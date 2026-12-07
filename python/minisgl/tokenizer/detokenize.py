"""流式 detokenize：把逐 token 的输出增量解码成文本。

难点：一个 UTF-8 字符可能由多个 token 组成，必须避免把半个字符提前发给
前端。策略是对比“已解码前缀”和“当前解码结果”，只发送新增部分，并在
字符不完整（解码结果以 ``�`` 结尾）时退化为按可打印边界截断。

部分逻辑借鉴自 sglang / transformers 的 streamer。
"""

from dataclasses import dataclass  # 数据类装饰器，保存每个请求的增量解码状态
from typing import Dict, List  # uid 映射与消息列表的类型注解

from minisgl.message import DetokenizeMsg  # 调度器产出的单个新 token 消息
from transformers import PreTrainedTokenizerBase  # HuggingFace tokenizer 基类，提供 batch_decode

# 借用自 sglang


def _is_chinese_char(cp: int):  # 判断码点是否属于 CJK 统一表意文字相关区段
    """判断码点是否属于 CJK 统一表意文字区。

    参数：cp 为 Unicode 码点（整数）。
    返回：属于 CJK 区段返回 True，否则 False。
    """
    # CJK 区定义见：
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # 注意：CJK 区并不包含所有日文/韩文字符。
    # 现代韩文 Hangul、日文假名属于其它 Unicode 区，
    # 它们以空格分词，因此按普通语言处理，不做特殊判断。
    if (
        (cp >= 0x4E00 and cp <= 0x9FFF)  # 基本 CJK 统一表意文字
        or (cp >= 0x3400 and cp <= 0x4DBF)  # 扩展 A 区
        or (cp >= 0x20000 and cp <= 0x2A6DF)  # 扩展 B 区
        or (cp >= 0x2A700 and cp <= 0x2B73F)  # 扩展 C 区
        or (cp >= 0x2B740 and cp <= 0x2B81F)  # 扩展 D 区
        or (cp >= 0x2B820 and cp <= 0x2CEAF)  # 扩展 E 区
        or (cp >= 0xF900 and cp <= 0xFAFF)  # 兼容表意文字
        or (cp >= 0x2F800 and cp <= 0x2FA1F)  # 兼容表意文字补充
    ):  # 命中任一 CJK 区段
        return True  # 视为中文类字符

    return False  # 不属于上述任何区段


def find_printable_text(text: str):  # 截取可安全发送的可打印前缀
    """返回 text 中最长的、以完整单词结尾的可打印前缀。

    规则：
    - 以换行结尾：整段都可打印；
    - 最后一个字符是 CJK：直接输出；
    - 倒数第二个是 CJK：输出到倒数第二个；
    - 其它情况：输出到最后一个空格（避免输出半个英文单词）。

    返回：可安全发送的字符串前缀（可能为空串）。
    """
    # 借用自 transformers 的 streamer 实现

    # 换行之后把缓存全部刷出
    if text.endswith("\n"):  # 换行是明确边界，整段安全
        return text  # 全部输出
    # 最后一个 token 是 CJK 字符：直接输出
    elif len(text) > 0 and _is_chinese_char(ord(text[-1])):  # 末字符为 CJK
        return text  # CJK 单字独立，整段可输出
    # 倒数第二个是 CJK：输出到倒数第二个
    elif len(text) > 1 and _is_chinese_char(ord(text[-2])):  # 末字符可能是半个多字节字符
        return text[:-1]  # 保留到倒数第二个，避免发送半个字符
    # 否则输出到最后一个空格（简单启发式，避免输出不完整单词）
    else:  # 按英文单词边界截断
        return text[: text.rfind(" ") + 1]  # 取到最后一个空格（含空格）；无空格时返回空串


@dataclass  # 数据类：追踪单个请求的解码进度
class DecodeStatus:  # 单个请求的增量解码状态
    """单个请求的增量解码状态。

    decoded_ids：累计的所有输出 token。
    decoded_str：已解码并确认完整的文本。
    read_offset / surr_offset / sent_offset：三个游标，分别记录已读取 token 数、
    已作为上下文对比的 token 数、已发送的字符串长度。
    """

    decoded_ids: List[int]  # 累计的输出 token id 列表
    decoded_str: str  # 已确认完整的解码文本
    read_offset: int  # 已读取的 token 数
    surr_offset: int  # 已参与“上下文对比”的 token 数
    sent_offset: int  # 已发送的字符串长度


class DetokenizeManager:  # 维护所有流式请求的解码状态
    """维护所有流式请求的解码状态，把逐 token 消息转成增量文本。"""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:  # 绑定 tokenizer 并初始化状态表
        # uid -> DecodeStatus
        self.decode_map: Dict[int, DecodeStatus] = {}  # 按请求 uid 保存解码进度
        self.tokenizer = tokenizer  # 用于批量解码的 tokenizer
        self.eos_token_id = self.tokenizer.eos_token_id  # 缓存 EOS id，便于过滤结束 token

    def detokenize(self, msgs: List[DetokenizeMsg]) -> List[str]:  # 批量解码并返回每请求的新增文本
        """批量解码新 token，返回每个请求本次新增的文本。

        参数：msgs 为本轮收到的 DetokenizeMsg 列表。
        返回：与 msgs 等长的字符串列表，元素是本次新增文本。
        返回示例：["你好", "", " world"]
        """
        read_ids: List[List[int]] = []  # 每个请求本批需要解码的完整 token 序列
        surr_ids: List[List[int]] = []  # 每个请求上一轮已解码的上下文 token 序列
        for msg in msgs:  # 逐条更新解码状态
            if msg.uid not in self.decode_map:  # 首次见到该请求
                self.decode_map[msg.uid] = DecodeStatus(  # 初始化解码进度
                    decoded_ids=[],  # 尚无 token
                    decoded_str="",  # 尚无已确认文本
                    read_offset=0,  # 读游标从 0 开始
                    surr_offset=0,  # 上下文游标从 0 开始
                    sent_offset=0,  # 已发送长度从 0 开始
                )
            s = self.decode_map[msg.uid]  # 取出该请求的状态
            # EOS 不写入输出
            if not (msg.finished and msg.next_token == self.eos_token_id):  # 结束 token 为 EOS 时跳过
                s.decoded_ids.append(msg.next_token)  # 追加有效 token
            # 本次需要解码的全部 token，以及上一轮的“上下文 token”
            read_ids.append(s.decoded_ids[s.surr_offset :])  # 从上下文游标到末尾的全部 token
            surr_ids.append(s.decoded_ids[s.surr_offset : s.read_offset])  # 上一轮已解码的上下文部分

        read_texts = self.tokenizer.batch_decode(read_ids)  # 一次性批量解码完整序列
        surr_texts = self.tokenizer.batch_decode(surr_ids)  # 一次性批量解码上下文序列

        incremental_strs: List[str] = []  # 每个请求本次新增的文本
        for msg, read_str, surr_str in zip(msgs, read_texts, surr_texts, strict=True):  # 逐请求计算增量
            s = self.decode_map[msg.uid]  # 取出该请求状态
            # 去掉上一轮已解码的上下文，得到新增文本
            new_text = read_str[len(surr_str) :]  # 用上下文长度截掉重复前缀
            # 流式块完整：更新解码状态
            if len(new_text) > 0 and not new_text.endswith("�"):  # 无替换字符说明字符完整
                output_str = s.decoded_str + new_text  # 拼到已确认文本之后
                s.decoded_str = output_str  # 更新已确认文本
                s.surr_offset = s.read_offset  # 上一轮读到的位置成为新的上下文起点
                s.read_offset = len(s.decoded_ids)  # 读游标推进到最新 token
            else:  # 出现替换字符或空串，说明可能截断在多字节字符中间
                # 字符不完整：只发送到可打印边界
                new_text = find_printable_text(new_text)  # 截取可安全发送的前缀
                output_str = s.decoded_str + new_text  # 拼到已确认文本之后

            # 只返回尚未发送过的部分
            incremental_output = output_str[s.sent_offset :]  # 切除已发送前缀
            s.sent_offset = len(output_str)  # 更新已发送长度
            incremental_strs.append(incremental_output)  # 记录本请求增量
            if msg.finished:  # 请求结束，释放状态
                del self.decode_map[msg.uid]  # 清理该 uid 的解码进度

        return incremental_strs  # 返回与输入等长的增量文本列表
