"""流式 detokenize：把逐 token 的输出增量解码成文本。

难点：一个 UTF-8 字符可能由多个 token 组成，必须避免把半个字符
提前发给前端。策略是对比“已解码前缀”和“当前解码结果”，只发送新增部分，
并在字符不完整（以 ``�`` 结尾）时退化为按可打印边界截断。

部分逻辑借鉴自 sglang / transformers 的 streamer。
"""

from dataclasses import dataclass
from typing import Dict, List

from minisgl.message import DetokenizeMsg
from transformers import PreTrainedTokenizerBase

# 借用自 sglang


def _is_chinese_char(cp: int):
    """判断码点是否属于 CJK 统一表意文字区。"""
    # CJK 区定义见：
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # 注意：CJK 区并不包含所有日文/韩文字符。
    # 现代韩文 Hangul、日文假名属于其它 Unicode 区，
    # 它们以空格分词，因此按普通语言处理，不做特殊判断。
    if (
        (cp >= 0x4E00 and cp <= 0x9FFF)
        or (cp >= 0x3400 and cp <= 0x4DBF)  #
        or (cp >= 0x20000 and cp <= 0x2A6DF)  #
        or (cp >= 0x2A700 and cp <= 0x2B73F)  #
        or (cp >= 0x2B740 and cp <= 0x2B81F)  #
        or (cp >= 0x2B820 and cp <= 0x2CEAF)  #
        or (cp >= 0xF900 and cp <= 0xFAFF)
        or (cp >= 0x2F800 and cp <= 0x2FA1F)  #
    ):  #
        return True

    return False


def find_printable_text(text: str):
    """返回 text 中最长的、以完整单词结尾的可打印前缀。

    规则：
    - 以换行结尾：整段都可打印；
    - 最后一个字符是 CJK：直接输出；
    - 倒数第二个是 CJK：输出到倒数第二个；
    - 其它情况：输出到最后一个空格（避免输出半个英文单词）。
    """
    # 借用自 transformers 的 streamer 实现

    # 换行之后把缓存全部刷出
    if text.endswith("\n"):
        return text
    # 最后一个 token 是 CJK 字符：直接输出
    elif len(text) > 0 and _is_chinese_char(ord(text[-1])):
        return text
    # 倒数第二个是 CJK：输出到倒数第二个
    elif len(text) > 1 and _is_chinese_char(ord(text[-2])):
        return text[:-1]
    # 否则输出到最后一个空格（简单启发式，避免输出不完整单词）
    else:
        return text[: text.rfind(" ") + 1]


@dataclass
class DecodeStatus:
    """单个请求的增量解码状态。"""

    decoded_ids: List[int]
    decoded_str: str
    read_offset: int  # 已读取的 token 数
    surr_offset: int  # 已参与“上下文对比”的 token 数
    sent_offset: int  # 已发送的字符串长度


class DetokenizeManager:
    """维护所有流式请求的解码状态。"""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        # uid -> DecodeStatus
        self.decode_map: Dict[int, DecodeStatus] = {}
        self.tokenizer = tokenizer
        self.eos_token_id = self.tokenizer.eos_token_id

    def detokenize(self, msgs: List[DetokenizeMsg]) -> List[str]:
        """批量解码新 token，返回每个请求本次新增的文本。

        返回示例：["你好", "", " world"]
        """
        read_ids: List[List[int]] = []
        surr_ids: List[List[int]] = []
        for msg in msgs:
            if msg.uid not in self.decode_map:
                self.decode_map[msg.uid] = DecodeStatus(
                    decoded_ids=[],
                    decoded_str="",
                    read_offset=0,
                    surr_offset=0,
                    sent_offset=0,
                )
            s = self.decode_map[msg.uid]
            # EOS 不写入输出
            if not (msg.finished and msg.next_token == self.eos_token_id):
                s.decoded_ids.append(msg.next_token)
            # 本次需要解码的全部 token，以及上一轮的“上下文 token”
            read_ids.append(s.decoded_ids[s.surr_offset :])
            surr_ids.append(s.decoded_ids[s.surr_offset : s.read_offset])

        read_texts = self.tokenizer.batch_decode(read_ids)
        surr_texts = self.tokenizer.batch_decode(surr_ids)

        incremental_strs: List[str] = []
        for msg, read_str, surr_str in zip(msgs, read_texts, surr_texts, strict=True):
            s = self.decode_map[msg.uid]
            # 去掉上一轮已解码的上下文，得到新增文本
            new_text = read_str[len(surr_str) :]
            # 流式块完整：更新解码状态
            if len(new_text) > 0 and not new_text.endswith("�"):
                output_str = s.decoded_str + new_text
                s.decoded_str = output_str
                s.surr_offset = s.read_offset
                s.read_offset = len(s.decoded_ids)
            else:
                # 字符不完整：只发送到可打印边界
                new_text = find_printable_text(new_text)
                output_str = s.decoded_str + new_text

            # 只返回尚未发送过的部分
            incremental_output = output_str[s.sent_offset :]
            s.sent_offset = len(output_str)
            incremental_strs.append(incremental_output)
            if msg.finished:
                del self.decode_map[msg.uid]

        return incremental_strs
