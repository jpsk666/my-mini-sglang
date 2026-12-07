"""批量 tokenize：普通文本直接编码，消息列表按 chat template 拼接。

把前端发来的 ``TokenizeMsg`` 转换成 int32 一维张量，作为 ``UserMsg.input_ids``
下发给调度器。
"""

from __future__ import annotations  # 启用延迟注解，简化类型标注

from typing import List  # 列表类型注解

import torch  # PyTorch 张量，用于承载 input_ids
from minisgl.message import TokenizeMsg  # 待编码的请求消息
from transformers import PreTrainedTokenizerBase  # HuggingFace tokenizer 基类


class TokenizeManager:  # 负责把文本 / chat 消息编码成 token 张量
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:  # 绑定底层 tokenizer
        self.tokenizer = tokenizer  # 保存 tokenizer 供编码使用

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:  # 批量编码多个请求
        """返回每个请求的 input_ids。

        参数：msgs 为待编码请求列表，text 可为 str 或 chat 消息列表。
        返回示例：
            [Tensor[int32, (12,)], Tensor[int32, (37,)]]
        """
        results: List[torch.Tensor] = []  # 每个请求的编码结果
        # TODO: 目前逐条编码，后续可改为批量编码
        for msg in msgs:  # 逐条处理请求
            if isinstance(msg.text, list):  # chat 消息列表需要套模板
                # 消息列表：套用 chat template 并加上 generation prompt
                prompt = self.tokenizer.apply_chat_template(  # 把对话历史渲染成单段文本
                    msg.text,  # 对话消息列表
                    tokenize=False,  # 先返回字符串，随后统一 encode
                    add_generation_prompt=True,  # 末尾追加生成提示，引导模型续写
                )
                assert isinstance(prompt, str)  # tokenize=False 时应返回字符串
            else:  # 已是纯文本
                prompt = msg.text  # 直接使用
            input_ids: torch.Tensor = (  # type: ignore
                self.tokenizer.encode(prompt, return_tensors="pt")  # 编码成 [1, n] 的 pt 张量
            )
            # 展平成一维 int32，便于消息序列化
            results.append(input_ids.view(-1).to(torch.int32))  # 展平并转 int32 后收集
        return results  # 返回每个请求的 input_ids 张量列表
