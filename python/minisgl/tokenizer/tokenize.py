"""批量 tokenize：普通文本直接编码，消息列表按 chat template 拼接。"""

from __future__ import annotations

from typing import List

import torch
from minisgl.message import TokenizeMsg
from transformers import PreTrainedTokenizerBase


class TokenizeManager:
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        """返回每个请求的 input_ids。

        返回示例：
            [Tensor[int32, (12,)], Tensor[int32, (37,)]]
        """
        results: List[torch.Tensor] = []
        # TODO: 目前逐条编码，后续可改为批量编码
        for msg in msgs:
            if isinstance(msg.text, list):
                # 消息列表：套用 chat template 并加上 generation prompt
                prompt = self.tokenizer.apply_chat_template(
                    msg.text,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                assert isinstance(prompt, str)
            else:
                prompt = msg.text
            input_ids: torch.Tensor = (  # type: ignore
                self.tokenizer.encode(prompt, return_tensors="pt")
            )
            # 展平成一维 int32，便于消息序列化
            results.append(input_ids.view(-1).to(torch.int32))
        return results
