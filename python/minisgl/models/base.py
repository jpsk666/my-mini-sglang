"""模型基类：所有因果语言模型都实现无参 forward()。

输入从全局 Context 的当前 batch 中读取，而不是通过参数传入，
这样可以与调度器 / 注意力后端共享同一份 batch 元数据。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.layers import BaseOP

if TYPE_CHECKING:
    import torch


class BaseLLMModel(ABC, BaseOP):
    """因果语言模型接口。

    forward() 返回 logits: [num_active_tokens, vocab_size]。
    """

    @abstractmethod
    def forward(self) -> torch.Tensor: ...
