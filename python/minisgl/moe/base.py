"""MoE 后端的抽象接口。

后端接收专家权重和路由 logits，完成 top-k 选择、token 分派、
专家 MLP 计算与加权汇总，返回与输入同形状的张量。
"""

from abc import ABC, abstractmethod

import torch


class BaseMoeBackend(ABC):
    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        activation: str,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor: ...
