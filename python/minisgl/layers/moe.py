"""混合专家（MoE）层：路由 + 专家计算。

本层只保存专家权重，并调用 ctx.moe_backend 完成 top-k 路由与专家计算；
具体 kernel（fused / triton）由后端决定。
"""

import torch
from minisgl.core import get_global_ctx
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even

from .base import BaseOP


class MoELayer(BaseOP):
    """MoE 专家层。

    权重按专家堆叠：
        gate_up_proj: [num_experts, 2*intermediate/tp, hidden]
        down_proj:    [num_experts, hidden, intermediate/tp]

    前向把 router_logits 交给后端做 top-k 路由与加权求和。
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
    ):
        super().__init__()

        self.num_experts = num_experts
        # 每个 token 激活的专家数
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._comm = DistributedCommunicator()

        tp_info = get_tp_info()
        self.tp_size = tp_size = tp_info.size
        # 路由概率是否在 top-k 内重新归一化
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        # 中间维按 TP 均分；gate 与 up 拼接后是 2 倍
        intermediate_size_per_partition = div_even(intermediate_size, tp_size)
        self.gate_up_proj = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_size,
        )
        self.down_proj = torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
        )

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
        """hidden_states: [tokens, hidden]；router_logits: [tokens, num_experts]
        返回: [tokens, hidden]（各专家输出按路由权重加权求和）
        """
        ctx = get_global_ctx()
        # 后端完成 top-k 选择、token 分派、专家 MLP 与加权汇总
        final_hidden_states = ctx.moe_backend.forward(
            hidden_states=hidden_states,
            w1=self.gate_up_proj,
            w2=self.down_proj,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
            activation=self.activation,
            apply_router_weight_on_input=self.apply_router_weight_on_input,
        )
        # 专家中间维已按 TP 切分，各 rank 的部分和需要 all_reduce
        if self.tp_size > 1:
            final_hidden_states = self._comm.all_reduce(final_hidden_states)
        return final_hidden_states
