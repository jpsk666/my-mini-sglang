"""混合专家（MoE）层：路由 + 专家计算。

本层只保存专家权重，并调用 ctx.moe_backend 完成 top-k 路由与专家计算；
具体 kernel（fused / triton）由后端决定。

设计目的：把专家权重布局与路由算法解耦，不同后端可复用同一份权重。
"""

import torch  # PyTorch，用于分配专家权重占位张量
from minisgl.core import get_global_ctx  # 读取全局 Context（含 MoE 后端）
from minisgl.distributed import DistributedCommunicator, get_tp_info  # 通信器与 TP 信息
from minisgl.utils import div_even  # 把中间维按 TP 均匀切分

from .base import BaseOP  # 带参数算子基类


class MoELayer(BaseOP):  # MoE 专家层
    """MoE 专家层。

    权重按专家堆叠：
        gate_up_proj: [num_experts, 2*intermediate/tp, hidden]
        down_proj:    [num_experts, hidden, intermediate/tp]

    前向把 router_logits 交给后端做 top-k 路由与加权求和。
    """

    def __init__(
        self,
        num_experts: int,  # 专家总数
        top_k: int,  # 每个 token 激活的专家数
        hidden_size: int,  # 隐藏维
        intermediate_size: int,  # 专家 MLP 中间维（切分前）
        renormalize: bool = True,  # 是否在 top-k 内重新归一化路由概率
        activation: str = "silu",  # 专家 MLP 使用的激活函数名
        apply_router_weight_on_input: bool = False,  # 路由权重是否作用在输入上
    ):  # 分配按专家堆叠的权重占位
        super().__init__()  # 初始化基类

        self.num_experts = num_experts  # 保存专家数
        # 每个 token 激活的专家数
        self.top_k = top_k  # 保存 top-k
        self.hidden_size = hidden_size  # 保存隐藏维
        self.intermediate_size = intermediate_size  # 保存完整中间维
        self._comm = DistributedCommunicator()  # 跨 rank 通信器

        tp_info = get_tp_info()  # 获取 TP 信息
        self.tp_size = tp_size = tp_info.size  # 保存 TP size（同时赋给局部变量）
        # 路由概率是否在 top-k 内重新归一化
        self.renormalize = renormalize  # 保存归一化开关
        self.activation = activation  # 保存激活函数名
        self.apply_router_weight_on_input = apply_router_weight_on_input  # 保存路由权重作用位置
        # 中间维按 TP 均分；gate 与 up 拼接后是 2 倍
        intermediate_size_per_partition = div_even(intermediate_size, tp_size)  # 本 rank 中间维
        self.gate_up_proj = torch.empty(  # gate 与 up 合并权重，[E, 2*I/tp, H]
            num_experts,  # 每个专家一份
            2 * intermediate_size_per_partition,  # gate 与 up 拼接
            hidden_size,  # 输入隐藏维
        )
        self.down_proj = torch.empty(  # down 投影权重，[E, H, I/tp]
            num_experts,  # 每个专家一份
            hidden_size,  # 输出隐藏维
            intermediate_size_per_partition,  # 输入中间维（已切分）
        )

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):  # MoE 前向
        """hidden_states: [tokens, hidden]；router_logits: [tokens, num_experts]
        返回: [tokens, hidden]（各专家输出按路由权重加权求和）
        """
        ctx = get_global_ctx()  # 取得全局 Context
        # 后端完成 top-k 选择、token 分派、专家 MLP 与加权汇总
        final_hidden_states = ctx.moe_backend.forward(  # 调用后端执行路由与专家计算
            hidden_states=hidden_states,  # [tokens, hidden] 输入
            w1=self.gate_up_proj,  # gate/up 合并权重
            w2=self.down_proj,  # down 投影权重
            gating_output=router_logits,  # [tokens, num_experts] 路由 logits
            topk=self.top_k,  # 每 token 激活数
            renormalize=self.renormalize,  # 是否重新归一化
            activation=self.activation,  # 激活函数名
            apply_router_weight_on_input=self.apply_router_weight_on_input,  # 路由权重作用位置
        )
        # 专家中间维已按 TP 切分，各 rank 的部分和需要 all_reduce
        if self.tp_size > 1:  # 多卡才需要通信
            final_hidden_states = self._comm.all_reduce(final_hidden_states)  # 求和得到完整输出
        return final_hidden_states  # 返回 [tokens, hidden]
