"""模型通用组件：门控 MLP、MoE MLP、带 RoPE 的注意力。

各模型文件（llama / mistral / qwen*）只是选择不同的注意力配置
（bias、QK-Norm）和 MLP 类型，具体计算都复用这里的实现。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from minisgl.layers import (
    AttentionLayer,
    BaseOP,
    LinearColParallelMerged,
    LinearOProj,
    LinearQKVMerged,
    LinearReplicated,
    LinearRowParallel,
    MoELayer,
    RMSNorm,
    gelu_and_mul,
    silu_and_mul,
)
from minisgl.models import ModelConfig
from minisgl.utils import nvtx_annotate

if TYPE_CHECKING:
    import torch


class GatedMLP(BaseOP):
    """门控前馈网络（Llama/Qwen 的稠密 MLP）。

    结构：
        gate_up = [gate(x) | up(x)]       # 一次矩阵乘得到两段输出
        y = act(gate) * up
        out = down(y)
    gate 与 up 合并成一个列并行投影，减少一次 kernel 启动。
    """

    def __init__(self, config: ModelConfig):
        # 输出维是 2 * intermediate：前一半 gate，后一半 up
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            has_bias=False,
        )

        # 按模型配置选择激活函数（silu / gelu）
        FN_MAP = {"silu": silu_and_mul, "gelu": gelu_and_mul}
        act_fn = FN_MAP.get(config.hidden_act, None)
        if act_fn is None:
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")
        self.act_fn = act_fn
        self.down_proj = LinearRowParallel(
            config.intermediate_size,
            config.hidden_size,
            has_bias=False,
        )

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens, hidden] -> out: [tokens, hidden]"""
        gate_up = self.gate_up_proj.forward(x)
        # 及时释放输入，降低峰值显存
        del x
        y = self.act_fn(gate_up)
        del gate_up
        return self.down_proj.forward(y)


class MoEMLP(BaseOP):
    """MoE 前馈网络：一个共享的路由门 + 多个专家。

    gate 是复制权重的线性层（输出 num_experts 个 logits），
    专家计算交给 MoELayer / moe_backend。
    """

    def __init__(self, config: ModelConfig):
        self.experts = MoELayer(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
        )
        # 路由门：hidden -> num_experts，权重在所有 rank 复制
        self.gate = LinearReplicated(
            config.hidden_size,
            config.num_experts,
            has_bias=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """hidden_states: [tokens, hidden] -> [tokens, hidden]"""
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # 每个 token 对每个专家的路由分数
        router_logits = self.gate.forward(hidden_states)
        final_hidden_states = self.experts.forward(
            hidden_states=hidden_states, router_logits=router_logits
        )
        final_hidden_states = final_hidden_states.view(num_tokens, hidden_dim)
        return final_hidden_states


class RopeAttn(BaseOP):
    """完整的自注意力块：QKV 投影 -> 注意力层 -> 输出投影。

    各模型的差异通过参数体现：
    - has_attn_bias: Qwen2 的 QKV 投影带 bias；
    - has_qk_norm  : Qwen3 在注意力前做 QK-Norm。
    """

    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,
        has_attn_bias: bool = False,
        has_qk_norm: bool = False,
    ):
        head_dim = config.head_dim
        # Q/K/V 合并投影，按头切分到各 rank
        self.qkv_proj = LinearQKVMerged(
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            has_bias=has_attn_bias,
        )
        self.has_qk_norm = has_qk_norm
        # Qwen3 等模型在 Q/K 上各加一个 RMSNorm（无 bias）
        if has_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        self.attn = AttentionLayer(
            layer_id=layer_id,
            head_dim=head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            rotary_config=config.rotary_config,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
        )
        # 输出投影：输入是所有 Q 头的展平结果
        self.o_proj = LinearOProj(
            head_dim * config.num_qo_heads,
            config.hidden_size,
            has_bias=False,
        )

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens, hidden] -> out: [tokens, hidden]"""
        qkv = self.qkv_proj.forward(x)
        del x
        # AttentionLayer 内部完成切分、QK-Norm、RoPE 与注意力 kernel
        o = self.attn.forward(qkv)
        return self.o_proj.forward(o)


__all__ = ["GatedMLP", "RopeAttn", "MoEMLP"]
