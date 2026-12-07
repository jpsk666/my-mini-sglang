"""注意力层：QKV 拆分、QK-Norm、RoPE、调用注意力后端。

设计目的：把“层内计算”和“注意力 kernel 实现”解耦。
本类只负责准备 q/k/v；真正的注意力计算由 ctx.attn_backend
（FlashAttention / FlashInfer / TRT-LLM）按 batch 元数据完成。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import StateLessOP
from .rotary import get_rope

if TYPE_CHECKING:
    from minisgl.layers import RMSNorm
    from minisgl.models import RotaryConfig


class AttentionLayer(StateLessOP):
    """单层注意力（输入是已投影好的 QKV，不含线性投影）。

    数据流：
        qkv [tokens, qo_attn_dim + 2*kv_attn_dim]
          -> split 成 q / k / v
          -> 可选 QK-Norm（Qwen3 等模型）
          -> RoPE
          -> attn_backend.forward(...)
          -> o [tokens, qo_attn_dim]
    """

    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: RotaryConfig,
        q_norm: RMSNorm | None = None,
        k_norm: RMSNorm | None = None,
    ):
        # GQA/MQA 要求 Q 头数能整除 KV 头数，否则分组注意力不成立
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        tp_size = get_tp_info().size
        # 本 rank 负责的 Q 头数（必须均匀切分）与 KV 头数（不足时可复制）
        self.num_qo_heads = div_even(num_qo_heads, tp_size)
        self.num_kv_heads = div_even(num_kv_heads, tp_size, allow_replicate=True)
        # 本 rank 上 Q 与 K/V 的展平宽度
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        # 构造（带缓存的）RoPE；scaling 为空表示不做长度外推
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,
        )
        # 可选的 QK-Norm 模块（Qwen3 使用）
        self.q_norm = q_norm
        self.k_norm = k_norm

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        """qkv: [tokens, qo_attn_dim + 2*kv_attn_dim] -> o: [tokens, qo_attn_dim]"""
        ctx = get_global_ctx()
        # 沿最后一维切成 Q、K、V 三段
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        # QK-Norm 原地作用在 [tokens, heads, head_dim] 视图上
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        # 用当前 batch 的 position_ids 对 q/k 原地做旋转位置编码
        # positions: [num_tokens]；返回的 q/k 仍为 [num_tokens, heads, head_dim]
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        # 后端内部会按 batch.attn_metadata 读写 KV cache，返回 [tokens, num_qo_heads, head_dim]
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        # 展平头维，回到 [tokens, qo_attn_dim]
        return o.view(-1, self.qo_attn_dim)
