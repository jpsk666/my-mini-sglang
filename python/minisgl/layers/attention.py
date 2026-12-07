"""注意力层：QKV 拆分、QK-Norm、RoPE、调用注意力后端。

设计目的：把“层内计算”和“注意力 kernel 实现”解耦。
本类只负责准备 q/k/v；真正的注意力计算由 ctx.attn_backend
（FlashAttention / FlashInfer / TRT-LLM）按 batch 元数据完成。

这样切换后端时无需改动模型结构，只需替换 Context 中的 backend 实例。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用未定义类型

from typing import TYPE_CHECKING  # 仅用于类型检查，避免运行时不必要导入

import torch  # PyTorch，用于张量与 split/view 等操作
from minisgl.core import get_global_ctx  # 读取全局 Context（含 batch 与后端）
from minisgl.distributed import get_tp_info  # 获取 TP rank / world size
from minisgl.utils import div_even  # 把维度按 TP 均匀切分的工具

from .base import StateLessOP  # 无参数算子基类
from .rotary import get_rope  # 带缓存的 RoPE 工厂

if TYPE_CHECKING:  # 仅在类型检查时导入
    from minisgl.layers import RMSNorm  # QK-Norm 模块类型
    from minisgl.models import RotaryConfig  # RoPE 配置类型


class AttentionLayer(StateLessOP):  # 单层注意力算子（不含线性投影）
    """单层注意力（输入是已投影好的 QKV，不含线性投影）。

    数据流：
        qkv [tokens, qo_attn_dim + 2*kv_attn_dim]
          -> split 成 q / k / v
          -> 可选 QK-Norm（Qwen3 等模型）
          -> RoPE
          -> attn_backend.forward(...)
          -> o [tokens, qo_attn_dim]
    """

    def __init__(  # 构造：完成 TP 切分与 RoPE 准备
        self,  # 实例自身
        layer_id: int,  # 层编号，供后端读写对应层的 KV cache
        num_qo_heads: int,  # 全局 Q/输出头数
        num_kv_heads: int,  # 全局 KV 头数（GQA/MQA 时可小于 Q 头数）
        head_dim: int,  # 每个头的维度
        rotary_config: RotaryConfig,  # RoPE 相关配置
        q_norm: RMSNorm | None = None,  # 可选 Q 归一化模块
        k_norm: RMSNorm | None = None,  # 可选 K 归一化模块
    ):  # 构造时完成 TP 切分与 RoPE 缓存准备
        # GQA/MQA 要求 Q 头数能整除 KV 头数，否则分组注意力不成立
        assert num_qo_heads % num_kv_heads == 0  # 校验头数整除关系
        self.layer_id = layer_id  # 保存层号
        self.head_dim = head_dim  # 保存头维
        tp_size = get_tp_info().size  # 当前 TP world size
        # 本 rank 负责的 Q 头数（必须均匀切分）与 KV 头数（不足时可复制）
        self.num_qo_heads = div_even(num_qo_heads, tp_size)  # 均匀切分 Q 头
        self.num_kv_heads = div_even(num_kv_heads, tp_size, allow_replicate=True)  # KV 头不足时复制
        # 本 rank 上 Q 与 K/V 的展平宽度
        self.qo_attn_dim = self.num_qo_heads * head_dim  # 本 rank Q 的展平维度
        self.kv_attn_dim = self.num_kv_heads * head_dim  # 本 rank K/V 的展平维度
        # 构造（带缓存的）RoPE；scaling 为空表示不做长度外推
        self.rotary = get_rope(  # 获取或构造按参数缓存的 RoPE 实例
            head_dim=head_dim,  # 参与旋转的头维
            rotary_dim=rotary_config.rotary_dim,  # 实际参与旋转的维度
            max_position=rotary_config.max_position,  # 缓存的最大位置数
            base=rotary_config.base,  # 旋转频率基数
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,  # dict 转 tuple 以便缓存哈希
        )
        # 可选的 QK-Norm 模块（Qwen3 使用）
        self.q_norm = q_norm  # 保存 Q 归一化模块
        self.k_norm = k_norm  # 保存 K 归一化模块

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:  # 单层注意力前向
        """qkv: [tokens, qo_attn_dim + 2*kv_attn_dim] -> o: [tokens, qo_attn_dim]"""  # 单层注意力的输入输出形状
        ctx = get_global_ctx()  # 拿到全局 Context
        # 沿最后一维切成 Q、K、V 三段
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)  # 按本 rank 维度切分
        # QK-Norm 原地作用在 [tokens, heads, head_dim] 视图上
        if self.q_norm is not None:  # 模型配置了 Q-Norm 才执行
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))  # 原地归一化 Q
        if self.k_norm is not None:  # 模型配置了 K-Norm 才执行
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))  # 原地归一化 K
        # 用当前 batch 的 position_ids 对 q/k 原地做旋转位置编码
        # positions: [num_tokens]；返回的 q/k 仍为 [num_tokens, heads, head_dim]
        q, k = self.rotary.forward(ctx.batch.positions, q, k)  # 按位置对 q/k 施加 RoPE
        q = q.view(-1, self.num_qo_heads, self.head_dim)  # 显式整理为带头的三维视图
        # 后端内部会按 batch.attn_metadata 读写 KV cache，返回 [tokens, num_qo_heads, head_dim]
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)  # 调用后端完成注意力计算
        # 展平头维，回到 [tokens, qo_attn_dim]
        return o.view(-1, self.qo_attn_dim)  # 合并头维作为输出
