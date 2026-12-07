"""模型通用组件：门控 MLP、MoE MLP、带 RoPE 的注意力。

各模型文件（llama / mistral / qwen*）只是选择不同的注意力配置
（bias、QK-Norm）和 MLP 类型，具体计算都复用这里的实现。
"""

from __future__ import annotations  # 延迟注解求值，避免运行时解析尚未定义的类型

from typing import TYPE_CHECKING  # 仅类型检查时导入 torch

from minisgl.layers import (  # 从算子层库导入本模块需要的组件
    AttentionLayer,  # 完整注意力层：切分 QKV、RoPE、调用注意力后端
    BaseOP,  # 算子基类，提供参数注册与权重加载接口
    LinearColParallelMerged,  # 输出维列并行、可一次产出多段输出的线性层
    LinearOProj,  # 注意力输出投影（行并行）
    LinearQKVMerged,  # 融合的 QKV 投影层，支持 GQA 头数
    LinearReplicated,  # 权重在所有 rank 复制的线性层（用于路由门）
    LinearRowParallel,  # 输入维行并行的线性层
    MoELayer,  # MoE 专家计算层，内部调用 moe_backend
    RMSNorm,  # RMS 归一化层
    gelu_and_mul,  # GELU 门控激活：act(gate) * up
    silu_and_mul,  # SiLU 门控激活：act(gate) * up
)
from minisgl.models import ModelConfig  # 统一模型超参快照
from minisgl.utils import nvtx_annotate  # NVTX 性能标注装饰器，便于 profiling

if TYPE_CHECKING:  # 仅在类型检查时导入 torch
    import torch  # 用于 forward 的 Tensor 类型注解


class GatedMLP(BaseOP):  # Llama/Qwen 系列使用的门控前馈网络
    """门控前馈网络（Llama/Qwen 的稠密 MLP）。

    结构：
        gate_up = [gate(x) | up(x)]       # 一次矩阵乘得到两段输出
        y = act(gate) * up
        out = down(y)
    gate 与 up 合并成一个列并行投影，减少一次 kernel 启动。

    输入:  x   [tokens, hidden]
    输出: out  [tokens, hidden]
    """

    def __init__(self, config: ModelConfig):  # 依据配置构造上/下投影并选定激活函数
        # 输出维是 2 * intermediate：前一半 gate，后一半 up
        self.gate_up_proj = LinearColParallelMerged(  # 融合的 gate/up 列并行投影
            config.hidden_size,  # 输入维度
            [config.intermediate_size, config.intermediate_size],  # 两段输出各 intermediate 维
            has_bias=False,  # Llama/Qwen 的 MLP 无 bias
        )

        # 按模型配置选择激活函数（silu / gelu）
        FN_MAP = {"silu": silu_and_mul, "gelu": gelu_and_mul}  # 配置名到门控激活函数的映射
        act_fn = FN_MAP.get(config.hidden_act, None)  # 查找配置指定的激活函数
        if act_fn is None:  # 配置了不支持的激活名
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")  # 启动即报错，避免静默错误
        self.act_fn = act_fn  # 保存选定的激活函数
        self.down_proj = LinearRowParallel(  # 下行投影：中间维回到隐藏维
            config.intermediate_size,  # 输入维度
            config.hidden_size,  # 输出维度
            has_bias=False,  # 无 bias
        )

    @nvtx_annotate("MLP")  # 在 profiling 中标记为 MLP 段
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 执行门控 MLP 前向
        """x: [tokens, hidden] -> out: [tokens, hidden]"""
        gate_up = self.gate_up_proj.forward(x)  # 一次矩阵乘得到拼接的 gate/up 两段
        # 及时释放输入，降低峰值显存
        del x  # 输入已不再需要，删除引用以便显存尽快回收
        y = self.act_fn(gate_up)  # 门控激活：act(gate) * up，输出 [tokens, intermediate]
        del gate_up  # 融合张量已消费，释放其显存
        return self.down_proj.forward(y)  # 下行投影回 [tokens, hidden]


class MoEMLP(BaseOP):  # MoE 模型使用的前馈网络
    """MoE 前馈网络：一个共享的路由门 + 多个专家。

    gate 是复制权重的线性层（输出 num_experts 个 logits），
    专家计算交给 MoELayer / moe_backend。

    输入:  hidden_states [tokens, hidden]
    输出:                [tokens, hidden]
    """

    def __init__(self, config: ModelConfig):  # 构造专家层与路由门
        self.experts = MoELayer(  # 专家计算层，内部按 top-k 路由分发 token
            num_experts=config.num_experts,  # 专家总数
            top_k=config.num_experts_per_tok,  # 每个 token 激活的专家数
            hidden_size=config.hidden_size,  # 隐藏维
            intermediate_size=config.moe_intermediate_size,  # 单专家中间维
            renormalize=config.norm_topk_prob,  # 是否对路由权重重新归一化
        )
        # 路由门：hidden -> num_experts，权重在所有 rank 复制
        self.gate = LinearReplicated(  # 每个 rank 都持有完整路由权重
            config.hidden_size,  # 输入维度
            config.num_experts,  # 输出为每个专家的 logit
            has_bias=False,  # 路由门无 bias
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # 执行路由与专家计算
        """hidden_states: [tokens, hidden] -> [tokens, hidden]"""
        num_tokens, hidden_dim = hidden_states.shape  # 记录原始形状，便于最后还原
        hidden_states = hidden_states.view(-1, hidden_dim)  # 展平成二维 token 矩阵
        # 每个 token 对每个专家的路由分数
        router_logits = self.gate.forward(hidden_states)  # 输出 [tokens, num_experts]
        final_hidden_states = self.experts.forward(  # 按路由分数分发给 top-k 专家并加权求和
            hidden_states=hidden_states, router_logits=router_logits  # 传入 token 与路由 logits
        )
        final_hidden_states = final_hidden_states.view(num_tokens, hidden_dim)  # 还原为原始 token 形状
        return final_hidden_states  # 返回 [tokens, hidden]


class RopeAttn(BaseOP):  # 带 RoPE 的完整自注意力块
    """完整的自注意力块：QKV 投影 -> 注意力层 -> 输出投影。

    各模型的差异通过参数体现：
    - has_attn_bias: Qwen2 的 QKV 投影带 bias；
    - has_qk_norm  : Qwen3 在注意力前做 QK-Norm。

    输入:  x   [tokens, hidden]
    输出: out  [tokens, hidden]
    """

    def __init__(  # 构造 QKV 投影、可选 QK-Norm、注意力层与输出投影
        self,
        config: ModelConfig,  # 模型超参
        layer_id: int,  # 当前层号，供 KV cache 与 NVTX 使用
        *,
        has_attn_bias: bool = False,  # QKV 投影是否带 bias（Qwen2 为 True）
        has_qk_norm: bool = False,  # 是否在注意力前对 Q/K 做 RMSNorm（Qwen3 为 True）
    ):
        head_dim = config.head_dim  # 缓存单头维度，后续多处使用
        # Q/K/V 合并投影，按头切分到各 rank
        self.qkv_proj = LinearQKVMerged(  # 一次投影产出 Q/K/V
            hidden_size=config.hidden_size,  # 输入隐藏维
            head_dim=config.head_dim,  # 单头维度
            num_qo_heads=config.num_qo_heads,  # Query 头数
            num_kv_heads=config.num_kv_heads,  # KV 头数
            has_bias=has_attn_bias,  # 是否带 bias
        )
        self.has_qk_norm = has_qk_norm  # 记录是否启用 QK-Norm
        # Qwen3 等模型在 Q/K 上各加一个 RMSNorm（无 bias）
        if has_qk_norm:  # 启用 QK-Norm 时构造两个独立 norm
            self.q_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)  # Query 的 RMSNorm
            self.k_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)  # Key 的 RMSNorm
        else:  # 不启用时置空，注意力层据此跳过归一化
            self.q_norm = None  # 无 Q-norm
            self.k_norm = None  # 无 K-norm
        self.attn = AttentionLayer(  # 注意力层：完成切分、RoPE 与 attention kernel
            layer_id=layer_id,  # 当前层号
            head_dim=head_dim,  # 单头维度
            num_qo_heads=config.num_qo_heads,  # Query 头数
            num_kv_heads=config.num_kv_heads,  # KV 头数
            rotary_config=config.rotary_config,  # RoPE 参数
            q_norm=self.q_norm,  # 可选 Q-norm
            k_norm=self.k_norm,  # 可选 K-norm
        )
        # 输出投影：输入是所有 Q 头的展平结果
        self.o_proj = LinearOProj(  # 多头输出融合投影
            head_dim * config.num_qo_heads,  # 输入为全部 Q 头展平后的维度
            config.hidden_size,  # 输出回隐藏维
            has_bias=False,  # 输出投影无 bias
        )

    @nvtx_annotate("MHA")  # 在 profiling 中标记为多头注意力段
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 执行 QKV 投影、注意力与输出投影
        """x: [tokens, hidden] -> out: [tokens, hidden]"""
        qkv = self.qkv_proj.forward(x)  # 融合投影得到 Q/K/V
        del x  # 输入已消费，及时释放显存
        # AttentionLayer 内部完成切分、QK-Norm、RoPE 与注意力 kernel
        o = self.attn.forward(qkv)  # 注意力输出 [tokens, num_qo_heads * head_dim]
        return self.o_proj.forward(o)  # 输出投影回 [tokens, hidden]


__all__ = ["GatedMLP", "RopeAttn", "MoEMLP"]  # 对外暴露三种通用组件
