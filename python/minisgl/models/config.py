"""模型配置：把 HuggingFace config 归一化成 MiniSGL 需要的字段。

不同模型（Llama / Mistral / Qwen）的字段命名略有差异，
这里统一兜底，避免各模型实现里到处写 getattr。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from transformers import PretrainedConfig


@dataclass(frozen=True)
class RotaryConfig:
    """RoPE 参数。

    scaling: HF 的 rope_scaling 字典（如 {"rope_type": "llama3", ...}），
             为 None 表示标准 RoPE。
    """

    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None


@dataclass(frozen=True)
class ModelConfig:
    """MiniSGL 内部使用的模型超参快照。"""

    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]

    @property
    def is_moe(self) -> bool:
        # 目前用 model_type 里是否含 "moe" 判断（如 qwen3_moe）
        return "moe" in self.model_type

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        """从 HF PretrainedConfig 构造；兼容多模态的 text_config 嵌套。"""
        # 多模态模型（如 Mistral3）把语言模型配置放在 text_config 下
        if hasattr(config, "text_config") and config.text_config is not None:
            top = config
            config = config.text_config
            # 顶层存在、子配置缺失时，把关键字段回填到 text_config
            for attr in ("architectures", "rope_theta", "rope_scaling"):
                if not getattr(config, attr, None) and getattr(top, attr, None):
                    setattr(config, attr, getattr(top, attr))

        # 以下字段在不同模型里可能缺失，给出与 HF 一致的默认值
        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        # 优先用显式 head_dim；老配置没有该字段时用 hidden / heads 推导
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "llama")
        # MoE 相关字段；稠密模型默认为 0
        num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", 0))
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)
        norm_topk_prob = getattr(config, "norm_topk_prob", False)
        architectures = getattr(config, "architectures", ["LlamaForCausalLM"])

        # Llama/Qwen 的 rope_theta 是顶层字段；Mistral 放在 rope_scaling 里
        rope_scaling = getattr(config, "rope_scaling", None)
        rope_theta = getattr(config, "rope_theta", None) or rope_scaling["rope_theta"]

        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            # MiniSGL 目前整段 head_dim 都参与旋转
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                scaling=rope_scaling,
            ),
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            model_type=model_type,
            architectures=architectures,
        )
