"""模型配置：把 HuggingFace config 归一化成 MiniSGL 需要的字段。

不同模型（Llama / Mistral / Qwen）的字段命名略有差异，
这里统一兜底，避免各模型实现里到处写 getattr。
"""

from __future__ import annotations  # 延迟注解求值，允许在注解中使用尚未定义的类型
from dataclasses import dataclass  # 用 dataclass 声明不可变的配置快照
from typing import Any, Dict  # Any 表示任意 JSON 值，Dict 用于描述 rope_scaling 结构
from transformers import PretrainedConfig  # HF 预训练配置类型，作为输入的公共基类


@dataclass(frozen=True)  # 冻结 dataclass：实例不可变，避免运行时被意外改写
class RotaryConfig:  # RoPE 参数快照，供注意力层构造旋转位置编码
    """RoPE 参数。

    scaling: HF 的 rope_scaling 字典（如 {"rope_type": "llama3", ...}），
             为 None 表示标准 RoPE。
    """

    head_dim: int  # 每个注意力头的维度，决定旋转向量的长度
    rotary_dim: int  # 实际参与旋转的维度；MiniSGL 中等于 head_dim
    max_position: int  # 支持的最大位置（来自 max_position_embeddings）
    base: float  # 旋转角的频率基数，通常为 rope_theta（如 10000.0）
    scaling: Dict[str, Any] | None  # RoPE 缩放配置；None 表示按标准 RoPE 计算


@dataclass(frozen=True)  # 冻结 dataclass：构造后只读，可作为全局共享配置
class ModelConfig:  # MiniSGL 内部统一的模型超参快照
    """MiniSGL 内部使用的模型超参快照。"""

    num_layers: int  # Transformer 解码层数量
    num_qo_heads: int  # Query 头数（所有 TP rank 合并后的全局值）
    num_kv_heads: int  # Key/Value 头数，GQA 下小于 num_qo_heads
    head_dim: int  # 单头维度
    hidden_size: int  # 隐藏层维度
    vocab_size: int  # 词表大小
    intermediate_size: int  # 稠密 MLP 的中间层维度
    rms_norm_eps: float  # RMSNorm 的数值稳定项
    rotary_config: RotaryConfig  # 旋转位置编码参数
    hidden_act: str  # 激活函数名（如 "silu" / "gelu"）
    tie_word_embeddings: bool  # 是否让输入 embedding 与 LM head 共享权重
    num_experts: int  # 专家总数；稠密模型为 0
    num_experts_per_tok: int  # 每个 token 激活的专家数（top-k）
    moe_intermediate_size: int  # 单个专家的中间层维度；稠密模型为 0
    norm_topk_prob: bool  # 是否对 top-k 路由权重重新归一化
    model_type: str  # 模型类型标识（如 "llama" / "qwen3_moe"）
    architectures: list[str]  # HF architectures 列表，用于查注册表

    @property
    def is_moe(self) -> bool:  # 判断是否为 MoE 模型，决定 MLP 与权重加载分支
        # 目前用 model_type 里是否含 "moe" 判断（如 qwen3_moe）
        return "moe" in self.model_type  # 含 "moe" 子串即视为 MoE 结构

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:  # 由 HF 配置构造内部快照的工厂方法
        """从 HF PretrainedConfig 构造；兼容多模态的 text_config 嵌套。

        参数:
            config: transformers 的 PretrainedConfig 实例或其多模态变体。
        返回:
            ModelConfig，字段已补全默认值，可直接驱动各模型实现。
        """
        # 多模态模型（如 Mistral3）把语言模型配置放在 text_config 下
        if hasattr(config, "text_config") and config.text_config is not None:  # 检测到嵌套语言模型配置
            top = config  # 暂存顶层配置，稍后用于回填缺失字段
            config = config.text_config  # 后续统一从子配置读取语言模型参数
            # 顶层存在、子配置缺失时，把关键字段回填到 text_config
            for attr in ("architectures", "rope_theta", "rope_scaling"):  # 只回填这三个易丢字段
                if not getattr(config, attr, None) and getattr(top, attr, None):  # 子配置为空且顶层有值
                    setattr(config, attr, getattr(top, attr))  # 用顶层值补齐子配置

        # 以下字段在不同模型里可能缺失，给出与 HF 一致的默认值
        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)  # 缺省时退化为 MHA
        # 优先用显式 head_dim；老配置没有该字段时用 hidden / heads 推导
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads  # 推导单头维度
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)  # 缺省不共享词嵌入
        model_type = getattr(config, "model_type", "llama")  # 缺省按 llama 处理
        # MoE 相关字段；稠密模型默认为 0
        num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", 0))  # 兼容两种专家字段名
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)  # top-k 专家数，缺省 0
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)  # 专家中间维，缺省 0
        norm_topk_prob = getattr(config, "norm_topk_prob", False)  # 是否重归一化路由权重
        architectures = getattr(config, "architectures", ["LlamaForCausalLM"])  # 缺省按 Llama 架构注册

        # Llama/Qwen 的 rope_theta 是顶层字段；Mistral 放在 rope_scaling 里
        rope_scaling = getattr(config, "rope_scaling", None)  # 取出 RoPE 缩放配置，可能为 None
        rope_theta = getattr(config, "rope_theta", None) or rope_scaling["rope_theta"]  # 顶层缺失时回落到 scaling 内字段

        return cls(  # 组装成不可变的 ModelConfig 快照
            num_layers=config.num_hidden_layers,  # 层数
            num_qo_heads=config.num_attention_heads,  # Query 头数
            num_kv_heads=num_kv_heads,  # 已补全的 KV 头数
            head_dim=head_dim,  # 已补全的单头维度
            hidden_size=config.hidden_size,  # 隐藏层维度
            vocab_size=config.vocab_size,  # 词表大小
            intermediate_size=config.intermediate_size,  # 稠密 MLP 中间维
            hidden_act=config.hidden_act,  # 激活函数名
            rms_norm_eps=config.rms_norm_eps,  # RMSNorm eps
            tie_word_embeddings=tie_word_embeddings,  # 是否共享词嵌入
            # MiniSGL 目前整段 head_dim 都参与旋转
            rotary_config=RotaryConfig(  # 构造 RoPE 参数
                head_dim=head_dim,  # 单头维度
                rotary_dim=head_dim,  # 整段维度参与旋转
                max_position=config.max_position_embeddings,  # 最大位置
                base=rope_theta,  # 频率基数
                scaling=rope_scaling,  # 缩放配置
            ),
            num_experts=num_experts,  # 专家总数
            num_experts_per_tok=num_experts_per_tok,  # top-k 专家数
            moe_intermediate_size=moe_intermediate_size,  # 专家中间维
            norm_topk_prob=norm_topk_prob,  # 是否重归一化
            model_type=model_type,  # 模型类型
            architectures=architectures,  # 架构名列表
        )
