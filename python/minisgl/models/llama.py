"""Llama 模型实现。

结构：token embedding -> N 个 DecoderLayer -> final RMSNorm -> LM head。
每个 DecoderLayer 采用 pre-norm + 残差融合：

    x, residual = norm(x, residual)   # residual += x; x = norm(residual)
    x = attn(x)
    x, residual = norm(x, residual)
    x = mlp(x)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .utils import GatedMLP as LlamaMLP
from .utils import RopeAttn as LlamaAttn

if TYPE_CHECKING:
    from .config import ModelConfig


class LlamaDecoderLayer(BaseOP):
    """单个 Transformer 解码层（pre-norm 结构）。

    residual 在层与层之间传递；两个 norm 负责把新输入累加进 residual。
    """

    def __init__(self, config: ModelConfig, layer_id: int):
        # 自注意力：QKV 投影 + RoPE + 注意力后端
        self.self_attn = LlamaAttn(config, layer_id)
        # 门控 MLP：gate/up 合并投影 -> 激活 -> down 投影
        self.mlp = LlamaMLP(config)
        # 注意力前的 norm（融合残差加法）
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        # MLP 前的 norm（融合残差加法）
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # nvtx 标注需要读取层号；下划线属性不进入 state_dict
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (本层输出, 更新后的残差)。"""
        # 第一处 pre-norm：residual += x，x = RMSNorm(residual)
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        # 第二处 pre-norm：把注意力输出累加进 residual
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class LlamaModel(BaseOP):
    """embedding + 所有解码层 + 最终 norm。"""

    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        # OPList 让参数名自动带上层号前缀（layers.0 / layers.1 ...）
        self.layers = OPList(
            [LlamaDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [tokens] -> hidden: [tokens, hidden_size]"""
        x = self.embed_tokens.forward(input_ids)
        # 初始残差为空：第一层 norm 退化为普通 RMSNorm
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        # 只取最终归一化结果，残差不再需要
        return self.norm.forward(x, residual)[0]


class LlamaForCausalLM(BaseLLMModel):
    """完整的因果语言模型：backbone + LM head。"""

    def __init__(self, config: ModelConfig):
        self.model = LlamaModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            # 词嵌入共享时，LM head 直接引用 embedding 权重
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        """返回 logits: [num_active_tokens, vocab_size]。

        prefill 阶段 num_active_tokens = 各请求最后位置数之和；
        decode 阶段等于 batch 大小。
        """
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["LlamaForCausalLM"]
