"""Llama 模型实现。

结构：token embedding -> N 个 DecoderLayer -> final RMSNorm -> LM head。
每个 DecoderLayer 采用 pre-norm + 残差融合：

    x, residual = norm(x, residual)   # residual += x; x = norm(residual)
    x = attn(x)
    x, residual = norm(x, residual)
    x = mlp(x)
"""

from __future__ import annotations  # 延迟注解求值，允许前向引用

from typing import TYPE_CHECKING, Tuple  # TYPE_CHECKING 控制导入，Tuple 标注返回值

import torch  # 张量库，用于类型注解
from minisgl.core import get_global_ctx  # 从全局上下文读取当前 batch 的输入
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding  # 所需算子层
from minisgl.utils import nvtx_annotate  # NVTX 性能标注装饰器

from .base import BaseLLMModel  # 模型抽象基类
from .utils import GatedMLP as LlamaMLP  # 复用通用门控 MLP，重命名为 Llama 风格
from .utils import RopeAttn as LlamaAttn  # 复用带 RoPE 的注意力块

if TYPE_CHECKING:  # 仅在类型检查时导入
    from .config import ModelConfig  # 模型配置类型


class LlamaDecoderLayer(BaseOP):  # 单个 Llama Transformer 解码层
    """单个 Transformer 解码层（pre-norm 结构）。

    residual 在层与层之间传递；两个 norm 负责把新输入累加进 residual。
    """

    def __init__(self, config: ModelConfig, layer_id: int):  # 按配置构造注意力、MLP 与两个 pre-norm
        # 自注意力：QKV 投影 + RoPE + 注意力后端
        self.self_attn = LlamaAttn(config, layer_id)  # 无 bias、无 QK-Norm 的 Llama 注意力
        # 门控 MLP：gate/up 合并投影 -> 激活 -> down 投影
        self.mlp = LlamaMLP(config)  # SiLU 门控稠密 MLP
        # 注意力前的 norm（融合残差加法）
        self.input_layernorm = RMSNormFused(  # pre-attention RMSNorm，融合 residual 累加
            size=config.hidden_size,  # 归一化维度
            eps=config.rms_norm_eps,  # 数值稳定项
        )
        # MLP 前的 norm（融合残差加法）
        self.post_attention_layernorm = RMSNormFused(  # pre-MLP RMSNorm，融合 residual 累加
            size=config.hidden_size,  # 归一化维度
            eps=config.rms_norm_eps,  # 数值稳定项
        )

        # nvtx 标注需要读取层号；下划线属性不进入 state_dict
        self._layer_id = layer_id  # 保存层号，供 NVTX 标注与缓存定位

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")  # 在 profiling 中按层号标注
    def forward(  # 执行一层前向：attn -> mlp，残差贯穿其中
        self,  # 实例自身
        x: torch.Tensor,  # 当前隐藏状态 [tokens, hidden]
        residual: torch.Tensor | None = None,  # 累积残差；首层为 None
    ) -> Tuple[torch.Tensor, torch.Tensor]:  # 返回 (层输出, 新残差)
        """返回 (本层输出, 更新后的残差)。

        x:        [tokens, hidden]
        residual: [tokens, hidden] 或 None
        输出:     均为 [tokens, hidden]
        """
        # 第一处 pre-norm：residual += x，x = RMSNorm(residual)
        x, residual = self.input_layernorm.forward(x, residual)  # 更新残差并归一化得到注意力输入
        x = self.self_attn.forward(x)  # 自注意力输出
        # 第二处 pre-norm：把注意力输出累加进 residual
        x, residual = self.post_attention_layernorm.forward(x, residual)  # 更新残差并归一化得到 MLP 输入
        x = self.mlp.forward(x)  # 门控 MLP 输出
        return x, residual  # 返回层输出与新残差


class LlamaModel(BaseOP):  # Llama 主干网络：embedding + 解码层堆叠 + 最终 norm
    """embedding + 所有解码层 + 最终 norm。"""  # 不含 LM head，供 backbone 复用

    def __init__(self, config: ModelConfig):  # 构造词嵌入、解码层列表与最终归一化
        self.embed_tokens = VocabParallelEmbedding(  # 词表并行嵌入层
            num_embeddings=config.vocab_size,  # 词表大小
            embedding_dim=config.hidden_size,  # 嵌入维度
        )
        # OPList 让参数名自动带上层号前缀（layers.0 / layers.1 ...）
        self.layers = OPList(  # 按配置层数堆叠解码层
            [LlamaDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]  # 逐层构造
        )
        self.norm = RMSNormFused(  # 最终 RMSNorm，融合最后一次残差加法
            size=config.hidden_size,  # 归一化维度
            eps=config.rms_norm_eps,  # 数值稳定项
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # 从 token id 执行 backbone 前向
        """input_ids: [tokens] -> hidden: [tokens, hidden_size]"""  # 逐层传递隐藏状态与残差
        x = self.embed_tokens.forward(input_ids)  # 查表得到初始隐藏状态 [tokens, hidden]
        # 初始残差为空：第一层 norm 退化为普通 RMSNorm
        residual: torch.Tensor | None = None  # 首层没有累积残差
        for layer in self.layers.op_list:  # 依次通过每个解码层
            x, residual = layer.forward(x, residual)  # 传递隐藏状态与残差
        # 只取最终归一化结果，残差不再需要
        return self.norm.forward(x, residual)[0]  # 返回 [tokens, hidden_size]


class LlamaForCausalLM(BaseLLMModel):  # 完整 Llama：backbone + LM head
    """完整的因果语言模型：backbone + LM head。"""  # 对外导出的模型入口

    def __init__(self, config: ModelConfig):  # 构造 backbone 与语言模型头
        self.model = LlamaModel(config)  # Llama 主干网络
        self.lm_head = ParallelLMHead(  # 词表并行 LM head，输出词表 logits
            num_embeddings=config.vocab_size,  # 词表大小
            embedding_dim=config.hidden_size,  # 输入隐藏维
            tie_word_embeddings=config.tie_word_embeddings,  # 是否共享权重
            # 词嵌入共享时，LM head 直接引用 embedding 权重
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,  # 共享时传入嵌入层
        )
        super().__init__()  # 初始化 BaseOP 内部状态

    def forward(self) -> torch.Tensor:  # 无参前向，从全局上下文读取输入
        """返回 logits: [num_active_tokens, vocab_size]。

        prefill 阶段 num_active_tokens = 各请求最后位置数之和；
        decode 阶段等于 batch 大小。
        """
        output = self.model.forward(get_global_ctx().batch.input_ids)  # backbone 输出 [tokens, hidden]
        logits = self.lm_head.forward(output)  # 映射到 [tokens, vocab_size]
        return logits  # 返回未归一化 logits


__all__ = ["LlamaForCausalLM"]  # 对外暴露完整模型类
