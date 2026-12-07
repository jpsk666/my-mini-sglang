"""词表并行（vocab parallel）的 embedding 与 LM head。

词表维按 TP 切分：每 rank 只保存自己负责的那一段词向量。

- embedding 前向：每 rank 只查自己词表段内的 token，段外返回 0，
  最后跨 rank all_reduce 得到完整 embedding；
- lm_head 前向：每 rank 只算自己词表段的 logits，最后 all_gather 拼回完整词表。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_ceil, nvtx_annotate

from .base import BaseOP


class VocabParallelEmbedding(BaseOP):
    """按词表维切分的 embedding 表。

    每 rank 持有 [num_embeddings_tp, embedding_dim] 的权重；
    ``vocab_range`` 记录本 rank 负责的 [起始 token id, 长度]。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        tp_info = get_tp_info()
        tp_rank = tp_info.rank
        self.tp_size = tp_info.size
        self.num_embeddings = num_embeddings
        # 向上取整，保证每 rank 分到的行数一致（最后一段可能含 padding）
        self.num_embeddings_tp = div_ceil(num_embeddings, self.tp_size)
        start_idx = self.num_embeddings_tp * tp_rank
        # 最后一段不能越过真实词表大小
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)
        self.vocab_range = (start_idx, finish_idx - start_idx)
        self.weight = torch.empty(self.num_embeddings_tp, embedding_dim)
        self._comm = DistributedCommunicator()

    @nvtx_annotate("Embedding")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens] 的 token id -> y: [tokens, embedding_dim]"""
        from minisgl.kernel import indexing

        # 只在本 rank 的词表段内查表；段外 token 返回 0
        y = indexing(
            weights=self.weight,
            indices=x,
            vocab_range=self.vocab_range if self.tp_size > 1 else None,
        )

        # 各 rank 的非零区段互补，求和即得到完整 embedding
        return self._comm.all_reduce(y) if self.tp_size > 1 else y


class ParallelLMHead(VocabParallelEmbedding):
    """词表并行的输出头：把 hidden state 投影到词表 logits。

    支持 tie_word_embeddings：此时复用 embedding 权重，不单独加载
    lm_head.weight。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: VocabParallelEmbedding | None = None,
    ):
        super().__init__(num_embeddings, embedding_dim)
        self.bias = torch.empty(self.num_embeddings_tp) if bias else None
        self.tied_embedding = tied_embedding
        # 共享词嵌入时，tied_embedding 必须存在；反之为空
        assert (tied_embedding is not None) == tie_word_embeddings

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not self.tied_embedding:
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        else:
            # 权重共享：直接丢弃 checkpoint 里的 lm_head.weight/bias
            possible_weight = f"{prefix}.weight"
            possible_bias = f"{prefix}.bias"
            if possible_weight in state_dict:
                state_dict.pop(possible_weight)
            if possible_bias in state_dict:
                state_dict.pop(possible_bias)

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        # 共享 embedding 时，lm_head 不额外导出权重
        if not self.tied_embedding:
            return super().state_dict(prefix=prefix, result=result)
        return {} if result is None else result

    @nvtx_annotate("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens, hidden] -> logits: [tokens, vocab_size]"""
        ctx = get_global_ctx()
        batch = ctx.batch
        bs = batch.size
        # prefill 只保留每个请求的最后一个 token 计算 logits
        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(bs)
            x = x[indices].contiguous()
            del indices

        # 共享词嵌入时用 embedding 的权重做投影
        module = self.tied_embedding or self
        logits = F.linear(x, module.weight, self.bias)
        if self.tp_size == 1:
            return logits
        # 词表并行：收集各 rank 的局部 logits
        input_shape = logits.shape
        output_tensor = self._comm.all_gather(logits)

        # 单请求时直接切片，省一次 reshape/permute
        if bs == 1:
            return output_tensor.view(1, -1)[:, : self.num_embeddings]

        # 多请求：[tp_size, batch, local_vocab] -> [batch, tp_size*local_vocab]
        output_tensor = output_tensor.view((self.tp_size,) + input_shape)
        output_tensor = output_tensor.permute(1, 0, 2).contiguous()
        output_tensor = output_tensor.reshape(input_shape[:1] + (self.tp_size * input_shape[1],))
        # 去掉最后一段的 padding，截到真实词表大小
        return output_tensor[:, : self.num_embeddings]
