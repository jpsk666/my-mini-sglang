"""采样器：把 logits 转成下一个 token。

支持 greedy（argmax）与 temperature / top-k / top-p 采样，
具体 kernel 由 flashinfer.sampling 提供。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from minisgl.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from minisgl.core import Batch


@dataclass
class BatchSamplingArgs:
    """一个 batch 的采样参数（按请求打包成张量）。

    temperatures: [batch] float32；None 表示整个 batch 都用 greedy
    top_k       : [batch] int32；None 表示不启用 top-k
    top_p       : [batch] float32；None 表示不启用 top-p
    """

    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """把 Python 列表经 pinned memory 异步拷到 GPU。"""
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    """按是否启用 top-k/top-p 选择对应的 flashinfer kernel。

    返回: [batch] 采样出的 token id
    """
    import flashinfer.sampling as sampling

    # 先做 temperature softmax（Hopper 上启用 PDL）
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


@dataclass
class Sampler:
    """批量采样器。"""

    device: torch.device
    vocab_size: int

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        """把各请求的 SamplingParams 打包成批量张量。

        全是 greedy 时返回 temperatures=None，走更快的 argmax 路径。
        """
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        # 避免除零 / 非法概率
        MIN_P = MIN_T = 1e-6
        # greedy 请求用极小 temperature 近似确定性
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        # top_k < 1 表示不限制，取 vocab_size
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p = None, None
        # 只有确实需要时才传 top-k/top-p 张量，减少 kernel 分支
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p)

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        """logits: [batch, vocab_size] -> token ids: [batch]"""
        with torch.cuda.nvtx.range("Sampler"):
            if args.temperatures is None:  # greedy sampling
                return torch.argmax(logits, dim=-1)
            return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)
