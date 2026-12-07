"""基于 sgl-kernel FlashAttention 的注意力后端。

前向直接调用 ``flash_attn_with_kvcache``：kernel 内部完成
past KV 读取、当前 K/V 写入以及 causal attention。
本文件主要负责把 Batch 信息整理成 RAgged 形式（cu_seqlens + page_table）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.utils import is_sm100_supported

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class FACaptureData(BaseCaptureData):
    """FlashAttention 的 CUDA Graph buffer，字段与基类一致。"""

    pass


@dataclass
class FAMetadata(BaseAttnMetadata):
    """FlashAttention 前向所需的 RAgged 元数据。

    cu_seqlens_k : [bs+1] int32，各请求 KV 长度前缀和（GPU）
    cu_seqlens_q : [bs+1] int32，各请求 Query 长度前缀和（GPU）
    cache_seqlens: [bs]   int32，各请求当前 KV 长度
    page_table   : [bs, max_pages] int32，逻辑页 -> 物理页映射
    """

    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int

    page_table: torch.Tensor

    def get_last_indices(self, bs: int) -> torch.Tensor:
        """返回每个请求最后一个 query token 在拼接张量中的下标。

        示例（cu_seqlens_q = [0, 5, 9]）：
            [4, 8]
        """
        return self.cu_seqlens_q[1 : 1 + bs] - 1


class FlashAttentionBackend(BaseAttnBackend):
    """FlashAttention 后端（FA3；Blackwell 上用 FA4）。"""

    def __init__(self, config: ModelConfig):
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.capture: FACaptureData | None = None
        self.max_graph_bs = 0
        self.capture_bs: List[int] = []
        # softmax 缩放系数，等于 1/sqrt(head_dim)
        self.scale = config.head_dim**-0.5
        # sm100（Blackwell）支持 FA4，其余用 FA3
        self.version = 4 if is_sm100_supported() else 3

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """计算 attention 并把当前 K/V 写入 paged cache。

        q: [tokens, qo_heads, head_dim]
        返回: [tokens, qo_heads, head_dim]
        """
        metadata = batch.attn_metadata
        assert isinstance(metadata, FAMetadata)
        # 先把当前 batch 的 K/V 写到 out_loc 指定的 cache 位置
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        return _fa_sgl_impl(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seqlen_q,
            softmax_scale=self.scale,
            version=self.version,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        """把各请求的 query/KV 长度整理成 RAgged 元数据。

        三种情况：
        - decode（max_seqlen_q == 1）：每个请求贡献 1 个 query；
        - 无 cache 命中的 prefill：query 长度等于 KV 长度；
        - 部分命中的 prefill：query 只包含未缓存的部分。
        """
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_k = max(seqlens_k)
        max_seqlen_q = max(seqlens_q)
        # 元数据先在 pinned CPU 上构造，再异步拷到 GPU
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.kvcache.device
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)
        # [0] + lengths 再 cumsum，得到前缀和形式的 cu_seqlens
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)

        if max_seqlen_q == 1:
            # decode：每个请求 1 个 query，前缀和就是 0..bs
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):  # prefill 且无 cache 命中
            cu_seqlens_q = cu_seqlens_k
        else:  # 部分 cache 命中的 extend prefill
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)

        page_table = get_global_ctx().page_table
        # 全局 page table 以 page_size=1 维护，这里按实际 page_size 抽稀
        new_page_table = torch.stack(
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
        )
        if self.page_size > 1:
            # 抽稀后的逻辑页号需要除以 page_size 才是物理页号
            new_page_table.div_(self.page_size, rounding_mode="floor")
        batch.attn_metadata = FAMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            page_table=new_page_table,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        """按最大 batch size 预分配 graph buffer。"""
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        # page_table 的列数按最大页数分配
        capture = FACaptureData.create(max_bs, max_seq_len // self.page_size, self.kvcache.device)
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        """捕获前：让元数据指向 capture buffer 的切片。"""
        assert (bs := batch.size) in self.capture_bs and self.capture
        capture = self.capture
        metadata = FAMetadata(
            # 切片只改变视图，底层存储仍是 capture buffer
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            max_seqlen_q=1,  # decode only
            page_table=capture.page_table[:bs, :],
        )
        batch.attn_metadata = metadata

    def prepare_for_replay(self, batch: Batch) -> None:
        """重放前：把实际 batch 的元数据拷进 capture buffer。"""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FAMetadata)
        assert self.capture is not None and bs in self.capture_bs
        # decode 时 cu_seqlens_q 恒为 [0,1,...,bs]，无需拷贝
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)


def _fa_sgl_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    version: int,
    sm_margin: int = 0,
    window_size: Tuple[int, int] = (-1, -1),  # -1 表示无限上下文窗口
    softcap: float = 0.0,  # 0.0 表示关闭 softcap
    num_splits: int = 0,  # 可调优：split-K 数量
    pack_gqa: bool | None = None,  # 可调优：GQA 打包
    causal: bool = True,
) -> torch.Tensor:
    """对 sgl-kernel 的 flash_attn_with_kvcache 做薄封装。

    q: [tokens, qo_heads, head_dim]
    返回: [tokens, qo_heads, head_dim]
    """
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
    except ImportError as e:
        # 给出明确的安装提示，避免只看到底层 ImportError
        raise ImportError(
            "sgl_kernel.flash_attn is not found. Please install it with `pip install sgl-kernel`.\n"
            "If you're sure it's correctly installed, try `apt update && apt install libnuma1`."
        ) from e

    return flash_attn_with_kvcache(  # type: ignore
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        # 当前 batch 新增的 K 用 cu_seqlens_k_new 指定
        cu_seqlens_k_new=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        sm_margin=sm_margin,
        window_size=window_size,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        causal=causal,
        ver=version,  # TODO: 后续支持 Blackwell 上的 FA4
    )
