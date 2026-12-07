"""基于 FlashInfer 的注意力后端。

FlashInfer 把 attention 拆成两步：

1. ``plan()``：根据 batch 长度信息规划 kernel 参数（只在元数据变化时执行）；
2. ``run()``：用规划好的参数执行 attention。

本文件还实现了 decode 阶段的 CUDA Graph 捕获，避免每次重复 plan/launch 的开销。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Dict, List, Literal

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.env import ENV
from minisgl.utils import div_even, init_logger

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    )
    from minisgl.models import ModelConfig


def _next_power_of_2(n: int) -> int:
    """返回 >= n 的最小 2 的幂。

    示例：_next_power_of_2(5) -> 8
    """
    if n <= 1:
        return 1
    return 1 << math.ceil(math.log2(n))


logger = init_logger(__name__)


@dataclass
class FICaptureData(BaseCaptureData):
    """FlashInfer 的 CUDA Graph buffer。

    FlashInfer 的 wrapper 直接复用其中的 seq_lens / page_table，
    因此用属性暴露成更直观的名字。
    """

    @property
    def one_tensor(self) -> torch.Tensor:
        # last_page_len 在 page_size=1 时恒为 1
        return self.seq_lens

    @property
    def indices(self) -> torch.Tensor:
        # FlashInfer 用扁平化的 page 索引
        return self.page_table


@dataclass
class FIMetadata(BaseAttnMetadata):
    """FlashInfer 的 batch 元数据。

    多数字段同时保留 CPU（plan 需要）和 GPU（run 需要）两份：
    cu_seqlens_q_cpu  : [bs+1] int32，query 长度前缀和（CPU）
    cu_seqlens_k_cpu  : [bs+1] int32，KV 长度前缀和（CPU）
    cu_seqlens_q_gpu  : 同上，GPU 版本
    indices           : [total_pages] int32，扁平化 page 编号（GPU）
    last_page_len_cpu : [bs] int32，每请求最后一页的有效长度
    seq_lens_cpu      : [bs] int32，每请求 KV 长度（CPU）
    """

    # fmt: off
    cu_seqlens_q_cpu:   torch.Tensor  # 在 CPU 上
    cu_seqlens_k_cpu:   torch.Tensor  # 在 CPU 上
    cu_seqlens_q_gpu:   torch.Tensor  # 在 GPU 上
    indices:            torch.Tensor  # 在 GPU 上
    last_page_len_cpu:  torch.Tensor  # 在 CPU 上
    num_qo_heads:       int
    num_kv_heads:       int
    head_dim:           int
    page_size:          Literal[1]    # 目前只支持 page_size=1
    pos_encoding_mode:  str
    seq_lens_cpu:       torch.Tensor  # 在 CPU 上
    dtype:              torch.dtype
    wrapper:            BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper
    initialized:        bool = False
    # fmt: on

    def __post_init__(self) -> None:
        # FlashInfer 路径目前只支持 page_size=1
        assert self.page_size == 1, "Currently only page_size=1 is supported."
        # CPU 字段和 GPU 字段的位置必须符合预期
        assert (
            self.cu_seqlens_k_cpu.is_cpu
            and self.cu_seqlens_q_cpu.is_cpu
            and self.cu_seqlens_q_gpu.is_cuda
            and self.indices.is_cuda
            and self.last_page_len_cpu.is_cpu
            and self.seq_lens_cpu.is_cpu
        )

    def get_last_indices(self, bs: int) -> torch.Tensor:
        """每个请求最后一个 query token 的下标，例如 [4, 8]。"""
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class FlashInferBackend(BaseAttnBackend):
    """FlashInfer 注意力后端（prefill / decode 各有 wrapper）。"""

    def __init__(self, config: ModelConfig) -> None:
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        # FlashInfer 需要一块固定的 workspace（128 MiB）
        self.float_workspace_buffer = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            backend="fa2",  # flashinfer 的 fa3 较慢，这里用 fa2
        )
        self.decode_wrappers = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            use_tensor_cores=self.use_tensor_cores,
            kv_layout="NHD",
            backend="fa2",
        )

        # 复用 prefill wrapper 内部的 int workspace，避免重复分配
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer
        self.decode_wrappers._int_workspace_buffer = self.int_workspace_buffer

        # 本 rank 负责的 Q/KV 头数（与权重切分保持一致）
        tp_size = get_tp_info().size
        self.qo_head_local = div_even(self.config.num_qo_heads, tp_size)
        self.kv_head_local = div_even(self.config.num_kv_heads, tp_size, allow_replicate=True)

        # page_size=1 时 last_page_len 恒为 1，可复用一个 pinned ones 向量
        self.cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32, pin_memory=True)
        # CUDA Graph 相关状态
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        self.graph_wrappers: Dict[int, CUDAGraphBatchDecodeWithPagedKVCacheWrapper] = {}
        self.capture: FICaptureData | None = None
        # 用于等待上一次 plan 的异步 H2D 拷贝完成
        self.last_event = torch.cuda.Event()
        self.last_event.record()

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:
        """对同一份元数据只执行一次 plan()。

        plan 内部会复用 pinned host buffer 并发起异步 H2D 拷贝；
        在它会覆盖 host buffer 之前，先等上一次拷贝完成。
        """
        if metadata.initialized:
            return

        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        metadata.initialized = True
        # 等待上一轮 plan 的 H2D 拷贝结束
        self.last_event.synchronize()
        if isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):
            # decode wrapper：用 indptr/indices/last_page_len 描述 paged KV
            metadata.wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu,
                indices=metadata.indices,
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                data_type=metadata.dtype,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
            )
        else:
            # prefill wrapper：额外需要 qo_indptr 描述 query 分段
            metadata.wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,
                paged_kv_indices=metadata.indices,
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim_qk=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
                causal=True,
            )
        # 记录本次 plan 的完成事件，供下一次等待
        self.last_event.record()

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:
        """返回长度为 bs 的全 1 pinned 向量（按 2 的幂扩容并缓存）。"""
        if bs <= len(self.cached_ones_cpu):
            return self.cached_ones_cpu[:bs]
        # 扩容到下一个 2 的幂，避免频繁分配
        next_len = _next_power_of_2(bs)
        self.cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)
        return self.cached_ones_cpu[:bs]

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """把 K/V 写入 paged cache 后调用 FlashInfer wrapper。"""

        def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:  # 按 page=1 展平
            # [num_pages, page_size, heads, dim] -> [num_pages*page_size, 1, heads, dim]
            return cache.view(-1, 1, cache.shape[2], cache.shape[3])

        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        # 首次使用该元数据时执行 plan
        self._initialize_metadata_once(metadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))
        kv_cache = (_flatten_cache(kv_cache[0]), _flatten_cache(kv_cache[1]))
        return metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)

    def prepare_metadata(self, batch: Batch) -> None:
        """构造 FlashInfer 所需的 CPU/GPU 双份元数据。"""
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_q = max(seqlens_q)
        # CPU 侧元数据放 pinned memory，便于异步拷贝
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.device
        seq_len_cpu = torch.tensor(seqlens_k, **CPU_KWARGS)
        cu_seqlens_k_cpu = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        if max_seqlen_q == 1:  # decode：每个请求 1 个 query
            cu_seqlens_q_cpu = torch.arange(0, padded_size + 1, **CPU_KWARGS)
        elif all(l == 0 for l in cached_lens):  # prefill 且无 cache 命中
            cu_seqlens_q_cpu = cu_seqlens_k_cpu
        else:  # 部分命中的 extend prefill
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)

        page_table = get_global_ctx().page_table
        batch.attn_metadata = FIMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(device, non_blocking=True),
            # 把各请求的 page 表拼成一维 ragged 索引
            indices=torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs]),
            # page_size=1，因此 last_page_len 全是 1
            last_page_len_cpu=self._get_ones_cpu(padded_size),
            num_qo_heads=self.qo_head_local,
            num_kv_heads=self.kv_head_local,
            head_dim=self.config.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",  # RoPE 已在 AttentionLayer 中完成
            seq_lens_cpu=seq_len_cpu,
            dtype=self.kvcache.dtype,
            # decode 与 prefill 使用不同 wrapper
            wrapper=self.decode_wrappers if batch.is_decode else self.prefill_wrapper,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        """预分配 CUDA Graph buffer。"""
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = FICaptureData.create(max_bs, max_seq_len, self.kvcache.device)
        # 扁平化成一维，作为 ragged page indices 使用
        capture.page_table = capture.page_table.view(-1)
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    @cached_property
    def use_tensor_cores(self) -> bool:
        """是否使用 tensor core 版 decode kernel。

        默认在 GQA 比例 >= 4 时启用；可用环境变量强制覆盖。
        """
        if (overriden_value := ENV.FLASHINFER_USE_TENSOR_CORES.value) is not None:
            logger.warning(f"Overriding FlashInfer tensor core usage to {overriden_value}")
            return overriden_value
        GQA = self.config.num_qo_heads // self.config.num_kv_heads
        return GQA >= 4

    def prepare_for_capture(self, batch: Batch) -> None:
        """为某个 batch size 创建专用的 CUDA Graph wrapper 并完成 plan。"""
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

        bs = batch.size
        assert bs in self.capture_bs and bs not in self.graph_wrappers and self.capture
        capture = self.capture
        self.graph_wrappers[bs] = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            # 直接复用 capture buffer 的切片，保证地址固定
            indptr_buffer=capture.cu_seqlens_k[: bs + 1],
            indices_buffer=capture.indices,
            last_page_len_buffer=capture.one_tensor[:bs],
        )
        self.graph_wrappers[bs]._backend = "fa2"
        self.graph_wrappers[bs]._int_workspace_buffer = self.int_workspace_buffer
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        """重放前选择对应 batch size 的 wrapper 并完成 plan。"""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)
