"""推理核心数据结构：请求、batch 与全局上下文。

Context 是进程级单例，持有 page_table、KV cache、attention / MoE 后端；
forward 期间通过 ``forward_batch`` 上下文把当前 Batch 暴露给各层，
这样各层无需层层传参就能拿到 batch 元数据。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal

import torch

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache import BaseCacheHandle, BaseKVCachePool
    from minisgl.moe import BaseMoeBackend


@dataclass
class SamplingParams:
    """单请求的采样参数。"""

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    @property
    def is_greedy(self) -> bool:
        """是否等价于 greedy（argmax）。"""
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


@dataclass(eq=False)
class Req:
    """一个推理请求。

    input_ids : CPU 上的 token 序列
    table_idx : 该请求在 page_table / token_pool 中的行号
    cached_len: 已经进入 KV cache 的前缀长度
    output_len: 计划生成的 token 数
    """

    input_ids: torch.Tensor  # CPU 张量
    table_idx: int
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        self.device_len = len(self.input_ids)
        self.max_device_len = len(self.input_ids) + self.output_len
        # cached_len 必须落在 [0, device_len) 内（至少留 1 个 token 要算）
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        """还可生成多少 token。"""
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        """本次 forward 需要新计算的 token 数。"""
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        """完成一个 step：已有前缀扩展到当前位置，并前进一位。"""
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        """把新采样出的 token 追加到 CPU 侧序列。"""
        self.input_ids = torch.cat([self.input_ids, next_token])

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class Batch:
    """一次 forward 的请求集合。

    input_ids / positions / out_loc / padded_reqs 由调度器填充；
    attn_metadata 由 attention 后端填充。
    """

    reqs: List[Req]
    phase: Literal["prefill", "decode"]
    # 以下字段由 scheduler 设置
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)
    padded_reqs: List[Req] = field(init=False)
    # 以下字段由 attention backend 设置
    attn_metadata: BaseAttnMetadata = field(init=False)

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        """真实请求数（不含 padding）。"""
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        """padding 后的请求数（CUDA Graph 用）。"""
        return len(self.padded_reqs)


@dataclass
class Context:
    """进程级全局上下文。"""

    page_size: int
    # NOTE: 全局 page_table 始终按 page_size=1 维护
    page_table: torch.Tensor = field(init=False)
    attn_backend: BaseAttnBackend = field(init=False)
    moe_backend: BaseMoeBackend = field(init=False)
    kv_cache: BaseKVCachePool = field(init=False)
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        """当前正在 forward 的 batch。"""
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        """在 with 块内把 batch 暴露给各层；不允许嵌套。"""
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None


_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    """设置全局 Context（只能设置一次）。"""
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    """读取全局 Context。"""
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
