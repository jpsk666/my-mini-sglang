"""KV cache 与前缀缓存的抽象接口。

两层抽象：

- BaseKVCachePool : 物理 KV 存储（paged 张量）；
- BasePrefixCache : 逻辑前缀匹配（radix / naive），负责分配与回收 cache 下标。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import torch


class BaseKVCachePool(ABC):
    """物理 KV cache 的接口。

    约定：
        k_cache(layer_id) / v_cache(layer_id)
        形状 [num_pages, page_size, num_kv_heads, head_dim]
    """

    @abstractmethod
    def k_cache(self, index: int) -> torch.Tensor: ...

    @abstractmethod
    def v_cache(self, index: int) -> torch.Tensor: ...

    @abstractmethod
    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        """把当前 batch 的 K/V 写到 out_loc 指定的 cache 位置。"""

    @property
    @abstractmethod
    def device(self) -> torch.device: ...

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype: ...

    @property
    @abstractmethod
    def num_layers(self) -> int: ...


@dataclass(frozen=True)
class BaseCacheHandle(ABC):
    """前缀匹配后返回的句柄，记录命中长度并提供具体 cache 下标。"""

    cached_len: int

    @abstractmethod
    def get_matched_indices(self) -> torch.Tensor:
        """返回命中前缀在物理 cache 中的下标，形状 [cached_len]。"""


class SizeInfo(NamedTuple):
    """cache 空间统计。

    evictable_size: 可被回收的 token 数
    protected_size: 被 lock 保护、不可回收的 token 数
    """

    evictable_size: int
    protected_size: int

    @property
    def total_size(self) -> int:
        return self.evictable_size + self.protected_size


class InsertResult(NamedTuple):
    """插入前缀的结果。

    cached_len: 插入前已经命中的长度（这段可以释放）
    handle    : 插入后覆盖完整前缀的句柄
    """

    cached_len: int  # 插入前已在 cache 中的长度（应被释放）
    handle: BaseCacheHandle  # 插入后前缀对应的 cache 句柄


class MatchResult(NamedTuple):
    """前缀匹配结果。"""

    cuda_handle: BaseCacheHandle
    # TODO: 支持 HiCache


class BasePrefixCache(ABC):
    """逻辑前缀缓存的接口。"""

    @abstractmethod
    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        """加锁/解锁一个 handle。

        加锁只改变可回收计数，不修改 cache 内容。
        使用 match_prefix 返回的 tensor 前必须先加锁，否则可能被 evict。

        Args:
            handle: 要加锁/解锁的句柄
            unlock: True 表示解锁
        """

    @abstractmethod
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        """匹配输入中最长的前缀。

        不修改 cache。返回的下标只有在 handle 加锁后才安全。

        Args:
            input_ids: [seq_len]
        Returns:
            MatchResult（含 cached_len 与 cache 句柄）
        """

    @abstractmethod
    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        """把新前缀写入 cache（会修改 cache）。

        Args:
            input_ids: [seq_len] 前缀 token
            indices:    [seq_len] 对应的物理 cache 下标
        Returns:
            InsertResult
        """

    @abstractmethod
    def evict(self, size: int) -> torch.Tensor:
        """回收至少 size 个 token 的空间。

        evict(0) 永远安全且不做任何事。实际回收量可能大于请求量。

        Returns:
            [evict_size] 被回收的 cache 下标
        Raises:
            RuntimeError: 请求量超过可回收空间
        """

    @abstractmethod
    def reset(self) -> None:
        """清空缓存管理器及其底层 cache。"""

    @property
    @abstractmethod
    def size_info(self) -> SizeInfo:
        """返回当前 cache 的空间统计。"""

    @abstractmethod
    def check_integrity(self) -> None:
        """检查缓存结构完整性，损坏时抛错。"""
