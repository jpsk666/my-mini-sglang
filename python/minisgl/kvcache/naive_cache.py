"""不做前缀复用的最简 cache 管理器。

每次匹配都返回空句柄，因此所有请求都从头计算；
主要用于调试或关闭前缀缓存（prefix cache）的场景。
"""

import torch

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo


class NaiveCacheHandle(BaseCacheHandle):
    """永远表示“没有命中”的句柄。"""

    empty_tensor: torch.Tensor  # 由 NaivePrefixCache 统一设置

    def __init__(self):
        super().__init__(cached_len=0)

    def get_matched_indices(self) -> torch.Tensor:
        # 没有命中任何前缀，返回空下标
        return self.empty_tensor


class NaivePrefixCache(BasePrefixCache):
    """不缓存任何前缀的管理器。"""

    def __init__(self, device: torch.device):
        self.device = device
        # 所有句柄共享同一个空张量
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)
        NaiveCacheHandle.empty_tensor = self.empty_tensor
        super().__init__()

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        # 无实际缓存，加解锁都是空操作
        pass

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        # 永远返回空命中
        return MatchResult(NaiveCacheHandle())

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        # 不记录任何前缀，cached_len 恒为 0
        return InsertResult(0, NaiveCacheHandle())

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        raise NotImplementedError("NaiveCacheManager does not support eviction.")

    def reset(self) -> None:
        pass

    @property
    def size_info(self) -> SizeInfo:
        # 没有任何可回收/受保护的 token
        return SizeInfo(evictable_size=0, protected_size=0)

    def check_integrity(self) -> None:
        pass
