"""KV cache 页管理与前缀缓存协作。

CacheManager 负责：

- 维护空闲页列表；
- 为请求分配/释放页，并写 page table；
- 与前缀缓存（radix/naive）配合完成 cache_req 的生命周期管理。

这里所有“槽位”都以 page 为单位；page_size=1 时退化为 token 粒度。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.utils import div_ceil

if TYPE_CHECKING:
    from .utils import PendingReq


class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):
        # free_slots 按页对齐：page_size=2 时形如 [0, 2, 4, 6, ...]
        # 每个元素代表一个 page 的起始 token 位置
        device = page_table.device
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    def match_req(self, req: PendingReq) -> MatchResult:
        """为请求匹配前缀。

        注意：不把最后一个 token 纳入匹配，保证至少有一个 token 需要计算，
        否则 decode 无法推进。
        """
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    @property
    def available_size(self) -> int:
        """可分配的总 token 数 = 可淘汰 + 空闲页。"""
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    def allocate_paged(self, reqs: List[Req]) -> None:
        """为一批请求分配它们尚未拥有的页，并写入 page table。"""
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            # 已缓存部分占用的页无需重新分配
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    def cache_req(self, req: Req, *, finished: bool) -> None:
        """把请求的 token 前缀插入前缀缓存，并处理页的归属。

        有效缓存区间：
        [0, req.cached_len)                       attention 可读写的有效区
        [0, old_handle.cached_len)                prefill 前已在前缀缓存中
        [old_handle.cached_len, req.cached_len)   本请求新分配的区域

        分配区间：
        [old_handle.cached_len, cached_len)       prefill 时不在缓存中，
                                                  但之后被其他请求缓存了，必须释放
        [cached_len, new_handle.cached_len)       新插入前缀缓存的部分
        [new_handle.cached_len, req.cached_len)   尾部不足一页，无法插入；
                                                  请求结束时应释放
        """
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # 所有对 handle 的操作完成后才能解锁
        self.unlock(old_handle)
        # 这段已经属于前缀缓存，释放本请求的占用
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:  # 尾部无法插入缓存的区域直接释放
            self._free(page_indices[new_handle.cached_len :])
        else:  # 保留尾部，更新句柄
            req.cache_handle = new_handle
            self.lock(new_handle)

    def check_integrity(self) -> None:
        """校验空闲页 + 缓存页 == 总页数。"""
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            # 空闲页必须保持页对齐
            assert torch.all(self.free_slots % self.page_size == 0)

    @contextmanager
    def lazy_free_region(self):
        """在上下文内延迟释放，最后统一合并回 free_slots。

        避免在遍历请求的过程中频繁 cat 张量。
        """

        def lazy_free(indices: torch.Tensor) -> None:
            # 只保留每页的起始位置
            lazy_free_list.append(indices[:: self.page_size])

        lazy_free_list: List[torch.Tensor] = []
        try:
            # 临时替换 _free 为延迟版本
            self._free = lazy_free
            yield
        finally:
            del self._free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list)

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        """分配 needed_pages 个页，必要时先从前缀缓存淘汰。"""
        if needed_pages > (free_pages := len(self.free_slots)):
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    def _free(self, indices: torch.Tensor) -> None:
        """把 token 下标对应的页归还到空闲列表。"""
        if len(indices) > 0:
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        """把页起始位置展开成该页内所有 token 槽位。"""
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    """把新分配的 token 槽位写入 page_table 的对应行列。

    allocation_info 每项是 (table_idx, first_page, last_page)。
    """
    needed_tokens = len(allocated)
    # 先在 pinned CPU 上准备好行号/列号，再异步拷到 GPU
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        # 这一段 token 都属于同一个请求行
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    # 散射写入：page_table[req_row, token_pos] = 物理槽位
    page_table[table_idxs, offsets] = allocated
