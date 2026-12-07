"""Prefill 阶段管理：把等待队列中的请求装进 token 预算内。

核心约束：
- 单次 prefill 的 token 数不超过 token_budget；
- 还要为正在 decode 的请求预留空间（reserved_size）；
- 放不下的请求按 chunk 切分，下次继续。

ChunkedReq 是“只做了一部分 prefill”的请求，它不能被采样/解码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, Req
from minisgl.utils import init_logger

from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.kvcache import BaseCacheHandle
    from minisgl.message import UserMsg

    from .cache import CacheManager
    from .decode import DecodeManager
    from .table import TableManager

logger = init_logger(__name__)


class ChunkedReq(Req):
    """被分块截断的 prefill 请求。

    它只占位、不做采样，也不会进入 DecodeManager。
    """

    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")

    @property
    def can_decode(self) -> bool:
        return False  # 避免被加入 DecodeManager


@dataclass
class PrefillAdder:
    """在一次 prefill 调度中逐个尝试加入请求。"""

    token_budget: int
    # 为已在 decode 的请求预留的 token 数
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        """为一个新请求匹配前缀、检查空间并分配槽位。"""
        if self.table_manager.available_size == 0:
            return None

        # TODO: 考虑 host cache 命中的情况
        handle = self.cache_manager.match_req(req).cuda_handle
        cached_len = handle.cached_len
        # TODO: 更精确的显存估算策略
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        # 预算不够直接放弃
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        # 先加锁，防止匹配结果在分配过程中被淘汰
        self.cache_manager.lock(handle)
        # 加锁后空间仍不够则回滚
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:  # 把已命中的前缀写进该请求的 token_pool / page_table
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            page_entry = self.table_manager.page_table[table_idx][:cached_len]
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
            page_entry.copy_(handle.get_matched_indices())

        return handle, table_idx

    def _add_one_req(
        self,
        pending_req: PendingReq,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
    ) -> Req:
        """在预算内为一请求创建 Req；放不下时创建 ChunkedReq。"""
        remain_len = pending_req.input_len - cached_len
        chunk_size = min(self.token_budget, remain_len)
        is_chunked = chunk_size < remain_len
        CLS = ChunkedReq if is_chunked else Req
        self.token_budget -= chunk_size
        self.reserved_size += remain_len + pending_req.output_len
        # NOTE: 这里只更新 token id；新页由 scheduler 在 forward 前分配
        _slice = slice(cached_len, cached_len + chunk_size)
        device_ids = self.table_manager.token_pool[table_idx, _slice]
        device_ids.copy_(pending_req.input_ids[_slice].pin_memory(), non_blocking=True)
        return CLS(
            input_ids=pending_req.input_ids[: cached_len + chunk_size],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,
            sampling_params=pending_req.sampling_params,
        )

    def try_add_one(self, pending_req: PendingReq) -> Req | None:
        """尝试把一个 pending 请求加入本次 prefill。"""
        if self.token_budget <= 0:
            return None

        # 上次被分块的请求：沿用它的槽位和句柄继续
        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
            )

        if resource := self._try_allocate_one(pending_req):
            cache_handle, table_idx = resource
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
            )

        return None


@dataclass
class PrefillManager:
    """维护待 prefill 队列，并组装 prefill batch。"""

    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        """把新用户请求放入等待队列。"""
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        """按顺序把 pending 请求装进预算，返回一个 prefill batch。"""
        if len(self.pending_list) == 0:
            return None

        # 为正在 decode 的请求预留空间
        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
        )
        reqs: List[Req] = []
        chunked_list: List[PendingReq] = []
        for pending_req in self.pending_list:
            if req := adder.try_add_one(pending_req):
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):
                    # 记录分块状态，下次继续
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
            else:
                break  # 预算/空间不足，后续请求留到下一轮

        if len(reqs) == 0:
            return None
        # 被分块的请求排到队首，其余保持原顺序
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return Batch(reqs=reqs, phase="prefill")

    def abort_req(self, uid: int) -> Req | None:
        """中断等待中的请求，返回它可能存在的分块 Req。"""
        for i, req in enumerate(self.pending_list):
            if req.uid == uid:
                self.pending_list.pop(i)
                return req.chunked_req
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
