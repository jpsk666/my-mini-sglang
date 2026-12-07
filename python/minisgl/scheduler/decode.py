"""Decode 阶段管理：维护正在生成中的请求集合，并组装 decode batch。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set

from minisgl.core import Batch, Req


@dataclass
class DecodeManager:
    """管理所有已进入 decode 阶段的请求。"""

    page_size: int
    running_reqs: Set[Req] = field(default_factory=set)

    def filter_reqs(self, reqs: Iterable[Req]) -> None:
        """加入新请求，并移除已经无法继续生成的请求。"""
        self.running_reqs = {req for req in self.running_reqs.union(reqs) if req.can_decode}

    def remove_req(self, req: Req) -> None:
        self.running_reqs.discard(req)

    def abort_req(self, uid: int) -> Req | None:
        """按 uid 中断请求，返回被移除的 Req（不存在则返回 None）。"""
        for req in self.running_reqs:
            if req.uid == uid:
                self.running_reqs.remove(req)
                return req
        return None

    @property
    def inflight_tokens(self) -> int:
        """估算 decode 阶段还要占用的 token 数。

        每个请求最多再生成 remain_len 个 token；
        另外按“每请求预留 1 页”估算尾部页浪费。
        """
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)  # 预留 1 页
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved

    def schedule_next_batch(self) -> Batch | None:
        """把所有可 decode 的请求组成一个 batch（按 uid 排序保证顺序稳定）。"""
        if not self.runnable:
            return None
        return Batch(reqs=sorted(self.running_reqs, key=lambda req: req.uid), phase="decode")

    @property
    def runnable(self) -> bool:
        return len(self.running_reqs) > 0
