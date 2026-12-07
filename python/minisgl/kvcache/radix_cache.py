"""基于 radix tree 的前缀缓存。

树中每条边保存一段 token 序列（key）及其对应的物理 cache 下标（value）。
多个请求共享相同前缀时只需计算一次：

    root -> [system prompt] -> [user turn] -> ...

关键不变量：
- 只有叶子节点可以被 evict；
- ref_count > 0 的节点受保护，不会被 evict；
- 节点按 page_size 对齐后再匹配/插入。
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple, TypeAlias

import torch
from minisgl.core import get_global_ctx
from minisgl.utils import align_down

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo

# 把一段 token 序列映射成“边 key”的函数
KEY_FN: TypeAlias = Callable[[torch.Tensor], Any]


class RadixTreeNode:
    """radix tree 节点。

    _key    : 本节点对应的一段 token（从父节点之后开始）
    _value  : 这段 token 对应的物理 cache 下标
    _length : len(_key)
    timestamp: 最近访问时间，用于 LRU 淘汰
    """

    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: Dict[Any, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0
        # 全局唯一 id，便于调试
        self.uuid = RadixTreeNode.counter
        RadixTreeNode.counter += 1
        self.timestamp = tic or time.monotonic_ns()

        # 这些字段在 set_key_value 后才有效
        self._key: torch.Tensor
        self._value: torch.Tensor
        self._length: int

    def set_key_value(self, key: torch.Tensor, value: torch.Tensor) -> None:
        assert len(key) == len(value)
        self._key = key
        self._value = value
        self._length = len(key)

    def set_parent(self, parent: RadixTreeNode) -> None:
        self._parent = parent
        # 用本节点 key 的第一个 page 作为父节点 children 的索引
        parent.children[self.key_fn(self._key)] = self

    @property
    def length(self) -> int:
        return self._length

    @property
    def parent(self) -> RadixTreeNode:
        assert self._parent is not None
        return self._parent

    @property
    def value(self) -> torch.Tensor:
        return self._value

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: torch.Tensor) -> int:
        """返回本节点 key 与 input_ids 的最长公共前缀长度。"""
        from minisgl.kernel import fast_compare_key

        # 逐元素比较，返回第一个不同的位置
        return fast_compare_key(self._key, input_ids)

    def split_at(self, pos: int) -> RadixTreeNode:
        """在 pos 处分裂节点，返回新的父节点。

        分裂前：parent -> self ([0:len])
        分裂后：parent -> new ([0:pos]) -> self ([pos:len])
        """
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        new_node.ref_count = self.ref_count

        # self 保留后半段，并挂到新节点下
        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)

        return new_node

    def __lt__(self, other: RadixTreeNode) -> bool:
        # 供 heapq 按时间戳做 LRU 排序
        return self.timestamp < other.timestamp


@dataclass(frozen=True)
class RadixCacheHandle(BaseCacheHandle):
    """radix 匹配句柄：指向命中的最深节点。"""

    node: RadixTreeNode

    def get_matched_indices(self) -> torch.Tensor:
        """从命中节点向上收集各段 value，反转后拼接成完整前缀下标。"""
        node = self.node
        value_list: List[torch.Tensor] = []
        while not node.is_root():
            value_list.append(node.value)
            node = node.parent
        value_list.reverse()
        return torch.cat(value_list)


class RadixPrefixCache(BasePrefixCache):
    """radix tree 前缀缓存管理器。"""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.page_size = get_global_ctx().page_size
        self.key_fn = _get_key_fn(self.page_size)
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)
        self.evictable_size = 0
        self.protected_size = 0
        self.root_node = RadixTreeNode(self.key_fn)
        # root 常驻受保护，避免被淘汰逻辑误删
        self.root_node.ref_count = 1  # root 永远受保护

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        """沿路径调整 ref_count，并同步可回收/受保护的 token 计数。"""
        assert isinstance(handle, RadixCacheHandle)
        node = handle.node
        if unlock:
            # 解锁：ref_count 减到 0 的节点变为可回收
            while not node.is_root():
                node.ref_count -= 1
                assert node.ref_count >= 0
                if node.ref_count == 0:
                    self.evictable_size += node.length
                    self.protected_size -= node.length
                node = node.parent
        else:
            # 加锁：首次被引用的节点从可回收转为受保护
            while not node.is_root():
                if node.ref_count == 0:
                    self.evictable_size -= node.length
                    self.protected_size += node.length
                node.ref_count += 1
                node = node.parent

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        """沿树匹配最长前缀。"""
        node, prefix_len = self._tree_walk(input_ids)
        return MatchResult(RadixCacheHandle(prefix_len, node))

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        """把前缀按 page 对齐后插入树中。"""
        # 只插入完整的 page，尾部不足一页的部分不缓存
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        node, prefix_len = self._tree_walk(input_ids)
        if prefix_len != insert_len:  # NOTE: prefix_len < insert_len
            # 剩余部分作为新节点挂到当前节点下
            new_node = RadixTreeNode(self.key_fn)
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())
            new_node.set_parent(node)
            self.evictable_size += new_node.length
            node = new_node
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))

    def evict(self, size: int) -> torch.Tensor:
        """按 LRU 淘汰叶子节点，直到回收足够 token。"""
        if size == 0:
            return self.empty_tensor
        assert (
            size <= self.evictable_size
        ), f"Cannot evict {size}, only {self.evictable_size} is evictable"

        # 只有叶子可淘汰；用小顶堆按 timestamp 取最久未访问的
        leave_nodes = self._collect_leave_nodes_for_evict()
        heapq.heapify(leave_nodes)
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert (
                leave_nodes
            ), f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            node = heapq.heappop(leave_nodes)
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()
            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length
            parent = node.parent
            # 从父节点的索引中移除自己
            del parent.children[self.key_fn(node._key)]
            # 父节点若也变成无引用的叶子，可继续参与淘汰
            if parent.is_leaf() and parent.ref_count == 0:
                heapq.heappush(leave_nodes, parent)

        return torch.cat(evicted_indices)

    def reset(self) -> None:
        raise NotImplementedError("RadixManager.reset is not implemented")

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(
            evictable_size=self.evictable_size,
            protected_size=self.protected_size,
        )

    def check_integrity(self) -> None:
        pass

    def _collect_leave_nodes_for_evict(self) -> List[RadixTreeNode]:
        """收集所有无引用的叶子节点。"""
        nodes: List[RadixTreeNode] = [self.root_node]
        leave_nodes: List[RadixTreeNode] = []

        while len(nodes) > 0:
            node = nodes.pop()
            if node.is_leaf():
                if node.ref_count == 0:
                    leave_nodes.append(node)
            else:
                for child in node.children.values():
                    nodes.append(child)

        return leave_nodes

    def _tree_walk(self, input_ids: torch.Tensor) -> Tuple[RadixTreeNode, int]:
        """沿树尽可能深地匹配 input_ids。

        返回 (最后命中节点, 命中总长度)。若只命中节点的一部分，
        会先 split 节点，保证返回节点的 key 完全被命中。
        """
        prefix_len = 0
        indice_len = len(input_ids)
        node = self.root_node
        tic = time.monotonic_ns()

        while prefix_len < indice_len:
            # 用下一个 page 作为边 key 找到子节点
            child_node = node.children.get(self.key_fn(input_ids[prefix_len:]))
            if child_node is None:
                return node, prefix_len
            node = child_node  # 走到子节点

            # NOTE: 至少命中 1 个 page，因此 match_len >= page_size
            match_len = node.get_match_len(input_ids[prefix_len:])
            match_len = align_down(match_len, self.page_size)
            prefix_len += match_len

            # 只命中节点的一部分：分裂，返回前半段
            if match_len != node.length:
                node = node.split_at(match_len)
                node.timestamp = tic
                return node, prefix_len

            # 完整命中的节点更新访问时间（LRU）
            node.timestamp = tic

        return node, prefix_len


def _get_key_fn(page_size: int) -> KEY_FN:
    """生成边 key 的映射函数。

    page_size=1 时 key 是单个 token id；
    否则 key 是一个 tuple（一页内的多个 token），用于一次比较整页。
    """
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())
