"""基于 radix tree 的前缀缓存。

树中每条边保存一段 token 序列（key）及其对应的物理 cache 下标（value）。
多个请求共享相同前缀时只需计算一次：

    root -> [system prompt] -> [user turn] -> ...

关键不变量：
- 只有叶子节点可以被 evict；
- ref_count > 0 的节点受保护，不会被 evict；
- 节点按 page_size 对齐后再匹配/插入。
"""

from __future__ import annotations  # 启用延迟注解求值

import heapq  # 小顶堆，用于按时间戳做 LRU 淘汰
import time  # 获取单调时钟，作为访问时间戳
from dataclasses import dataclass  # dataclass 装饰器，简化句柄类声明
from typing import Any, Callable, Dict, List, Tuple, TypeAlias  # 类型注解工具

import torch  # 张量操作
from minisgl.core import get_global_ctx  # 全局上下文，读取 page_size
from minisgl.utils import align_down  # 向下对齐到 page_size

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo  # 前缀缓存相关类型

# 把一段 token 序列映射成“边 key”的函数
KEY_FN: TypeAlias = Callable[[torch.Tensor], Any]  # 边 key 映射函数类型


class RadixTreeNode:  # radix tree 节点
    """radix tree 节点。

    _key    : 本节点对应的一段 token（从父节点之后开始）
    _value  : 这段 token 对应的物理 cache 下标
    _length : len(_key)
    timestamp: 最近访问时间，用于 LRU 淘汰
    """

    counter: int = 0  # 类级自增计数器，用于生成唯一 uuid

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:  # 构造节点
        self.key_fn = key_fn  # 边 key 映射函数
        self.children: Dict[Any, RadixTreeNode] = {}  # 子节点索引：key -> 节点
        self._parent: RadixTreeNode | None = None  # 父节点，根节点为 None
        self.ref_count: int = 0  # 引用计数，>0 时受保护不可淘汰
        # 全局唯一 id，便于调试
        self.uuid = RadixTreeNode.counter  # 分配当前计数作为 uuid
        RadixTreeNode.counter += 1  # 计数器自增
        self.timestamp = tic or time.monotonic_ns()  # 访问时间戳（未指定则取当前时间）

        # 这些字段在 set_key_value 后才有效
        self._key: torch.Tensor  # 本节点的 token 段
        self._value: torch.Tensor  # 对应的物理 cache 下标
        self._length: int  # token 段长度

    def set_key_value(self, key: torch.Tensor, value: torch.Tensor) -> None:  # 设置节点的 key/value
        assert len(key) == len(value)  # key 与 value 必须等长
        self._key = key  # 保存 token 段
        self._value = value  # 保存物理下标
        self._length = len(key)  # 记录长度

    def set_parent(self, parent: RadixTreeNode) -> None:  # 挂到父节点下
        self._parent = parent  # 记录父节点
        # 用本节点 key 的第一个 page 作为父节点 children 的索引
        parent.children[self.key_fn(self._key)] = self  # 按边 key 注册到父节点

    @property  # 只读属性：节点长度
    def length(self) -> int:  # 返回 token 段长度
        return self._length  # 直接返回缓存值

    @property  # 只读属性：父节点
    def parent(self) -> RadixTreeNode:  # 返回父节点
        assert self._parent is not None  # 根节点不应访问 parent
        return self._parent  # 返回父节点引用

    @property  # 只读属性：物理下标
    def value(self) -> torch.Tensor:  # 返回节点的物理 cache 下标
        return self._value  # 直接返回缓存值

    def is_root(self) -> bool:  # 是否为根节点
        return self._parent is None  # 无父节点即根

    def is_leaf(self) -> bool:  # 是否为叶子
        return len(self.children) == 0  # 无子节点即叶子

    def get_match_len(self, input_ids: torch.Tensor) -> int:  # 计算公共前缀长度
        """返回本节点 key 与 input_ids 的最长公共前缀长度。"""
        from minisgl.kernel import fast_compare_key  # 延迟导入快速比较 kernel

        # 逐元素比较，返回第一个不同的位置
        return fast_compare_key(self._key, input_ids)  # 返回公共前缀长度

    def split_at(self, pos: int) -> RadixTreeNode:  # 在 pos 处分裂节点
        """在 pos 处分裂节点，返回新的父节点。

        分裂前：parent -> self ([0:len])
        分裂后：parent -> new ([0:pos]) -> self ([pos:len])
        """
        assert 0 < pos < self.length  # 分裂点必须严格位于节点内部
        parent = self.parent  # 取原父节点

        new_node = RadixTreeNode(self.key_fn, self.timestamp)  # 新建前半段节点，继承时间戳
        new_node.set_key_value(self._key[:pos], self._value[:pos])  # 前半段作为新节点内容
        new_node.set_parent(parent)  # 新节点挂到原父节点下
        new_node.ref_count = self.ref_count  # 继承引用计数

        # self 保留后半段，并挂到新节点下
        self.set_key_value(self._key[pos:], self._value[pos:])  # self 只保留后半段
        self.set_parent(new_node)  # self 变为新节点的子节点

        return new_node  # 返回新的前半段节点

    def __lt__(self, other: RadixTreeNode) -> bool:  # 比较时间戳，供堆排序
        # 供 heapq 按时间戳做 LRU 排序
        return self.timestamp < other.timestamp  # 越早访问越小


@dataclass(frozen=True)  # 不可变 dataclass
class RadixCacheHandle(BaseCacheHandle):  # radix 匹配句柄
    """radix 匹配句柄：指向命中的最深节点。"""

    node: RadixTreeNode  # 命中的最深节点

    def get_matched_indices(self) -> torch.Tensor:  # 收集完整命中前缀的下标
        """从命中节点向上收集各段 value，反转后拼接成完整前缀下标。"""
        node = self.node  # 从命中节点开始
        value_list: List[torch.Tensor] = []  # 自底向上收集各段 value
        while not node.is_root():  # 一直到根为止
            value_list.append(node.value)  # 收集当前节点的物理下标
            node = node.parent  # 上移到父节点
        value_list.reverse()  # 反转成从根到叶的顺序
        return torch.cat(value_list)  # 拼接为完整前缀下标


class RadixPrefixCache(BasePrefixCache):  # radix tree 前缀缓存管理器
    """radix tree 前缀缓存管理器。"""

    def __init__(self, device: torch.device):  # 初始化根节点与计数
        super().__init__()  # 调用基类构造
        self.device = device  # 记录设备
        self.page_size = get_global_ctx().page_size  # 读取全局 page_size
        self.key_fn = _get_key_fn(self.page_size)  # 生成边 key 映射函数
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)  # 空下标张量
        self.evictable_size = 0  # 可回收 token 计数
        self.protected_size = 0  # 受保护 token 计数
        self.root_node = RadixTreeNode(self.key_fn)  # 创建根节点
        # root 常驻受保护，避免被淘汰逻辑误删
        self.root_node.ref_count = 1  # root 永远受保护

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:  # 加锁/解锁句柄
        """沿路径调整 ref_count，并同步可回收/受保护的 token 计数。"""
        assert isinstance(handle, RadixCacheHandle)  # 句柄类型必须正确
        node = handle.node  # 从命中节点开始
        if unlock:  # 解锁路径
            # 解锁：ref_count 减到 0 的节点变为可回收
            while not node.is_root():  # 逐级上移到根
                node.ref_count -= 1  # 引用计数减 1
                assert node.ref_count >= 0  # 计数不应为负
                if node.ref_count == 0:  # 降到 0 表示不再被引用
                    self.evictable_size += node.length  # 该段变为可回收
                    self.protected_size -= node.length  # 从受保护中扣除
                node = node.parent  # 上移父节点
        else:  # 加锁路径
            # 加锁：首次被引用的节点从可回收转为受保护
            while not node.is_root():  # 逐级上移到根
                if node.ref_count == 0:  # 首次被引用
                    self.evictable_size -= node.length  # 从可回收中扣除
                    self.protected_size += node.length  # 计入受保护
                node.ref_count += 1  # 引用计数加 1
                node = node.parent  # 上移父节点

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:  # 匹配最长前缀
        """沿树匹配最长前缀。"""
        node, prefix_len = self._tree_walk(input_ids)  # 沿树查找最深命中节点
        return MatchResult(RadixCacheHandle(prefix_len, node))  # 包装句柄返回

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:  # 插入前缀
        """把前缀按 page 对齐后插入树中。"""
        # 只插入完整的 page，尾部不足一页的部分不缓存
        insert_len = align_down(len(input_ids), self.page_size)  # 向下对齐到整页
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]  # 截掉不足一页的尾部
        node, prefix_len = self._tree_walk(input_ids)  # 先查已有前缀
        if prefix_len != insert_len:  # NOTE: prefix_len < insert_len  # 还有未命中的新部分
            # 剩余部分作为新节点挂到当前节点下
            new_node = RadixTreeNode(self.key_fn)  # 为剩余部分创建新节点
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())  # 保存剩余 token 与下标
            new_node.set_parent(node)  # 挂到已命中节点下
            self.evictable_size += new_node.length  # 新节点初始为可回收
            node = new_node  # 句柄指向新节点
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))  # 返回插入前命中长度与句柄

    def evict(self, size: int) -> torch.Tensor:  # 按 LRU 淘汰叶子
        """按 LRU 淘汰叶子节点，直到回收足够 token。"""
        if size == 0:  # 请求 0 个 token 是空操作
            return self.empty_tensor  # 返回空下标
        assert (  # 请求量不能超过可回收量
            size <= self.evictable_size  # 校验可回收空间足够
        ), f"Cannot evict {size}, only {self.evictable_size} is evictable"  # 空间不足时报错

        # 只有叶子可淘汰；用小顶堆按 timestamp 取最久未访问的
        leave_nodes = self._collect_leave_nodes_for_evict()  # 收集无引用叶子
        heapq.heapify(leave_nodes)  # 按时间戳建小顶堆
        evicted_indices: List[torch.Tensor] = []  # 已回收的物理下标
        evicted_size = 0  # 已回收 token 数

        while evicted_size < size:  # 直到回收足够
            assert (  # 堆空说明无法继续淘汰
                leave_nodes  # 堆中仍有可淘汰叶子
            ), f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"  # 无法满足时报错
            node = heapq.heappop(leave_nodes)  # 取最久未访问的叶子
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()  # 校验确为无引用叶子
            evicted_size += node.length  # 累计回收量
            evicted_indices.append(node.value)  # 收集物理下标
            self.evictable_size -= node.length  # 更新可回收计数
            parent = node.parent  # 取父节点
            # 从父节点的索引中移除自己
            del parent.children[self.key_fn(node._key)]  # 从父节点摘除该边
            # 父节点若也变成无引用的叶子，可继续参与淘汰
            if parent.is_leaf() and parent.ref_count == 0:  # 父节点变为可淘汰叶子
                heapq.heappush(leave_nodes, parent)  # 加入堆继续参与淘汰

        return torch.cat(evicted_indices)  # 拼接所有被回收的物理下标

    def reset(self) -> None:  # 清空缓存
        raise NotImplementedError("RadixManager.reset is not implemented")  # 暂未实现

    @property  # 只读属性：空间统计
    def size_info(self) -> SizeInfo:  # 返回当前空间统计
        return SizeInfo(  # 组装统计结果
            evictable_size=self.evictable_size,  # 可回收 token 数
            protected_size=self.protected_size,  # 受保护 token 数
        )

    def check_integrity(self) -> None:  # 完整性检查
        pass  # 暂未实现检查

    def _collect_leave_nodes_for_evict(self) -> List[RadixTreeNode]:  # 收集无引用叶子
        """收集所有无引用的叶子节点。"""
        nodes: List[RadixTreeNode] = [self.root_node]  # 从根开始遍历
        leave_nodes: List[RadixTreeNode] = []  # 结果列表

        while len(nodes) > 0:  # 深度优先遍历
            node = nodes.pop()  # 取出一个待访问节点
            if node.is_leaf():  # 叶子节点
                if node.ref_count == 0:  # 且无引用才可淘汰
                    leave_nodes.append(node)  # 加入结果
            else:  # 非叶子继续下探
                for child in node.children.values():  # 遍历所有子节点
                    nodes.append(child)  # 压入待访问栈

        return leave_nodes  # 返回无引用叶子列表

    def _tree_walk(self, input_ids: torch.Tensor) -> Tuple[RadixTreeNode, int]:  # 沿树匹配
        """沿树尽可能深地匹配 input_ids。

        返回 (最后命中节点, 命中总长度)。若只命中节点的一部分，
        会先 split 节点，保证返回节点的 key 完全被命中。
        """
        prefix_len = 0  # 已命中长度
        indice_len = len(input_ids)  # 待匹配总长度
        node = self.root_node  # 从根开始
        tic = time.monotonic_ns()  # 本次访问时间戳

        while prefix_len < indice_len:  # 还有 token 未匹配
            # 用下一个 page 作为边 key 找到子节点
            child_node = node.children.get(self.key_fn(input_ids[prefix_len:]))  # 按边 key 查子节点
            if child_node is None:  # 没有对应子节点则停止
                return node, prefix_len  # 返回当前节点与已命中长度
            node = child_node  # 走到子节点

            # NOTE: 至少命中 1 个 page，因此 match_len >= page_size
            match_len = node.get_match_len(input_ids[prefix_len:])  # 计算与子节点的公共前缀长度
            match_len = align_down(match_len, self.page_size)  # 对齐到整页
            prefix_len += match_len  # 累加已命中长度

            # 只命中节点的一部分：分裂，返回前半段
            if match_len != node.length:  # 部分命中
                node = node.split_at(match_len)  # 在命中点分裂
                node.timestamp = tic  # 更新分裂节点的访问时间
                return node, prefix_len  # 返回被完整命中的前半段

            # 完整命中的节点更新访问时间（LRU）
            node.timestamp = tic  # 刷新访问时间戳

        return node, prefix_len  # 返回最后命中节点与总长度


def _get_key_fn(page_size: int) -> KEY_FN:  # 生成边 key 映射函数
    """生成边 key 的映射函数。

    page_size=1 时 key 是单个 token id；
    否则 key 是一个 tuple（一页内的多个 token），用于一次比较整页。
    """
    if page_size == 1:  # 单 token 页
        return lambda x: x[0].item()  # key 取首 token 的 Python 标量
    return lambda x: tuple(x[:page_size].tolist())  # key 取整页 token 组成的 tuple
