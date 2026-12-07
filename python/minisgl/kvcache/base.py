"""KV cache 与前缀缓存的抽象接口。

两层抽象：

- BaseKVCachePool : 物理 KV 存储（paged 张量）；
- BasePrefixCache : 逻辑前缀匹配（radix / naive），负责分配与回收 cache 下标。
"""

from __future__ import annotations  # 启用延迟注解求值

from abc import ABC, abstractmethod  # 抽象基类与抽象方法装饰器
from dataclasses import dataclass  # dataclass 装饰器，简化句柄类声明
from typing import NamedTuple  # 轻量不可变元组结构

import torch  # 张量类型注解与下标返回


class BaseKVCachePool(ABC):  # 物理 KV cache 的接口
    """物理 KV cache 的接口。

    约定：
        k_cache(layer_id) / v_cache(layer_id)
        形状 [num_pages, page_size, num_kv_heads, head_dim]
    """

    @abstractmethod  # 抽象方法：返回某层 K cache
    def k_cache(self, index: int) -> torch.Tensor: ...  # 返回第 index 层 K cache，形状 [pages, page_size, heads, dim]

    @abstractmethod  # 抽象方法：返回某层 V cache
    def v_cache(self, index: int) -> torch.Tensor: ...  # 返回第 index 层 V cache，形状同 K

    @abstractmethod  # 抽象方法：把当前 batch 的 K/V 写入 cache
    def store_kv(  # 抽象方法：把当前 batch 的 K/V 写入 cache 的指定位置
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int  # self 为池对象；k/v 形状 [num_tokens, num_kv_heads, head_dim]；out_loc [num_tokens] 为写入的扁平 cache 下标；layer_id 为层号
    ) -> None:  # 原地写入，无返回值
        """把当前 batch 的 K/V 写到 out_loc 指定的 cache 位置。"""  # 写入后 out_loc 处即持有本批 token 的 K/V

    @property  # 只读属性：设备
    @abstractmethod  # 抽象属性
    def device(self) -> torch.device: ...  # 返回 cache 所在设备

    @property  # 只读属性：数据类型
    @abstractmethod  # 抽象属性
    def dtype(self) -> torch.dtype: ...  # 返回 cache 数据类型

    @property  # 只读属性：层数
    @abstractmethod  # 抽象属性
    def num_layers(self) -> int: ...  # 返回模型层数


@dataclass(frozen=True)  # 不可变 dataclass
class BaseCacheHandle(ABC):  # 前缀匹配后返回的句柄
    """前缀匹配后返回的句柄，记录命中长度并提供具体 cache 下标。"""  # cached_len 是命中长度，子类负责给出对应物理下标

    cached_len: int  # 命中的前缀长度（token 数）

    @abstractmethod  # 抽象方法：返回命中的物理下标
    def get_matched_indices(self) -> torch.Tensor:  # 抽象方法：返回命中前缀的物理 cache 下标
        """返回命中前缀在物理 cache 中的下标，形状 [cached_len]。"""  # 输出形状 [cached_len]，供 attention 直接索引 KV


class SizeInfo(NamedTuple):  # cache 空间统计结果
    """cache 空间统计。

    evictable_size: 可被回收的 token 数
    protected_size: 被 lock 保护、不可回收的 token 数
    """

    evictable_size: int  # 可回收 token 数
    protected_size: int  # 受保护 token 数

    @property  # 只读属性：总大小
    def total_size(self) -> int:  # 返回总量
        return self.evictable_size + self.protected_size  # 可回收 + 受保护


class InsertResult(NamedTuple):  # 插入前缀的结果
    """插入前缀的结果。

    cached_len: 插入前已经命中的长度（这段可以释放）
    handle    : 插入后覆盖完整前缀的句柄
    """

    cached_len: int  # 插入前已在 cache 中的长度（应被释放）
    handle: BaseCacheHandle  # 插入后前缀对应的 cache 句柄


class MatchResult(NamedTuple):  # 前缀匹配结果
    """前缀匹配结果。"""  # 目前只携带一个 CUDA 端的命中句柄

    cuda_handle: BaseCacheHandle  # 命中的 cache 句柄
    # TODO: 支持 HiCache


class BasePrefixCache(ABC):  # 逻辑前缀缓存的接口
    """逻辑前缀缓存的接口。"""  # 子类实现 radix / naive 两种前缀匹配策略

    @abstractmethod  # 抽象方法：加锁/解锁句柄
    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:  # 抽象方法：对句柄加锁或解锁，防止其被淘汰
        """加锁/解锁一个 handle。

        加锁只改变可回收计数，不修改 cache 内容。
        使用 match_prefix 返回的 tensor 前必须先加锁，否则可能被 evict。

        Args:
            handle: 要加锁/解锁的句柄
            unlock: True 表示解锁
        """

    @abstractmethod  # 抽象方法：匹配最长前缀
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:  # 抽象方法：匹配输入中最长的已缓存前缀
        """匹配输入中最长的前缀。

        不修改 cache。返回的下标只有在 handle 加锁后才安全。

        Args:
            input_ids: [seq_len]
        Returns:
            MatchResult（含 cached_len 与 cache 句柄）
        """

    @abstractmethod  # 抽象方法：插入新前缀
    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:  # 抽象方法：把新前缀及其物理下标写入缓存
        """把新前缀写入 cache（会修改 cache）。

        Args:
            input_ids: [seq_len] 前缀 token
            indices:    [seq_len] 对应的物理 cache 下标
        Returns:
            InsertResult
        """

    @abstractmethod  # 抽象方法：按需淘汰
    def evict(self, size: int) -> torch.Tensor:  # 抽象方法：回收至少 size 个 token 的缓存空间
        """回收至少 size 个 token 的空间。

        evict(0) 永远安全且不做任何事。实际回收量可能大于请求量。

        Returns:
            [evict_size] 被回收的 cache 下标
        Raises:
            RuntimeError: 请求量超过可回收空间
        """

    @abstractmethod  # 抽象方法：清空缓存
    def reset(self) -> None:  # 抽象方法：清空缓存管理器及其底层 cache
        """清空缓存管理器及其底层 cache。"""  # 重置后所有已缓存前缀失效

    @property  # 只读属性：空间统计
    @abstractmethod  # 抽象属性
    def size_info(self) -> SizeInfo:  # 抽象属性：返回当前 cache 的空间统计
        """返回当前 cache 的空间统计。"""  # 含可回收与受保护的 token 数

    @abstractmethod  # 抽象方法：完整性检查
    def check_integrity(self) -> None:  # 抽象方法：检查缓存结构完整性
        """检查缓存结构完整性，损坏时抛错。"""  # 仅用于调试/断言，正常路径不调用
