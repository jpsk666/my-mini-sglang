"""不做前缀复用的最简 cache 管理器。

每次匹配都返回空句柄，因此所有请求都从头计算；
主要用于调试或关闭前缀缓存（prefix cache）的场景。
"""

import torch  # 张量类型与空下标张量

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo  # 前缀缓存相关类型


class NaiveCacheHandle(BaseCacheHandle):  # 永远表示“没有命中”的句柄
    """永远表示“没有命中”的句柄。"""  # cached_len 恒为 0，命中下标为空

    empty_tensor: torch.Tensor  # 由 NaivePrefixCache 统一设置  # 共享的空下标张量

    def __init__(self):  # 命中长度固定为 0
        super().__init__(cached_len=0)  # 调用基类构造，cached_len=0

    def get_matched_indices(self) -> torch.Tensor:  # 返回命中下标
        # 没有命中任何前缀，返回空下标
        return self.empty_tensor  # 返回全局共享的空张量


class NaivePrefixCache(BasePrefixCache):  # 不缓存任何前缀的管理器
    """不缓存任何前缀的管理器。"""  # 所有匹配结果都是空命中

    def __init__(self, device: torch.device):  # 初始化共享空张量
        self.device = device  # 记录设备
        # 所有句柄共享同一个空张量
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)  # 分配长度为 0 的 int32 张量
        NaiveCacheHandle.empty_tensor = self.empty_tensor  # 注入到句柄类，供其实例共享
        super().__init__()  # 调用基类构造

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:  # 加锁/解锁
        # 无实际缓存，加解锁都是空操作
        pass  # 无需处理引用计数

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:  # 匹配最长前缀
        # 永远返回空命中
        return MatchResult(NaiveCacheHandle())  # 包一个 cached_len=0 的句柄

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:  # 插入前缀
        # 不记录任何前缀，cached_len 恒为 0
        return InsertResult(0, NaiveCacheHandle())  # 插入前命中长度 0，句柄为空

    def evict(self, size: int) -> torch.Tensor:  # 淘汰缓存
        if size == 0:  # 请求 0 个 token 是合法的空操作
            return self.empty_tensor  # 返回空下标
        raise NotImplementedError("NaiveCacheManager does not support eviction.")  # 其余情况不支持淘汰

    def reset(self) -> None:  # 清空缓存
        pass  # 本就没有缓存，无需清空

    @property  # 只读属性：空间统计
    def size_info(self) -> SizeInfo:  # 返回空间统计
        # 没有任何可回收/受保护的 token
        return SizeInfo(evictable_size=0, protected_size=0)  # 两者均为 0

    def check_integrity(self) -> None:  # 完整性检查
        pass  # 无结构可检查
