"""KV cache 页管理与前缀缓存协作。

CacheManager 负责：

- 维护空闲页列表；
- 为请求分配/释放页，并写 page table；
- 与前缀缓存（radix/naive）配合完成 cache_req 的生命周期管理。

这里所有“槽位”都以 page 为单位；page_size=1 时退化为 token 粒度。
page 是分配单位，token 槽位是 page 展开后的最小读写单位。
"""

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的名字

from contextlib import contextmanager  # 提供 @contextmanager，用于 lazy_free_region 上下文
from typing import TYPE_CHECKING, List, Tuple  # TYPE_CHECKING 做仅类型导入；List/Tuple 用于类型注解

import torch  # 张量库，空闲页、page_table 等全部用张量表示
from minisgl.core import Req  # 请求对象，携带 input_ids/cached_len/table_idx 等字段
from minisgl.kvcache import (  # 前缀缓存相关：句柄基类、匹配结果、工厂函数
    BaseCacheHandle,  # 前缀缓存句柄，记录已缓存长度与匹配到的槽位
    MatchResult,  # 前缀匹配结果，指向一个可用的缓存句柄
    create_prefix_cache,  # 按类型创建 radix/naive 前缀缓存实例
)
from minisgl.utils import div_ceil  # 向上取整除法，用于 token 数换算成 page 数

if TYPE_CHECKING:  # 仅在类型检查时导入，避免与 prefill 模块形成运行时循环依赖
    from .utils import PendingReq  # 待调度请求类型，仅用于类型注解


class CacheManager:  # 统一管理空闲页、页表写入与前缀缓存的组件
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):  # 构造空闲页表并创建前缀缓存
        # free_slots 按页对齐：page_size=2 时形如 [0, 2, 4, 6, ...]
        # 每个元素代表一个 page 的起始 token 位置
        device = page_table.device  # 所有分配张量都与 page_table 同设备，避免跨设备拷贝
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size  # 初始空闲页：0, page_size, 2*page_size...
        self.prefix_cache = create_prefix_cache(device=device, type=type)  # 按配置创建 radix 或 naive 前缀缓存
        self.device = device  # 保存设备，供后续生成页内偏移张量
        self.num_pages = num_pages  # 总页数，用于完整性校验
        self.page_table = page_table  # 物理槽位映射表，形状为 [请求行, token 位置]
        self.page_size = page_size  # 每页包含的 token 数

    def match_req(self, req: PendingReq) -> MatchResult:  # 为新请求查询可复用的前缀缓存
        """为请求匹配前缀。

        返回 MatchResult，其中 cuda_handle 的 cached_len 表示可直接复用的 token 数，
        对应页在 page_table 中已可通过 handle 获取。
        注意：不把最后一个 token 纳入匹配，保证至少有一个 token 需要计算，
        否则 decode 无法推进。
        """
        input_len = req.input_len  # 该请求输入 token 总数
        assert input_len > 0, "Input length must be greater than 0."  # 空输入无法调度，直接断言失败
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])  # 去掉最后一个 token 做匹配，确保至少一个待计算

    @property  # 以属性形式提供，调用侧读取 available_size 即可
    def available_size(self) -> int:  # 当前可供新请求使用的 token 容量
        """可分配的总 token 数 = 可淘汰 + 空闲页。"""  # 单位是 token，供调度器判断还能否放新请求
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size  # 可淘汰 token + 空闲页展开的 token

    def lock(self, handle: BaseCacheHandle) -> None:  # 锁住句柄，防止其占用的页被淘汰
        self.prefix_cache.lock_handle(handle, unlock=False)  # unlock=False 表示加锁

    def unlock(self, handle: BaseCacheHandle) -> None:  # 解锁句柄，允许其页被回收
        self.prefix_cache.lock_handle(handle, unlock=True)  # unlock=True 表示解锁

    def allocate_paged(self, reqs: List[Req]) -> None:  # 为一批请求补齐尚未拥有的页并写入 page_table
        """为一批请求分配它们尚未拥有的页，并写入 page table。"""  # 仅补齐 cached_len 之后、device_len 之前的部分
        needed_pages = 0  # 累计本批请求还缺多少页
        allocation_info: List[Tuple[int, int, int]] = []  # 每项为 (请求行号, 起始页, 结束页)，供批量写页表
        for req in reqs:  # 逐个请求计算需要新分配的页区间
            # 已缓存部分占用的页无需重新分配
            first_page = div_ceil(req.cached_len, self.page_size)  # 已缓存长度对应的页边界，从这页之后才开始分配
            last_page = div_ceil(req.device_len, self.page_size)  # 当前设备侧长度对应的页边界
            if last_page > first_page:  # 只有确实新增了页才需要分配
                needed_pages += last_page - first_page  # 累加缺失页数
                allocation_info.append((req.table_idx, first_page, last_page))  # 记录行号与页区间
        if needed_pages > 0:  # 整批确实需要新页才进入分配路径
            allocated = self._page_to_token(self._allocate(needed_pages))  # 先分配页，再展开成页内全部 token 槽位
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)  # 散射写入各请求行对应的列

    def cache_req(self, req: Req, *, finished: bool) -> None:  # 把请求前缀写入缓存并处理页归属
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
        insert_ids = req.input_ids[: req.cached_len]  # 需要写入前缀缓存的完整 token 序列
        page_indices = self.page_table[req.table_idx, : req.cached_len]  # 这些 token 当前占用的物理槽位
        old_handle = req.cache_handle  # 插入前请求持有的旧句柄
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)  # 插入前缀，返回实际可缓存长度与新句柄
        # 所有对 handle 的操作完成后才能解锁
        self.unlock(old_handle)  # 旧句柄用尽后解锁，允许其被淘汰
        # 这段已经属于前缀缓存，释放本请求的占用
        self._free(page_indices[old_handle.cached_len : cached_len])  # 已由前缀缓存接管的部分归还空闲列表
        if finished:  # 请求已结束，尾部不会再追加
            self._free(page_indices[new_handle.cached_len :])  # 尾部不足一页、无法插入的部分直接释放
        else:  # 请求仍会继续 decode
            req.cache_handle = new_handle  # 更新句柄，后续继续往缓存里追加
            self.lock(new_handle)  # 锁住新句柄，防止其页被他人淘汰

    def check_integrity(self) -> None:  # 校验页统计是否自洽
        """校验空闲页 + 缓存页 == 总页数。"""  # 不一致说明存在页泄漏或重复计数
        self.prefix_cache.check_integrity()  # 先让前缀缓存自检内部结构
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size  # 缓存占用的 token 数换算成页数
        if len(self.free_slots) + cache_pages != self.num_pages:  # 空闲页 + 缓存页必须等于总页数
            raise RuntimeError(  # 违反说明存在页泄漏或重复计数，立即报错
                "CacheManager integrity check failed:"  # 错误信息首行
                f" free_pages({len(self.free_slots)}) +"  # 打印空闲页数
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"  # 打印缓存页与总页数
            )
        if self.page_size > 1:  # 只有多 token 页才需要检查对齐
            # 空闲页必须保持页对齐
            assert torch.all(self.free_slots % self.page_size == 0)  # 每个空闲页起点都是 page_size 的整数倍

    @contextmanager  # 包装下面的生成器，使 lazy_free_region 可作 with 上下文
    def lazy_free_region(self):  # 上下文管理器：区间内延迟释放，退出时统一合并
        """在上下文内延迟释放，最后统一合并回 free_slots。

        避免在遍历请求的过程中频繁 cat 张量。
        """

        def lazy_free(indices: torch.Tensor) -> None:  # 延迟释放版本：只记录，不立即合并
            # 只保留每页的起始位置
            lazy_free_list.append(indices[:: self.page_size])  # 跳页采样，仅留每页起点

        lazy_free_list: List[torch.Tensor] = []  # 收集待释放页，最后一次性 cat
        try:  # 即使 with 块内抛异常也保证 finally 恢复 _free
            # 临时替换 _free 为延迟版本
            self._free = lazy_free  # 覆盖实例方法，使区间内的释放走延迟逻辑
            yield  # 把控制权交给 with 块内的调用方
        finally:  # 退出上下文时统一恢复方法并合并待释放页
            del self._free  # 删除实例属性，恢复类上原本的 _free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list)  # 所有待释放页一次合并回空闲列表

    def _allocate(self, needed_pages: int) -> torch.Tensor:  # 分配指定页数，不足时先淘汰
        """分配 needed_pages 个页，必要时先从前缀缓存淘汰。"""  # 返回页起始位置张量，形状 [needed_pages]
        if needed_pages > (free_pages := len(self.free_slots)):  # 空闲页不足时先从前缀缓存淘汰
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)  # 按缺口淘汰对应 token 数，返回可复用槽位
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])  # 淘汰得到的页并入空闲列表
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."  # 淘汰后仍不够说明核算有误
        allocated = self.free_slots[:needed_pages]  # 从头部切出所需页
        self.free_slots = self.free_slots[needed_pages:]  # 剩余页保留在空闲列表
        return allocated  # 返回这些页的起始位置张量

    def _free(self, indices: torch.Tensor) -> None:  # 把 token 下标对应的页归还空闲列表
        """把 token 下标对应的页归还到空闲列表。"""  # 只取每页起点，按页粒度回收
        if len(indices) > 0:  # 空张量无需操作
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])  # 跳页采样后追加空闲列表

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:  # 把页起点展开成页内全部 token 槽位
        """把页起始位置展开成该页内所有 token 槽位。"""  # 返回一维张量，长度 = len(pages) * page_size
        if self.page_size == 1:  # 单 token 页无需展开
            return pages  # 页起点即 token 槽位
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)  # 页内偏移 0..page_size-1
        return (pages.unsqueeze(1) + offsets).flatten()  # 广播相加后展平为一维 token 槽位


def _write_page_table(  # 工具函数：把新分配的槽位批量散射写入 page_table
    page_table: torch.Tensor,  # 目标页表，形状 [请求行, token 位置]
    allocated: torch.Tensor,  # 新分配的物理槽位，按 allocation_info 顺序排列
    allocation_info: List[Tuple[int, int, int]],  # 每项 (请求行号, 起始页, 结束页)
    page_size: int,  # 每页 token 数，用于把页区间换算成 token 区间
) -> None:  # 无返回值，就地修改 page_table
    """把新分配的 token 槽位写入 page_table 的对应行列。

    allocation_info 每项是 (table_idx, first_page, last_page)，
    即把 allocated 中连续的一段写到 page_table[table_idx, first_page*page_size:last_page*page_size]。
    """
    needed_tokens = len(allocated)  # 本批需要写入的总 token 数
    # 先在 pinned CPU 上准备好行号/列号，再异步拷到 GPU
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)  # pinned 内存，便于异步 H2D
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)  # pinned 内存，存放每 token 的列位置
    offset = 0  # 已填充的元素数
    for table_idx, first_page, last_page in allocation_info:  # 逐请求填充行号与列号
        first_pos, last_pos = first_page * page_size, last_page * page_size  # 页区间换算成 token 位置区间
        length = last_pos - first_pos  # 本请求这一段要写的 token 数
        # 这一段 token 都属于同一个请求行
        table_idx_host[offset : offset + length].fill_(table_idx)  # 整段填入同一个行号
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])  # 整段填入连续列位置
        offset += length  # 推进写指针
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."  # 填充数必须与分配数一致
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)  # 行号异步拷到设备
    offsets = positions_host.to(page_table.device, non_blocking=True)  # 列位置异步拷到设备
    # 散射写入：page_table[req_row, token_pos] = 物理槽位
    page_table[table_idxs, offsets] = allocated  # 一次性完成所有槽位映射
