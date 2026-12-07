"""Prefill 阶段管理：把等待队列中的请求装进 token 预算内。

核心约束：
- 单次 prefill 的 token 数不超过 token_budget；
- 还要为正在 decode 的请求预留空间（reserved_size）；
- 放不下的请求按 chunk 切分，下次继续。

ChunkedReq 是“只做了一部分 prefill”的请求，它不能被采样/解码，
只借用 Req 的字段记录进度，本质是一个占位对象。
"""

from __future__ import annotations  # 启用延迟注解求值，兼容 Python 3.9 的联合类型写法

from dataclasses import dataclass, field  # dataclass 定义 PrefillAdder/PrefillManager；field 提供默认工厂
from typing import TYPE_CHECKING, List, Tuple  # TYPE_CHECKING 做仅类型导入；List/Tuple 为类型注解

import torch  # 张量库，token_pool 拷贝与位置计算使用
from minisgl.core import Batch, Req  # Batch 为待执行批次；Req 为单个请求
from minisgl.utils import init_logger  # 初始化日志器

from .utils import PendingReq  # 待调度请求，运行期即需使用

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环依赖
    from minisgl.kvcache import BaseCacheHandle  # 前缀缓存句柄类型
    from minisgl.message import UserMsg  # 用户请求消息类型

    from .cache import CacheManager  # 页/前缀缓存管理器
    from .decode import DecodeManager  # decode 管理器
    from .table import TableManager  # 槽位管理器

logger = init_logger(__name__)  # 本模块日志器


class ChunkedReq(Req):  # 仅完成部分 prefill 的占位请求
    """被分块截断的 prefill 请求。

    它只占位、不做采样，也不会进入 DecodeManager；
    can_decode 恒为 False，调度侧据此跳过采样与写回。
    """

    def append_host(self, next_token: torch.Tensor) -> None:  # 分块请求不允许采样，覆写为报错
        raise NotImplementedError("ChunkedReq should not be sampled")  # 一旦被误采样立即暴露问题

    @property  # 只读属性：暴露恒为 False 的 can_decode
    def can_decode(self) -> bool:  # 恒为不可 decode
        return False  # 避免被加入 DecodeManager


@dataclass  # 数据类：自动生成构造方法
class PrefillAdder:  # 在一次 prefill 调度中按预算逐个加入请求
    """在一次 prefill 调度中逐个尝试加入请求。

    通过 token_budget 与 reserved_size 两个计数器控制总量：
    每加入一个请求，budget 减少本次处理的 token，reserved 增加其后续占位。
    """

    token_budget: int  # 本轮还剩多少 token 可用于 prefill
    # 为已在 decode 的请求预留的 token 数
    reserved_size: int  # 已占用/预留给 decode 的 token 数
    cache_manager: CacheManager  # 负责前缀匹配与页分配
    table_manager: TableManager  # 负责请求槽位分配

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:  # 尝试为新请求分配句柄与槽位
        """为一个新请求匹配前缀、检查空间并分配槽位。

        返回 (cache_handle, table_idx)；空间不足或无法分配时返回 None。
        命中前缀时会把已缓存的 token id 与物理槽位一并写入该请求行。
        """
        if self.table_manager.available_size == 0:  # 槽位耗尽，无法再加入请求
            return None  # 直接放弃

        # 待办：考虑 host cache 命中的情况
        handle = self.cache_manager.match_req(req).cuda_handle  # 匹配前缀，取设备侧句柄
        cached_len = handle.cached_len  # 可直接复用的 token 数
        # 待办：更精确的显存估算策略
        extend_len = req.input_len - cached_len  # 本次需要实际计算的 token 数
        estimated_len = extend_len + req.output_len  # 连同预计输出一起估算占用

        # 预算不够直接放弃
        if estimated_len + self.reserved_size > self.cache_manager.available_size:  # 预留后仍放不下
            return None  # 交给下一轮
        # 先加锁，防止匹配结果在分配过程中被淘汰
        self.cache_manager.lock(handle)  # 锁住已匹配页，保证分配期间不被回收
        # 加锁后空间仍不够则回滚
        if estimated_len + self.reserved_size > self.cache_manager.available_size:  # 加锁后可能已被别人占走空间
            return self.cache_manager.unlock(handle)  # 解锁并返回 None 回滚

        table_idx = self.table_manager.allocate()  # 分配一个请求行
        if cached_len > 0:  # 把已命中的前缀写进该请求的 token_pool / page_table
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]  # 该行前 cached_len 个 token 位置
            page_entry = self.table_manager.page_table[table_idx][:cached_len]  # 对应的物理槽位位置
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)  # 异步拷贝命中前缀的 token id
            page_entry.copy_(handle.get_matched_indices())  # 写入命中前缀对应的物理槽位

        return handle, table_idx  # 返回句柄与分配到的行号

    def _add_one_req(  # 在预算内为一个请求创建 Req 或 ChunkedReq
        self,  # 实例自身
        pending_req: PendingReq,  # 待调度请求
        cache_handle: BaseCacheHandle,  # 该请求持有的前缀缓存句柄
        table_idx: int,  # 分配到的请求行号
        cached_len: int,  # 已被缓存复用的 token 数
    ) -> Req:  # 返回 Req 或 ChunkedReq（二者字段结构相同）
        """在预算内为一请求创建 Req；放不下时创建 ChunkedReq。

        返回 Req 或 ChunkedReq，二者共享同样的字段结构；
        ChunkedReq 意味着本次只处理 chunk_size 个 token，下次从断点续做。
        """
        remain_len = pending_req.input_len - cached_len  # 还需要计算的 token 数
        chunk_size = min(self.token_budget, remain_len)  # 本轮最多能处理的部分
        is_chunked = chunk_size < remain_len  # 处理不完则需要分块
        CLS = ChunkedReq if is_chunked else Req  # 动态选择要实例化的类
        self.token_budget -= chunk_size  # 扣减本轮预算
        self.reserved_size += remain_len + pending_req.output_len  # 把该请求后续占用计入预留
        # 注意：这里只更新 token id；新页由 scheduler 在 forward 前分配
        _slice = slice(cached_len, cached_len + chunk_size)  # 本次要写入的 token 区间
        device_ids = self.table_manager.token_pool[table_idx, _slice]  # 目标行的对应 token 位置
        device_ids.copy_(pending_req.input_ids[_slice].pin_memory(), non_blocking=True)  # 异步拷贝输入 token
        return CLS(  # 构造请求对象
            input_ids=pending_req.input_ids[: cached_len + chunk_size],  # 截断到本次处理位置
            table_idx=table_idx,  # 请求行号
            cached_len=cached_len,  # 已缓存长度
            output_len=pending_req.output_len,  # 预计输出长度
            uid=pending_req.uid,  # 用户请求 id
            cache_handle=cache_handle,  # 前缀缓存句柄
            sampling_params=pending_req.sampling_params,  # 采样参数
        )

    def try_add_one(self, pending_req: PendingReq) -> Req | None:  # 尝试把一个请求加入本轮 prefill
        """尝试把一个 pending 请求加入本次 prefill。

        成功返回 Req/ChunkedReq，失败返回 None 表示预算或空间不足。
        """
        if self.token_budget <= 0:  # 预算耗尽，无法再加入
            return None  # 留待下一轮

        # 上次被分块的请求：沿用它的槽位和句柄继续
        if chunked_req := pending_req.chunked_req:  # 存在分块状态说明是续做
            return self._add_one_req(  # 从上次断点继续
                pending_req=pending_req,  # 原待调度请求
                cache_handle=chunked_req.cache_handle,  # 沿用原句柄
                table_idx=chunked_req.table_idx,  # 沿用原请求行
                cached_len=chunked_req.cached_len,  # 从上次进度继续
            )

        if resource := self._try_allocate_one(pending_req):  # 首次调度：分配句柄与槽位
            cache_handle, table_idx = resource  # 解包分配结果
            return self._add_one_req(  # 用分配结果构造请求
                pending_req=pending_req,  # 原待调度请求
                cache_handle=cache_handle,  # 新匹配的句柄
                table_idx=table_idx,  # 新分配的请求行
                cached_len=cache_handle.cached_len,  # 复用长度来自句柄
            )

        return None  # 空间不足，本轮放弃


@dataclass  # 数据类：自动生成构造方法
class PrefillManager:  # 维护待 prefill 队列并组装 prefill batch
    """维护待 prefill 队列，并组装 prefill batch。

    pending_list 中每个元素是 PendingReq；
    调度后返回的 Batch.reqs 按队列顺序排列。
    """

    cache_manager: CacheManager  # 页与前缀缓存管理器
    table_manager: TableManager  # 请求槽位管理器
    decode_manager: DecodeManager  # 用于估算 decode 预留空间
    pending_list: List[PendingReq] = field(default_factory=list)  # 等待 prefill 的请求队列

    def add_one_req(self, req: UserMsg) -> None:  # 把新用户请求放入等待队列
        """把新用户请求放入等待队列。"""  # 无返回值，仅追加到 pending_list
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))  # 包装成 PendingReq 入队

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:  # 按预算组装下一轮 prefill
        """按顺序把 pending 请求装进预算，返回一个 prefill batch。

        返回 Batch(reqs=[...], phase="prefill")；无可加入请求时返回 None。
        """
        if len(self.pending_list) == 0:  # 队列为空
            return None  # 无需调度

        # 为正在 decode 的请求预留空间
        adder = PrefillAdder(  # 创建本轮累加器
            token_budget=prefill_budget,  # 本轮 prefill 预算
            reserved_size=self.decode_manager.inflight_tokens,  # decode 请求的占用估算
            cache_manager=self.cache_manager,  # 页/前缀缓存管理器
            table_manager=self.table_manager,  # 槽位管理器
        )
        reqs: List[Req] = []  # 本轮选中的请求
        chunked_list: List[PendingReq] = []  # 本轮被分块的请求
        for pending_req in self.pending_list:  # 按队列顺序尝试加入
            if req := adder.try_add_one(pending_req):  # 成功加入一个请求
                pending_req.chunked_req = None  # 清除旧分块状态
                if isinstance(req, ChunkedReq):  # 本次仍未处理完
                    # 记录分块状态，下次继续
                    pending_req.chunked_req = req  # 保存断点
                    chunked_list.append(pending_req)  # 排到下次队首
                reqs.append(req)  # 收集本轮请求
            else:  # 当前请求放不下，后续者也必然放不下
                break  # 预算/空间不足，后续请求留到下一轮

        if len(reqs) == 0:  # 一个都没能加入
            return None  # 本轮无 prefill
        # 被分块的请求排到队首，其余保持原顺序
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]  # 重排队列
        return Batch(reqs=reqs, phase="prefill")  # 返回 prefill 批次

    def abort_req(self, uid: int) -> Req | None:  # 中断等待中的请求
        """中断等待中的请求，返回它可能存在的分块 Req。"""  # 不存在时返回 None
        for i, req in enumerate(self.pending_list):  # 线性扫描等待队列
            if req.uid == uid:  # 找到对应用户请求
                self.pending_list.pop(i)  # 从队列移除
                return req.chunked_req  # 返回分块请求供释放资源，可能为 None
        return None  # 未找到说明请求不在 prefill 队列

    @property  # 只读属性：暴露恒为 False 的 can_decode
    def runnable(self) -> bool:  # 是否存在待 prefill 请求
        return len(self.pending_list) > 0  # 队列非空即可调度
