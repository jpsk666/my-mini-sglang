"""Decode 阶段管理：维护正在生成中的请求集合，并组装 decode batch。

DecodeManager 只保存已经完成 prefill、可以逐 token 续写的请求；
不能继续 decode 的请求（如采样到 EOS）会在每轮 filter_reqs 时被剔除。
"""

from __future__ import annotations  # 启用延迟注解求值，兼容 Python 3.9 的联合类型写法

from dataclasses import dataclass, field  # dataclass 定义管理器；field 提供默认工厂
from typing import Iterable, Set  # Iterable 作输入类型；Set 表示去重集合

from minisgl.core import Batch, Req  # Batch 为待执行批次；Req 为单个请求


@dataclass  # 数据类：自动生成 __init__，字段默认值用 field 工厂
class DecodeManager:  # 持有所有处于 decode 阶段的请求
    """管理所有已进入 decode 阶段的请求。

    running_reqs 是按对象去重的集合；
    can_decode 为 False 的请求不会被保留。
    """

    page_size: int  # 每页 token 数，用于估算尾部页浪费
    running_reqs: Set[Req] = field(default_factory=set)  # 正在 decode 的请求集合

    def filter_reqs(self, reqs: Iterable[Req]) -> None:  # 合并新请求并剔除不可继续者
        """加入新请求，并移除已经无法继续生成的请求。"""  # 原地更新 running_reqs，无返回值
        self.running_reqs = {req for req in self.running_reqs.union(reqs) if req.can_decode}  # 并集后只保留仍可 decode 的请求

    def remove_req(self, req: Req) -> None:  # 从集合中移除指定请求
        self.running_reqs.discard(req)  # 不存在时静默忽略，避免 KeyError

    def abort_req(self, uid: int) -> Req | None:  # 按 uid 中断并返回被移除请求
        """按 uid 中断请求，返回被移除的 Req（不存在则返回 None）。"""  # 找到即从集合移除并返回该对象
        for req in self.running_reqs:  # 线性扫描，集合通常只含数十个请求
            if req.uid == uid:  # 找到对应用户请求
                self.running_reqs.remove(req)  # 从集合中删除
                return req  # 返回给调用方释放资源
        return None  # 未找到说明请求不在 decode 阶段

    @property  # 只读属性：估算的在途 token 数
    def inflight_tokens(self) -> int:  # 估算 decode 请求还要占用的显存 token 数
        """估算 decode 阶段还要占用的 token 数。

        每个请求最多再生成 remain_len 个 token；
        另外按“每请求预留 1 页”估算尾部页浪费。
        返回值单位是 token，用于给 prefill 预留空间。
        """
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)  # 每请求最多浪费 page_size-1 个尾部槽位
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved  # 待生成 token 总量 + 尾部预留

    def schedule_next_batch(self) -> Batch | None:  # 组装下一轮 decode 批次
        """把所有可 decode 的请求组成一个 batch（按 uid 排序保证顺序稳定）。"""  # 无可调度请求时返回 None
        if not self.runnable:  # 没有请求时无需成批
            return None  # 返回 None 表示本轮无 decode 任务
        return Batch(reqs=sorted(self.running_reqs, key=lambda req: req.uid), phase="decode")  # 按 uid 排序保证各 rank 顺序一致

    @property  # 只读属性：是否有可调度请求
    def runnable(self) -> bool:  # 是否存在可调度的 decode 请求
        return len(self.running_reqs) > 0  # 集合非空即可调度
