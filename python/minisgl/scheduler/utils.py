"""调度器内部使用的轻量数据结构。

PendingReq 描述尚未调度的用户请求（含分块续做状态）；
ScheduleResult 描述一次调度的选中请求与输出位置。
"""

from __future__ import annotations  # 启用延迟注解求值，兼容前向引用类型

from dataclasses import dataclass  # 用 dataclass 简化数据容器定义
from typing import TYPE_CHECKING, List  # TYPE_CHECKING 做仅类型导入；List 为类型注解

import torch  # 张量类型，用于 input_ids 与输出位置

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环依赖
    from minisgl.core import SamplingParams  # 采样参数类型

    from .prefill import ChunkedReq  # 分块请求类型


@dataclass  # 数据类：自动生成 __init__ 与比较方法
class PendingReq:  # 等待调度/等待完整 prefill 的请求
    """尚未被调度或仍在等待完整 prefill 的请求。

    chunked_req 非空表示该请求上次 prefill 被分块截断，
    下次调度需要从同一分块位置继续。
    """

    uid: int  # 用户请求 id
    input_ids: torch.Tensor  # 输入 token 序列，形状 [input_len]
    sampling_params: SamplingParams  # 采样参数
    chunked_req: ChunkedReq | None = None  # 分块续做状态，None 表示尚未开始或已完成

    @property  # 只读属性：输入 token 数
    def input_len(self) -> int:  # 输入 token 数
        return len(self.input_ids)  # 一维序列的长度

    @property  # 只读属性：预计输出 token 数
    def output_len(self) -> int:  # 预计输出 token 数
        # 预估要生成的 token 数
        return self.sampling_params.max_tokens  # 以采样参数中的上限作为估计


@dataclass  # 数据类：自动生成 __init__ 与比较方法
class ScheduleResult:  # 一次调度的结果
    """一次调度结果：选中的请求及其输出位置。

    reqs 与 output_indices 一一对应；
    output_indices 中每个张量给出该请求新 token 的写入位置。
    """

    reqs: List[PendingReq]  # 选中的请求
    output_indices: List[torch.Tensor]  # 各请求的输出位置
