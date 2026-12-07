"""调度器内部使用的轻量数据结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch

if TYPE_CHECKING:
    from minisgl.core import SamplingParams

    from .prefill import ChunkedReq


@dataclass
class PendingReq:
    """尚未被调度或仍在等待完整 prefill 的请求。

    chunked_req 非空表示该请求上次 prefill 被分块截断，
    下次调度需要从同一分块位置继续。
    """

    uid: int
    input_ids: torch.Tensor
    sampling_params: SamplingParams
    chunked_req: ChunkedReq | None = None

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def output_len(self) -> int:
        # 预估要生成的 token 数
        return self.sampling_params.max_tokens


@dataclass
class ScheduleResult:
    """一次调度结果：选中的请求及其输出位置。"""

    reqs: List[PendingReq]
    output_indices: List[torch.Tensor]
