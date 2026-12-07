"""后端消息类型：tokenizer / 前端 -> 调度器。

所有消息都可序列化为 JSON 友好的 dict，通过 ZMQ 传输。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseBackendMsg:
    """所有后端消息的基类，提供序列化入口。"""

    def encoder(self) -> Dict:
        return serialize_type(self)

    @staticmethod
    def decoder(json: Dict) -> BaseBackendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    """批量消息，减少 ZMQ 往返。"""

    data: List[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    """通知调度器退出。"""

    pass


@dataclass
class UserMsg(BaseBackendMsg):
    """一条新的用户请求。"""

    uid: int
    input_ids: torch.Tensor  # CPU 一维 int32 张量
    sampling_params: SamplingParams


@dataclass
class AbortBackendMsg(BaseBackendMsg):
    """中断指定请求。"""

    uid: int
