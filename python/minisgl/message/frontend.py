"""前端消息类型：tokenizer -> 前端（HTTP 层）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .utils import deserialize_type, serialize_type


@dataclass
class BaseFrontendMsg:
    """所有前端消息的基类。"""

    @staticmethod
    def encoder(msg: BaseFrontendMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseFrontendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchFrontendMsg(BaseFrontendMsg):
    """批量回复。"""

    data: List[BaseFrontendMsg]


@dataclass
class UserReply(BaseFrontendMsg):
    """流式回复的一段增量文本。"""

    uid: int
    incremental_output: str
    finished: bool
