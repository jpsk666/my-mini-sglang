"""调度器配置：在 EngineConfig 基础上增加调度相关参数与 ZMQ 地址。"""

from __future__ import annotations

from dataclasses import dataclass, field

from minisgl.engine import EngineConfig


def _get_pid_suffix() -> str:
    """用进程号区分同一台机器上的多个 MiniSGL 实例的 IPC 地址。"""
    import os

    return f".pid={os.getpid()}"


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    # prefill 阶段单次 forward 的 token 预算
    max_extend_tokens: int = 8192
    # 前缀缓存类型："radix" 或 "naive"
    cache_type: str = "radix"
    # 离线模式：不启动 ZMQ，直接由 Python 调用
    offline_mode: bool = False

    # 网络配置：后缀保证多实例互不冲突
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        # 前端 -> 后端（tokenizer -> scheduler）的消息队列
        return "ipc:///tmp/minisgl_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        # scheduler -> detokenizer 的消息队列
        return "ipc:///tmp/minisgl_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        # 主 rank -> 其它 TP rank 的广播队列
        return "ipc:///tmp/minisgl_2" + self._unique_suffix

    @property
    def max_forward_len(self) -> int:
        # 调度器视角下，一次 forward 最多处理 max_extend_tokens
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return True
