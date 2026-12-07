"""调度器配置：在 EngineConfig 基础上增加调度相关参数与 ZMQ 地址。

SchedulerConfig 是 frozen dataclass，实例化后不可变，可安全在进程间传递；
ZMQ 地址由固定前缀 + 进程号后缀拼成，保证同机多实例互不抢占。
"""

from __future__ import annotations  # 启用延迟注解求值，允许在注解中使用前置定义的类型

from dataclasses import dataclass, field  # dataclass 定义配置；field 用于默认工厂

from minisgl.engine import EngineConfig  # 引擎配置基类，继承其模型/并行/显存等字段


def _get_pid_suffix() -> str:  # 生成随进程变化的 IPC 地址后缀
    """用进程号区分同一台机器上的多个 MiniSGL 实例的 IPC 地址。"""  # 返回形如 .pid=<pid> 的后缀字符串
    import os  # 延迟导入 os，仅在生成后缀时使用

    return f".pid={os.getpid()}"  # 形如 .pid=12345 的后缀


@dataclass(frozen=True)  # frozen=True 使配置实例不可变，可安全共享
class SchedulerConfig(EngineConfig):  # 调度器专用配置，继承引擎配置
    # prefill 阶段单次 forward 的 token 预算
    max_extend_tokens: int = 8192  # 每轮 prefill 最多处理的 token 数
    # 前缀缓存类型："radix" 或 "naive"
    cache_type: str = "radix"  # 前缀缓存实现选择，radix 为树结构、naive 为简单映射
    # 离线模式：不启动 ZMQ，直接由 Python 调用
    offline_mode: bool = False  # True 时跳过 ZMQ，改用子类实现的离线收发

    # 网络配置：后缀保证多实例互不冲突
    _unique_suffix: str = field(default_factory=_get_pid_suffix)  # 进程号后缀，构造时自动生成

    @property  # 只读属性：前端到后端的地址
    def zmq_backend_addr(self) -> str:  # 前端到后端的消息地址
        # 前端 -> 后端（tokenizer -> scheduler）的消息队列
        return "ipc:///tmp/minisgl_0" + self._unique_suffix  # tokenizer 推送请求到调度器

    @property  # 只读属性：后端到前端的地址
    def zmq_detokenizer_addr(self) -> str:  # 后端到前端的消息地址
        # scheduler -> detokenizer 的消息队列
        return "ipc:///tmp/minisgl_1" + self._unique_suffix  # 调度器回传生成结果

    @property  # 只读属性：TP rank 间广播地址
    def zmq_scheduler_broadcast_addr(self) -> str:  # 各 TP rank 之间的广播地址
        # 主 rank -> 其它 TP rank 的广播队列
        return "ipc:///tmp/minisgl_2" + self._unique_suffix  # 主 rank 广播 batch 消息

    @property  # 只读属性：单次 forward 的 token 上限
    def max_forward_len(self) -> int:  # 单次 forward 的 token 上限
        # 调度器视角下，一次 forward 最多处理 max_extend_tokens
        return self.max_extend_tokens  # 与 prefill 预算保持一致

    @property  # 只读属性：detokenizer 链路方向
    def backend_create_detokenizer_link(self) -> bool:  # 是否由后端主动创建 detokenizer 链路
        return True  # 后端作为发送端，负责创建该链路
