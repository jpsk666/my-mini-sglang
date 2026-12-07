"""TP 进程信息（rank / world size）的进程级单例。

每个进程在启动时通过 ``set_tp_info`` 设置一次，之后全局通过
``get_tp_info`` 读取；这样调度器、通信器等模块无需层层传参即可获知
自己所属的 TP 组位置。
"""

from __future__ import annotations  # 启用延迟注解，允许使用较新的联合类型写法

from dataclasses import dataclass  # 数据类装饰器，自动生成初始化与比较逻辑


@dataclass(frozen=True)  # 冻结数据类：实例创建后不可修改，可安全共享
class DistributedInfo:  # 不建议从这里直接导出
    """当前进程在 TP 组中的位置（rank 与 size）。

    示例：4 卡张量并行时，各进程分别为 DistributedInfo(0, 4) ~ DistributedInfo(3, 4)。
    """

    rank: int  # 当前进程在 TP 组内的编号，取值 [0, size)
    size: int  # TP 组的总进程数，即张量并行度

    def __post_init__(self):  # 构造后校验 rank 的合法范围
        assert 0 <= self.rank < self.size  # rank 必须落在 [0, size) 之内

    def is_primary(self) -> bool:  # 判断当前进程是否为主 rank
        """rank 0 负责对外通信和日志输出。"""  # 主 rank 的唯一标识，供日志与通信分支判断
        return self.rank == 0  # 只有 rank 0 返回 True，用于避免重复输出


_TP_INFO: DistributedInfo | None = None  # 进程级单例，未初始化时为 None


def set_tp_info(rank: int, size: int) -> None:  # 初始化全局 TP 信息
    """设置全局 TP 信息（只能设置一次），重复设置会报错。"""  # 进程启动时调用一次，保证单例语义
    global _TP_INFO  # 声明修改模块级单例
    if _TP_INFO is not None:  # 已初始化时禁止重复设置，防止状态被意外覆盖
        raise RuntimeError("TP info has been set")  # 重复初始化属于使用错误
    _TP_INFO = DistributedInfo(rank, size)  # 用给定 rank/size 创建并保存单例


def get_tp_info() -> DistributedInfo:  # 读取全局 TP 信息
    """读取全局 TP 信息，未设置时报错。"""  # 返回 DistributedInfo(rank, size)
    if _TP_INFO is None:  # 尚未初始化时访问属于使用错误
        raise RuntimeError("TP info has not been set")  # 明确报错，避免拿到 None
    return _TP_INFO  # 返回已初始化的单例


def try_get_tp_info() -> DistributedInfo | None:  # 宽松读取：未设置时返回 None
    """读取全局 TP 信息，未设置时返回 None（调用方自行判断）。"""  # 可能为 None，无需 try
    return _TP_INFO  # 直接返回当前值，可能为 None


__all__ = ["DistributedInfo", "set_tp_info", "get_tp_info", "try_get_tp_info"]  # 对外公开的符号列表
