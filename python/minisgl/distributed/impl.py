"""分布式通信的插件式实现。

默认使用 torch.distributed 完成 all-reduce / all-gather；启用 PyNCCL 后会向
插件列表追加一个实现并优先使用 ``plugins[-1]``，以获得更低的通信延迟。
对外统一通过 ``DistributedCommunicator`` 调用，屏蔽底层用哪种后端。
"""

from __future__ import annotations  # 启用延迟注解，允许在注解中引用尚未定义的类型

from abc import ABC, abstractmethod  # 抽象基类与抽象方法装饰器，用于定义通信原语接口
from dataclasses import dataclass  # 数据类装饰器，简化只带字段的实现类定义
from typing import TYPE_CHECKING, List  # 仅类型检查常量与列表类型注解

import torch  # PyTorch 张量类型与底层运算
import torch.distributed as dist  # torch 分布式通信原语（all_reduce / all_gather 等）

if TYPE_CHECKING:  # 仅在类型检查阶段导入，避免运行时循环依赖与额外开销
    from minisgl.distributed import DistributedInfo  # TP 进程信息，用于推导 world size
    from minisgl.kernel import PyNCCLCommunicator  # PyNCCL 通信器类型，仅用于注解


@dataclass  # 以数据类形式定义，便于后续作为插件对象存放
class DistributedImpl(ABC):  # 通信原语的抽象接口，规定所有实现需提供的方法
    """通信原语的抽象接口：各 rank 之间交换张量所需的最小操作集合。"""  # 只规定 all_reduce/all_gather 两个能力，具体后端自由实现

    @abstractmethod  # 抽象方法，子类必须实现
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...  # 对输入张量在所有 rank 间做归约，返回同形状结果

    @abstractmethod  # 抽象方法，子类必须实现
    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...  # 收集所有 rank 的张量并沿首维拼接后返回


@dataclass  # 数据类：无额外字段，仅承载方法
class TorchDistributedImpl(DistributedImpl):  # 基于 torch.distributed 的默认实现，作为兜底后端
    """基于 torch.distributed 的默认实现，依赖已初始化的进程组。"""  # 无字段，方法直接调用 torch.distributed 集合通信

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:  # 对所有 rank 的 x 求和，单卡时原样返回
        """对所有 rank 求和；单卡时直接返回。

        参数：x 为待归约张量，形状任意。
        返回：与 x 同形状、同 dtype 的归约结果（就地修改后返回同一对象）。
        """
        tp_size = dist.get_world_size()  # 读取进程组大小，即 TP 并行度
        if tp_size == 1:  # 单卡无需通信
            return x  # 直接返回原张量，省去一次集合通信
        dist.all_reduce(x, op=dist.ReduceOp.SUM)  # 就地执行跨 rank 求和
        return x  # 返回被就地修改后的张量

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:  # 沿第 0 维拼接各 rank 的张量
        """沿第 0 维拼接各 rank 的张量。

        参数：x 形状为 [n, ...]。
        返回：形状 [n * tp_size, ...]，各 rank 数据按 rank 顺序沿首维堆叠。
        """
        tp_size = dist.get_world_size()  # 读取进程组大小，用于计算拼接后的首维
        if tp_size == 1:  # 单卡时无需收集
            return x  # 直接返回原张量
        shape = list(x.shape)  # 复制原形状，准备修改首维
        shape[0] = shape[0] * tp_size  # 首维放大 tp_size 倍以容纳所有 rank 的数据
        out = torch.empty(shape, dtype=x.dtype, device=x.device)  # 预分配输出缓冲，避免额外拷贝
        dist.all_gather_into_tensor(out, x)  # 将各 rank 的 x 写入 out 的对应分段
        return out  # 返回拼接完成的张量

@dataclass  # 数据类：只有一个通信器字段
class PyNCCLDistributedImpl(DistributedImpl):  # 基于自定义 PyNCCL 通信器的实现，延迟更低
    """基于自定义 PyNCCL 通信器的实现，通常比 torch 实现延迟更低。"""  # 持有已初始化好的 PyNCCL comm 对象

    comm: PyNCCLCommunicator  # 底层 PyNCCL 通信器实例，负责实际数据传输

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:  # 调用 PyNCCL 做求和归约
        self.comm.all_reduce(x, "sum")  # 就地按 sum 归约，结果写回 x
        return x  # 返回归约后的张量

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:  # 调用 PyNCCL 收集并拼接各 rank 张量
        # 用 TP size 推导拼接后的首维长度
        from .info import get_tp_info  # 延迟导入，避免模块级循环依赖

        world_size = get_tp_info().size  # 读取当前 TP 组的进程数
        output_shape = list(x.shape)  # 复制原形状，准备修改首维
        output_shape[0] *= world_size  # 首维放大 world_size 倍
        result = x.new_empty(output_shape)  # 用相同 dtype/device 预分配输出缓冲
        self.comm.all_gather(result, x)  # 将各 rank 数据收集进 result 的分段
        return result  # 返回拼接完成的张量


class DistributedCommunicator:  # 对外统一入口，自动选择最后注册（优先级最高）的插件
    """对外统一入口：始终使用最后注册的插件，以便 PyNCCL 覆盖默认实现。"""  # 类属性 plugins 充当全局注册表

    plugins: List[DistributedImpl] = [TorchDistributedImpl()]  # 插件列表，默认只含 torch 实现

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:  # 转发到当前最高优先级插件的归约
        return self.plugins[-1].all_reduce(x)  # 取列表末尾插件执行 all-reduce

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:  # 转发到当前最高优先级插件的收集
        return self.plugins[-1].all_gather(x)  # 取列表末尾插件执行 all-gather


def enable_pynccl_distributed(  # 初始化 PyNCCL 并把对应实现追加为最高优先级插件
    tp_info: DistributedInfo, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int  # TP 信息、CPU 进程组、缓冲区字节上限
) -> None:  # 无返回值，仅通过副作用注册插件
    """启用 PyNCCL 通信（单卡无需启用）。

    参数：
        tp_info：当前进程的 rank / size 信息。
        tp_cpu_group：用于 bootstrap 的 CPU 进程组。
        max_bytes：单次通信允许的最大字节数，决定缓冲区大小。
    返回：None；副作用是向插件列表追加 PyNCCL 实现。
    """
    if tp_info.size == 1:  # 单卡没有跨卡通信需求
        return  # 直接返回，保持 torch 兜底实现即可
    from minisgl.kernel import init_pynccl  # 延迟导入，避免未编译 PyNCCL 时导入失败

    comm = init_pynccl(  # 在给定进程组上初始化 PyNCCL 通信器
        tp_rank=tp_info.rank,  # 当前进程在 TP 组中的 rank
        tp_size=tp_info.size,  # TP 组总进程数
        tp_cpu_group=tp_cpu_group,  # 用于初始握手的 CPU 进程组
        max_size_bytes=max_bytes,  # 通信缓冲区上限
    )

    # 追加到列表末尾，使其优先于 torch 实现
    DistributedCommunicator.plugins.append(PyNCCLDistributedImpl(comm))  # 注册 PyNCCL 实现为当前首选插件


def destroy_distributed() -> None:  # 进程退出时清理，避免残留插件持有资源
    """清空所有通信插件，通常在进程退出或重新初始化前调用。"""  # 置空后下次访问会回退到默认 torch 实现
    DistributedCommunicator.plugins = []  # 置空插件列表，释放对通信器的引用
