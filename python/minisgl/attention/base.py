"""注意力后端的抽象接口。

后端负责三件事：

1. 把当前 batch 的请求信息转换成 kernel 需要的元数据（prepare_metadata）；
2. 执行 attention 计算（forward）；
3. 支持 CUDA Graph 的捕获与重放（init_capture_graph / prepare_for_capture / prepare_for_replay）。

HybridBackend 允许 prefill 与 decode 使用不同后端。
"""

from __future__ import annotations  # 启用延迟注解求值，允许在注解中引用尚未定义的类型

from abc import ABC, abstractmethod  # 抽象基类与抽象方法装饰器，用于定义后端接口
from dataclasses import dataclass  # dataclass 装饰器，简化元数据类的字段声明
from typing import TYPE_CHECKING, List  # TYPE_CHECKING 常量与 List 类型注解

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环导入与开销
    import torch  # torch 类型，仅用于注解
    from minisgl.core import Batch  # Batch 类型，仅用于注解


@dataclass  # 自动生成 __init__ 等样板方法
class BaseAttnMetadata(ABC):  # 每个 batch 的注意力元数据基类
    """每个 batch 的注意力元数据基类。

    get_last_indices 用于 prefill 阶段取每个请求最后一个 token 的位置，
    以便只为这些位置计算 LM head。
    """

    @abstractmethod  # 子类必须实现的抽象方法
    def get_last_indices(self, bs: int) -> torch.Tensor: ...  # 返回各请求最后一个 query token 的下标，形状 [bs]


class BaseAttnBackend(ABC):  # 注意力后端接口，屏蔽不同 kernel 的差异
    """注意力后端接口。

    forward 约定：
        q:   [num_tokens, num_qo_heads, head_dim]
        k/v: [num_tokens, num_kv_heads, head_dim]
        返回: [num_tokens, num_qo_heads, head_dim]
    """

    @abstractmethod  # 抽象方法：执行 attention 计算
    def forward(  # 抽象方法：对当前 batch 执行 attention
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch  # q [num_tokens, num_qo_heads, head_dim]；k/v [num_tokens, num_kv_heads, head_dim]；layer_id 为当前层号；batch 提供位置/掩码元数据
    ) -> torch.Tensor: ...  # 返回注意力输出，形状同 q


    @abstractmethod  # 抽象方法：为当前 batch 生成 kernel 元数据
    def prepare_metadata(self, batch: Batch) -> None:  # 抽象方法：根据 batch 生成 kernel 元数据
        """按 batch 内各请求的长度信息生成 kernel 元数据。"""  # 结果通常挂到 batch 上供 forward 使用

    @abstractmethod  # 抽象方法：预分配 CUDA Graph 捕获所需的 buffer
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:  # 抽象方法：为给定 batch size 预分配捕获 buffer
        """为给定的 batch size 列表预分配 CUDA Graph 捕获所需的 buffer。"""  # 每个 bs 参数组合一份，重放时按实际 bs 选择

    @abstractmethod  # 抽象方法：捕获前绑定元数据到 capture buffer
    def prepare_for_capture(self, batch: Batch) -> None:  # 抽象方法：捕获前把 batch 元数据绑定到捕获缓冲区
        """捕获前把 batch 元数据绑定到 capture buffer。"""  # 捕获到的 graph 会记住这批 buffer 的地址

    @abstractmethod  # 抽象方法：重放前把真实元数据拷入 capture buffer
    def prepare_for_replay(self, batch: Batch) -> None:  # 抽象方法：重放前把真实 batch 元数据拷入捕获缓冲区
        """重放前把实际元数据拷贝进 capture buffer。"""  # 保证重放时 kernel 读到的是当前真实请求信息


class HybridBackend(BaseAttnBackend):  # 组合后端：prefill 与 decode 可分别选不同实现
    """Prefill 与 decode 使用不同后端的组合后端。

    例如 prefill 用 FlashAttention、decode 用 FlashInfer / TRT-LLM。
    CUDA Graph 相关方法只转发给 decode 后端（只有 decode 需要捕获）。
    """

    def __init__(  # 构造组合后端，保存两个子后端
        self,  # 组合后端实例
        prefill_backend: BaseAttnBackend,  # prefill 阶段使用的后端
        decode_backend: BaseAttnBackend,  # decode 阶段使用的后端
    ) -> None:  # 构造完成，无返回值
        self.prefill_backend = prefill_backend  # 记录 prefill 后端
        self.decode_backend = decode_backend  # 记录 decode 后端

    def forward(  # 按当前 batch 所处阶段转发到对应后端
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch  # q/k/v 为本层输入张量；layer_id 为层号；batch 决定走 prefill 还是 decode 后端
    ) -> torch.Tensor:  # 返回对应后端的注意力输出，形状同 q
        # 按 batch 阶段选择后端
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend  # prefill 走 prefill 后端，否则走 decode 后端
        return backend.forward(q, k, v, layer_id, batch)  # 转发计算，返回注意力输出

    def prepare_metadata(self, batch: Batch) -> None:  # 把元数据准备工作委托给对应阶段的后端
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend  # 根据阶段选择后端
        return backend.prepare_metadata(batch)  # 委托生成元数据

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:  # 只给 decode 后端初始化 graph buffer
        # 只有 decode 阶段使用 CUDA Graph
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)  # 转发给 decode 后端预分配 buffer

    def prepare_for_capture(self, batch: Batch) -> None:  # 捕获前处理，委托给 decode 后端
        self.decode_backend.prepare_for_capture(batch)  # decode 后端负责绑定 capture buffer

    def prepare_for_replay(self, batch: Batch) -> None:  # 重放前处理，委托给 decode 后端
        self.decode_backend.prepare_for_replay(batch)  # decode 后端负责拷贝真实元数据
