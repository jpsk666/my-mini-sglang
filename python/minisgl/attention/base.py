"""注意力后端的抽象接口。

后端负责三件事：

1. 把当前 batch 的请求信息转换成 kernel 需要的元数据（prepare_metadata）；
2. 执行 attention 计算（forward）；
3. 支持 CUDA Graph 的捕获与重放（init_capture_graph / prepare_for_capture / prepare_for_replay）。

HybridBackend 允许 prefill 与 decode 使用不同后端。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch
    from minisgl.core import Batch


@dataclass
class BaseAttnMetadata(ABC):
    """每个 batch 的注意力元数据基类。

    get_last_indices 用于 prefill 阶段取每个请求最后一个 token 的位置，
    以便只为这些位置计算 LM head。
    """

    @abstractmethod
    def get_last_indices(self, bs: int) -> torch.Tensor: ...


class BaseAttnBackend(ABC):
    """注意力后端接口。

    forward 约定：
        q:   [num_tokens, num_qo_heads, head_dim]
        k/v: [num_tokens, num_kv_heads, head_dim]
        返回: [num_tokens, num_qo_heads, head_dim]
    """

    @abstractmethod
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor: ...

    @abstractmethod
    def prepare_metadata(self, batch: Batch) -> None:
        """按 batch 内各请求的长度信息生成 kernel 元数据。"""

    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        """为给定的 batch size 列表预分配 CUDA Graph 捕获所需的 buffer。"""

    @abstractmethod
    def prepare_for_capture(self, batch: Batch) -> None:
        """捕获前把 batch 元数据绑定到 capture buffer。"""

    @abstractmethod
    def prepare_for_replay(self, batch: Batch) -> None:
        """重放前把实际元数据拷贝进 capture buffer。"""


class HybridBackend(BaseAttnBackend):
    """Prefill 与 decode 使用不同后端的组合后端。

    例如 prefill 用 FlashAttention、decode 用 FlashInfer / TRT-LLM。
    CUDA Graph 相关方法只转发给 decode 后端（只有 decode 需要捕获）。
    """

    def __init__(
        self,
        prefill_backend: BaseAttnBackend,
        decode_backend: BaseAttnBackend,
    ) -> None:
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        # 按 batch 阶段选择后端
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch)

    def prepare_metadata(self, batch: Batch) -> None:
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.prepare_metadata(batch)

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        # 只有 decode 阶段使用 CUDA Graph
        self.decode_backend.init_capture_graph(max_seq_len, bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.decode_backend.prepare_for_capture(batch)

    def prepare_for_replay(self, batch: Batch) -> None:
        self.decode_backend.prepare_for_replay(batch)
