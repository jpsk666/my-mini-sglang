"""Engine 运行配置。

包含模型路径、TP 信息、显存策略、后端选择等；部分字段在
Engine 初始化时会根据硬件自动调整（见 engine._adjust_config）。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, List

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    # 单次 forward 最多同时处理的请求数
    max_running_req: int = 256
    # "auto" 会按 GPU 架构自动选择
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    # 需要捕获 CUDA Graph 的 batch size 列表；None 表示自动推导
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    # KV cache 的页大小（1 表示不分页）
    page_size: int = 1
    # KV cache 可使用的空闲显存比例
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    # 覆盖模型配置中的最大序列长度
    max_seq_len_override: int | None = None
    # 非 None 时直接指定页数，跳过自动计算
    num_page_override: int | None = None  # 非 None 时覆盖页数

    @cached_property
    def hf_config(self):
        """HF 原始 config（只读取一次）。"""
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        """归一化后的 MiniSGL 模型配置。"""
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        """模型支持的最大序列长度（可被参数覆盖）。"""
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        # Engine 层一次 forward 的长度上界
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        # TP 进程组 rendezvous 地址（本机多卡场景）
        return "tcp://127.0.0.1:2333"
