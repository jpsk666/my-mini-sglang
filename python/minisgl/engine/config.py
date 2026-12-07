"""Engine 运行配置模块。

集中定义 EngineConfig，包含模型路径、TP 信息、显存策略、后端选择等字段；
部分字段会在 Engine 初始化时根据硬件自动调整（见 engine._adjust_config）。
"""

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的类型

from dataclasses import dataclass  # 数据类装饰器，自动生成构造与比较方法
from functools import cached_property  # 缓存属性装饰器，首次计算后缓存结果
from typing import TYPE_CHECKING, List  # 仅类型检查常量与列表类型注解，避免运行时导入

import torch  # PyTorch 主库，这里用于 torch.dtype 类型
from minisgl.distributed import DistributedInfo  # 分布式信息类，记录 rank 与 world_size
from minisgl.utils import cached_load_hf_config  # 带缓存的 HF config 加载工具

if TYPE_CHECKING:  # 仅在类型检查阶段导入，避免运行时循环依赖
    from minisgl.models import ModelConfig  # 模型配置类型，仅用于类型注解


@dataclass(frozen=True)  # 冻结数据类：字段不可变，配置创建后只能读
class EngineConfig:  # Engine 的完整运行配置
    model_path: str  # 模型权重目录或 HF 模型名
    tp_info: DistributedInfo  # 张量并行信息（rank 与 world_size）
    dtype: torch.dtype  # 计算与权重使用的数据类型
    # 单次 forward 最多同时处理的请求数
    max_running_req: int = 256  # 同时运行请求数上限，决定 batch 与 page table 行数
    # "auto" 会按 GPU 架构自动选择
    attention_backend: str = "auto"  # attention 后端名称，auto 表示运行时自动挑选
    moe_backend: str = "auto"  # MoE 后端名称，auto 表示运行时自动挑选
    # 需要捕获 CUDA Graph 的 batch size 列表；None 表示自动推导
    cuda_graph_bs: List[int] | None = None  # 显式指定要捕获的 batch size 列表
    cuda_graph_max_bs: int | None = None  # CUDA Graph 捕获的最大 batch size 上限
    # KV cache 的页大小（1 表示不分页）
    page_size: int = 1  # 每页容纳的 token 数，1 表示逐 token 分页
    # KV cache 可使用的空闲显存比例
    memory_ratio: float = 0.9  # 可用于 KV cache 的显存占空闲显存的比例
    distributed_timeout: float = 60.0  # 进程组 rendezvous 的超时时间（秒）
    use_dummy_weight: bool = False  # 是否用随机 dummy 权重替代真实权重（调试用）
    use_pynccl: bool = True  # 是否启用自定义 pynccl 通信器
    # 覆盖模型配置中的最大序列长度
    max_seq_len_override: int | None = None  # 非 None 时强制覆盖模型最大序列长度
    # 非 None 时直接指定页数，跳过自动计算
    num_page_override: int | None = None  # 非 None 时覆盖页数

    @cached_property  # 首次访问时加载并缓存，避免重复读盘
    def hf_config(self):  # 返回 HF 原始 config 对象
        """HF 原始 config（只读取一次）。

        返回：HuggingFace 的 PretrainedConfig 实例，包含模型结构超参。
        """
        return cached_load_hf_config(self.model_path)  # 从模型路径加载并缓存 HF config

    @cached_property  # 归一化结果只计算一次
    def model_config(self) -> ModelConfig:  # 把 HF config 转成 MiniSGL 内部模型配置
        """归一化后的 MiniSGL 模型配置。

        返回：ModelConfig，含层数、hidden_size、rotary_config 等字段。
        """
        from minisgl.models import ModelConfig  # 延迟导入，避免模块级循环依赖

        return ModelConfig.from_hf(self.hf_config)  # 由 HF config 构造内部模型配置

    @property  # 只读派生属性，不额外缓存
    def max_seq_len(self) -> int:  # 模型支持的最大序列长度
        """模型支持的最大序列长度（可被参数覆盖）。

        返回：int，取自 rotary_config.max_position 或被 max_seq_len_override 覆盖。
        """
        if self.max_seq_len_override is not None:  # 优先使用显式覆盖值
            return self.max_seq_len_override  # 返回覆盖后的长度
        return self.model_config.rotary_config.max_position  # 否则取旋转位置编码的上限

    @property  # 只读派生属性
    def max_forward_len(self) -> int:  # Engine 层单次 forward 的长度上界
        # Engine 层一次 forward 的长度上界
        return self.max_seq_len  # 当前实现与最大序列长度保持一致

    @property  # 只读派生属性
    def distributed_addr(self) -> str:  # 进程组 rendezvous 地址
        # TP 进程组 rendezvous 地址（本机多卡场景）
        return "tcp://127.0.0.1:2333"  # 固定本机回环地址与端口
