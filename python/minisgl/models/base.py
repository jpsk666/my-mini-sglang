"""模型基类：所有因果语言模型都实现无参 forward()。

输入从全局 Context 的当前 batch 中读取，而不是通过参数传入，
这样可以与调度器 / 注意力后端共享同一份 batch 元数据。
"""

from __future__ import annotations  # 启用延迟注解求值，类型注解可引用尚未定义的类型

from abc import ABC, abstractmethod  # ABC 提供抽象基类，abstractmethod 标记必须实现的接口
from typing import TYPE_CHECKING  # 仅用于类型检查的常量，避免运行时导入 torch

from minisgl.layers import BaseOP  # 所有算子层的基类，提供参数注册与设备管理能力

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时加载 torch
    import torch  # torch 仅用于 forward 返回值的类型注解


class BaseLLMModel(ABC, BaseOP):  # 因果语言模型的抽象接口，同时复用 BaseOP 的层能力
    """因果语言模型接口。

    forward() 返回 logits: [num_active_tokens, vocab_size]。
    num_active_tokens 在 prefill 时是各请求最后位置数之和，decode 时等于 batch 大小。
    """

    @abstractmethod  # 子类必须实现 forward，缺失则无法实例化
    def forward(self) -> torch.Tensor: ...  # 无参接口：从全局 Context 读取输入，返回未归一化的词表 logits
