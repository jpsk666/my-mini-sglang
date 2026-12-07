"""基础算子（OP）抽象。

MiniSGL 不继承 torch.nn.Module，而是用普通 Python 对象表示计算图节点，
通过扫描实例属性（__dict__）递归收集/加载权重。本文件定义三类基类：

- BaseOP      : 带参数算子，自动递归处理 state_dict；
- StateLessOP : 无参数算子（只做计算，不持有可训练权重）；
- OPList      : 有序容器，用下标作为参数名前缀。

约定：实例属性中以下划线 ``_`` 开头的视为内部状态，不参与 state_dict。
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Generic, List, TypeAlias, TypeVar

import torch

# 统一权重字典类型：完整参数名 -> 张量
_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]


def _concat_prefix(prefix: str, name: str) -> str:
    """拼接参数名前缀。

    示例：
        _concat_prefix("layers.0", "q_proj") -> "layers.0.q_proj"
        _concat_prefix("", "weight")         -> "weight"
    """
    return f"{prefix}.{name}" if prefix else name


class BaseOP:
    """带参数算子的基类。

    子类把权重直接保存为实例属性（如 ``self.weight``），
    ``state_dict()`` / ``load_state_dict()`` 会递归扫描这些属性。
    """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """纯函数式前向；子类必须实现。"""
        ...

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        """递归收集本算子及其所有子算子的权重。

        返回示例（模型有多层时）：
            {
                "embed.weight":           Tensor[151936, 4096],
                "layers.0.qkv.weight":    Tensor[6144, 4096],
                "layers.0.o_proj.weight": Tensor[4096, 4096],
            }
        """
        # 允许传入外部字典，便于多个算子写入同一个结果对象
        result = result if result is not None else {}

        # 遍历实例属性：张量即权重；BaseOP 即子算子递归处理；_ 开头跳过
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                result[_concat_prefix(prefix, name)] = param
            elif isinstance(param, BaseOP):
                param.state_dict(prefix=_concat_prefix(prefix, name), result=result)

        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        """按完整参数名从字典加载权重，加载过的 key 会被弹出。

        约定：递归调用时 ``_internal=True``，由最外层统一检查是否残留多余 key。
        """
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                # 取出同名张量，并确认形状和 dtype 与模型定义完全一致
                item = state_dict.pop(_concat_prefix(prefix, name))
                assert isinstance(item, torch.Tensor)
                assert param.shape == item.shape and param.dtype == item.dtype
                setattr(self, name, item)
            elif isinstance(param, BaseOP):
                # 子算子递归加载；不在这里做多余 key 检查
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )

        # 最外层加载完成后仍有剩余 key，说明权重文件与模型结构不匹配
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


class StateLessOP(BaseOP):
    """无参数算子基类：没有可加载的权重。

    典型场景：AttentionLayer 只组合子模块、并在外部 buffer 上做计算，
    自身不持有权重；state_dict 恒为空，加载时只检查是否有多余 key。
    """

    def __init__(self):
        super().__init__()

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        # 无参算子不接受任何权重；出现多余 key 视为模型结构不匹配
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        # 无参算子始终返回空字典（或调用方传入的字典）
        return result if result is not None else {}


T = TypeVar("T", bound=BaseOP)


class OPList(BaseOP, Generic[T]):
    """有序算子容器，参数名用下标作为前缀。

    示例：三层 MLP 的参数名形如 "0.weight"、"1.weight"、"2.weight"。
    """

    def __init__(self, ops: List[T]):
        super().__init__()
        self.op_list = ops

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}
        # 每个子算子用其下标作为参数名前缀
        for i, op in enumerate(self.op_list):
            op.state_dict(prefix=_concat_prefix(prefix, str(i)), result=result)
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        # 按相同下标前缀递归加载
        for i, op in enumerate(self.op_list):
            op.load_state_dict(state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True)

        # 最外层检查是否有未被消费的多余参数
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
