"""基础算子（OP）抽象。

MiniSGL 不继承 torch.nn.Module，而是用普通 Python 对象表示计算图节点，
通过扫描实例属性（__dict__）递归收集/加载权重。本文件定义三类基类：

- BaseOP      : 带参数算子，自动递归处理 state_dict；
- StateLessOP : 无参数算子（只做计算，不持有可训练权重）；
- OPList      : 有序容器，用下标作为参数名前缀。

约定：实例属性中以下划线 ``_`` 开头的视为内部状态，不参与 state_dict。

设计目的：摆脱 nn.Module 的模块注册机制，让权重收集逻辑显式可读，
也便于推理引擎对参数做自定义切分与加载。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用未定义类型

from abc import abstractmethod  # 抽象方法装饰器，强制子类实现 forward
from typing import Any, Dict, Generic, List, TypeAlias, TypeVar  # 类型工具：任意类型、字典、泛型等

import torch  # PyTorch，用于识别与保存张量权重

# 统一权重字典类型：完整参数名 -> 张量
_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]  # 状态字典别名，键为 "a.b.weight" 形式


def _concat_prefix(prefix: str, name: str) -> str:  # 拼接参数名前缀
    """拼接参数名前缀。

    示例：
        _concat_prefix("layers.0", "q_proj") -> "layers.0.q_proj"
        _concat_prefix("", "weight")         -> "weight"
    """
    return f"{prefix}.{name}" if prefix else name  # 前缀非空时用点连接，否则直接用名字


class BaseOP:  # 带参数算子基类
    """带参数算子的基类。

    子类把权重直接保存为实例属性（如 ``self.weight``），
    ``state_dict()`` / ``load_state_dict()`` 会递归扫描这些属性。
    """

    @abstractmethod  # 标记为抽象方法，子类必须实现
    def forward(self, *args: Any, **kwargs: Any) -> Any:  # 纯函数式前向，输入输出由子类定义
        """纯函数式前向；子类必须实现。"""  # 输入输出完全由子类决定
        ...  # 抽象方法体，占位

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:  # 递归导出全部权重
        """递归收集本算子及其所有子算子的权重。

        返回示例（模型有多层时）：
            {
                "embed.weight":           Tensor[151936, 4096],
                "layers.0.qkv.weight":    Tensor[6144, 4096],
                "layers.0.o_proj.weight": Tensor[4096, 4096],
            }
        """
        # 允许传入外部字典，便于多个算子写入同一个结果对象
        result = result if result is not None else {}  # 未传结果字典时新建

        # 遍历实例属性：张量即权重；BaseOP 即子算子递归处理；_ 开头跳过
        for name, param in self.__dict__.items():  # 扫描当前实例的所有属性
            if name.startswith("_"):  # 下划线开头为内部状态，跳过
                continue  # 不纳入 state_dict
            if isinstance(param, torch.Tensor):  # 张量属性即本层权重
                result[_concat_prefix(prefix, name)] = param  # 以完整名称写入结果
            elif isinstance(param, BaseOP):  # 子算子则递归收集
                param.state_dict(prefix=_concat_prefix(prefix, name), result=result)  # 用子前缀递归导出

        return result  # 返回汇总后的权重字典

    def load_state_dict(  # 按完整参数名加载权重并校验形状
        self,  # 当前算子实例
        state_dict: _STATE_DICT,  # 完整参数名到张量的映射
        *,  # 以下为仅关键字参数
        prefix: str = "",  # 当前算子的参数名前缀
        _internal: bool = False,  # 是否由递归调用进入（内部标志）
    ) -> None:  # 按名字加载权重并校验形状
        """按完整参数名从字典加载权重，加载过的 key 会被弹出。

        约定：递归调用时 ``_internal=True``，由最外层统一检查是否残留多余 key。
        """
        for name, param in self.__dict__.items():  # 遍历实例属性，找到权重槽位
            if name.startswith("_"):  # 内部状态不参与加载
                continue  # 跳过
            if isinstance(param, torch.Tensor):  # 权重属性则从字典取出替换
                # 取出同名张量，并确认形状和 dtype 与模型定义完全一致
                item = state_dict.pop(_concat_prefix(prefix, name))  # 弹出并消费对应 key
                assert isinstance(item, torch.Tensor)  # 确保取到的是张量
                assert param.shape == item.shape and param.dtype == item.dtype  # 校验形状与 dtype 匹配
                setattr(self, name, item)  # 用加载到的张量替换原占位
            elif isinstance(param, BaseOP):  # 子算子递归加载
                # 子算子递归加载；不在这里做多余 key 检查
                param.load_state_dict(  # 递归加载子算子的同名权重
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True  # 传入子前缀并标记内部调用
                )

        # 最外层加载完成后仍有剩余 key，说明权重文件与模型结构不匹配
        if not _internal and state_dict:  # 仅最外层检查残留
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")  # 报错并列出多余 key


class StateLessOP(BaseOP):  # 无参数算子基类
    """无参数算子基类：没有可加载的权重。

    典型场景：AttentionLayer 只组合子模块、并在外部 buffer 上做计算，
    自身不持有权重；state_dict 恒为空，加载时只检查是否有多余 key。
    """

    def __init__(self):  # 初始化基类
        super().__init__()  # 调用父类构造，保持一致性

    def load_state_dict(  # 无参算子加载：只校验不有多余 key
        self,  # 当前算子实例
        state_dict: _STATE_DICT,  # 待加载的状态字典
        *,  # 以下为仅关键字参数
        prefix: str = "",  # 前缀（无参算子并不使用）
        _internal: bool = False,  # 是否由递归调用进入
    ) -> None:  # 无参算子加载：只校验不有多余 key
        # 无参算子不接受任何权重；出现多余 key 视为模型结构不匹配
        if not _internal and state_dict:  # 最外层仍有残留 key 则报错
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")  # 抛出异常

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:  # 无参算子导出空权重
        # 无参算子始终返回空字典（或调用方传入的字典）
        return result if result is not None else {}  # 原样返回外部字典或新建空字典


T = TypeVar("T", bound=BaseOP)  # 泛型变量，约束为 BaseOP 的子类


class OPList(BaseOP, Generic[T]):  # 有序算子容器
    """有序算子容器，参数名用下标作为前缀。

    示例：三层 MLP 的参数名形如 "0.weight"、"1.weight"、"2.weight"。
    """

    def __init__(self, ops: List[T]):  # 用一组同类型算子构造容器
        super().__init__()  # 初始化基类
        self.op_list = ops  # 保存有序算子列表

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:  # 按序导出各子算子权重
        result = result if result is not None else {}  # 准备结果字典
        # 每个子算子用其下标作为参数名前缀
        for i, op in enumerate(self.op_list):  # 逐个子算子处理
            op.state_dict(prefix=_concat_prefix(prefix, str(i)), result=result)  # 下标拼进前缀后递归导出
        return result  # 返回汇总结果

    def load_state_dict(  # 按序加载各子算子权重
        self,  # 当前容器实例
        state_dict: _STATE_DICT,  # 待加载的状态字典
        *,  # 以下为仅关键字参数
        prefix: str = "",  # 当前容器前缀
        _internal: bool = False,  # 是否由递归调用进入
    ) -> None:  # 按序加载各子算子权重
        # 按相同下标前缀递归加载
        for i, op in enumerate(self.op_list):  # 逐个子算子处理
            op.load_state_dict(state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True)  # 用下标前缀递归加载

        # 最外层检查是否有未被消费的多余参数
        if not _internal and state_dict:  # 仅最外层检查残留
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")  # 多余 key 则报错
