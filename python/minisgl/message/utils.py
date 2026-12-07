"""消息的通用序列化 / 反序列化。

用一个 ``__type__`` 字段记录类名，递归处理 dict / list / 基础类型，
并支持一维 torch.Tensor（转成 bytes 传输）。
"""

from __future__ import annotations

from typing import Any, Dict, Type

import numpy as np
import torch


def _serialize_any(value: Any) -> Any:
    """递归序列化任意字段值。"""
    if isinstance(value, dict):
        return {k: _serialize_any(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        # 保留原容器类型（list / tuple）
        return type(value)(_serialize_any(v) for v in value)
    elif isinstance(value, (int, float, str, type(None), bool, bytes)):
        return value
    else:
        # 其它对象（消息类本身）递归序列化
        return serialize_type(value)


def serialize_type(self) -> Dict:
    """把对象转成可 JSON 化的 dict（Tensor 用 bytes 承载）。"""
    # 收集所有成员变量
    serialized = {}

    if isinstance(self, torch.Tensor):
        # 目前只支持一维张量，够用于 input_ids
        assert self.dim() == 1, "we can only serialize 1D tensor for now"
        serialized["__type__"] = "Tensor"
        serialized["buffer"] = self.numpy().tobytes()
        serialized["dtype"] = str(self.dtype)
        return serialized

    # 普通消息类型：记录类名和所有 __dict__ 字段
    serialized["__type__"] = self.__class__.__name__
    for k, v in self.__dict__.items():
        serialized[k] = _serialize_any(v)
    return serialized


def _deserialize_any(cls_map: Dict[str, Type], data: Any) -> Any:
    """递归反序列化。"""
    if isinstance(data, dict):
        if "__type__" in data:
            return deserialize_type(cls_map, data)
        else:
            return {k: _deserialize_any(cls_map, v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(_deserialize_any(cls_map, d) for d in data)
    elif isinstance(data, (int, float, str, type(None), bool, bytes)):
        return data
    else:
        raise ValueError(f"Cannot deserialize type {type(data)}")


def deserialize_type(cls_map: Dict[str, Type], data: Dict) -> Any:
    """从 dict 恢复对象。

    cls_map 通常是调用方模块的 globals()，用于按类名查找消息类。
    """
    type_name = data["__type__"]
    # Tensor 单独处理
    if type_name == "Tensor":
        buffer = data["buffer"]
        dtype_str = data["dtype"].replace("torch.", "")
        np_dtype = getattr(np, dtype_str)
        assert isinstance(buffer, bytes)
        np_tensor = np.frombuffer(buffer, dtype=np_dtype)
        # copy 一份，避免依赖只读的 bytes buffer
        return torch.from_numpy(np_tensor.copy())

    cls = cls_map[type_name]
    kwargs = {}
    for k, v in data.items():
        if k == "__type__":
            continue
        kwargs[k] = _deserialize_any(cls_map, v)
    return cls(**kwargs)
