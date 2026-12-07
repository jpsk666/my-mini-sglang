"""消息的通用序列化 / 反序列化。

用一个 ``__type__`` 字段记录类名，递归处理 dict / list / tuple / 基础类型，
并支持一维 torch.Tensor（先转 numpy 再以 bytes 承载），从而让消息可以
经由 JSON 友好的结构在 ZMQ 上传输。
"""

from __future__ import annotations  # 启用延迟注解，简化类型标注

from typing import Any, Dict, Type  # 任意值、字典与类型对象的注解

import numpy as np  # 用于 Tensor <-> bytes 的转换与 dtype 查找
import torch  # PyTorch 张量类型与重建


def _serialize_any(value: Any) -> Any:  # 递归编码任意字段值
    """递归序列化任意字段值。

    参数：value 可以是 dict / list / tuple / 基础类型 / 需要整体序列化的对象。
    返回：可直接 JSON 化的结构（Tensor 会在更深层被转成 dict）。
    """
    if isinstance(value, dict):  # 字典：逐值递归
        return {k: _serialize_any(v) for k, v in value.items()}  # 保留键，递归处理值
    elif isinstance(value, (list, tuple)):  # 列表 / 元组：逐元素递归
        # 保留原容器类型（list / tuple）
        return type(value)(_serialize_any(v) for v in value)  # 用相同容器类型重建
    elif isinstance(value, (int, float, str, type(None), bool, bytes)):  # 基础类型可直接传输
        return value  # 原样返回
    else:  # 其余视为消息对象，交给 serialize_type 记录类名并展开字段
        # 其它对象（消息类本身）递归序列化
        return serialize_type(value)  # 递归编码该对象


def serialize_type(self) -> Dict:  # 把对象或一维 Tensor 转成 dict
    """把对象转成可 JSON 化的 dict（Tensor 用 bytes 承载）。

    对 Tensor：返回 {"__type__": "Tensor", "buffer": bytes, "dtype": "torch.int32"}。
    对消息对象：返回 {"__type__": 类名, 字段名: 递归编码值, ...}。
    """
    # 收集所有成员变量
    serialized = {}  # 输出字典

    if isinstance(self, torch.Tensor):  # Tensor 走特殊编码分支
        # 目前只支持一维张量，够用于 input_ids
        assert self.dim() == 1, "we can only serialize 1D tensor for now"  # 多维暂不支持
        serialized["__type__"] = "Tensor"  # 标记编码类型，供反序列化识别
        serialized["buffer"] = self.numpy().tobytes()  # 原始字节流，避免 JSON 数值膨胀
        serialized["dtype"] = str(self.dtype)  # 记录 dtype 字符串以便还原
        return serialized  # 返回 Tensor 编码结果

    # 普通消息类型：记录类名和所有 __dict__ 字段
    serialized["__type__"] = self.__class__.__name__  # 保存类名，反序列化时据此查找
    for k, v in self.__dict__.items():  # 遍历实例字段
        serialized[k] = _serialize_any(v)  # 逐字段递归编码
    return serialized  # 返回消息编码结果


def _deserialize_any(cls_map: Dict[str, Type], data: Any) -> Any:  # 递归解码任意字段值
    """递归反序列化。

    参数：cls_map 为类名到类的映射；data 为序列化后的结构。
    返回：还原后的 Python 对象。
    """
    if isinstance(data, dict):  # 字典可能本身就是一个对象
        if "__type__" in data:  # 带类型标记则交给 deserialize_type 还原
            return deserialize_type(cls_map, data)  # 按类名构造对象
        else:  # 普通字典：逐值递归
            return {k: _deserialize_any(cls_map, v) for k, v in data.items()}  # 保留键递归解码
    elif isinstance(data, (list, tuple)):  # 列表 / 元组：逐元素递归
        return type(data)(_deserialize_any(cls_map, d) for d in data)  # 用相同容器类型重建
    elif isinstance(data, (int, float, str, type(None), bool, bytes)):  # 基础类型直接返回
        return data  # 原样返回
    else:  # 无法识别的类型，说明数据来源不合法
        raise ValueError(f"Cannot deserialize type {type(data)}")  # 明确报错便于排查


def deserialize_type(cls_map: Dict[str, Type], data: Dict) -> Any:  # 由 dict 还原对象或 Tensor
    """从 dict 恢复对象。

    参数：
        cls_map：通常是调用方模块的 globals()，用于按类名查找消息类。
        data：serialize_type 产出的 dict。
    返回：还原后的 Tensor 或消息对象。
    """
    type_name = data["__type__"]  # 读取编码时写入的类名标记
    # Tensor 单独处理
    if type_name == "Tensor":  # Tensor 编码结构不同于普通消息
        buffer = data["buffer"]  # 原始字节流
        dtype_str = data["dtype"].replace("torch.", "")  # 去掉 "torch." 前缀以匹配 numpy dtype 名
        np_dtype = getattr(np, dtype_str)  # 按名称取得 numpy dtype
        assert isinstance(buffer, bytes)  # 确保 buffer 是 bytes
        np_tensor = np.frombuffer(buffer, dtype=np_dtype)  # 从字节流构造 numpy 数组（只读）
        # copy 一份，避免依赖只读的 bytes buffer
        return torch.from_numpy(np_tensor.copy())  # 拷贝后转成可写 Tensor
    cls = cls_map[type_name]  # 按类名查找消息类
    kwargs = {}  # 收集构造参数
    for k, v in data.items():  # 遍历序列化后的字段
        if k == "__type__":  # 跳过类型标记本身
            continue  # 不作为构造参数
        kwargs[k] = _deserialize_any(cls_map, v)  # 逐字段递归解码
    return cls(**kwargs)  # 用解码后的字段构造对象
