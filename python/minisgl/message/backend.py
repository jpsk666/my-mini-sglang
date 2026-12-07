"""后端消息类型：tokenizer / 前端 -> 调度器。

所有消息都可能序列化为 JSON 友好的 dict，通过 ZMQ 传输；每个类通过
``encoder`` / ``decoder`` 完成序列化与按类名还原。
"""

from __future__ import annotations  # 启用延迟注解，允许前向引用自身类型

from dataclasses import dataclass  # 数据类装饰器，简化消息字段定义
from typing import Dict, List  # 序列化字典与消息列表的类型注解

import torch  # PyTorch 张量，用于承载 input_ids
from minisgl.core import SamplingParams  # 采样参数类型，随用户请求一起传递

from .utils import deserialize_type, serialize_type  # 通用序列化 / 反序列化工具


@dataclass  # 数据类：所有后端消息的共同基类
class BaseBackendMsg:  # 后端消息基类，提供统一的序列化入口
    """所有后端消息的基类，提供序列化入口与按类名还原的静态方法。"""  # 子类只需声明字段即可复用编解码

    def encoder(self) -> Dict:  # 实例方法：把自身转成可传输的 dict
        return serialize_type(self)  # 委托通用序列化器，按字段递归编码

    @staticmethod  # 静态方法：由 dict 还原具体消息对象
    def decoder(json: Dict) -> BaseBackendMsg:  # 参数为序列化后的 dict
        return deserialize_type(globals(), json)  # 用本模块全局命名空间按类名查找并构造


@dataclass  # 数据类：批量消息容器
class BatchBackendMsg(BaseBackendMsg):  # 一次传输多条后端消息，减少 ZMQ 往返
    """批量消息，减少 ZMQ 往返次数。"""  # data 中的消息会被依次编解码

    data: List[BaseBackendMsg]  # 被批量打包的后端消息列表


@dataclass  # 数据类：退出信号
class ExitMsg(BaseBackendMsg):  # 通知调度器退出主循环
    """通知调度器退出。"""  # 无字段，仅靠类名传达语义

    pass  # 无字段，仅作为信号消息


@dataclass  # 数据类：新用户请求
class UserMsg(BaseBackendMsg):  # 调度器接收的一条新请求
    """一条新的用户请求。"""  # 调度器收到后构造 Req 进入 prefill 队列

    uid: int  # 请求唯一编号，用于回填结果
    input_ids: torch.Tensor  # CPU 一维 int32 张量
    sampling_params: SamplingParams  # 采样参数


@dataclass  # 数据类：中断请求
class AbortBackendMsg(BaseBackendMsg):  # 通知调度器中断指定请求
    """中断指定请求。"""  # 调度器按 uid 找到并释放对应请求

    uid: int  # 要中断的请求编号
