"""Tokenizer 消息类型：前端 -> tokenizer 进程。

前端把待编码的请求封装成 ``TokenizeMsg``；tokenizer 进程还可能收到
调度器下发的 ``DetokenizeMsg`` 以及中断信号 ``AbortMsg``，统一用同一套
序列化机制在 ZMQ 上传输。
"""

from __future__ import annotations  # 启用延迟注解，允许前向引用与较新联合类型

from dataclasses import dataclass  # 数据类装饰器，简化消息字段定义
from typing import Dict, List  # 序列化字典与消息列表的类型注解

from minisgl.core import SamplingParams  # 采样参数类型，随编码请求一起传递

from .utils import deserialize_type, serialize_type  # 通用序列化 / 反序列化工具


@dataclass  # 数据类：所有 tokenizer 消息的共同基类
class BaseTokenizerMsg:  # tokenizer 消息基类，提供统一序列化入口
    """所有 tokenizer 消息的基类，提供序列化入口与按类名还原的静态方法。"""  # encoder/decoder 成对使用

    @staticmethod  # 静态方法：把消息对象转成可传输的 dict
    def encoder(msg: BaseTokenizerMsg) -> Dict:  # 参数为任意 tokenizer 消息实例
        return serialize_type(msg)  # 委托通用序列化器递归编码

    @staticmethod  # 静态方法：由 dict 还原具体消息对象
    def decoder(json: Dict) -> BaseTokenizerMsg:  # 参数为序列化后的 dict
        return deserialize_type(globals(), json)  # 用本模块全局命名空间按类名查找并构造


@dataclass  # 数据类：批量消息容器
class BatchTokenizerMsg(BaseTokenizerMsg):  # 一次传输多条 tokenizer 消息，减少 ZMQ 往返
    """批量消息，把多个 tokenizer 消息打包传输。"""  # data 中每项为一条 tokenizer 消息

    data: List[BaseTokenizerMsg]  # 被批量打包的 tokenizer 消息列表


@dataclass  # 数据类：解码结果
class DetokenizeMsg(BaseTokenizerMsg):  # 调度器产出的单个新 token
    """调度器产出的一个新 token。"""  # tokenizer 据此做增量解码

    uid: int  # 请求唯一编号
    next_token: int  # 本次新生成的 token id
    finished: bool  # 该请求是否已结束（此时 next_token 可能为 EOS）


@dataclass  # 数据类：编码请求
class TokenizeMsg(BaseTokenizerMsg):  # 待编码的用户输入
    """待编码的用户输入。

    text 为 str 时直接编码；为 list 时按 chat template 拼接。
    text 为 list 时元素形如 {"role": "user", "content": "..."}。
    """

    uid: int  # 请求唯一编号
    text: str | List[Dict[str, str]]  # 纯文本，或 chat 消息列表
    sampling_params: SamplingParams  # 采样参数，编码后随 UserMsg 一起下发


@dataclass  # 数据类：中断信号
class AbortMsg(BaseTokenizerMsg):  # 前端要求中断某请求
    """中断请求。"""  # tokenizer 收到后停止该 uid 的后续解码

    uid: int  # 要中断的请求编号
