"""前端消息类型：tokenizer -> 前端（HTTP 层）。

tokenizer 进程把调度器产出的增量文本封装成 ``UserReply``，再经 ZMQ 发回
HTTP 前端；同样通过 ``encoder`` / ``decoder`` 完成序列化与还原。
"""

from __future__ import annotations  # 启用延迟注解，允许前向引用自身类型

from dataclasses import dataclass  # 数据类装饰器，简化消息字段定义
from typing import Dict, List  # 序列化字典与消息列表的类型注解

from .utils import deserialize_type, serialize_type  # 通用序列化 / 反序列化工具


@dataclass  # 数据类：所有前端消息的共同基类
class BaseFrontendMsg:  # 前端消息基类，提供统一序列化入口
    """所有前端消息的基类，提供序列化入口与按类名还原的静态方法。"""  # encoder/decoder 成对使用

    @staticmethod  # 静态方法：把消息对象转成可传输的 dict
    def encoder(msg: BaseFrontendMsg) -> Dict:  # 参数为任意前端消息实例
        return serialize_type(msg)  # 委托通用序列化器递归编码

    @staticmethod  # 静态方法：由 dict 还原具体消息对象
    def decoder(json: Dict) -> BaseFrontendMsg:  # 参数为序列化后的 dict
        return deserialize_type(globals(), json)  # 用本模块全局命名空间按类名查找并构造


@dataclass  # 数据类：批量回复容器
class BatchFrontendMsg(BaseFrontendMsg):  # 一次传输多条前端回复，减少 ZMQ 往返
    """批量回复，把多个 UserReply 打包传输。"""  # data 中每项为一条前端消息

    data: List[BaseFrontendMsg]  # 被批量打包的前端消息列表


@dataclass  # 数据类：流式增量回复
class UserReply(BaseFrontendMsg):  # 发给前端的一段增量文本
    """流式回复的一段增量文本。"""  # 前端按 uid 归并、按 finished 判断收尾

    uid: int  # 请求唯一编号，前端据此归并到对应请求
    incremental_output: str  # 本次新增的文本片段，可能为空串
    finished: bool  # 该请求是否已生成结束
