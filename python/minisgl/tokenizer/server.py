"""Tokenizer 工作进程。

职责：
- 从队列接收 TokenizeMsg / DetokenizeMsg / AbortMsg；
- 编码新请求，经 ZMQ 发给调度器；
- 解码调度器产出的 token，经 ZMQ 发给前端。

支持启动多个 tokenizer 进程（tokenizer_count > 1），它们共享同一个输入队列，
从而实现进程级别的并行编码 / 解码。
"""

from __future__ import annotations  # 启用延迟注解，允许使用较新的联合类型

import multiprocessing as mp  # 多进程模块，用于队列类型注解
from typing import List  # 列表类型注解

import torch  # PyTorch，这里用 inference_mode 装饰器降低推理开销
from minisgl.message import (  # 收发所需的各种消息类型
    AbortBackendMsg,  # 转发给调度器的中断消息
    AbortMsg,  # 前端发来的中断消息
    BaseBackendMsg,  # 后端消息基类（用于 encoder）
    BaseFrontendMsg,  # 前端消息基类（用于 encoder）
    BaseTokenizerMsg,  # tokenizer 消息基类（用于 decoder）
    BatchBackendMsg,  # 发往后端的批量消息
    BatchFrontendMsg,  # 发往前端的批量消息
    BatchTokenizerMsg,  # 从输入队列接收的批量消息
    DetokenizeMsg,  # 调度器产出的单 token 消息
    TokenizeMsg,  # 前端发来的待编码请求
    UserMsg,  # 编码后发往调度器的用户请求
    UserReply,  # 解码后发往前端的增量回复
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger, load_tokenizer  # ZMQ 队列、日志与 tokenizer 加载工具


def _unwrap_msg(msg: BaseTokenizerMsg) -> List[BaseTokenizerMsg]:  # 把批量消息展开成单条列表
    """把批量消息展开成单条列表，便于后续按类型分组。"""  # 返回 List[BaseTokenizerMsg]
    if isinstance(msg, BatchTokenizerMsg):  # 批量消息取出内部列表
        return msg.data  # 返回打包的消息
    return [msg]  # 单条消息包成列表统一处理


@torch.inference_mode()  # 进入推理模式，关闭 autograd
def tokenize_worker(  # tokenizer 子进程主函数
    *,  # 后续参数必须用关键字传入，避免位置参数误用
    tokenizer_path: str,  # tokenizer 的路径或 HuggingFace 标识
    addr: str,  # 接收前端消息的 ZMQ 地址
    create: bool,  # 是否由本进程创建（绑定）该输入队列
    backend_addr: str,  # 发往后端调度器的 ZMQ 地址
    frontend_addr: str,  # 发往前端的 ZMQ 地址
    local_bs: int,  # 单轮最多处理的本地批大小
    tokenizer_id: int = -1,  # 进程编号，用于日志区分
    model_source: str = "huggingface",  # 模型来源，决定 tokenizer 加载方式
    ack_queue: mp.Queue[str] | None = None,  # 就绪确认队列，向父进程报告已启动
) -> None:  # 无返回值；函数内部为常驻循环
    """tokenizer 进程主函数。

    参数：
        addr          ：接收前端消息的队列地址
        backend_addr  ：发送 UserMsg 给调度器的地址
        frontend_addr ：发送 UserReply 给前端的地址
        local_bs      ：单轮最多处理的本地批大小
    返回：None；函数内部是常驻循环，直到收到 KeyboardInterrupt 才退出。
    """
    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=BaseBackendMsg.encoder)  # 创建发往后端的推送队列
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=BaseFrontendMsg.encoder)  # 创建发往前端的推送队列
    recv_listener = ZmqPullQueue(addr, create=create, decoder=BatchTokenizerMsg.decoder)  # 创建从前端接收的拉取队列
    assert local_bs > 0  # 本地批大小必须为正
    tokenizer = load_tokenizer(tokenizer_path)  # 加载 HuggingFace tokenizer
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")  # 初始化带进程编号的日志器

    from .detokenize import DetokenizeManager  # 延迟导入，避免循环依赖
    from .tokenize import TokenizeManager  # 延迟导入，避免循环依赖

    tokenize_manager = TokenizeManager(tokenizer)  # 编码管理器
    detokenize_manager = DetokenizeManager(tokenizer)  # 流式解码管理器

    # 通知父进程已就绪
    if ack_queue is not None:  # 仅在被传入确认队列时才通知
        ack_queue.put(f"Tokenize server {tokenizer_id} is ready")  # 发送就绪消息

    try:  # 常驻循环，Ctrl+C 时优雅退出
        while True:  # 持续处理消息
            # 先阻塞取一条，再尽量凑满本地 batch
            pending_msg = _unwrap_msg(recv_listener.get())  # 阻塞等待至少一条消息
            while len(pending_msg) < local_bs and not recv_listener.empty():  # 队列非空且未满批
                pending_msg.extend(_unwrap_msg(recv_listener.get()))  # 继续取消息直到凑批或队列空

            logger.debug(f"Received {len(pending_msg)} messages")  # 调试日志：本轮消息数

            # 按类型分组
            detokenize_msg = [m for m in pending_msg if isinstance(m, DetokenizeMsg)]  # 待解码的 token 消息
            tokenize_msg = [m for m in pending_msg if isinstance(m, TokenizeMsg)]  # 待编码的请求消息
            abort_msg = [m for m in pending_msg if isinstance(m, AbortMsg)]  # 待转发的中断消息
            assert len(detokenize_msg) + len(tokenize_msg) + len(abort_msg) == len(pending_msg)  # 确保没有未知类型
            if len(detokenize_msg) > 0:  # 有需要解码的 token
                # 解码后回复前端
                replies = detokenize_manager.detokenize(detokenize_msg)  # 批量解码得到增量文本
                batch_output = BatchFrontendMsg(  # 打包成前端批量消息
                    data=[  # 每条输入消息对应一条 UserReply
                        UserReply(  # 每个请求一条增量回复
                            uid=msg.uid,  # 请求编号
                            incremental_output=reply,  # 本次新增文本
                            finished=msg.finished,  # 是否结束
                        )
                        for msg, reply in zip(detokenize_msg, replies, strict=True)  # 与输入一一对应
                    ]
                )
                if len(batch_output.data) == 1:  # 单条时解包，减少一层封装
                    batch_output = batch_output.data[0]  # 直接发送单条消息
                send_frontend.put(batch_output)  # 发送给前端

            if len(tokenize_msg) > 0:  # 有需要编码的请求
                # 编码后发给调度器
                tensors = tokenize_manager.tokenize(tokenize_msg)  # 批量编码得到 input_ids 张量
                batch_output = BatchBackendMsg(  # 打包成后端批量消息
                    data=[  # 每条输入消息对应一条 UserMsg
                        UserMsg(  # 每个请求一条用户消息
                            uid=msg.uid,  # 请求编号
                            input_ids=t,  # 编码后的 int32 张量
                            sampling_params=msg.sampling_params,  # 透传采样参数
                        )
                        for msg, t in zip(tokenize_msg, tensors, strict=True)  # 与输入一一对应
                    ]
                )
                if len(batch_output.data) == 1:  # 单条时解包
                    batch_output = batch_output.data[0]  # 直接发送单条消息
                send_backend.put(batch_output)  # 发送给调度器
            if len(abort_msg) > 0:  # 有待转发的终端请求
                # 转发中断消息
                batch_output = BatchBackendMsg(  # 打包成后端批量消息
                    data=[AbortBackendMsg(uid=msg.uid) for msg in abort_msg]  # 转为后端中断消息
                )
                if len(batch_output.data) == 1:  # 单条时解包
                    batch_output = batch_output.data[0]  # 直接发送单条消息
                send_backend.put(batch_output)  # 发送给调度器
    except KeyboardInterrupt:  # 收到 Ctrl+C，停止进程
        pass  # 静默退出
