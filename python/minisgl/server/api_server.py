"""前端 API 服务：FastAPI + uvicorn，以及可选的交互式 shell。

数据流：

    客户端 HTTP
        -> FrontendManager 分配 uid，发送 TokenizeMsg
        -> tokenizer 进程编码
        -> 调度器推理
        -> tokenizer 进程流式 detokenize
        -> UserReply 回到前端
        -> SSE 流式返回客户端

真正的推理后端由 ``start_backend`` 回调在子进程中启动。
"""

from __future__ import annotations  # 启用延迟注解求值，允许在注解中使用尚未定义的类型

import asyncio  # 异步 IO 与事件循环，用于后台监听和取消处理
import json  # 把 SSE 分块序列化为 JSON 文本
import time  # 获取时间戳，用于响应中的 created 字段
from contextlib import asynccontextmanager  # 把生命周期钩子写成异步上下文管理器
from dataclasses import dataclass, field  # 定义前端管理器数据类并提供字段默认工厂
from typing import Callable, Dict, List, Literal, Tuple  # 类型注解工具

import uvicorn  # ASGI 服务器，承载 FastAPI 应用
from fastapi import FastAPI, Request  # Web 框架及应用实例；Request 用于检测客户端断开
from fastapi.responses import StreamingResponse  # 构造 SSE 流式响应
from minisgl.core import SamplingParams  # 采样参数（温度、top_k、max_tokens 等）
from minisgl.env import ENV  # 环境变量配置，shell 模式读取采样默认值
from minisgl.message import (  # 前端与 tokenizer/调度器之间的消息协议
    AbortMsg,  # 取消/中断某个请求的消息
    BaseFrontendMsg,  # 前端接收消息的基类（用于解码）
    BaseTokenizerMsg,  # 发给 tokenizer 的消息基类（用于编码）
    BatchFrontendMsg,  # 批量回复消息，内含多条 UserReply
    TokenizeMsg,  # 请求 tokenize + 推理的消息
    UserReply,  # 返回给前端的单条增量回复
)
from minisgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue, init_logger  # ZMQ 异步队列与日志器
from prompt_toolkit import PromptSession  # 交互式命令行会话
from prompt_toolkit.completion import WordCompleter  # 命令自动补全器
from pydantic import BaseModel, Field  # 请求/响应模型与字段默认值
from starlette.background import BackgroundTask  # 响应结束后执行的后台任务

from .args import ServerArgs  # 服务端配置类型，供 FrontendManager 使用

logger = init_logger(__name__, "FrontendAPI")  # 创建带名字的日志器，区分前端日志

_GLOBAL_STATE = None  # 进程级单例，保存 FrontendManager，由 run_api_server 初始化


def get_global_state() -> FrontendManager:  # 取出全局前端管理器单例
    """读取全局 FrontendManager（由 run_api_server 初始化）。

    返回:
        FrontendManager：已初始化的前端管理器实例；未初始化时断言失败。
    """
    global _GLOBAL_STATE  # 声明引用模块级变量
    assert _GLOBAL_STATE is not None, "Global state is not initialized"  # 未初始化则直接报错
    return _GLOBAL_STATE  # 返回单例实例


def _unwrap_msg(msg: BaseFrontendMsg) -> List[UserReply]:  # 把批量消息统一展开成单条回复列表
    """把批量前端消息展开成 UserReply 列表。

    参数:
        msg: 单条 UserReply，或包含多条回复的 BatchFrontendMsg。

    返回:
        List[UserReply]：按原顺序展开的回复列表，例如 ``[reply1, reply2]``。
    """
    if isinstance(msg, BatchFrontendMsg):  # 批量消息需要逐条取出
        result = []  # 收集展开后的回复
        for reply in msg.data:  # 遍历批量中的每条数据
            assert isinstance(reply, UserReply)  # 防御性校验：只接受 UserReply
            result.append(reply)  # 追加到结果列表
        return result  # 返回展开结果
    assert isinstance(msg, UserReply)  # 非批量情况下必须本身就是 UserReply
    return [msg]  # 包装成单元素列表，保持返回类型统一


class GenerateRequest(BaseModel):  # /generate 的请求体模型
    """/generate 接口的请求体。

    字段: prompt 为输入提示词；max_tokens 为最多生成 token 数；
    ignore_eos 为 True 时即使遇到结束符也继续生成。
    """

    prompt: str  # 用户输入的文本提示
    max_tokens: int  # 生成的最大 token 数
    ignore_eos: bool = False  # 为 True 时忽略 EOS 继续生成


class Message(BaseModel):  # 一条对话消息模型
    """一条对话消息。

    结构示例: ``{"role": "user", "content": "你好"}``。
    """

    role: Literal["system", "user", "assistant"]  # 消息角色，仅允许三种取值
    content: str  # 消息正文


class OpenAICompletionRequest(BaseModel):  # OpenAI 兼容的统一请求模型
    """OpenAI 风格 completions / chat-completions 的统一请求模型。

    普通 completion 用 prompt 字段；chat 用 messages 字段，二者至少提供一个。
    结构示例::

        {"model": "x", "messages": [{"role": "user", "content": "hi"}],
         "max_tokens": 16, "stream": true}
    """

    model: str  # 模型标识，原样回显到响应中

    # 普通 completion 用 prompt；chat 用 messages
    prompt: str | None = None  # 纯文本提示，chat 模式下为空
    messages: List[Message] | None = None  # 对话消息列表，completion 模式下为空

    max_tokens: int = 16  # 最多生成的 token 数
    temperature: float = 1.0  # 采样温度，越大输出越随机

    top_k: int = -1  # top-k 采样，-1 表示不限制
    top_p: float = 1.0  # nucleus 采样阈值
    n: int = 1  # 期望结果数量（当前实现固定按 1 处理）
    stream: bool = False  # 是否以 SSE 流式返回
    stop: List[str] = []  # 停止词列表
    # 目前仅保留字段，未实现对应采样逻辑
    presence_penalty: float = 0.0  # 存在惩罚（预留，未生效）
    frequency_penalty: float = 0.0  # 频率惩罚（预留，未生效）

    ignore_eos: bool = False  # 为 True 时忽略 EOS 继续生成


class ModelCard(BaseModel):  # 单个模型信息卡片
    """OpenAI /v1/models 返回的模型信息。

    返回示例: ``{"id": "<model_path>", "object": "model",
    "created": 1700000000, "owned_by": "mini-sglang", "root": "<model_path>"}``。
    """

    id: str  # 模型唯一标识
    object: str = "model"  # 对象类型，固定为 model
    created: int = Field(default_factory=lambda: int(time.time()))  # 创建时间戳，默认当前秒
    owned_by: str = "mini-sglang"  # 归属方
    root: str  # 模型根路径/来源


class ModelList(BaseModel):  # 模型列表响应模型
    """/v1/models 的响应体。

    结构示例: ``{"object": "list", "data": [ModelCard, ...]}``。
    """

    object: str = "list"  # 对象类型，固定为 list
    data: List[ModelCard] = Field(default_factory=list)  # 模型卡片列表，默认为空


@dataclass  # 自动生成初始化方法
class FrontendManager:  # 前端与 tokenizer 之间的异步消息管理器
    """管理前端与 tokenizer 之间的异步消息收发。

    字段含义:
        ack_map  : uid -> 已收到但尚未被消费的 UserReply 列表，例如 ``{1: [reply]}``。
        event_map: uid -> 通知“有新回复”的 asyncio.Event。
    """

    config: ServerArgs  # 服务端配置（host/port、模型路径等）
    send_tokenizer: ZmqAsyncPushQueue[BaseTokenizerMsg]  # 前端 -> tokenizer 的发送队列
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg]  # tokenizer -> 前端的接收队列
    uid_counter: int = 0  # 自增的请求 id 计数器
    initialized: bool = False  # 监听后台任务是否已启动
    ack_map: Dict[int, List[UserReply]] = field(default_factory=dict)  # 每个请求的待消费回复
    event_map: Dict[int, asyncio.Event] = field(default_factory=dict)  # 每个请求的“有新回复”事件

    def new_user(self) -> int:  # 为新请求分配 uid 并初始化缓冲区
        """为一个新请求分配 uid，并初始化它的回复缓冲。

        返回:
            int：自增分配的请求 id，同时已建立对应的 ack/event 条目。
        """
        uid = self.uid_counter  # 取当前计数器值作为 uid
        self.uid_counter += 1  # 计数器自增，供下一个请求使用
        self.ack_map[uid] = []  # 初始化该请求的回复缓冲
        self.event_map[uid] = asyncio.Event()  # 初始化该请求的唤醒事件
        return uid  # 返回分配的 uid

    async def listen(self):  # 后台任务：持续收取并分发回复
        """后台任务：持续从 tokenizer 收回复并唤醒等待者。

        没有返回值，会无限循环直到任务被取消。
        """
        while True:  # 常驻循环
            msg = await self.recv_tokenizer.get()  # 阻塞等待一条前端消息
            for msg in _unwrap_msg(msg):  # 展开批量消息后逐条处理
                # 请求可能已被取消，忽略迟到消息
                if msg.uid not in self.ack_map:  # uid 不在映射中说明请求已清理
                    continue  # 丢弃迟到回复
                self.ack_map[msg.uid].append(msg)  # 缓存该请求的回复
                self.event_map[msg.uid].set()  # 唤醒等待该请求的协程

    def _create_listener_once(self):  # 懒启动监听任务，保证只启动一次
        """懒启动 listen 后台任务，只启动一次。"""
        if not self.initialized:  # 尚未启动时
            asyncio.create_task(self.listen())  # 创建常驻监听任务
            self.initialized = True  # 标记已启动

    async def send_one(self, msg: BaseTokenizerMsg):  # 向 tokenizer 发送一条消息
        """发送一条消息给 tokenizer。"""
        self._create_listener_once()  # 确保接收端监听已开始
        await self.send_tokenizer.put(msg)  # 异步投递到发送队列

    async def wait_for_ack(self, uid: int):  # 异步迭代某请求的回复直到 finished
        """异步迭代某个请求的回复，直到收到 finished。

        参数:
            uid: 请求 id。

        产出:
            UserReply：逐条增量回复，最后一条的 ``finished`` 为 True。
        """
        event = self.event_map[uid]  # 取该请求的唤醒事件

        while True:  # 反复等待/取走回复
            await event.wait()  # 阻塞直到有新回复
            event.clear()  # 清除事件，准备下一次等待

            pending = self.ack_map[uid]  # 取出当前累积的回复
            self.ack_map[uid] = []  # 清空缓冲，避免重复产出
            ack = None  # 记录最后一条回复
            for ack in pending:  # 逐条产出
                yield ack  # 把回复交给调用方
            if ack and ack.finished:  # 最后一条标记结束则退出
                break  # 结束迭代

        # 清理该请求的状态
        del self.ack_map[uid]  # 删除回复缓冲
        del self.event_map[uid]  # 删除唤醒事件

    async def stream_generate(self, uid: int):  # 把回复包装成 /generate 的 SSE 流
        """把回复包装成 SSE 文本流（/generate 用）。

        产出:
            bytes：形如 ``b"data: <文本>\\n"`` 的分块，结尾为 ``b"data: [DONE]\\n"``。
        """
        async for ack in self.wait_for_ack(uid):  # 逐条消费增量回复
            yield f"data: {ack.incremental_output}\n".encode()  # 编码为 SSE 分块
            if ack.finished:  # 收到结束标记
                break  # 提前结束
        yield "data: [DONE]\n".encode()  # 发送流结束哨兵
        logger.debug("Finished streaming response for user %s", uid)  # 记录流结束

    async def stream_chat_completions(self, uid: int):  # 包装成 OpenAI chat chunk 流
        """把回复包装成 OpenAI chat completion chunk（SSE）。

        产出:
            bytes：每个 chunk 形如 ``b"data: {json}\\n\\n"``，
            最后一块 finish_reason 为 ``"stop"``，再以 ``b"data: [DONE]\\n\\n"`` 收尾。
        """
        first_chunk = True  # 标记是否首个分块（需要带 role）
        async for ack in self.wait_for_ack(uid):  # 逐条消费增量回复
            delta = {}  # 本块的增量字段
            # 第一块需要带 role
            if first_chunk:  # 首个分块
                delta["role"] = "assistant"  # 告知客户端角色
                first_chunk = False  # 清除标记
            if ack.incremental_output:  # 有正文增量时
                delta["content"] = ack.incremental_output  # 填入 content

            chunk = {  # 构造 chunk 字典
                "id": f"cmpl-{uid}",  # chunk 唯一 id
                "object": "text_completion.chunk",  # 对象类型
                "choices": [{"delta": delta, "index": 0, "finish_reason": None}],  # 选择项列表
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()  # 序列化并编码为 SSE 分块

            if ack.finished:  # 收到结束标记
                break  # 退出增量循环

        # 最后一个 chunk 带 finish_reason
        end_chunk = {  # 构造结束块
            "id": f"cmpl-{uid}",  # 与前面保持相同 id
            "object": "text_completion.chunk",  # 对象类型
            "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],  # 标记正常结束
        }
        yield f"data: {json.dumps(end_chunk)}\n\n".encode()  # 发送结束块
        yield b"data: [DONE]\n\n"  # 发送流结束哨兵
        logger.debug("Finished streaming response for user %s", uid)  # 记录流结束

    async def stream_with_cancellation(self, generator, request: Request, uid: int):  # 流式转发并检测断开
        """流式输出时检测客户端断开，断开则中止请求。

        产出:
            透传 generator 产生的分块；客户端断开时触发取消并中止后端请求。
        """
        try:  # 捕获取消以做清理
            async for chunk in generator:  # 逐块转发
                # 检测客户端是否已断开
                if await request.is_disconnected():  # 客户端已断开
                    logger.info("Client disconnected for user %s", uid)  # 记录断开日志
                    raise asyncio.CancelledError  # 主动触发取消
                yield chunk  # 把分块转发给客户端
        except asyncio.CancelledError:  # 被取消时
            # 异步中止，不阻塞当前响应
            asyncio.create_task(self.abort_user(uid))  # 后台任务里中止该请求
            raise  # 继续向上抛出取消异常

    async def abort_user(self, uid: int):  # 清理本地状态并通知后端中断
        """清理本地状态并通知后端中断该请求。"""
        await asyncio.sleep(0.1)  # 稍等，让在途消息落定
        if uid in self.ack_map:  # 若仍有回复缓冲
            del self.ack_map[uid]  # 删除缓冲
        if uid in self.event_map:  # 若仍有唤醒事件
            del self.event_map[uid]  # 删除事件
        logger.warning("Aborting request for user %s", uid)  # 记录中止日志
        await self.send_one(AbortMsg(uid=uid))  # 发送中止消息给 tokenizer/调度器

    def shutdown(self):  # 关闭底层 ZMQ 队列
        """关闭 ZMQ 队列。"""
        self.send_tokenizer.stop()  # 停止发送队列
        self.recv_tokenizer.stop()  # 停止接收队列


@asynccontextmanager  # 声明为异步上下文管理器
async def lifespan(_: FastAPI):  # FastAPI 生命周期钩子
    """FastAPI 生命周期：退出时关闭前端资源。

    参数:
        _: FastAPI 应用实例（此处不使用）。
    """
    yield  # 应用运行期间挂起
    # 退出清理
    global _GLOBAL_STATE  # 声明引用模块级单例
    if _GLOBAL_STATE is not None:  # 单例存在时
        _GLOBAL_STATE.shutdown()  # 关闭 ZMQ 队列


app = FastAPI(title="MiniSGL API Server", version="0.0.1", lifespan=lifespan)  # 创建 FastAPI 应用并绑定生命周期


@app.post("/generate")  # 注册 POST /generate 路由
async def generate(req: GenerateRequest, request: Request):  # /generate 处理函数
    """/generate：最简文本生成接口，SSE 流式返回。

    返回:
        StreamingResponse：每个事件形如 ``data: <增量文本>\\n``，以 ``data: [DONE]\\n`` 结束。
    """
    logger.debug("Received generate request %s", req)  # 记录请求日志
    state = get_global_state()  # 取全局前端管理器
    uid = state.new_user()  # 为新请求分配 uid
    await state.send_one(  # 发送 tokenize + 推理消息
        TokenizeMsg(  # 构造 tokenize 消息
            uid=uid,  # 绑定请求 id
            text=req.prompt,  # 输入文本
            sampling_params=SamplingParams(  # 构造采样参数
                ignore_eos=req.ignore_eos,  # 是否忽略 EOS
                max_tokens=req.max_tokens,  # 最大生成数
            ),
        )
    )

    return StreamingResponse(  # 返回 SSE 流式响应
        state.stream_with_cancellation(state.stream_generate(uid), request, uid),  # 带上断开检测的生成流
        media_type="text/event-stream",  # SSE 媒体类型
    )


@app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])  # 注册 /v1 多方法路由
async def v1_root():  # 健康检查处理函数
    """健康检查端点。

    返回:
        dict：``{"status": "ok"}``。
    """
    return {"status": "ok"}  # 返回健康状态


@app.post("/v1/chat/completions")  # 注册 OpenAI 兼容的 completions 路由
async def v1_completions(req: OpenAICompletionRequest, request: Request):  # completions 处理函数
    """OpenAI 兼容的 chat completions 接口（支持流式与非流式）。

    返回:
        流式时为 SSE 的 chunk；非流式时为 OpenAI 风格 dict，
        如 ``{"id": "chatcmpl-1", "choices": [...], "usage": {...}}``。
    """
    state = get_global_state()  # 取全局前端管理器
    if req.messages:  # 提供了对话消息列表
        # chat 模式：把消息列表交给 tokenizer 套 chat template
        prompt = [msg.model_dump() for msg in req.messages]  # 转成 dict 列表
    else:  # 否则视为普通 completion
        assert req.prompt is not None, "Either 'messages' or 'prompt' must be provided"  # 两者至少有一个
        prompt = req.prompt  # 直接使用文本提示

    # TODO: 支持更多采样参数
    uid = state.new_user()  # 为新请求分配 uid
    await state.send_one(  # 发送 tokenize + 推理消息
        TokenizeMsg(  # 构造 tokenize 消息
            uid=uid,  # 绑定请求 id
            text=prompt,  # 文本或消息列表
            sampling_params=SamplingParams(  # 构造采样参数
                ignore_eos=req.ignore_eos,  # 是否忽略 EOS
                max_tokens=req.max_tokens,  # 最大生成数
                temperature=req.temperature,  # 采样温度
                top_k=req.top_k,  # top-k
                top_p=req.top_p,  # nucleus 阈值
            ),
        )
    )

    if req.stream:  # 流式请求
        return StreamingResponse(  # 返回 SSE 流式响应
            state.stream_with_cancellation(state.stream_chat_completions(uid), request, uid),  # 带断开检测的 chunk 流
            media_type="text/event-stream",  # SSE 媒体类型
        )

    # 非流式：收集所有增量，最后一次性返回
    full_content = ""  # 累积完整输出
    async for ack in state.wait_for_ack(uid):  # 逐条消费增量回复
        full_content += ack.incremental_output  # 拼接正文
        if ack.finished:  # 收到结束标记
            break  # 停止累积

    return {  # 构造 OpenAI 非流式响应
        "id": f"chatcmpl-{uid}",  # 响应唯一 id
        "object": "chat.completion",  # 对象类型
        "created": int(time.time()),  # 创建时间戳
        "model": req.model,  # 回显模型名
        "choices": [  # 选择项列表
            {
                "index": 0,  # 序号
                "message": {"role": "assistant", "content": full_content},  # 完整回复
                "finish_reason": "stop",  # 结束原因
            }
        ],
        "usage": {  # token 用量（当前未统计）
            # TODO: 统计真实 token 数
            "prompt_tokens": 0,  # 提示 token 数
            "completion_tokens": 0,  # 生成 token 数
            "total_tokens": 0,  # 总 token 数
        },
    }


@app.get("/v1/models")  # 注册模型列表路由
async def available_models():  # 模型列表处理函数
    """/v1/models：返回当前加载的模型。

    返回:
        ModelList：``{"object": "list", "data": [{"id": ..., "root": ...}]}``。
    """
    state = get_global_state()  # 取全局前端管理器
    return ModelList(data=[ModelCard(id=state.config.model_path, root=state.config.model_path)])  # 用模型路径构造卡片


async def shell_completion(req: OpenAICompletionRequest):  # shell 模式的单轮推理
    """shell 模式下的单轮推理：走 chat-completions 流式接口。

    参数:
        req: 已构造好的 OpenAI 兼容请求（messages 必须存在）。

    返回:
        StreamingResponse：``text/event-stream`` 流，结束后触发兜底中断。
    """
    state = get_global_state()  # 取全局前端管理器
    assert req.messages is not None, "Shell completion only supports chat-completions"  # 仅支持 messages 形式
    prompt = [msg.model_dump() for msg in req.messages]  # 转成 dict 列表

    # TODO: 支持更多采样参数
    uid = state.new_user()  # 为新请求分配 uid
    await state.send_one(  # 发送 tokenize + 推理消息
        TokenizeMsg(  # 构造 tokenize 消息
            uid=uid,  # 绑定请求 id
            text=prompt,  # 消息列表
            sampling_params=SamplingParams(  # 构造采样参数
                ignore_eos=req.ignore_eos,  # 是否忽略 EOS
                max_tokens=req.max_tokens,  # 最大生成数
                temperature=req.temperature,  # 采样温度
                top_k=req.top_k,  # top-k
                top_p=req.top_p,  # nucleus 阈值
            ),
        )
    )

    async def _abort():  # 响应结束后的兜底清理
        # 请求结束后兜底中断，避免后端残留
        await state.abort_user(uid)  # 中止该请求

    return StreamingResponse(  # 返回 SSE 流式响应
        state.stream_generate(uid),  # 生成流
        media_type="text/event-stream",  # SSE 媒体类型
        background=BackgroundTask(lambda: _abort),  # 响应结束后执行清理
    )


async def shell():  # 交互式终端主循环
    """交互式终端：维护多轮对话历史，逐字打印流式输出。

    无返回值；通过 /exit 退出、/reset 清空历史，Ctrl-D 亦可退出。
    """
    commands = ["/exit", "/reset"]  # 支持的内置命令
    completer = WordCompleter(commands)  # 命令补全器
    session = PromptSession("$ ", completer=completer)  # 创建交互式会话，提示符为 $

    try:  # 捕获用户中断/EOF
        history: List[Tuple[str, str]] = []  # 多轮对话历史，元素为 (用户, 助手)
        while True:  # 常驻循环读取输入
            cmd = (await session.prompt_async()).strip()  # 异步读取一行并去空白
            if cmd == "":  # 空输入
                continue  # 忽略
            if cmd.startswith("/"):  # 内置命令
                if cmd == "/exit":  # 退出命令
                    return  # 结束 shell
                if cmd == "/reset":  # 重置命令
                    history = []  # 清空历史
                    continue  # 继续下一轮
                raise ValueError(f"Unknown command: {cmd}")  # 未知命令报错
            # 把历史对话展开成消息列表
            history_messages: List[Message] = []  # 历史消息容器
            for user_msg, assistant_msg in history:  # 遍历历史轮次
                history_messages.append(Message(role="user", content=user_msg))  # 追加用户消息
                history_messages.append(Message(role="assistant", content=assistant_msg))  # 追加助手消息
            # 发送到服务端
            req = OpenAICompletionRequest(  # 构造本轮请求
                model="",  # shell 模式不需要模型名
                messages=history_messages + [Message(role="user", content=cmd)],  # 历史 + 本轮输入
                max_tokens=ENV.SHELL_MAX_TOKENS.value,  # 最大生成数
                top_k=ENV.SHELL_TOP_K.value,  # top-k
                top_p=ENV.SHELL_TOP_P.value,  # nucleus 阈值
                temperature=ENV.SHELL_TEMPERATURE.value,  # 采样温度
                stream=True,  # 强制流式
            )
            cur_msg = ""  # 本轮累积的完整回复
            # 解析 SSE，逐段打印
            async for chunk in (await shell_completion(req)).body_iterator:  # 逐块读取 SSE 流
                msg = chunk.decode()  # type: ignore  # 字节块解码为文本
                assert msg.startswith("data: "), msg  # 校验 SSE 前缀
                msg = msg[6:]  # 去掉 "data: " 前缀
                assert msg.endswith("\n"), msg  # 校验行尾换行
                msg = msg[:-1]  # 去掉末尾换行
                if msg == "[DONE]":  # 结束哨兵
                    continue  # 跳过
                cur_msg += msg  # 累积正文
                print(msg, end="", flush=True)  # 立即打印增量
            print("", flush=True)  # 每个回复结束后换行
            history.append((cmd, cur_msg))  # 记录本轮对话
    except EOFError:  # 用户按下 Ctrl-D
        # 用户按下 Ctrl-D
        pass  # 正常退出
    finally:  # 无论如何都做清理
        print("Exiting shell...")  # 提示退出
        await asyncio.sleep(0.1)  # 稍等，让输出刷出
        get_global_state().shutdown()  # 关闭前端 ZMQ 队列
        # 然后杀掉所有子进程
        import psutil  # 进程管理库，用于清理子进程

        parent = psutil.Process()  # 当前进程
        for child in parent.children(recursive=True):  # 递归遍历所有子进程
            child.kill()  # 杀掉子进程


def run_api_server(config: ServerArgs, start_backend: Callable[[], None], run_shell: bool) -> None:  # 启动前端服务总入口
    """启动前端（FastAPI + uvicorn）或交互式 shell，并连接 tokenizer 进程。

    Args:
        config: 服务配置（host/port、ZMQ IPC 地址等）。
        start_backend: 启动后端子进程（TP 调度器 + tokenizer/detokenizer）的回调。
        run_shell: 为 True 时进入交互式 shell，而不是启动 uvicorn。

    返回:
        None：函数阻塞运行，直到服务/shell 结束。
    """

    global _GLOBAL_STATE  # 声明引用模块级单例

    if run_shell:  # shell 模式下
        assert not config.use_dummy_weight, "Shell mode does not support dummy weights."  # 不允许 dummy 权重

    host = config.server_host  # 监听地址
    port = config.server_port  # 监听端口

    assert _GLOBAL_STATE is None, "Global state is already initialized"  # 防止重复初始化
    _GLOBAL_STATE = FrontendManager(  # 构造并保存全局前端管理器
        config=config,  # 传入服务配置
        recv_tokenizer=ZmqAsyncPullQueue(  # 创建接收队列
            config.zmq_frontend_addr,  # tokenizer -> 前端地址
            create=True,  # 由前端负责创建
            decoder=BaseFrontendMsg.decoder,  # 消息解码器
        ),
        send_tokenizer=ZmqAsyncPushQueue(  # 创建发送队列
            config.zmq_tokenizer_addr,  # 前端 -> tokenizer 地址
            create=config.frontend_create_tokenizer_link,  # 是否由前端创建链路
            encoder=BaseTokenizerMsg.encoder,  # 消息编码器
        ),
    )

    # 启动后端子进程
    start_backend()  # 调用回调启动调度器与 tokenizer/detokenizer

    logger.info(f"API server is ready to serve on {host}:{port}")  # 记录服务就绪
    if not run_shell:  # 普通服务模式
        uvicorn.run(app, host=host, port=port)  # 启动 ASGI 服务器
    else:  # shell 模式
        asyncio.run(shell())  # 运行交互式终端
