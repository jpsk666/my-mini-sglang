"""离线推理入口：不走 HTTP / ZMQ，直接在 Python 进程中批量生成。

继承 ``Scheduler`` 并重写消息收发的两个钩子，把内存中的待处理请求当成
“消息”喂给调度器，从而实现同步的 ``generate`` 调用。

用法：
    llm = LLM("Qwen/Qwen3-1.7B")
    llm.generate(["你好"], SamplingParams(max_tokens=32))
"""

from __future__ import annotations  # 启用延迟注解，允许前向引用类型

from dataclasses import dataclass  # 数据类装饰器，简化请求状态容器
from typing import Dict, List, Tuple  # 容器类型注解

import torch  # PyTorch 张量，用于承载 input_ids
from minisgl.core import SamplingParams  # 采样参数（max_tokens、temperature 等）
from minisgl.distributed import DistributedInfo  # 分布式信息，离线模式固定为单卡 rank 0
from minisgl.message import (  # 后端消息类型：基类、解码结果、用户请求
    BaseBackendMsg,  # 后端消息基类
    DetokenizeMsg,  # 调度器产出的单个新 token
    UserMsg,  # 一条新的用户请求
)
from minisgl.scheduler import Scheduler, SchedulerConfig  # 调度器主体及其配置


class RequestAllFinished(Exception):  # 自定义异常，作为跳出常驻调度循环的信号
    """所有请求都已完成，用于跳出常驻调度循环。"""  # 由 offline_receive_msg 抛出

    pass  # 空实现，仅用作控制流信号


@dataclass  # 数据类：按 uid 保存单个请求的 token 记录
class RequestStatus:  # 单个请求的输入/输出 token 追踪
    """单个请求的输入/输出 token 记录。

    input_ids：输入 token 列表（字符串 prompt 会被预编码后存入）。
    output_ids：已生成（不含 EOS）的 token 列表。
    """

    uid: int  # 请求唯一编号
    input_ids: List[int]  # 输入 token 序列
    output_ids: List[int]  # 已生成的输出 token 序列


class LLM(Scheduler):  # 离线批量生成器，复用 Scheduler 的调度逻辑
    """离线批量生成器（单卡），通过内存消息驱动调度器完成同步生成。"""  # 不启动 ZMQ/HTTP 服务

    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):  # 构造离线 LLM
        """初始化离线 LLM。

        参数：
            model_path：模型权重路径或 HuggingFace 标识。
            dtype：模型计算精度，默认 bfloat16。
            **kwargs：透传给 SchedulerConfig 的其余参数。
        """
        # 离线模式：不创建 ZMQ 队列，消息收发由本类重写
        config = SchedulerConfig(  # 构造调度器配置
            model_path=model_path,  # 模型路径
            tp_info=DistributedInfo(0, 1),  # 离线模式固定单卡，rank 0 / size 1
            dtype=dtype,  # 计算精度
            offline_mode=True,  # 标记离线模式，跳过 ZMQ 初始化
            **kwargs,  # 其余可选参数
        )
        super().__init__(config)  # 交给父类 Scheduler 完成模型与缓存初始化
        self.pending_requests: List[Tuple[List[int] | str, SamplingParams]] = []  # 待提交请求队列，元素为 (prompt, 采样参数)
        self.status_map: Dict[int, RequestStatus] = {}  # uid -> 请求状态，收集生成结果
        self.counter = 0  # 下一个可用 uid 计数器

    def _tokenize_one(self, prompt: List[int] | str) -> torch.Tensor:  # 把单条 prompt 规整为 int32 张量
        """把字符串或 token 列表转成 int32 CPU 一维张量。

        参数：prompt 为原始字符串或已编码的 token 列表。
        返回：形状 [n] 的 int32 CPU 张量。
        """
        if isinstance(prompt, str):  # 字符串分支：交给 tokenizer 编码
            return self.tokenizer.encode(prompt, return_tensors="pt").view(-1).to(torch.int32)  # 编码后展平并转 int32
        else:  # 已是 token 列表的分支
            return torch.tensor(prompt, dtype=torch.int32, device="cpu")  # 直接构造 int32 CPU 张量

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:  # 重写调度器的收消息钩子
        """把 pending 请求转成 UserMsg；预算用完或全部提交后退出。

        参数：blocking 为真且已无待处理请求时，抛出 RequestAllFinished 以结束循环。
        返回：本轮要交给调度器的消息列表，元素为 UserMsg。
        """
        if blocking and len(self.pending_requests) == 0:  # 阻塞取消息却没有待处理请求，说明全部完成
            raise RequestAllFinished()  # 抛出信号，跳出 run_forever
        results: List[BaseBackendMsg] = []  # 本轮产出的消息列表
        added, sum_input_len = 0, 0  # 本轮已提交条数与已累计输入 token 数
        for tokens_or_prompt, sampling_params in self.pending_requests:  # 依次处理待提交请求
            # 单轮最多提交 prefill_budget 个输入 token
            if sum_input_len >= self.prefill_budget:  # 达到本批 token 预算则停止
                break  # 剩余请求留到下一轮
            input_ids = self._tokenize_one(tokens_or_prompt)  # 把 prompt 规整成 int32 张量
            sum_input_len += len(input_ids)  # 累加本批输入 token 数
            uid, added = self.counter + added, added + 1  # 计算本条 uid 并推进条数
            results.append(UserMsg(uid=uid, input_ids=input_ids, sampling_params=sampling_params))  # 包装成 UserMsg
            self.status_map[uid] = RequestStatus(  # 记录该请求的输入，供后续解码与结果回填
                uid=uid,  # 请求编号
                input_ids=(  # 记录原始输入，便于返回时对照
                    input_ids.tolist() if isinstance(tokens_or_prompt, str) else tokens_or_prompt  # 字符串 case 存编码后的 id
                ),
                output_ids=[],  # 输出初始为空
            )
        self.counter += added  # 推进全局 uid 计数器
        self.pending_requests = self.pending_requests[added:]  # 移除本轮已提交的请求
        return results  # 返回本轮消息

    def offline_send_result(self, reply: List[DetokenizeMsg]) -> None:  # 重写调度器的回结果钩子
        """收集生成结果；EOS 不写入输出。

        参数：reply 为本轮调度器产出的 token 消息列表。
        返回：None；副作用是把非 EOS token 追加到对应请求状态。
        """
        for msg in reply:  # 逐条处理生成的 token
            status = self.status_map[msg.uid]  # 取出对应请求的状态
            if not (msg.finished and msg.next_token == self.eos_token_id):  # 结束标记为 EOS 时不记录
                status.output_ids.append(msg.next_token)  # 追加有效的输出 token

    def generate(  # 批量生成的同步入口
        self,  # 实例自身
        prompts: List[str] | List[List[int]],  # 字符串或 token 列表形式的多个 prompt
        sampling_params: List[SamplingParams] | SamplingParams,  # 单个参数或与 prompt 等长的参数列表
    ) -> List[Dict[str, str | List[int]]]:  # 每个元素形如 {"text": str, "token_ids": List[int]}
        """批量生成并返回文本与 token。

        参数：
            prompts：多个提示词，元素可为 str 或 List[int]。
            sampling_params：单个共享参数，或与 prompts 一一对应的参数列表。
        返回示例：
            [
                {"text": "你好！", "token_ids": [151644, 872, ...]},
                ...
            ]
        """
        # 每次调用都重置状态
        self.pending_requests = []  # 清空上一轮遗留请求
        self.status_map = {}  # 清空上一轮状态
        self.counter = 0  # uid 从 0 重新计数
        # 允许只传一个 SamplingParams 给所有 prompt
        if isinstance(sampling_params, SamplingParams):  # 单参数需要扩展成与 prompt 等长
            sampling_params = [sampling_params] * len(prompts)  # 复制同一参数给每个 prompt
        for prompt, sp in zip(prompts, sampling_params):  # 组装待提交队列
            self.pending_requests.append((prompt, sp))  # 追加 (prompt, 参数)
        try:  # 常驻调度循环需要靠异常跳出
            # 常驻循环，直到所有请求完成抛异常
            self.run_forever()  # 驱动调度器处理完全部请求
        except RequestAllFinished:  # 全部请求完成时的正常退出信号
            pass  # 吞掉异常，继续收集结果
        results: List[Dict[str, str | List[int]]] = []  # 最终结果列表
        for i in range(len(prompts)):  # 按请求顺序整理输出
            status = self.status_map[i]  # uid 从 0 递增，与 prompts 下标对应
            output_text = self.tokenizer.decode(status.output_ids)  # 把输出 token 解码成文本
            results.append({"text": output_text, "token_ids": status.output_ids})  # 组装 {文本, token 列表}
        return results  # 返回批量生成结果
