"""离线推理入口：不走 HTTP / ZMQ，直接在 Python 中批量生成。

用法：
    llm = LLM("Qwen/Qwen3-1.7B")
    llm.generate(["你好"], SamplingParams(max_tokens=32))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.message import (
    BaseBackendMsg,
    DetokenizeMsg,
    UserMsg,
)
from minisgl.scheduler import Scheduler, SchedulerConfig


class RequestAllFinished(Exception):
    """所有请求都已完成，用于跳出常驻调度循环。"""

    pass


@dataclass
class RequestStatus:
    """单个请求的输入/输出 token 记录。"""

    uid: int
    input_ids: List[int]
    output_ids: List[int]


class LLM(Scheduler):
    """离线批量生成器（单卡）。"""

    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        # 离线模式：不创建 ZMQ 队列，消息收发由本类重写
        config = SchedulerConfig(
            model_path=model_path,
            tp_info=DistributedInfo(0, 1),
            dtype=dtype,
            offline_mode=True,
            **kwargs,
        )
        super().__init__(config)
        self.pending_requests: List[Tuple[List[int] | str, SamplingParams]] = []
        self.status_map: Dict[int, RequestStatus] = {}
        self.counter = 0

    def _tokenize_one(self, prompt: List[int] | str) -> torch.Tensor:
        """把字符串或 token 列表转成 int32 CPU 张量。"""
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt, return_tensors="pt").view(-1).to(torch.int32)
        else:
            return torch.tensor(prompt, dtype=torch.int32, device="cpu")

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """把 pending 请求转成 UserMsg；预算用完或全部提交后退出。"""
        if blocking and len(self.pending_requests) == 0:
            raise RequestAllFinished()
        results: List[BaseBackendMsg] = []
        added, sum_input_len = 0, 0
        for tokens_or_prompt, sampling_params in self.pending_requests:
            # 单轮最多提交 prefill_budget 个输入 token
            if sum_input_len >= self.prefill_budget:
                break
            input_ids = self._tokenize_one(tokens_or_prompt)
            sum_input_len += len(input_ids)
            uid, added = self.counter + added, added + 1
            results.append(UserMsg(uid=uid, input_ids=input_ids, sampling_params=sampling_params))
            self.status_map[uid] = RequestStatus(
                uid=uid,
                input_ids=(
                    input_ids.tolist() if isinstance(tokens_or_prompt, str) else tokens_or_prompt
                ),
                output_ids=[],
            )
        self.counter += added
        self.pending_requests = self.pending_requests[added:]
        return results

    def offline_send_result(self, reply: List[DetokenizeMsg]) -> None:
        """收集生成结果；EOS 不写入输出。"""
        for msg in reply:
            status = self.status_map[msg.uid]
            if not (msg.finished and msg.next_token == self.eos_token_id):
                status.output_ids.append(msg.next_token)

    def generate(
        self,
        prompts: List[str] | List[List[int]],
        sampling_params: List[SamplingParams] | SamplingParams,
    ) -> List[Dict[str, str | List[int]]]:
        """批量生成。

        返回示例：
            [
                {"text": "你好！", "token_ids": [151644, 872, ...]},
                ...
            ]
        """
        # 每次调用都重置状态
        self.pending_requests = []
        self.status_map = {}
        self.counter = 0
        # 允许只传一个 SamplingParams 给所有 prompt
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.pending_requests.append((prompt, sp))
        try:
            # 常驻循环，直到所有请求完成抛异常
            self.run_forever()
        except RequestAllFinished:
            pass
        results: List[Dict[str, str | List[int]]] = []
        for i in range(len(prompts)):
            status = self.status_map[i]
            output_text = self.tokenizer.decode(status.output_ids)
            results.append({"text": output_text, "token_ids": status.output_ids})
        return results
