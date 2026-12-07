"""采样器模块：把 logits 转成下一个 token。

支持 greedy（argmax）与 temperature / top-k / top-p 采样，
具体 kernel 由 flashinfer.sampling 提供。
"""

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的类型

from dataclasses import dataclass  # 数据类装饰器，简化参数容器定义
from typing import TYPE_CHECKING, List  # 仅类型检查常量与列表类型注解

import torch  # PyTorch 主库，负责张量与 CUDA 操作
from minisgl.utils import is_sm90_supported, nvtx_annotate  # 架构判断与 NVTX 性能标记装饰器

if TYPE_CHECKING:  # 仅在类型检查阶段导入，避免运行时依赖
    from minisgl.core import Batch  # batch 类型，仅用于类型注解


@dataclass  # 自动生成 __init__，便于按字段构造批量采样参数
class BatchSamplingArgs:  # 一个 batch 的采样参数容器
    """一个 batch 的采样参数（按请求打包成张量）。

    temperatures: [batch] float32；None 表示整个 batch 都用 greedy
    top_k       : [batch] int32；None 表示不启用 top-k
    top_p       : [batch] float32；None 表示不启用 top-p
    """

    temperatures: torch.Tensor | None  # [batch] float32 温度；None 表示全 greedy
    top_k: torch.Tensor | None = None  # [batch] int32 top-k；None 表示不启用
    top_p: torch.Tensor | None = None  # [batch] float32 top-p；None 表示不启用


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:  # 列表异步上传到 GPU
    """把 Python 列表经 pinned memory 异步拷到 GPU。

    返回：指定 dtype/device 的 1 维张量，形状 [len(data)]。
    """
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)  # 固定内存中转后非阻塞拷贝


def sample_impl(  # 根据启用项选择 flashinfer 采样 kernel
    logits: torch.Tensor,  # [batch, vocab_size] 原始 logits
    temperatures: torch.Tensor,  # [batch] 温度
    top_k: torch.Tensor | int | None,  # [batch] 或标量 top-k
    top_p: torch.Tensor | float | None,  # [batch] 或标量 top-p
) -> torch.Tensor:  # 返回 [batch] 的 token id 张量
    """按是否启用 top-k/top-p 选择对应的 flashinfer kernel。

    返回: [batch] 采样出的 token id
    """
    import flashinfer.sampling as sampling  # 延迟导入 flashinfer 采样算子

    # 先做 temperature softmax（Hopper 上启用 PDL）
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())  # 温度缩放后转概率分布
    if top_k is None and top_p is None:  # 纯 temperature 采样
        return sampling.sampling_from_probs(probs)  # 直接从概率分布采样

    if top_p is None:  # 仅启用 top-k
        assert top_k is not None  # 类型收窄，确保 top_k 存在
        return sampling.top_k_sampling_from_probs(probs, top_k)  # 走 top-k 采样 kernel

    if top_k is None:  # 仅启用 top-p
        assert top_p is not None  # 类型收窄，确保 top_p 存在
        return sampling.top_p_sampling_from_probs(probs, top_p)  # 走 top-p 采样 kernel

    assert top_k is not None and top_p is not None  # 类型收窄，确认两者都存在
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)  # 同时启用 top-k 与 top-p


@dataclass  # 自动生成初始化，字段即采样所需设备与词表信息
class Sampler:  # 批量采样器
    """批量采样器。"""  # 负责 prepare 打包参数与 sample 执行采样两步

    device: torch.device  # 采样张量所在设备
    vocab_size: int  # 词表大小，用于把“不限制”的 top-k 归一

    def prepare(self, batch: Batch) -> BatchSamplingArgs:  # 把各请求采样参数打包成批量张量
        """把各请求的 SamplingParams 打包成批量张量。

        全是 greedy 时返回 temperatures=None，走更快的 argmax 路径。

        返回：BatchSamplingArgs，张量字段形状均为 [batch]。
        """
        params = [r.sampling_params for r in batch.reqs]  # 收集每个请求的采样参数
        if all(p.is_greedy for p in params):  # 全部为 greedy 时无需构造张量
            return BatchSamplingArgs(temperatures=None)  # 走 argmax 快速路径

        # 避免除零 / 非法概率
        MIN_P = MIN_T = 1e-6  # 温度与概率的下限
        # greedy 请求用极小 temperature 近似确定性
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]  # 逐请求取温度并夹到下限
        # top_k < 1 表示不限制，取 vocab_size
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]  # 逐请求解析 top-k
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]  # 逐请求把 top-p 夹到 (0, 1]
        temperatures = make_device_tensor(ts, torch.float32, self.device)  # 上传温度张量
        top_k, top_p = None, None  # 默认不启用 top-k/top-p
        # 只有确实需要时才传 top-k/top-p 张量，减少 kernel 分支
        if any(k != self.vocab_size for k in top_ks):  # 存在真正限制的 top-k
            top_k = make_device_tensor(top_ks, torch.int32, self.device)  # 上传 top-k 张量
        if any(p < 1.0 for p in top_ps):  # 存在真正限制的 top-p
            top_p = make_device_tensor(top_ps, torch.float32, self.device)  # 上传 top-p 张量
        return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p)  # 打包返回

    @nvtx_annotate("Sampler")  # 在 NVTX 时间线上标记采样区间
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:  # 执行采样
        """logits: [batch, vocab_size] -> token ids: [batch]"""  # 返回每个请求采样出的下一个 token
        with torch.cuda.nvtx.range("Sampler"):  # 标记 NVTX 区间，便于性能分析
            if args.temperatures is None:  # 全 greedy 路径，走更快的 argmax
                return torch.argmax(logits, dim=-1)  # 取每行最大概率下标
            return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)  # 走 flashinfer 采样
