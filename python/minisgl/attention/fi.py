"""基于 FlashInfer 的注意力后端。

FlashInfer 把 attention 拆成两步：

1. ``plan()``：根据 batch 长度信息规划 kernel 参数（只在元数据变化时执行）；
2. ``run()``：用规划好的参数执行 attention。

本文件还实现了 decode 阶段的 CUDA Graph 捕获，避免每次重复 plan/launch 的开销。
"""

from __future__ import annotations  # 启用延迟注解求值

import math  # 用于计算 2 的幂与 log2
from dataclasses import dataclass  # dataclass 装饰器，简化元数据类声明
from functools import cached_property  # 只计算一次的属性缓存
from typing import TYPE_CHECKING, Dict, List, Literal  # 类型注解工具

import torch  # 张量运算与 GPU 数据搬运
from minisgl.core import Batch, get_global_ctx  # Batch 数据结构与全局上下文
from minisgl.distributed import get_tp_info  # 获取张量并行信息（rank / world size）
from minisgl.env import ENV  # 环境变量配置（如强制 tensor core）
from minisgl.utils import div_even, init_logger  # 整除工具与日志器初始化

from .base import BaseAttnBackend, BaseAttnMetadata  # 后端与元数据基类
from .utils import BaseCaptureData  # CUDA Graph 捕获 buffer 基类

if TYPE_CHECKING:  # 仅在类型检查时导入 FlashInfer 类型
    from flashinfer import (  # FlashInfer 的 wrapper 类型，仅用于注解
        BatchDecodeWithPagedKVCacheWrapper,  # decode wrapper
        BatchPrefillWithPagedKVCacheWrapper,  # prefill wrapper
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,  # 支持 CUDA Graph 的 decode wrapper
    )
    from minisgl.models import ModelConfig  # 模型配置类型


def _next_power_of_2(n: int) -> int:  # 求 >= n 的最小 2 的幂
    """返回 >= n 的最小 2 的幂。

    示例：_next_power_of_2(5) -> 8
    """
    if n <= 1:  # 0 或 1 直接返回 1
        return 1  # 最小有效长度为 1
    return 1 << math.ceil(math.log2(n))  # 向上取整 log2 后左移，得到 2 的幂


logger = init_logger(__name__)  # 本模块日志器


@dataclass  # 自动生成构造方法
class FICaptureData(BaseCaptureData):  # FlashInfer 的 CUDA Graph buffer
    """FlashInfer 的 CUDA Graph buffer。

    FlashInfer 的 wrapper 直接复用其中的 seq_lens / page_table，
    因此用属性暴露成更直观的名字。
    """

    @property  # 以属性形式暴露 seq_lens
    def one_tensor(self) -> torch.Tensor:  # last_page_len 的别名
        # last_page_len 在 page_size=1 时恒为 1
        return self.seq_lens  # 复用 seq_lens 存储全 1 向量

    @property  # 以属性形式暴露 page_table
    def indices(self) -> torch.Tensor:  # 扁平化 page 索引的别名
        # FlashInfer 用扁平化的 page 索引
        return self.page_table  # 复用 page_table 存储扁平索引


@dataclass  # 自动生成构造方法
class FIMetadata(BaseAttnMetadata):  # FlashInfer 的 batch 元数据
    """FlashInfer 的 batch 元数据。

    多数字段同时保留 CPU（plan 需要）和 GPU（run 需要）两份：
    cu_seqlens_q_cpu  : [bs+1] int32，query 长度前缀和（CPU）
    cu_seqlens_k_cpu  : [bs+1] int32，KV 长度前缀和（CPU）
    cu_seqlens_q_gpu  : 同上，GPU 版本
    indices           : [total_pages] int32，扁平化 page 编号（GPU）
    last_page_len_cpu : [bs] int32，每请求最后一页的有效长度
    seq_lens_cpu      : [bs] int32，每请求 KV 长度（CPU）
    """

    # fmt: off
    cu_seqlens_q_cpu:   torch.Tensor  # 在 CPU 上  # Query 长度前缀和（plan 用）
    cu_seqlens_k_cpu:   torch.Tensor  # 在 CPU 上  # KV 长度前缀和（plan 用）
    cu_seqlens_q_gpu:   torch.Tensor  # 在 GPU 上  # Query 长度前缀和（run 用）
    indices:            torch.Tensor  # 在 GPU 上  # 扁平的物理页索引
    last_page_len_cpu:  torch.Tensor  # 在 CPU 上  # 每请求最后一页有效长度
    num_qo_heads:       int  # 本 rank 的 Q 头数
    num_kv_heads:       int  # 本 rank 的 KV 头数
    head_dim:           int  # 每个头的维度
    page_size:          Literal[1]    # 目前只支持 page_size=1  # 页大小
    pos_encoding_mode:  str  # 位置编码模式（此处为 NONE）
    seq_lens_cpu:       torch.Tensor  # 在 CPU 上  # 每请求 KV 长度（plan 用）
    dtype:              torch.dtype  # KV cache 数据类型
    wrapper:            BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper  # prefill 或 decode wrapper
    initialized:        bool = False  # 是否已完成 plan
    # fmt: on

    def __post_init__(self) -> None:  # 构造后校验字段合法性
        # FlashInfer 路径目前只支持 page_size=1
        assert self.page_size == 1, "Currently only page_size=1 is supported."  # 仅支持 page_size=1
        # CPU 字段和 GPU 字段的位置必须符合预期
        assert (  # 校验各张量确实位于预期的 CPU/GPU
            self.cu_seqlens_k_cpu.is_cpu  # KV 前缀和在 CPU
            and self.cu_seqlens_q_cpu.is_cpu  # Query 前缀和在 CPU
            and self.cu_seqlens_q_gpu.is_cuda  # Query 前缀和在 GPU
            and self.indices.is_cuda  # 页索引在 GPU
            and self.last_page_len_cpu.is_cpu  # 末页长度在 CPU
            and self.seq_lens_cpu.is_cpu  # KV 长度在 CPU
        )

    def get_last_indices(self, bs: int) -> torch.Tensor:  # 取每个请求最后一个 query token 的下标
        """每个请求最后一个 query token 的下标，例如 [4, 8]。"""
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1  # 前缀和区间末元素减 1


class FlashInferBackend(BaseAttnBackend):  # FlashInfer 后端实现
    """FlashInfer 注意力后端（prefill / decode 各有 wrapper）。"""

    def __init__(self, config: ModelConfig) -> None:  # 初始化 workspace、wrapper 与 graph 状态
        from flashinfer import (  # 延迟导入 FlashInfer wrapper
            BatchDecodeWithPagedKVCacheWrapper,  # decode wrapper
            BatchPrefillWithPagedKVCacheWrapper,  # prefill wrapper
        )

        self.config = config  # 保存模型配置
        self.kvcache = get_global_ctx().kv_cache  # 物理 KV cache 池
        self.device = self.kvcache.device  # 目标 GPU 设备
        # FlashInfer 需要一块固定的 workspace（128 MiB）
        self.float_workspace_buffer = torch.empty(  # 分配 float workspace
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device  # 128 MiB uint8
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(  # 构造 prefill wrapper
            self.float_workspace_buffer,  # 共用 workspace
            kv_layout="NHD",  # KV 内存布局
            backend="fa2",  # flashinfer 的 fa3 较慢，这里用 fa2
        )
        self.decode_wrappers = BatchDecodeWithPagedKVCacheWrapper(  # 构造 decode wrapper
            self.float_workspace_buffer,  # 共用 workspace
            use_tensor_cores=self.use_tensor_cores,  # 是否启用 tensor core
            kv_layout="NHD",  # KV 内存布局
            backend="fa2",  # 使用 fa2 后端
        )

        # 复用 prefill wrapper 内部的 int workspace，避免重复分配
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer  # 取 prefill 的 int workspace
        self.decode_wrappers._int_workspace_buffer = self.int_workspace_buffer  # 让 decode 复用同一块

        # 本 rank 负责的 Q/KV 头数（与权重切分保持一致）
        tp_size = get_tp_info().size  # 张量并行 world size
        self.qo_head_local = div_even(self.config.num_qo_heads, tp_size)  # 本地 Q 头数
        self.kv_head_local = div_even(self.config.num_kv_heads, tp_size, allow_replicate=True)  # 本地 KV 头数（允许复制）

        # page_size=1 时 last_page_len 恒为 1，可复用一个 pinned ones 向量
        self.cached_ones_cpu: torch.Tensor = torch.tensor([], dtype=torch.int32, pin_memory=True)  # 空的 pinned 全 1 缓存
        # CUDA Graph 相关状态
        self.capture_bs: List[int] = []  # 需要捕获的 batch size 列表
        self.max_graph_bs = 0  # graph 支持的最大 batch size
        self.graph_wrappers: Dict[int, CUDAGraphBatchDecodeWithPagedKVCacheWrapper] = {}  # 每个 batch size 对应的 graph wrapper
        self.capture: FICaptureData | None = None  # CUDA Graph buffer，未初始化时为 None
        # 用于等待上一次 plan 的异步 H2D 拷贝完成
        self.last_event = torch.cuda.Event()  # 创建 CUDA 事件
        self.last_event.record()  # 立即记录一次，作为初始已完成状态

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:  # 对同一份元数据只 plan 一次
        """对同一份元数据只执行一次 plan()。

        plan 内部会复用 pinned host buffer 并发起异步 H2D 拷贝；
        在它会覆盖 host buffer 之前，先等上一次拷贝完成。
        """
        if metadata.initialized:  # 已 plan 过则直接返回
            return  # 避免重复规划

        from flashinfer import BatchDecodeWithPagedKVCacheWrapper  # 延迟导入用于类型判断

        metadata.initialized = True  # 标记为已规划
        # 等待上一轮 plan 的 H2D 拷贝结束
        self.last_event.synchronize()  # 同步等待上一次拷贝完成
        if isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):  # decode wrapper 的 plan 参数
            # decode wrapper：用 indptr/indices/last_page_len 描述 paged KV
            metadata.wrapper.plan(  # 规划 decode kernel
                indptr=metadata.cu_seqlens_k_cpu,  # KV 长度前缀和（CPU）
                indices=metadata.indices,  # 扁平页索引
                last_page_len=metadata.last_page_len_cpu,  # 末页有效长度
                num_qo_heads=metadata.num_qo_heads,  # Q 头数
                num_kv_heads=metadata.num_kv_heads,  # KV 头数
                head_dim=metadata.head_dim,  # 头维度
                page_size=metadata.page_size,  # 页大小
                pos_encoding_mode=metadata.pos_encoding_mode,  # 位置编码模式
                seq_lens=metadata.seq_lens_cpu,  # 每请求 KV 长度
                data_type=metadata.dtype,  # 数据类型
                q_data_type=metadata.dtype,  # Q 数据类型
                kv_data_type=metadata.dtype,  # KV 数据类型
                non_blocking=True,  # 允许异步 H2D 拷贝
            )
        else:  # prefill wrapper 的 plan 参数
            # prefill wrapper：额外需要 qo_indptr 描述 query 分段
            metadata.wrapper.plan(  # 规划 prefill kernel
                qo_indptr=metadata.cu_seqlens_q_cpu,  # Query 长度前缀和（CPU）
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,  # KV 长度前缀和（CPU）
                paged_kv_indices=metadata.indices,  # 扁平页索引
                paged_kv_last_page_len=metadata.last_page_len_cpu,  # 末页有效长度
                num_qo_heads=metadata.num_qo_heads,  # Q 头数
                num_kv_heads=metadata.num_kv_heads,  # KV 头数
                head_dim_qk=metadata.head_dim,  # QK 头维度
                page_size=metadata.page_size,  # 页大小
                pos_encoding_mode=metadata.pos_encoding_mode,  # 位置编码模式
                seq_lens=metadata.seq_lens_cpu,  # 每请求 KV 长度
                q_data_type=metadata.dtype,  # Q 数据类型
                kv_data_type=metadata.dtype,  # KV 数据类型
                non_blocking=True,  # 允许异步 H2D 拷贝
                causal=True,  # 使用 causal 掩码
            )
        # 记录本次 plan 的完成事件，供下一次等待
        self.last_event.record()  # 记录事件完成点

    def _get_ones_cpu(self, bs: int) -> torch.Tensor:  # 取长度为 bs 的全 1 pinned 向量
        """返回长度为 bs 的全 1 pinned 向量（按 2 的幂扩容并缓存）。"""
        if bs <= len(self.cached_ones_cpu):  # 缓存足够长则直接切片
            return self.cached_ones_cpu[:bs]  # 返回前 bs 个元素
        # 扩容到下一个 2 的幂，避免频繁分配
        next_len = _next_power_of_2(bs)  # 计算新的缓存长度
        self.cached_ones_cpu = torch.ones(next_len, dtype=torch.int32, pin_memory=True)  # 分配新的 pinned 全 1 向量
        return self.cached_ones_cpu[:bs]  # 返回前 bs 个元素

    def forward(  # 执行 attention 并写入当前 K/V
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        """把 K/V 写入 paged cache 后调用 FlashInfer wrapper。"""

        def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:  # 按 page=1 展平
            # [num_pages, page_size, heads, dim] -> [num_pages*page_size, 1, heads, dim]
            return cache.view(-1, 1, cache.shape[2], cache.shape[3])  # 合并页维与页内槽位维

        metadata = batch.attn_metadata  # 取本 batch 的元数据
        assert isinstance(metadata, FIMetadata)  # 确保元数据类型正确
        # 首次使用该元数据时执行 plan
        self._initialize_metadata_once(metadata)  # 按需完成 kernel 规划
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)  # 散射写入当前层 KV cache
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))  # 取当前层 K/V cache
        kv_cache = (_flatten_cache(kv_cache[0]), _flatten_cache(kv_cache[1]))  # 展平成 FlashInfer 期望的形状
        return metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)  # 执行 attention，返回输出

    def prepare_metadata(self, batch: Batch) -> None:  # 构造 CPU/GPU 双份元数据
        """构造 FlashInfer 所需的 CPU/GPU 双份元数据。"""
        reqs = batch.padded_reqs  # 取出补齐后的请求列表

        padded_size = len(reqs)  # 补齐后的 batch size
        seqlens_q = [req.extend_len for req in reqs]  # 每请求 query 长度
        seqlens_k = [req.device_len for req in reqs]  # 每请求 KV 总长度
        cached_lens = [req.cached_len for req in reqs]  # 每请求已缓存长度
        max_seqlen_q = max(seqlens_q)  # 本 batch 最大 query 长度
        # CPU 侧元数据放 pinned memory，便于异步拷贝
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}  # pinned CPU 张量参数

        device = self.device  # 目标 GPU 设备
        seq_len_cpu = torch.tensor(seqlens_k, **CPU_KWARGS)  # 在 pinned CPU 上构造 KV 长度向量
        cu_seqlens_k_cpu = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)  # KV 长度前缀和（CPU）
        if max_seqlen_q == 1:  # decode：每个请求 1 个 query
            cu_seqlens_q_cpu = torch.arange(0, padded_size + 1, **CPU_KWARGS)  # 生成 0..bs 递增序列
        elif all(l == 0 for l in cached_lens):  # prefill 且无 cache 命中
            cu_seqlens_q_cpu = cu_seqlens_k_cpu  # query 覆盖全部 KV
        else:  # 部分命中的 extend prefill
            cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)  # 按 query 长度构造前缀和

        page_table = get_global_ctx().page_table  # 全局 page table（page_size=1 维护）
        batch.attn_metadata = FIMetadata(  # 组装并挂到 batch 上
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,  # Query 长度前缀和（CPU）
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,  # KV 长度前缀和（CPU）
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(device, non_blocking=True),  # Query 前缀和（GPU）
            # 把各请求的 page 表拼成一维 ragged 索引
            indices=torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs]),  # 拼接各请求页索引
            # page_size=1，因此 last_page_len 全是 1
            last_page_len_cpu=self._get_ones_cpu(padded_size),  # 末页长度全为 1
            num_qo_heads=self.qo_head_local,  # 本 rank Q 头数
            num_kv_heads=self.kv_head_local,  # 本 rank KV 头数
            head_dim=self.config.head_dim,  # 头维度
            page_size=1,  # 仅支持 page_size=1
            pos_encoding_mode="NONE",  # RoPE 已在 AttentionLayer 中完成
            seq_lens_cpu=seq_len_cpu,  # 每请求 KV 长度（CPU）
            dtype=self.kvcache.dtype,  # KV cache 数据类型
            # decode 与 prefill 使用不同 wrapper
            wrapper=self.decode_wrappers if batch.is_decode else self.prefill_wrapper,  # 按阶段选择 wrapper
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:  # 初始化 graph buffer
        """预分配 CUDA Graph buffer。"""
        assert self.capture is None, "Capture already initialized."  # 只允许初始化一次
        max_bs = max(bs_list)  # 需要支持的最大 batch size
        capture = FICaptureData.create(max_bs, max_seq_len, self.kvcache.device)  # 分配固定形状 buffer
        # 扁平化成一维，作为 ragged page indices 使用
        capture.page_table = capture.page_table.view(-1)  # 将二维页表展平为一维索引
        self.max_graph_bs = max_bs  # 记录最大 batch size
        self.capture = capture  # 保存 buffer 引用
        self.capture_bs = sorted(bs_list)  # 记录可捕获的 batch size（排序便于查找）

    @cached_property  # 只计算一次并缓存
    def use_tensor_cores(self) -> bool:  # 是否使用 tensor core 版 decode kernel
        """是否使用 tensor core 版 decode kernel。

        默认在 GQA 比例 >= 4 时启用；可用环境变量强制覆盖。
        """
        if (overriden_value := ENV.FLASHINFER_USE_TENSOR_CORES.value) is not None:  # 环境变量可强制覆盖
            logger.warning(f"Overriding FlashInfer tensor core usage to {overriden_value}")  # 记录覆盖行为
            return overriden_value  # 返回环境变量指定的值
        GQA = self.config.num_qo_heads // self.config.num_kv_heads  # 计算 GQA 分组比
        return GQA >= 4  # 分组比足够大时启用 tensor core

    def prepare_for_capture(self, batch: Batch) -> None:  # 为指定 batch size 创建 graph wrapper 并 plan
        """为某个 batch size 创建专用的 CUDA Graph wrapper 并完成 plan。"""
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper  # 延迟导入 graph wrapper

        bs = batch.size  # 当前 batch size
        assert bs in self.capture_bs and bs not in self.graph_wrappers and self.capture  # 校验 size 可用且未重复创建
        capture = self.capture  # 取已分配的 capture buffer
        self.graph_wrappers[bs] = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(  # 构造该 size 的 graph wrapper
            self.float_workspace_buffer,  # 共用 float workspace
            kv_layout="NHD",  # KV 内存布局
            use_tensor_cores=self.use_tensor_cores,  # 是否启用 tensor core
            # 直接复用 capture buffer 的切片，保证地址固定
            indptr_buffer=capture.cu_seqlens_k[: bs + 1],  # KV 前缀和切片
            indices_buffer=capture.indices,  # 页索引 buffer
            last_page_len_buffer=capture.one_tensor[:bs],  # 末页长度切片
        )
        self.graph_wrappers[bs]._backend = "fa2"  # 强制使用 fa2 后端
        self.graph_wrappers[bs]._int_workspace_buffer = self.int_workspace_buffer  # 复用 int workspace
        self.prepare_metadata(batch)  # 为当前 batch 生成元数据
        metadata = batch.attn_metadata  # 取刚生成的元数据
        assert isinstance(metadata, FIMetadata)  # 确保元数据类型正确
        metadata.wrapper = self.graph_wrappers[bs]  # 绑定专用 graph wrapper
        self._initialize_metadata_once(metadata)  # 完成 plan（捕获前规划一次）

    def prepare_for_replay(self, batch: Batch) -> None:  # 重放前选择 wrapper 并 plan
        """重放前选择对应 batch size 的 wrapper 并完成 plan。"""
        metadata, bs = batch.attn_metadata, batch.padded_size  # 取元数据与补齐后的 batch size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized  # 元数据须未规划过
        assert self.capture is not None and bs in self.capture_bs  # buffer 已初始化且 size 受支持
        metadata.wrapper = self.graph_wrappers[bs]  # 选择该 size 的 graph wrapper
        self._initialize_metadata_once(metadata)  # 完成 plan
