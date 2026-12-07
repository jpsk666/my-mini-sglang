"""基于 FlashInfer TensorRT-LLM kernel 的注意力后端。

与 FlashAttention 后端的数据流一致：先把当前 K/V 写入 paged cache，
再调用 trtllm 的 context（prefill）或 decode kernel。

TRT-LLM kernel 需要 block_tables + seq_lens 的形式，
因此元数据与 FA 后端类似，但 page table 会按 page_size 抽稀。
"""

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass  # dataclass 装饰器，简化元数据类声明
from typing import TYPE_CHECKING, List  # 类型注解工具

import torch  # 张量运算与 GPU 数据搬运
from minisgl.core import Batch, get_global_ctx  # Batch 数据结构与全局上下文

from .base import BaseAttnBackend, BaseAttnMetadata  # 后端与元数据基类
from .utils import BaseCaptureData  # CUDA Graph 捕获 buffer 基类

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时依赖
    from minisgl.models import ModelConfig  # 模型配置类型，仅用于注解


@dataclass  # 自动生成构造方法
class TRTLLMCaptureData(BaseCaptureData):  # TRT-LLM 的 CUDA Graph buffer
    """TRT-LLM 的 CUDA Graph buffer，字段与基类一致。"""  # 无额外字段，仅作类型区分

    pass  # 无需额外字段，直接复用基类


@dataclass  # 自动生成构造方法
class TRTLLMMetadata(BaseAttnMetadata):  # TRT-LLM 前向所需的元数据
    """TRT-LLM 前向所需的元数据。

    cu_seqlens_k : [bs+1] int32，KV 长度前缀和
    cu_seqlens_q : [bs+1] int32，Query 长度前缀和
    cache_seqlens: [bs]   int32，各请求当前 KV 长度
    page_table   : [bs, max_blocks] int32，逻辑块 -> 物理块映射
    """

    cu_seqlens_k: torch.Tensor  # [bs+1]，KV 长度前缀和
    cu_seqlens_q: torch.Tensor  # [bs+1]，Query 长度前缀和
    cache_seqlens: torch.Tensor  # [bs]，每请求当前 KV 长度
    max_seqlen_k: int  # 本 batch 的最大 KV 长度
    max_seqlen_q: int  # 本 batch 的最大 Query 长度

    page_table: torch.Tensor  # [bs, max_blocks]，逻辑块到物理块映射

    def get_last_indices(self, bs: int) -> torch.Tensor:  # 取每个请求最后一个 query token 的下标
        """每个请求最后一个 query token 的下标，例如 [4, 8]。"""  # 返回 [bs] int64 张量
        return self.cu_seqlens_q[1 : 1 + bs] - 1  # 前缀和区间末元素减 1


class TensorRTLLMBackend(BaseAttnBackend):  # TRT-LLM 后端实现
    """TensorRT-LLM attention 后端。"""  # 负责 metadata 构造与 kernel 调用

    def __init__(self, config: ModelConfig):  # 初始化后端状态与 workspace
        ctx = get_global_ctx()  # 取全局上下文，获取 KV cache 与 page_size
        self.config = config  # 保存模型配置
        self.kvcache = ctx.kv_cache  # 物理 KV cache 池
        self.page_size = ctx.page_size  # 每个 page 容纳的 token 数
        self.capture: TRTLLMCaptureData | None = None  # CUDA Graph buffer，未初始化时为 None
        self.max_graph_bs = 0  # graph 支持的最大 batch size
        self.capture_bs: List[int] = []  # 需要捕获的 batch size 列表
        # softmax 缩放系数，等于 1/sqrt(head_dim)
        self.scale = config.head_dim**-0.5  # QK^T 后乘的缩放因子
        # TRT-LLM kernel 需要一块 workspace
        self.workspace_buffer = torch.empty(  # 分配 kernel workspace
            128 * 1024 * 1024, dtype=torch.uint8, device=self.kvcache.device  # 128 MiB 的 uint8 工作区
        )

    def forward(  # 执行 attention 并写入当前 K/V
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch  # 本层 q/k/v 与所属层号、batch
    ) -> torch.Tensor:  # 返回 [tokens, qo_heads, head_dim] 的注意力输出
        """计算 attention 并把当前 K/V 写入 paged cache。"""  # 先 store_kv 再调 context/decode kernel
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache  # decode 阶段 kernel
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache  # prefill（context）阶段 kernel

        metadata = batch.attn_metadata  # 取本 batch 的元数据
        assert isinstance(metadata, TRTLLMMetadata)  # 确保元数据类型正确
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)  # 散射写入当前层 KV cache
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))  # 取当前层 K/V cache

        if batch.is_prefill:  # prefill 阶段走 context kernel
            # context kernel：处理变长 query（可能包含未缓存的新 token）
            return trtllm_batch_context_with_kv_cache(  # 调用 context kernel
                query=q,  # 查询张量
                kv_cache=kv_cache,  # K/V cache 元组
                workspace_buffer=self.workspace_buffer,  # kernel 工作区
                block_tables=metadata.page_table,  # 逻辑块到物理块映射
                seq_lens=metadata.cache_seqlens,  # 每请求 KV 长度
                max_q_len=metadata.max_seqlen_q,  # 最大 query 长度
                max_kv_len=metadata.max_seqlen_k,  # 最大 KV 长度
                bmm1_scale=self.scale,  # QK^T 缩放
                bmm2_scale=1.0,  # PV 缩放
                cum_seq_lens_q=metadata.cu_seqlens_q,  # Query 长度前缀和
                cum_seq_lens_kv=metadata.cu_seqlens_k,  # KV 长度前缀和
                kv_layout="NHD",  # KV 内存布局
                batch_size=batch.size,  # 实际 batch size
                out_dtype=q.dtype,  # 输出数据类型
            )
        else:  # decode 阶段走 decode kernel
            # decode 阶段 kernel：每个请求 1 个 query
            return trtllm_batch_decode_with_kv_cache(  # 调用 decode kernel
                query=q,  # 查询张量
                kv_cache=kv_cache,  # K/V cache 元组
                workspace_buffer=self.workspace_buffer,  # kernel 工作区
                block_tables=metadata.page_table,  # 逻辑块到物理块映射
                seq_lens=metadata.cache_seqlens,  # 每请求 KV 长度
                max_seq_len=metadata.max_seqlen_k,  # 最大 KV 长度
                bmm1_scale=self.scale,  # QK^T 缩放
                bmm2_scale=1.0,  # PV 缩放
                kv_layout="NHD",  # KV 内存布局
                out_dtype=q.dtype,  # 输出数据类型
            )

    def prepare_metadata(self, batch: Batch) -> None:  # 把各请求长度整理成 block table 元数据
        """把各请求长度整理成 TRT-LLM 需要的 block table 形式。"""  # 结果写入 batch.attn_metadata
        reqs = batch.padded_reqs  # 取出补齐后的请求列表

        padded_size = len(reqs)  # 补齐后的 batch size
        seqlens_q = [req.extend_len for req in reqs]  # 每请求 query 长度
        seqlens_k = [req.device_len for req in reqs]  # 每请求 KV 总长度
        cached_lens = [req.cached_len for req in reqs]  # 每请求已缓存长度
        max_seqlen_k = max(seqlens_k)  # 本 batch 最大 KV 长度
        max_seqlen_q = max(seqlens_q)  # 本 batch 最大 query 长度
        # 元数据先在 pinned CPU 上构造，再异步拷到 GPU
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}  # pinned CPU 张量参数

        device = self.kvcache.device  # 目标 GPU 设备
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)  # 在 pinned CPU 上构造 KV 长度向量
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)  # 异步拷到 GPU
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)  # KV 长度前缀和
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)  # 异步拷到 GPU

        if max_seqlen_q == 1:  # decode 阶段：每请求恰好 1 个 query
            # decode：每个请求 1 个 query
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)  # 生成 0..bs 递增序列
        elif all(l == 0 for l in cached_lens):  # prefill 且无 cache 命中
            cu_seqlens_q = cu_seqlens_k  # query 覆盖全部 KV
        else:  # 部分命中的 extend prefill
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)  # 按 query 长度构造前缀和
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)  # 异步拷到 GPU

        page_table = get_global_ctx().page_table  # 全局 page table（page_size=1 维护）
        # 全局 page table 以 page_size=1 维护，这里按实际 page_size 抽稀
        new_page_table = torch.stack(  # 为每个请求抽取其页表行
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]  # 每隔 page_size 取一个逻辑块
        )
        if self.page_size > 1:  # 当 page_size 大于 1 时需要换算物理块号
            # 抽稀后的逻辑页号需要除以 page_size 才是物理块号
            new_page_table.div_(self.page_size, rounding_mode="floor")  # 逻辑块号整除 page_size 得物理块号
        batch.attn_metadata = TRTLLMMetadata(  # 组装并挂到 batch 上
            cu_seqlens_k=cu_seqlens_k,  # KV 长度前缀和
            cu_seqlens_q=cu_seqlens_q,  # Query 长度前缀和
            cache_seqlens=cache_seqlens,  # 每请求 KV 长度
            max_seqlen_k=max_seqlen_k,  # 最大 KV 长度
            max_seqlen_q=max_seqlen_q,  # 最大 query 长度
            page_table=new_page_table,  # 抽稀后的 block table
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:  # 初始化 graph buffer
        """按最大 batch size 预分配 graph buffer。"""  # 只允许调用一次，结果存入 self.capture
        assert self.capture is None, "Capture already initialized."  # 只允许初始化一次
        max_bs = max(bs_list)  # 需要支持的最大 batch size
        capture = TRTLLMCaptureData.create(  # 分配固定形状 buffer
            max_bs, max_seq_len // self.page_size, self.kvcache.device  # 列数按最大块数分配
        )
        self.max_graph_bs = max_bs  # 记录最大 batch size
        self.capture = capture  # 保存 buffer 引用
        self.capture_bs = sorted(bs_list)  # 记录可捕获的 batch size（排序便于查找）

    def prepare_for_capture(self, batch: Batch) -> None:  # 捕获前让元数据指向 capture buffer
        """捕获前：让元数据指向 capture buffer 的切片。"""  # 切片共享底层存储，保证图内地址稳定
        assert (bs := batch.size) in self.capture_bs and self.capture  # 校验 batch size 受支持且 buffer 已分配
        capture = self.capture  # 取已分配的 capture buffer
        metadata = TRTLLMMetadata(  # 用 buffer 切片构造元数据，保证捕获地址固定
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],  # buffer 的 KV 前缀和切片
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],  # buffer 的 Query 前缀和切片
            cache_seqlens=capture.seq_lens[:bs],  # buffer 的 KV 长度切片
            max_seqlen_k=capture.page_table.size(1) * self.page_size,  # 按最大块数换算最大 KV 长度
            max_seqlen_q=1,  # 仅 decode 阶段恒为 1
            page_table=capture.page_table[:bs, :],  # buffer 的 block table 切片
        )
        batch.attn_metadata = metadata  # 挂到 batch 上供捕获使用

    def prepare_for_replay(self, batch: Batch) -> None:  # 重放前把真实元数据拷进 buffer
        """重放前：把实际 batch 的元数据拷进 capture buffer。"""  # 原地 copy_，不改变 buffer 地址
        metadata, bs = batch.attn_metadata, batch.padded_size  # 取真实元数据与补齐后的 batch size
        assert isinstance(metadata, TRTLLMMetadata)  # 确保元数据类型正确
        assert self.capture is not None and bs in self.capture_bs  # 确保 buffer 已初始化且 size 受支持
        # decode 时 cu_seqlens_q 恒为 [0,1,...,bs]，无需拷贝
        table_len = metadata.page_table.size(1)  # 实际 block table 列数
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)  # 拷贝 KV 前缀和
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)  # 拷贝每请求 KV 长度
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)  # 拷贝 block table 内容
