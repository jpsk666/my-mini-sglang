"""基于 sgl-kernel FlashAttention 的注意力后端。

前向直接调用 ``flash_attn_with_kvcache``：kernel 内部完成
past KV 读取、当前 K/V 写入以及 causal attention。
本文件主要负责把 Batch 信息整理成 Ragged 形式（cu_seqlens + page_table）。
"""

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass  # dataclass 装饰器，简化元数据类声明
from typing import TYPE_CHECKING, List, Tuple  # 类型注解工具

import torch  # 张量运算与 GPU 数据搬运
from minisgl.core import Batch, get_global_ctx  # Batch 数据结构与全局上下文（含 kv_cache / page_table）
from minisgl.utils import is_sm100_supported  # 判断是否为 sm100（Blackwell）以选择 FA4

from .base import BaseAttnBackend, BaseAttnMetadata  # 后端与元数据基类
from .utils import BaseCaptureData  # CUDA Graph 捕获 buffer 基类

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时依赖
    from minisgl.models import ModelConfig  # 模型配置类型，仅用于注解


@dataclass  # 自动生成构造方法
class FACaptureData(BaseCaptureData):  # FlashAttention 的 CUDA Graph buffer
    """FlashAttention 的 CUDA Graph buffer，字段与基类一致。"""  # 无额外字段，仅作类型区分

    pass  # 无需额外字段，直接复用基类


@dataclass  # 自动生成构造方法
class FAMetadata(BaseAttnMetadata):  # FlashAttention 前向所需的 RAged 元数据
    """FlashAttention 前向所需的 RAged 元数据。

    cu_seqlens_k : [bs+1] int32，各请求 KV 长度前缀和（GPU）
    cu_seqlens_q : [bs+1] int32，各请求 Query 长度前缀和（GPU）
    cache_seqlens: [bs]   int32，各请求当前 KV 长度
    page_table   : [bs, max_pages] int32，逻辑页 -> 物理页映射
    """

    cu_seqlens_k: torch.Tensor  # [bs+1]，KV 长度前缀和
    cu_seqlens_q: torch.Tensor  # [bs+1]，Query 长度前缀和
    cache_seqlens: torch.Tensor  # [bs]，每请求当前 KV 长度
    max_seqlen_k: int  # 本 batch 的最大 KV 长度
    max_seqlen_q: int  # 本 batch 的最大 Query 长度

    page_table: torch.Tensor  # [bs, max_pages]，逻辑页到物理页映射

    def get_last_indices(self, bs: int) -> torch.Tensor:  # 取每个请求最后一个 query token 的下标
        """返回每个请求最后一个 query token 在拼接张量中的下标。

        示例（cu_seqlens_q = [0, 5, 9]）：
            [4, 8]
        """
        return self.cu_seqlens_q[1 : 1 + bs] - 1  # 前缀和每个区间的末元素减 1 即最后一个 token 位置


class FlashAttentionBackend(BaseAttnBackend):  # FlashAttention 后端实现
    """FlashAttention 后端（FA3；Blackwell 上用 FA4）。"""  # 封装 sgl-kernel 的 paged attention

    def __init__(self, config: ModelConfig):  # 初始化后端状态与缩放系数
        ctx = get_global_ctx()  # 取全局上下文，获取 KV cache 与 page_size
        self.config = config  # 保存模型配置
        self.kvcache = ctx.kv_cache  # 物理 KV cache 池
        self.page_size = ctx.page_size  # 每个 page 容纳的 token 数
        self.capture: FACaptureData | None = None  # CUDA Graph buffer，未初始化时为 None
        self.max_graph_bs = 0  # graph 支持的最大 batch size
        self.capture_bs: List[int] = []  # 需要捕获的 batch size 列表
        # softmax 缩放系数，等于 1/sqrt(head_dim)
        self.scale = config.head_dim**-0.5  # QK^T 后乘的缩放因子
        # sm100（Blackwell）支持 FA4，其余用 FA3
        self.version = 4 if is_sm100_supported() else 3  # 选择 kernel 版本

    def forward(  # 执行 attention 并写入当前 K/V
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch  # 本层 q/k/v 与所属层号、batch
    ) -> torch.Tensor:  # 返回 [tokens, qo_heads, head_dim] 的注意力输出
        """计算 attention 并把当前 K/V 写入 paged cache。

        q: [tokens, qo_heads, head_dim]
        返回: [tokens, qo_heads, head_dim]
        """
        metadata = batch.attn_metadata  # 取本 batch 的 RAged 元数据
        assert isinstance(metadata, FAMetadata)  # 确保元数据类型正确
        # 先把当前 batch 的 K/V 写到 out_loc 指定的 cache 位置
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)  # 散射写入当前层 KV cache
        return _fa_sgl_impl(  # 调用 sgl-kernel 的 flash attention 实现
            q=q,  # 查询张量
            k_cache=self.kvcache.k_cache(layer_id),  # 第 layer_id 层 K cache
            v_cache=self.kvcache.v_cache(layer_id),  # 第 layer_id 层 V cache
            page_table=metadata.page_table,  # 逻辑页到物理页映射
            cache_seqlens=metadata.cache_seqlens,  # 每请求 KV 长度
            cu_seqlens_q=metadata.cu_seqlens_q,  # Query 长度前缀和
            cu_seqlens_k=metadata.cu_seqlens_k,  # KV 长度前缀和
            max_seqlen_q=metadata.max_seqlen_q,  # 最大 query 长度
            softmax_scale=self.scale,  # softmax 缩放系数
            version=self.version,  # FA 版本号
        )

    def prepare_metadata(self, batch: Batch) -> None:  # 把各请求长度整理成 RAged 元数据
        """把各请求的 query/KV 长度整理成 RAged 元数据。

        三种情况：
        - decode（max_seqlen_q == 1）：每个请求贡献 1 个 query；
        - 无 cache 命中的 prefill：query 长度等于 KV 长度；
        - 部分命中的 prefill：query 只包含未缓存的部分。
        """
        reqs = batch.padded_reqs  # 取出补齐后的请求列表

        padded_size = len(reqs)  # 补齐后的 batch size
        seqlens_q = [req.extend_len for req in reqs]  # 每请求 query 长度（未缓存部分）
        seqlens_k = [req.device_len for req in reqs]  # 每请求 KV 总长度
        cached_lens = [req.cached_len for req in reqs]  # 每请求已缓存长度
        max_seqlen_k = max(seqlens_k)  # 本 batch 最大 KV 长度
        max_seqlen_q = max(seqlens_q)  # 本 batch 最大 query 长度
        # 元数据先在 pinned CPU 上构造，再异步拷到 GPU
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}  # pinned CPU 张量参数

        device = self.kvcache.device  # 目标 GPU 设备
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)  # 在 pinned CPU 上构造 KV 长度向量
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)  # 异步拷到 GPU
        # [0] + lengths 再 cumsum，得到前缀和形式的 cu_seqlens
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)  # 构造 KV 长度前缀和
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)  # 异步拷到 GPU

        if max_seqlen_q == 1:  # decode 阶段：每请求恰好 1 个 query
            # decode：每个请求 1 个 query，前缀和就是 0..bs
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)  # 生成 0..bs 的递增序列
        elif all(l == 0 for l in cached_lens):  # prefill 且无 cache 命中
            cu_seqlens_q = cu_seqlens_k  # query 覆盖全部 KV，前缀和与 K 相同
        else:  # 部分 cache 命中的 extend prefill
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)  # 按 query 长度构造前缀和
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)  # 异步拷到 GPU

        page_table = get_global_ctx().page_table  # 全局 page table（page_size=1 维护）
        # 全局 page table 以 page_size=1 维护，这里按实际 page_size 抽稀
        new_page_table = torch.stack(  # 为每个请求抽取其页表行
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]  # 每隔 page_size 取一个逻辑页
        )
        if self.page_size > 1:  # 当 page_size 大于 1 时需要换算物理页号
            # 抽稀后的逻辑页号需要除以 page_size 才是物理页号
            new_page_table.div_(self.page_size, rounding_mode="floor")  # 逻辑页号整除 page_size 得物理页号
        batch.attn_metadata = FAMetadata(  # 组装并挂到 batch 上
            cu_seqlens_k=cu_seqlens_k,  # KV 长度前缀和
            cu_seqlens_q=cu_seqlens_q,  # Query 长度前缀和
            cache_seqlens=cache_seqlens,  # 每请求 KV 长度
            max_seqlen_k=max_seqlen_k,  # 最大 KV 长度
            max_seqlen_q=max_seqlen_q,  # 最大 query 长度
            page_table=new_page_table,  # 抽稀后的页表
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:  # 初始化 graph buffer
        """按最大 batch size 预分配 graph buffer。"""  # 只允许调用一次，结果存入 self.capture
        assert self.capture is None, "Capture already initialized."  # 只允许初始化一次
        max_bs = max(bs_list)  # 需要支持的最大 batch size
        # page_table 的列数按最大页数分配
        capture = FACaptureData.create(max_bs, max_seq_len // self.page_size, self.kvcache.device)  # 分配固定形状 buffer
        self.max_graph_bs = max_bs  # 记录最大 batch size
        self.capture = capture  # 保存 buffer 引用
        self.capture_bs = sorted(bs_list)  # 记录可捕获的 batch size（排序便于查找）

    def prepare_for_capture(self, batch: Batch) -> None:  # 捕获前让元数据指向 capture buffer
        """捕获前：让元数据指向 capture buffer 的切片。"""  # 切片共享底层存储，保证图内地址稳定
        assert (bs := batch.size) in self.capture_bs and self.capture  # 校验 batch size 受支持且 buffer 已分配
        capture = self.capture  # 取已分配的 capture buffer
        metadata = FAMetadata(  # 用 buffer 切片构造元数据，保证捕获地址固定
            # 切片只改变视图，底层存储仍是 capture buffer
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],  # buffer 的 KV 前缀和切片
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],  # buffer 的 Query 前缀和切片
            cache_seqlens=capture.seq_lens[:bs],  # buffer 的 KV 长度切片
            max_seqlen_k=capture.page_table.size(1) * self.page_size,  # 按最大页数换算最大 KV 长度
            max_seqlen_q=1,  # 仅 decode 阶段恒为 1
            page_table=capture.page_table[:bs, :],  # buffer 的页表切片
        )
        batch.attn_metadata = metadata  # 挂到 batch 上供捕获使用

    def prepare_for_replay(self, batch: Batch) -> None:  # 重放前把真实元数据拷进 buffer
        """重放前：把实际 batch 的元数据拷进 capture buffer。"""  # 原地 copy_，不改变 buffer 地址
        metadata, bs = batch.attn_metadata, batch.padded_size  # 取真实元数据与补齐后的 batch size
        assert isinstance(metadata, FAMetadata)  # 确保元数据类型正确
        assert self.capture is not None and bs in self.capture_bs  # 确保 buffer 已初始化且 size 受支持
        # decode 时 cu_seqlens_q 恒为 [0,1,...,bs]，无需拷贝
        table_len = metadata.page_table.size(1)  # 实际页表列数
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)  # 拷贝 KV 前缀和
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)  # 拷贝每请求 KV 长度
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)  # 拷贝页表内容


def _fa_sgl_impl(  # 对 sgl-kernel flash_attn_with_kvcache 的薄封装
    q: torch.Tensor,  # 查询张量
    k_cache: torch.Tensor,  # K cache（键缓存）
    v_cache: torch.Tensor,  # V cache（值缓存）
    page_table: torch.Tensor,  # 页表
    cache_seqlens: torch.Tensor,  # 每请求 KV 长度
    cu_seqlens_q: torch.Tensor,  # Query 长度前缀和
    cu_seqlens_k: torch.Tensor,  # KV 长度前缀和
    max_seqlen_q: int,  # 最大 query 长度
    softmax_scale: float,  # softmax 缩放系数
    version: int,  # FA 版本号
    sm_margin: int = 0,  # 预留 SM 数量，0 表示不预留
    window_size: Tuple[int, int] = (-1, -1),  # -1 表示无限上下文窗口
    softcap: float = 0.0,  # 0.0 表示关闭 softcap
    num_splits: int = 0,  # 可调优：split-K 数量
    pack_gqa: bool | None = None,  # 可调优：GQA 打包
    causal: bool = True,  # 是否使用 causal 掩码
) -> torch.Tensor:  # 返回 [tokens, qo_heads, head_dim]
    """对 sgl-kernel 的 flash_attn_with_kvcache 做薄封装。

    q: [tokens, qo_heads, head_dim]
    返回: [tokens, qo_heads, head_dim]
    """
    try:  # 延迟导入，未安装 sgl-kernel 时给出友好提示
        from sgl_kernel.flash_attn import flash_attn_with_kvcache  # sgl-kernel 提供的 FA kernel
    except ImportError as e:  # 捕获导入失败
        # 给出明确的安装提示，避免只看到底层 ImportError
        raise ImportError(  # 抛出带安装指引的异常
            "sgl_kernel.flash_attn is not found. Please install it with `pip install sgl-kernel`.\n"  # 提示安装 sgl-kernel
            "If you're sure it's correctly installed, try `apt update && apt install libnuma1`."  # 提示缺失系统库
        ) from e  # 保留原始异常链

    return flash_attn_with_kvcache(  # type: ignore  # 调用 kernel，返回注意力输出
        q=q,  # 查询张量
        k_cache=k_cache,  # K cache（键缓存）
        v_cache=v_cache,  # V cache（值缓存）
        page_table=page_table,  # 页表
        cache_seqlens=cache_seqlens,  # 每请求 KV 长度
        cu_seqlens_q=cu_seqlens_q,  # Query 长度前缀和
        # 当前 batch 新增的 K 用 cu_seqlens_k_new 指定
        cu_seqlens_k_new=cu_seqlens_k,  # 新写入的 KV 长度前缀和
        max_seqlen_q=max_seqlen_q,  # 最大 query 长度
        softmax_scale=softmax_scale,  # softmax 缩放系数
        sm_margin=sm_margin,  # 预留 SM 数量
        window_size=window_size,  # 滑动窗口大小
        softcap=softcap,  # softcap 阈值
        num_splits=num_splits,  # split-K 数量
        pack_gqa=pack_gqa,  # GQA 打包开关
        causal=causal,  # causal 掩码开关
        ver=version,  # TODO: 后续支持 Blackwell 上的 FA4  # 指定 FA 版本
    )
