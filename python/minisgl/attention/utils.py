"""注意力后端共用的 CUDA Graph 捕获 buffer。

捕获时需要形状固定的张量；这里按 (max_bs, max_seq_len) 预先分配，
之后每次 decode 只更新内容、不改变形状，从而可以重放 graph。
"""

from dataclasses import dataclass  # dataclass 装饰器，简化 buffer 字段声明

import torch  # 用于分配捕获所需的 GPU 张量


@dataclass  # 自动生成构造方法
class BaseCaptureData:  # CUDA Graph 捕获用的固定形状 buffer 基类
    """CUDA Graph 捕获用的固定形状 buffer。

    seq_lens    : [max_bs]           每个请求的 KV 长度
    positions   : [max_bs]           每个请求的当前位置
    cu_seqlens_k: [max_bs+1]         KV 长度的累计和
    cu_seqlens_q: [max_bs+1]         Query 长度的累计和
    page_table  : [max_bs, max_seq]  page 编号表
    """

    seq_lens: torch.Tensor  # [max_bs]，每个请求的 KV 长度
    positions: torch.Tensor  # [max_bs]，每个请求的当前位置
    cu_seqlens_k: torch.Tensor  # [max_bs+1]，KV 长度前缀和
    cu_seqlens_q: torch.Tensor  # [max_bs+1]，Query 长度前缀和
    page_table: torch.Tensor  # [max_bs, max_seq]，逻辑页到物理页的映射

    @classmethod  # 类方法：按最大形状一次性分配整组 buffer
    def create(cls, max_bs: int, max_seq_len: int, device: torch.device, **kwargs):  # 按最大形状分配整组 buffer
        """按最大 batch / 序列长度分配一组捕获 buffer。"""  # 返回 BaseCaptureData 及其子类实例
        return cls(  # 构造 buffer 实例，子类可追加字段
            # 初始长度设为 1，避免捕获时出现非法长度 0
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),  # [max_bs] 全 1 的 KV 长度
            positions=torch.zeros((max_bs,), dtype=torch.int32, device=device),  # [max_bs] 位置初始化为 0
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),  # [max_bs+1] 递增前缀和
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),  # [max_bs+1] decode 时每请求 1 个 query
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),  # [max_bs, max_seq] 页表占位
            **kwargs,  # 透传子类额外字段
        )
