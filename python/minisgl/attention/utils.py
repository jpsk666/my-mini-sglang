"""注意力后端共用的 CUDA Graph 捕获 buffer。

捕获时需要形状固定的张量；这里按 (max_bs, max_seq_len) 预先分配，
之后每次 decode 只更新内容、不改变形状，从而可以重放 graph。
"""

from dataclasses import dataclass

import torch


@dataclass
class BaseCaptureData:
    """CUDA Graph 捕获用的固定形状 buffer。

    seq_lens    : [max_bs]           每个请求的 KV 长度
    positions   : [max_bs]           每个请求的当前位置
    cu_seqlens_k: [max_bs+1]         KV 长度的累计和
    cu_seqlens_q: [max_bs+1]         Query 长度的累计和
    page_table  : [max_bs, max_seq]  page 编号表
    """

    seq_lens: torch.Tensor
    positions: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    page_table: torch.Tensor

    @classmethod
    def create(cls, max_bs: int, max_seq_len: int, device: torch.device, **kwargs):
        """按最大 batch / 序列长度分配一组捕获 buffer。"""
        return cls(
            # 初始长度设为 1，避免捕获时出现非法长度 0
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),
            positions=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),
            **kwargs,
        )
