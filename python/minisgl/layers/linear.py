"""张量并行（TP）线性层实现。

MiniSGL 用几种手写线性层替代 nn.Linear：

- LinearReplicated       : 权重在各 rank 完整复制；
- LinearColParallelMerged: 按输出维切分（列并行），可合并多个输出段；
- LinearQKVMerged        : Q/K/V 投影合并后按头切分；
- LinearOProj            : 输出投影，输入维切分（行并行）+ all_reduce；
- LinearRowParallel      : 通用行并行（如 MLP down_proj）。

设计目的：权重切分方式直接决定通信时机，显式建模比 nn.Linear 更可控。
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even

from .base import BaseOP


class _LinearTPImpl(BaseOP):
    """TP 线性层的公共实现：只持有本 rank 的局部权重并做普通矩阵乘。

    注意：这里不处理通信，通信由列并行/行并行的子类或调用方负责。
    """

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        # 记录切分前的完整输入/输出维度，便于后续推导切分关系
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        # 记录本 rank 实际持有的局部维度
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        # 局部权重形状 [local_out, local_in]；bias 可选
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., local_input_size] -> y: [..., local_output_size]"""
        return F.linear(x, self.weight, self.bias)


class LinearReplicated(_LinearTPImpl):
    """权重在每张 TP 卡上完整复制的线性层。

    适用场景：小矩阵，复制比切分+通信更划算。
    此时 local_* 与 full_* 完全相同。
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class LinearColParallelMerged(_LinearTPImpl):
    """列并行 + 多输出段合并的线性层。

    权重形状 [sum(tp_output_sizes), input_size]：每 rank 只持有自己那一段。
    前向输出各 rank 的维度相同，但内容对应不同输出段，因此无需 all_reduce。

    示例（TP=2，output_sizes=[4096, 4096]）：
        full_output_size  = 8192
        local_output_size = 4096
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # 每个输出段都必须能被 tp_size 整除，否则无法均匀切分
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        # 完整输出维 = 各段之和；本 rank 输出维 = 各段切分后之和
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    """把 Q/K/V 投影合并成一个矩阵乘的列并行层。

    输出布局沿最后一维拼接：
        [Q: num_qo_heads*head_dim | K: num_kv_heads*head_dim | V: num_kv_heads*head_dim]

    切分规则：
        - Q 头数按 TP 均分；
        - KV 头数不足 TP size 时允许复制（适配 GQA/MQA）。
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        # 本 rank 的 Q 头数：必须整除
        local_num_qo = div_even(num_qo_heads, tp_info.size)
        # 本 rank 的 KV 头数：头数少于 TP size 时复制，避免除不尽
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        # 完整输出维 = (Q + 2*KV) * head_dim；局部按本 rank 的头数同理计算
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    """输出投影（o_proj）：输入维按 TP 切分，输出维完整。

    行并行的一种特例：每 rank 先算局部结果，再用 all_reduce 求和，
    因此 forward 的输出在每 rank 上都是完整结果。
    """

    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        # 输入维（每个头的注意力输出）按 TP 均分，输出维完整复制
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        # 通信器与 TP size 只用于前向阶段判断是否需要 all_reduce
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens, local_input_size] -> y: [tokens, output_size]"""
        y = F.linear(x, self.weight, self.bias)
        # 行并行的局部结果需要跨 rank 求和，得到完整输出
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    """通用行并行线性层：输入维按 TP 切分，输出维完整。

    典型用途：MLP 的 down_proj（输入是已经按 TP 切分的中间维）。
    前向末尾做 all_reduce，使每 rank 得到完整输出。
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        # 输入维均分到各 rank，输出维完整
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [tokens, local_input_size] -> y: [tokens, output_size]"""
        y = F.linear(x, self.weight, self.bias)
        # 局部输出跨 rank 求和
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
