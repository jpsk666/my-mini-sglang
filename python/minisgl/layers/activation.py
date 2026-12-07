"""门控 MLP 使用的激活函数封装。

Gated MLP 的中间结果形状是 [tokens, 2*intermediate]：前半是 gate、后半是 up，
激活函数负责计算 act(gate) * up，输出 [tokens, intermediate]。
这里直接复用 flashinfer 的融合 kernel。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    """计算 SiLU(gate) * up。

    x  : [tokens, 2*intermediate]（gate 与 up 沿最后一维拼接）
    返回: [tokens, intermediate]
    """
    # 延迟导入：避免无 GPU / 无 flashinfer 的环境在 import 阶段失败
    from flashinfer import silu_and_mul

    return silu_and_mul(x, out=out)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    """计算 GELU(gate) * up，形状约定同 silu_and_mul。"""
    from flashinfer import gelu_and_mul

    return gelu_and_mul(x, out=out)


__all__ = ["silu_and_mul", "gelu_and_mul"]
