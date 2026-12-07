"""门控 MLP 使用的激活函数封装。

Gated MLP 的中间结果形状是 [tokens, 2*intermediate]：前半是 gate、后半是 up，
激活函数负责计算 act(gate) * up，输出 [tokens, intermediate]。
这里直接复用 flashinfer 的融合 kernel。

设计目的：把 gate/up 融合激活下沉到 kernel，避免先切分再做两次 pointwise，
减少一次显存读写与 kernel launch 开销。
"""

from __future__ import annotations  # 启用延迟注解求值，允许在注解中使用未定义类型

from typing import TYPE_CHECKING  # 仅用于类型检查的常量，避免运行时导入 torch

if TYPE_CHECKING:  # 仅在类型检查时导入
    import torch  # 仅用于注解 torch.Tensor，运行时不导入


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):  # 融合计算 SiLU(gate) * up
    """计算 SiLU(gate) * up。

    x  : [tokens, 2*intermediate]（gate 与 up 沿最后一维拼接）
    返回: [tokens, intermediate]；若传入 out 则写入 out 并返回它。
    """
    # 延迟导入：避免无 GPU / 无 flashinfer 的环境在 import 阶段失败
    from flashinfer import silu_and_mul  # flashinfer 的融合 SiLU 乘 kernel

    return silu_and_mul(x, out=out)  # 调用融合 kernel，可选写回 out


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):  # 融合计算 GELU(gate) * up
    """计算 GELU(gate) * up，形状约定同 silu_and_mul。

    x  : [tokens, 2*intermediate]（gate 与 up 沿最后一维拼接）
    返回: [tokens, intermediate]；若传入 out 则写入 out 并返回它。
    """
    from flashinfer import gelu_and_mul  # 延迟导入 flashinfer 的融合 GELU 乘 kernel

    return gelu_and_mul(x, out=out)  # 调用融合 kernel，可选写回 out


__all__ = ["silu_and_mul", "gelu_and_mul"]  # 导出两个激活函数
