"""RMSNorm 层。

提供两个版本：

- RMSNorm      : 不融合残差，返回归一化结果；
- RMSNormFused : 把残差加法融进 norm kernel，减少一次显存读写。
"""

from typing import Tuple

import torch

from .base import BaseOP


class RMSNorm(BaseOP):
    """标准 RMSNorm：y = x / sqrt(mean(x^2) + eps) * weight。

    x 的形状可以是 [..., size]，归一化沿最后一维进行。
    """

    def __init__(self, size: int, eps: float) -> None:
        # 延迟导入 flashinfer kernel
        from flashinfer import rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., size] -> y: 同形状"""
        return self.rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        """原地归一化，结果直接写回 x（要求 x 是可写张量/视图）。"""
        self.rmsnorm(x, self.weight, self.eps, out=x)


class RMSNormFused(BaseOP):
    """带残差融合的 RMSNorm。

    调用 fused_add_rmsnorm(x, residual)，等价于：
        residual = residual + x
        x = RMSNorm(residual)
    两个结果都原地更新，避免额外分配。
    """

    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import fused_add_rmsnorm, rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm
        self.fused_add_rmsnorm = fused_add_rmsnorm

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (归一化后的 x, 更新后的 residual)。

        residual 为 None 时退化为普通 RMSNorm，并把原 x 作为新残差返回。
        """
        if residual is None:
            return self.rmsnorm(x, self.weight, self.eps), x
        # 先做 residual += x，再对 residual 归一化并写入 x
        self.fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual
