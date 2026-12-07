"""RMSNorm 层。

提供两个版本：

- RMSNorm      : 不融合残差，返回归一化结果；
- RMSNormFused : 把残差加法融进 norm kernel，减少一次显存读写。

设计目的：Decoder 每层要做两次 residual + norm，融合版本可省掉独立的加法 kernel。
"""

from typing import Tuple  # 类型工具：返回二元组的注解

import torch  # PyTorch，用于分配权重占位与张量运算

from .base import BaseOP  # 带参数算子基类


class RMSNorm(BaseOP):  # 标准 RMSNorm
    """标准 RMSNorm：y = x / sqrt(mean(x^2) + eps) * weight。

    x 的形状可以是 [..., size]，归一化沿最后一维进行。
    """

    def __init__(self, size: int, eps: float) -> None:  # 构造归一化层
        # 延迟导入 flashinfer kernel
        from flashinfer import rmsnorm  # flashinfer 的 RMSNorm kernel

        self.eps = eps  # 数值稳定项
        self.weight = torch.empty(size)  # 可学习的缩放权重，[size]
        self.rmsnorm = rmsnorm  # 保存 kernel 引用，避免每次前向再导入

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 非原地归一化
        """x: [..., size] -> y: 同形状"""  # 沿最后一维归一化，返回新张量
        return self.rmsnorm(x, self.weight, self.eps)  # 返回新的归一化张量

    def forward_inplace(self, x: torch.Tensor) -> None:  # 原地归一化
        """原地归一化，结果直接写回 x（要求 x 是可写张量/视图）。"""  # 无返回值，省一次分配
        self.rmsnorm(x, self.weight, self.eps, out=x)  # 写入 out=x，省一次分配


class RMSNormFused(BaseOP):  # 带残差融合的 RMSNorm
    """带残差融合的 RMSNorm。

    调用 fused_add_rmsnorm(x, residual)，等价于：
        residual = residual + x
        x = RMSNorm(residual)
    两个结果都原地更新，避免额外分配。
    """

    def __init__(self, size: int, eps: float) -> None:  # 构造融合归一化层
        from flashinfer import fused_add_rmsnorm, rmsnorm  # 导入融合 kernel 与普通 kernel

        self.eps = eps  # 数值稳定项
        self.weight = torch.empty(size)  # 可学习的缩放权重，[size]
        self.rmsnorm = rmsnorm  # 普通 RMSNorm kernel 引用
        self.fused_add_rmsnorm = fused_add_rmsnorm  # 残差融合 kernel 引用

    def forward(  # 残差融合前向，可能原地更新两个张量
        self, x: torch.Tensor, residual: torch.Tensor | None = None  # 输入与可选残差
    ) -> Tuple[torch.Tensor, torch.Tensor]:  # 返回 (归一化结果, 更新后的残差)
        """返回 (归一化后的 x, 更新后的 residual)。

        residual 为 None 时退化为普通 RMSNorm，并把原 x 作为新残差返回。
        """
        if residual is None:  # 首次进入，无残差可融合
            return self.rmsnorm(x, self.weight, self.eps), x  # 普通归一化，原 x 作为新残差
        # 先做 residual += x，再对 residual 归一化并写入 x
        self.fused_add_rmsnorm(x, residual, self.weight, self.eps)  # 原地更新 x 与 residual
        return x, residual  # 返回原地更新后的两个张量
