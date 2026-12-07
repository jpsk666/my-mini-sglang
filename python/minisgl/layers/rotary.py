"""旋转位置编码（RoPE）。

RoPE 把位置信息编码成对 q/k 的旋转：相对位置越远，旋转角越大。
本文件负责：

- 预计算 cos/sin 缓存（表长 = max_position_embeddings）；
- 支持 llama3 / yarn 两种长度外推的 frequency scaling；
- 调用 flashinfer 的 in-place kernel 完成旋转。

设计目的：缓存按 (head_dim, base, scaling) 只算一次，前向按 position 索引即可。
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Dict, Tuple

import torch

from .base import StateLessOP


class RotaryEmbedding(StateLessOP):
    """RoPE 算子。

    持有只读的 cos/sin 缓存 ``_cos_sin_cache``（下划线开头，不进入 state_dict）：
        形状 [max_position_embeddings, rotary_dim]
        前半列是 cos，后半列是 sin。
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        post_process: None | Callable[[torch.Tensor], torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        # MiniSGL 目前只支持整段 head_dim 参与旋转（不做 partial rotary）
        assert rotary_dim == head_size
        # 每个旋转对的频率：1 / base^(2i/rotary_dim)，形状 [rotary_dim//2]
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        # 可选：按长度外推策略改写频率
        if post_process is not None:
            inv_freq = post_process(inv_freq)
        # t: [max_position]；与 inv_freq 做外积得到 [max_position, rotary_dim//2] 的角度
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        # 只读 buffer：下划线属性不参与 state_dict；拼接后形状 [max_position, rotary_dim]
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)
        # flashinfer kernel 只支持这几种 head_size
        assert self.head_size in [64, 128, 256, 512]

        # 延迟导入：避免无 GPU / 无 flashinfer 的环境在 import 阶段就失败
        from flashinfer import apply_rope_with_cos_sin_cache_inplace

        self.apply_rope_with_cos_sin_cache_inplace = apply_rope_with_cos_sin_cache_inplace

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对 q/k 原地施加 RoPE。

        positions: [num_tokens] 的整型张量
        query/key: [num_tokens, num_heads, head_size]
        返回: (query, key)，内容已被原地旋转
        """
        self.apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_size,
            cos_sin_cache=self._cos_sin_cache,
        )
        return query, key


def _get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Dict[str, Any] | None = None,
) -> RotaryEmbedding:
    """根据 rope_scaling 配置选择具体构造方式。

    rope_scaling 为 None 或 rope_type="default" 时使用标准 RoPE；
    也支持 "llama3" / "yarn" 两种长度外推。
    """
    if rope_scaling is None:
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)
    # 不同模型的 scaling 字段互不相同，按 rope_type 分派
    match rope_scaling["rope_type"]:
        case "default":
            return RotaryEmbedding(head_dim, rotary_dim, max_position, base)

        case "llama3":
            # Llama 3 分段缩放：高频（短波）保持原频率，
            # 低频（长波）平滑过渡到除以 factor。
            scaling_factor: float = rope_scaling["factor"]
            low_freq_factor: float = rope_scaling["low_freq_factor"]
            high_freq_factor: float = rope_scaling["high_freq_factor"]
            original_max_position: int = rope_scaling["original_max_position_embeddings"]

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                # 波长 = 2π / 频率
                wave_len = 2 * math.pi / inv_freq
                # 不开启平滑时：短波保持，长波整体缩小
                if low_freq_factor == high_freq_factor:
                    return torch.where(
                        wave_len < original_max_position / high_freq_factor,
                        inv_freq,
                        inv_freq / scaling_factor,
                    )

                # 在 low/high 两个阈值之间做线性插值，实现平滑过渡
                delta = high_freq_factor - low_freq_factor
                smooth = (original_max_position / wave_len - low_freq_factor) / delta
                smooth = torch.clamp(smooth, 0, 1)
                factor = (1 - smooth) / scaling_factor + smooth
                return factor * inv_freq

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

        case "yarn":
            # YaRN：按旋转圈数把维度分成低/中/高三段，只在中间段做插值
            factor: float = rope_scaling["factor"]
            beta_fast: float = rope_scaling.get("beta_fast", 32.0)
            beta_slow: float = rope_scaling.get("beta_slow", 1.0)
            orig_max_pos: int = rope_scaling["original_max_position_embeddings"]

            def _find_correction_dim(num_rotations: float) -> float:
                # 给定旋转圈数，求对应的维度下标
                return rotary_dim * math.log(orig_max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

            # 修正区间 [low, high]，夹在合法维度范围内
            low = max(math.floor(_find_correction_dim(beta_fast)), 0)
            high = min(math.ceil(_find_correction_dim(beta_slow)), rotary_dim // 2 - 1)

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                # ramp 在 [low, high] 内从 0 线性升到 1，区间外饱和
                ramp = torch.clamp(
                    (torch.arange(rotary_dim // 2, dtype=torch.float32) - low) / max(high - low, 1),
                    0, 1,
                )
                # 区间外保持原频率，区间内逐渐过渡到 inv_freq / factor
                return (inv_freq / factor) * ramp + inv_freq * (1 - ramp)

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

    # 未知的 scaling 类型直接报错，避免静默使用错误的位置编码
    raise ValueError(f"Unsupported {rope_scaling = }")


# RoPE 缓存无法在 meta device 上计算，需要在真实设备上构造；
# 该变量记录构造缓存时应使用的设备。
_ROPE_DEVICE: torch.device | None = None


def set_rope_device(device: torch.device):
    """记录 RoPE 缓存应在哪个设备上创建（用于 meta 设备初始化流程）。"""
    global _ROPE_DEVICE
    _ROPE_DEVICE = device


@functools.cache
def get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Tuple[Tuple[str, Any], ...] | None = None,
) -> RotaryEmbedding:
    """带缓存的工厂：相同参数只构造一个 RotaryEmbedding 实例。

    rope_scaling 用 tuple 形式传入，才能作为 functools.cache 的哈希键。
    """
    rope_map = dict(rope_scaling) if rope_scaling is not None else None
    # torch.tensor([]) 默认落在当前默认设备，用它探测是否为 meta 设备
    t = torch.tensor([])
    if t.device == torch.device("meta"):
        # meta 设备上无法做真实数值计算，必须切到 _ROPE_DEVICE 再构造
        if _ROPE_DEVICE is None:
            raise RuntimeError(
                "We cannot use meta device for rope. Please call set_rope_device() first."
            )
        with torch.device(_ROPE_DEVICE):
            return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)
    return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)


__all__ = ["get_rope", "RotaryEmbedding", "set_rope_device"]
