"""旋转位置编码（RoPE）。

RoPE 把位置信息编码成对 q/k 的旋转：相对位置越远，旋转角越大。
本文件负责：

- 预计算 cos/sin 缓存（表长 = max_position_embeddings）；
- 支持 llama3 / yarn 两种长度外推的 frequency scaling；
- 调用 flashinfer 的 in-place kernel 完成旋转。

设计目的：缓存按 (head_dim, base, scaling) 只算一次，前向按 position 索引即可。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用未定义类型

import functools  # 提供 cache 装饰器，缓存 RoPE 实例
import math  # 数学函数（pi、log、floor、ceil）
from typing import Any, Callable, Dict, Tuple  # 类型工具：任意类型、回调、字典、元组

import torch  # PyTorch，用于计算频率与 cos/sin 缓存

from .base import StateLessOP  # 无参数算子基类


class RotaryEmbedding(StateLessOP):  # RoPE 算子
    """RoPE 算子。

    持有只读的 cos/sin 缓存 ``_cos_sin_cache``（下划线开头，不进入 state_dict）：
        形状 [max_position_embeddings, rotary_dim]
        前半列是 cos，后半列是 sin。
    """

    def __init__(  # 构造时一次性算好 cos/sin 缓存，前向只做索引
        self,  # RoPE 实例自身，缓存挂在该实例上
        head_size: int,  # 每个头的维度
        rotary_dim: int,  # 参与旋转的维度
        max_position_embeddings: int,  # 缓存覆盖的最大位置数
        base: float,  # 频率基数（通常 10000 或 500000）
        post_process: None | Callable[[torch.Tensor], torch.Tensor] = None,  # 可选频率改写回调
    ) -> None:  # 预计算 cos/sin 缓存
        super().__init__()  # 初始化基类
        self.head_size = head_size  # 保存头维
        # MiniSGL 目前只支持整段 head_dim 参与旋转（不做 partial rotary）
        assert rotary_dim == head_size  # 暂不支持部分旋转
        # 每个旋转对的频率：1 / base^(2i/rotary_dim)，形状 [rotary_dim//2]
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))  # 计算逆频率
        # 可选：按长度外推策略改写频率
        if post_process is not None:  # 存在外推回调才改写
            inv_freq = post_process(inv_freq)  # 应用 llama3/yarn 频率修正
        # t: [max_position]；与 inv_freq 做外积得到 [max_position, rotary_dim//2] 的角度
        t = torch.arange(max_position_embeddings, dtype=torch.float)  # 所有位置 id
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # 外积得到角度矩阵
        cos = freqs.cos()  # 角度余弦
        sin = freqs.sin()  # 角度正弦
        # 只读 buffer：下划线属性不参与 state_dict；拼接后形状 [max_position, rotary_dim]
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)  # 缓存拼接 cos|sin
        # flashinfer kernel 只支持这几种 head_size
        assert self.head_size in [64, 128, 256, 512]  # 校验头维受支持

        # 延迟导入：避免无 GPU / 无 flashinfer 的环境在 import 阶段就失败
        from flashinfer import apply_rope_with_cos_sin_cache_inplace  # 原地 RoPE kernel

        self.apply_rope_with_cos_sin_cache_inplace = apply_rope_with_cos_sin_cache_inplace  # 保存 kernel 引用

    def forward(  # 按 positions 索引缓存，对 q/k 原地旋转
        self,  # 持有 _cos_sin_cache 与 kernel 引用
        positions: torch.Tensor,  # [num_tokens] 位置 id
        query: torch.Tensor,  # [num_tokens, num_heads, head_size]
        key: torch.Tensor,  # [num_tokens, num_heads, head_size]
    ) -> Tuple[torch.Tensor, torch.Tensor]:  # 返回原地旋转后的 (query, key)
        """对 q/k 原地施加 RoPE。

        positions: [num_tokens] 的整型张量
        query/key: [num_tokens, num_heads, head_size]
        返回: (query, key)，内容已被原地旋转
        """
        self.apply_rope_with_cos_sin_cache_inplace(  # 调用 flashinfer 原地 kernel
            positions=positions,  # 每个 token 的位置
            query=query,  # 待旋转的 Q
            key=key,  # 待旋转的 K
            head_size=self.head_size,  # 头维
            cos_sin_cache=self._cos_sin_cache,  # 预计算的 cos/sin 缓存
        )
        return query, key  # 返回同一份原地更新后的张量


def _get_rope(  # 内部工厂：按 rope_scaling 分派到具体 RoPE 构造
    head_dim: int,  # 头维
    rotary_dim: int,  # 参与旋转的维度
    max_position: int,  # 最大位置数
    base: float,  # 频率基数
    rope_scaling: Dict[str, Any] | None = None,  # 长度外推配置
) -> RotaryEmbedding:  # 按配置构造 RoPE 实例
    """根据 rope_scaling 配置选择具体构造方式。

    rope_scaling 为 None 或 rope_type="default" 时使用标准 RoPE；
    也支持 "llama3" / "yarn" 两种长度外推。
    """
    if rope_scaling is None:  # 无外推配置则用标准 RoPE
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)  # 直接构造
    # 不同模型的 scaling 字段互不相同，按 rope_type 分派
    match rope_scaling["rope_type"]:  # 依据外推类型选择实现
        case "default":  # 标准 RoPE
            return RotaryEmbedding(head_dim, rotary_dim, max_position, base)  # 不修改频率

        case "llama3":  # Llama 3 分段缩放
            # Llama 3 分段缩放：高频（短波）保持原频率，
            # 低频（长波）平滑过渡到除以 factor。
            scaling_factor: float = rope_scaling["factor"]  # 缩放因子
            low_freq_factor: float = rope_scaling["low_freq_factor"]  # 低频阈值
            high_freq_factor: float = rope_scaling["high_freq_factor"]  # 高频阈值
            original_max_position: int = rope_scaling["original_max_position_embeddings"]  # 原始训练长度

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:  # 改写逆频率
                # 波长 = 2π / 频率
                wave_len = 2 * math.pi / inv_freq  # 每个旋转对的波长
                # 不开启平滑时：短波保持，长波整体缩小
                if low_freq_factor == high_freq_factor:  # 两阈值相同即无平滑过渡
                    return torch.where(  # 按波长阈值二选一
                        wave_len < original_max_position / high_freq_factor,  # 短波条件
                        inv_freq,  # 短波保持原频率
                        inv_freq / scaling_factor,  # 长波除以缩放因子
                    )

                # 在 low/high 两个阈值之间做线性插值，实现平滑过渡
                delta = high_freq_factor - low_freq_factor  # 阈值跨度
                smooth = (original_max_position / wave_len - low_freq_factor) / delta  # 平滑系数
                smooth = torch.clamp(smooth, 0, 1)  # 夹到 [0, 1]
                factor = (1 - smooth) / scaling_factor + smooth  # 插值后的缩放因子
                return factor * inv_freq  # 返回缩放后的逆频率

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)  # 带回调构造

        case "yarn":  # YaRN 长度外推
            # YaRN：按旋转圈数把维度分成低/中/高三段，只在中间段做插值
            factor: float = rope_scaling["factor"]  # 整体缩放因子
            beta_fast: float = rope_scaling.get("beta_fast", 32.0)  # 高频边界（旋转圈数）
            beta_slow: float = rope_scaling.get("beta_slow", 1.0)  # 低频边界（旋转圈数）
            orig_max_pos: int = rope_scaling["original_max_position_embeddings"]  # 原始训练长度

            def _find_correction_dim(num_rotations: float) -> float:  # 由旋转圈数反推维度下标
                # 给定旋转圈数，求对应的维度下标
                return rotary_dim * math.log(orig_max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))  # 解析解

            # 修正区间 [low, high]，夹在合法维度范围内
            low = max(math.floor(_find_correction_dim(beta_fast)), 0)  # 区间下界，不小于 0
            high = min(math.ceil(_find_correction_dim(beta_slow)), rotary_dim // 2 - 1)  # 区间上界，不越界

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:  # 改写逆频率
                # ramp 在 [low, high] 内从 0 线性升到 1，区间外饱和
                ramp = torch.clamp(  # 计算每维的插值系数
                    (torch.arange(rotary_dim // 2, dtype=torch.float32) - low) / max(high - low, 1),  # 线性斜坡
                    0, 1,  # 夹到 [0, 1]
                )
                # 区间外保持原频率，区间内逐渐过渡到 inv_freq / factor
                return (inv_freq / factor) * ramp + inv_freq * (1 - ramp)  # 按斜坡混合

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)  # 带回调构造

    # 未知的 scaling 类型直接报错，避免静默使用错误的位置编码
    raise ValueError(f"Unsupported {rope_scaling = }")  # 抛出明确错误


# RoPE 缓存无法在 meta device 上计算，需要在真实设备上构造；
# 该变量记录构造缓存时应使用的设备。
_ROPE_DEVICE: torch.device | None = None  # 默认未指定，遇到 meta 设备时才需要


def set_rope_device(device: torch.device):  # 设置 RoPE 缓存构造设备
    """记录 RoPE 缓存应在哪个设备上创建（用于 meta 设备初始化流程）。"""  # 仅赋值全局变量，无返回值
    global _ROPE_DEVICE  # 声明修改模块级变量
    _ROPE_DEVICE = device  # 记录目标设备


@functools.cache  # 相同参数只构造一次，避免重复计算缓存
def get_rope(  # 对外工厂：带 functools.cache，相同参数复用同一实例
    head_dim: int,  # 头维
    rotary_dim: int,  # 参与旋转的维度
    max_position: int,  # 最大位置数
    base: float,  # 频率基数
    rope_scaling: Tuple[Tuple[str, Any], ...] | None = None,  # tuple 形式的外推配置
) -> RotaryEmbedding:  # 带缓存的 RoPE 工厂
    """带缓存的工厂：相同参数只构造一个 RotaryEmbedding 实例。

    rope_scaling 用 tuple 形式传入，才能作为 functools.cache 的哈希键。
    """
    rope_map = dict(rope_scaling) if rope_scaling is not None else None  # tuple 转回 dict 供内部使用
    # torch.tensor([]) 默认落在当前默认设备，用它探测是否为 meta 设备
    t = torch.tensor([])  # 探测当前默认设备
    if t.device == torch.device("meta"):  # meta 设备无法做真实数值计算
        # meta 设备上无法做真实数值计算，必须切到 _ROPE_DEVICE 再构造
        if _ROPE_DEVICE is None:  # 未预先指定设备则无法构造
            raise RuntimeError(  # 缺少设备配置，无法在 meta 下构造缓存，直接报错
                "We cannot use meta device for rope. Please call set_rope_device() first."  # 提示先设置设备
            )
        with torch.device(_ROPE_DEVICE):  # 临时切换到真实设备
            return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)  # 在真实设备上构造
    return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)  # 常规设备直接构造


__all__ = ["get_rope", "RotaryEmbedding", "set_rope_device"]  # 对外导出 RoPE 相关接口
