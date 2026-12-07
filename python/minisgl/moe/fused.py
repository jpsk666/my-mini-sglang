"""融合 MoE 前向模块：top-k 路由 + Triton 专家计算。

实现三段式 fused 流程：

1. fused_topk      : softmax 后取 top-k，得到权重与专家 id；
2. moe_align_block_size : 按专家把 token 分桶，并补齐到 block 的整数倍；
3. fused_experts_impl   : 两次 Triton 矩阵乘（gate/up、down）+ 激活 + 求和。
"""

import functools  # 偏函数工具，用于固定部分 kernel 配置参数
from typing import Dict, Tuple  # 字典与元组类型注解

import torch  # PyTorch 主库，负责张量与设备管理
from minisgl.moe import BaseMoeBackend  # MoE 后端抽象基类
from minisgl.utils import div_ceil  # 向上取整除法


def fused_topk(  # 计算 top-k 专家与权重
    hidden_states: torch.Tensor,  # [tokens, hidden] 输入隐状态
    gating_output: torch.Tensor,  # [tokens, num_experts] 路由分数
    topk: int,  # 每个 token 选中的专家数
    renormalize: bool,  # 是否对 top-k 权重归一化
    num_token_non_padded: torch.Tensor | None = None,  # 有效 token 数，超出部分标记为 padding
) -> Tuple[torch.Tensor, torch.Tensor]:  # 返回 (权重, 专家 id)
    """计算每个 token 的 top-k 专家与权重。

    gating_output: [tokens, num_experts]
    返回:
        topk_weights: [tokens, topk] float32
        topk_ids:     [tokens, topk] int32（专家下标）
    """
    from sgl_kernel import topk_softmax  # 延迟导入 SGL 的 top-k softmax 算子

    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"  # 校验 token 数一致
    M, _ = hidden_states.shape  # 取出 token 数
    # 预分配输出，kernel 原地填充
    topk_weights = torch.empty(M, topk, dtype=torch.float32, device=hidden_states.device)  # 权重输出缓冲 [M, topk]
    topk_ids = torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)  # 专家 id 输出缓冲 [M, topk]
    topk_softmax(topk_weights, topk_ids, gating_output.float(), renormalize)  # 原地计算 top-k softmax
    # 需要时再把 top-k 权重归一化到和为 1
    if renormalize:  # 用户要求归一化时
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)  # 逐 token 归一化并防止除零
    if num_token_non_padded is not None:  # 存在 padding token 时清理其路由
        # 超出有效 token 数的位置标记为 -1（padding，后续忽略）
        indices = torch.arange(0, topk_ids.shape[0], device=topk_ids.device)  # 生成 token 行下标
        topk_ids[indices >= num_token_non_padded, :] = -1  # 把 padding 行的专家 id 置为 -1
    return topk_weights, topk_ids  # 返回权重与专家 id


def moe_align_block_size(  # 按专家分桶并对齐 block
    topk_ids: torch.Tensor, block_size: int, num_experts: int  # 专家 id、块大小与专家总数
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回排序下标、块专家 id、补齐后 token 数
    """把 token 按专家分桶，并补齐到 block_size 的整数倍。

    参数：
    - topk_ids: [total_tokens, top_k]，每个 token 的 top-k 专家下标
    - block_size: 分块矩阵乘的块大小
    - num_experts: 专家总数

    返回：
    - sorted_token_ids: 按专家排序后的 token 下标（含 padding）
    - expert_ids: 每个 block 对应的专家下标
    - num_tokens_post_padded: padding 后的 token 总数（必为 block_size 的倍数）

    每个专家分到的 token 数会被补齐到 block_size 的整数倍，
    这样后续分块矩阵乘的维度才能对齐。

    示例：
    设 topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]]，
    block_size = 4，num_experts = 4：
    - 共 12 个 (token, expert) 对，每个专家 3 个 token；
    - 每个专家补 1 个 padding token，凑成 4 的倍数；
    - 展平后追加 padding 下标 12，排序得到例如
      [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12]，
      其中 12 是不存在的 padding 位置，计算时会被忽略。
    """
    from sgl_kernel import moe_align_block_size as sgl_moe_align_block_size  # 延迟导入 SGL 分桶算子

    # 最坏情况下每个专家都要单独补齐
    max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)  # 估计补齐后最大 token 数
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device)  # 排序结果缓冲
    max_num_m_blocks = div_ceil(max_num_tokens_padded, block_size)  # 最大块数，向上取整
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device)  # 每块对应专家缓冲
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)  # 补齐后 token 总数缓冲
    cumsum_buffer = torch.empty((num_experts + 2,), dtype=torch.int32, device=topk_ids.device)  # 前缀和缓冲
    sgl_moe_align_block_size(  # 调用 SGL 分桶算子
        topk_ids,  # 输入专家 id
        num_experts + 1,  # 额外一个桶用于 padding
        block_size,  # 分块大小
        sorted_ids,  # 输出排序下标
        expert_ids,  # 输出每块专家 id
        num_tokens_post_pad,  # 输出补齐后 token 数
        cumsum_buffer,  # 前缀和临时缓冲
        True,  # 启用分桶模式
    )
    return sorted_ids, expert_ids, num_tokens_post_pad  # 返回三个输出缓冲


def get_default_config(  # 给出 Triton kernel 默认分块参数
    M: int,  # token 数
    E: int,  # 专家数
    N: int,  # 中间维
    K: int,  # hidden 维
    topk: int,  # 每个 token 的专家数
) -> Dict[str, int]:  # 返回分块参数字典
    """给出 Triton MoE kernel 的分块参数。

    M: token 数，E: 专家数，N: 中间维，K: hidden 维。
    token 数不超过专家数时用更小的 M 块，提高并行度。

    返回：dict，键为 BLOCK_SIZE_M/N/K 与 GROUP_SIZE_M。
    """

    config = {  # 默认配置：较大的 M 块
        "BLOCK_SIZE_M": 64,  # M 方向块大小
        "BLOCK_SIZE_N": 64,  # N 方向块大小
        "BLOCK_SIZE_K": 32,  # K 方向块大小
        "GROUP_SIZE_M": 8,  # M 方向分组数以提升 cache 复用
    }
    if M <= E:  # token 较少时并行度不足
        config = {  # 改用更小的 M 块、更大的 K 块
            "BLOCK_SIZE_M": 16,  # 更小的 M 块以提高并行
            "BLOCK_SIZE_N": 32,  # 更小的 N 块
            "BLOCK_SIZE_K": 64,  # 更大的 K 块
            "GROUP_SIZE_M": 1,  # 取消 M 分组
        }
    return config  # 返回选定配置


def try_get_optimal_moe_config(  # 按形状与 token 数选 kernel 配置
    w1_shape: Tuple[int, ...],  # w1 形状
    w2_shape: Tuple[int, ...],  # w2 形状
    top_k: int,  # 每个 token 的专家数
    M: int,  # token 数
) -> Dict[str, int]:  # 返回分块参数字典
    """按权重形状与 token 数选择 kernel 配置。

    返回：dict，同 get_default_config 的键结构。
    """
    E, _, N = w2_shape  # 从 w2 解析专家数与中间维
    config = get_default_config(M, E, N, w1_shape[2], top_k)  # 用默认策略生成配置
    return config  # 返回配置


def fused_experts_impl(  # 执行融合专家计算
    hidden_states: torch.Tensor,  # [tokens, hidden] 输入隐状态
    w1: torch.Tensor,  # [num_experts, 2*intermediate, hidden] gate/up 权重
    w2: torch.Tensor,  # [num_experts, hidden, intermediate] down 权重
    topk_weights: torch.Tensor,  # [tokens, topk] 路由权重
    topk_ids: torch.Tensor,  # [tokens, topk] 专家 id
    activation: str = "silu",  # 激活函数名
    apply_router_weight_on_input: bool = False,  # 是否在输入侧乘路由权重
) -> torch.Tensor:  # 返回 [tokens, hidden]
    """执行融合的专家计算，返回 [tokens, hidden]。

    w1: [num_experts, 2*intermediate, hidden]（gate 与 up 拼接）
    w2: [num_experts, hidden, intermediate]
    """
    from minisgl.kernel import fused_moe_kernel_triton, moe_sum_reduce_triton  # 延迟导入 Triton 算子
    from minisgl.layers import gelu_and_mul, silu_and_mul  # 延迟导入门控激活函数

    padded_size = 0  # 当前实现不支持额外的 padding 偏移
    assert hidden_states.shape[1] == w1.shape[2] - padded_size, "Hidden size mismatch"  # 校验 hidden 维一致
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"  # 校验权重与 id 形状一致
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"  # 要求输入连续
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"  # 要求 w1 连续
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"  # 要求 w2 连续
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]  # 校验 dtype 受支持
    num_tokens, _ = hidden_states.shape  # 取 token 数
    E, N, _ = w1.shape  # 取专家数与中间维
    M = num_tokens  # 本实现的 M 即全部 token
    # 按当前 token 数取 kernel 分块配置
    get_config_func = functools.partial(  # 固定权重形状与 topk 后得到配置函数
        try_get_optimal_moe_config,  # 被偏函数包装的配置选择函数
        w1.shape,  # w1 形状
        (w2.shape[0], w2.shape[1], w2.shape[2] - padded_size),  # 去除 padding 后的 w2 形状
        topk_ids.shape[1],  # 每个 token 的专家数
    )
    config = get_config_func(M)  # 先用全量 token 数取一次配置

    # 复用一块大 cache 存放两次矩阵乘的中间结果
    cache = torch.empty(  # 分配共享中间缓存
        M * topk_ids.shape[1] * max(N, w2.shape[1]),  # 取两次矩阵乘所需的最大容量
        device=hidden_states.device,  # 与输入同设备
        dtype=hidden_states.dtype,  # 与输入同 dtype
    )
    # 第一段：[tokens, topk, intermediate]（gate/up 输出）
    intermediate_cache1 = cache[: M * topk_ids.shape[1] * N].view(  # 从共享缓存切出第一段
        (M, topk_ids.shape[1], N),  # 形状 [tokens, topk, intermediate]
    )
    # 激活后的中间结果：宽度减半
    intermediate_cache2 = torch.empty(  # 单独分配激活后缓冲
        (M * topk_ids.shape[1], N // 2),  # 行数为 token×topk，列数为中间维一半
        device=hidden_states.device,  # 与输入同设备
        dtype=hidden_states.dtype,  # 与输入同 dtype
    )
    # 第二段：[tokens, topk, hidden]（down 输出）
    intermediate_cache3 = cache[: M * topk_ids.shape[1] * w2.shape[1]].view(  # 从共享缓存切出第二段
        (M, topk_ids.shape[1], w2.shape[1]),  # 形状 [tokens, topk, hidden]
    )
    compute_type = hidden_states.dtype  # 矩阵乘计算 dtype 与输入一致

    out_hidden_states = hidden_states  # 输出写回输入张量
    curr_hidden_states = hidden_states  # 当前处理的隐状态
    tokens_num, _ = curr_hidden_states.shape  # 当前 token 数
    begin_token_idx, end_token_idx = 0, num_tokens  # 本实现一次处理全部 token

    # 按实际 token 数裁剪 cache（当前实现一次处理全部 token）
    intermediate_cache1 = intermediate_cache1[:tokens_num]  # 裁剪第一段缓存
    intermediate_cache2 = intermediate_cache2[: tokens_num * topk_ids.shape[1]]  # 裁剪激活后缓存
    intermediate_cache3 = intermediate_cache3[:tokens_num]  # 裁剪第二段缓存
    config = get_config_func(tokens_num)  # 用实际 token 数重新取配置

    curr_topk_ids = topk_ids[begin_token_idx:end_token_idx]  # 当前处理范围的专家 id
    curr_topk_weights = topk_weights[begin_token_idx:end_token_idx]  # 当前处理范围的路由权重

    # 按专家分桶并对齐 block
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(  # 得到分桶与对齐结果
        curr_topk_ids, config["BLOCK_SIZE_M"], E  # 专家 id、块大小与专家数
    )

    # 第一次矩阵乘：hidden -> gate_up（w1）
    fused_moe_kernel_triton(  # 执行 gate/up 分块矩阵乘
        curr_hidden_states,  # 输入隐状态
        w1,  # gate/up 权重
        intermediate_cache1,  # 输出缓冲
        curr_topk_weights,  # 路由权重
        curr_topk_ids,  # 专家 id
        sorted_token_ids,  # 排序后的 token 下标
        expert_ids,  # 每块专家 id
        num_tokens_post_padded,  # 补齐后 token 数
        apply_router_weight_on_input,  # 是否输入侧乘路由权重
        topk_ids.shape[1],  # top-k 专家数
        config,  # 分块配置
        compute_type=compute_type,  # 计算 dtype
    )
    # 激活：act(gate) * up，结果宽度减半
    FN_MAP = {"silu": silu_and_mul, "gelu": gelu_and_mul}  # 激活名到门控函数映射
    FN_MAP[activation](intermediate_cache1.view(-1, N), intermediate_cache2)  # 执行门控激活并写入缓冲
    # 第二次矩阵乘：intermediate -> hidden（w2）
    fused_moe_kernel_triton(  # 执行 down 分块矩阵乘
        intermediate_cache2,  # 激活后的中间结果
        w2,  # down 权重
        (intermediate_cache3),  # 输出缓冲
        curr_topk_weights,  # 路由权重
        curr_topk_ids,  # 专家 id
        sorted_token_ids,  # 排序后的 token 下标
        expert_ids,  # 每块专家 id
        num_tokens_post_padded,  # 补齐后 token 数
        not apply_router_weight_on_input,  # 第二段与第一段互补地应用路由权重
        1,  # 该段 topk 维度为 1
        config,  # 分块配置
        compute_type=compute_type,  # 计算 dtype
    )

    # 把 top-k 个专家的输出按权重求和
    moe_sum_reduce_triton(  # 汇总 top-k 专家输出
        intermediate_cache3,  # down 输出
        out_hidden_states[begin_token_idx:end_token_idx],  # 写回输出张量
    )
    return out_hidden_states  # 返回与输入同形状的结果


class FusedMoe(BaseMoeBackend):  # 融合 MoE 后端实现
    """融合 MoE 后端：路由 + Triton 专家计算。"""

    def forward(  # 执行路由 + 专家计算
        self,
        hidden_states: torch.Tensor,  # [tokens, hidden] 输入隐状态
        w1: torch.Tensor,  # [num_experts, 2*intermediate, hidden] gate/up 权重
        w2: torch.Tensor,  # [num_experts, hidden, intermediate] down 权重
        gating_output: torch.Tensor,  # [tokens, num_experts] 路由分数
        topk: int,  # 每个 token 选中的专家数
        renormalize: bool,  # 是否归一化 top-k 权重
        activation: str = "silu",  # 激活函数名
        apply_router_weight_on_input: bool = False,  # 是否在输入侧乘路由权重
    ) -> torch.Tensor:  # 返回 [tokens, hidden]
        """执行融合 MoE 前向，返回 [tokens, hidden]。"""
        # 先做 top-k 路由
        topk_weights, topk_ids = fused_topk(  # 计算每个 token 的专家与权重
            hidden_states=hidden_states,  # 输入隐状态
            gating_output=gating_output,  # 路由分数
            topk=topk,  # 专家数
            renormalize=renormalize,  # 是否归一化
        )
        # 再执行融合专家计算
        return fused_experts_impl(  # 用路由结果执行专家 MLP
            hidden_states,  # 输入隐状态
            w1,  # gate/up 权重
            w2,  # down 权重
            topk_weights,  # 路由权重
            topk_ids,  # 专家 id
            activation,  # 激活函数
            apply_router_weight_on_input=apply_router_weight_on_input,  # 路由权重应用位置
        )
