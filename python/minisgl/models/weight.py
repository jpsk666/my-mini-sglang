"""权重加载：流式读取 safetensors，按 TP 切分、合并、堆叠专家。

加载过程不把整个 checkpoint 读进内存：

- 逐文件、逐张量读取（峰值 CPU 内存约等于单个完整张量）；
- 需要合并的投影（q/k/v、gate/up）先缓存，凑齐后 concat；
- MoE 的专家逐个缓存，凑齐后 stack 成 [num_experts, ...]。
"""

from __future__ import annotations

import glob
import re
from typing import Dict, Iterator, Tuple

import safetensors
import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import cached_load_hf_config, div_ceil, download_hf_weight
from tqdm import tqdm

# 输出维需要按 TP 切分的投影（列并行）
_SPLIT_DIM_0 = [".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".up_proj"]
# 输入维需要按 TP 切分的投影（行并行）
_SPLIT_DIM_1 = [".o_proj", ".down_proj"]

# 合并规则：HF 中分开的投影 -> MiniSGL 中融合后的投影
# 例如 .q_proj/.k_proj/.v_proj 合并成 .qkv_proj，槽位分别是 q/k/v
_MERGE_GROUPS = {
    ".q_proj": (".qkv_proj", ("q", "k", "v")),
    ".k_proj": (".qkv_proj", ("q", "k", "v")),
    ".v_proj": (".qkv_proj", ("q", "k", "v")),
    ".gate_proj": (".gate_up_proj", ("gate", "up")),
    ".up_proj": (".gate_up_proj", ("gate", "up")),
}
# 每个被合并投影在融合张量中的槽位名
_SLOT_NAMES = {
    ".q_proj": "q",
    ".k_proj": "k",
    ".v_proj": "v",
    ".gate_proj": "gate",
    ".up_proj": "up",
}
# 匹配 HF 中逐专家存储的 key，如 "model.layers.0.mlp.experts.3.gate_proj.weight"
_EXPERT_PATTERN = re.compile(r"^(?P<prefix>.+\.experts)\.(?P<idx>\d+)\.(?P<name>.+)$")


def _shard_tensor(key: str, value: torch.Tensor, r: int, n: int, num_kv_heads: int):
    """从完整张量中取出第 r/n 个分片，返回连续拷贝。

    返回示例（n=4, r=1）：
        .q_proj  [4096, 4096] -> [1024, 4096]
        .o_proj  [4096, 4096] -> [4096, 1024]
        embed    [151936, 4096] -> [37984, 4096]
    """
    if any(key.count(sub) for sub in _SPLIT_DIM_0):
        # K/V 投影在 GQA 下按“头”切分，而不是简单按行数均分
        is_kv_proj = any(key.count(sub) for sub in (".k_proj", ".v_proj"))
        if is_kv_proj and num_kv_heads is not None and num_kv_heads < n:
            head_dim = value.shape[0] // num_kv_heads
            # 本 rank 负责的 KV 头区间（允许拷贝，故用整除下取整）
            head_idx = r * num_kv_heads // n
            return value[head_idx * head_dim : (head_idx + 1) * head_dim].clone()
        # Q/gate/up：直接沿输出维均分
        return value.chunk(n, dim=0)[r].clone()
    elif any(key.count(sub) for sub in _SPLIT_DIM_1):
        # o_proj / down_proj：沿输入维均分
        return value.chunk(n, dim=1)[r].clone()
    elif key.count("lm_head") or key.count("embed_tokens"):
        # 词表并行：按行均分，最后一段可能不足
        num_embeddings = value.shape[0]
        num_embeddings_per_partition = div_ceil(num_embeddings, n)
        vocab_start_idx = r * num_embeddings_per_partition
        vocab_end_idx = min((r + 1) * num_embeddings_per_partition, num_embeddings)
        return value[vocab_start_idx:vocab_end_idx, :].clone()
    else:
        # 其余权重（norm、bias 等）不做切分
        return value


def _get_merge_info(key: str):
    """若 key 属于某个合并组，返回 (融合后的 key, 当前槽位, 全部槽位)；否则 None。

    示例：
        "model.layers.0.self_attn.q_proj.weight"
        -> ("model.layers.0.self_attn.qkv_proj.weight", "q", ("q", "k", "v"))
    """
    for suffix, (fused_suffix, slots) in _MERGE_GROUPS.items():
        if key.count(suffix):
            return key.replace(suffix, fused_suffix), _SLOT_NAMES[suffix], slots
    return None


def _get_expert_stack_info(key: str) -> tuple[str, int] | None:
    """把逐专家存储的 key 映射成打包后的 key + 专家下标。

    示例：
        "model.layers.0.mlp.experts.3.gate_up_proj.weight"
        -> ("model.layers.0.mlp.experts.gate_up_proj", 3)
    """
    match = _EXPERT_PATTERN.match(key)
    if match is None:
        return None

    packed_name = match.group("name")
    # 权重后缀不再需要（运行时属性名就是 gate_up_proj）
    if packed_name.endswith(".weight"):
        packed_name = packed_name.removesuffix(".weight")
    return f"{match.group('prefix')}.{packed_name}", int(match.group("idx"))


def load_weight(model_path: str, device: torch.device) -> Iterator[Tuple[str, torch.Tensor]]:
    """流式权重加载器，逐个 yield 已完成切分/合并/上卡的 (name, tensor)。

    峰值 CPU 内存：一个完整张量 + 少量合并缓冲。
    """
    from .config import ModelConfig

    # repo id 会先下载成本地目录
    model_folder = download_hf_weight(model_path)
    config = ModelConfig.from_hf(cached_load_hf_config(model_path))
    files = glob.glob(f"{model_folder}/*.safetensors")
    # 如果只有 consolidated 文件则保留它，否则排除（避免重复加载）
    files = [f for f in files if not f.endswith("consolidated.safetensors")] or files
    tp_info = get_tp_info()

    # 合并缓冲区：融合 key -> {槽位: 张量}
    merge_buf: Dict[str, Dict[str, torch.Tensor]] = {}
    # MoE 专家缓冲区：打包 key -> {专家下标: 张量}
    expert_buf: Dict[str, Dict[int, torch.Tensor]] = {}
    for file in tqdm(files, desc="Loading weights", disable=not tp_info.is_primary()):
        # 用 safetensors 的 mmap 逐张量读取，避免整文件载入
        with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
            for name in f.keys():
                # 跳过多模态模型的视觉塔/投影层，只加载语言模型部分
                if name.startswith(("vision_tower.", "multi_modal_projector.")):
                    continue
                raw = f.get_tensor(name)
                # 去掉多模态包装前缀
                name = name.removeprefix("language_model.")
                # 按 TP 切出本 rank 需要的分片
                tensor = _shard_tensor(name, raw, tp_info.rank, tp_info.size, config.num_kv_heads)
                del raw

                if (info := _get_merge_info(name)) is None:
                    out = (name, tensor)
                else:
                    # 先把当前槽位放进缓冲，凑齐 q/k/v 或 gate/up 后再拼接
                    merged_key, slot, all_slots = info
                    merge_buf.setdefault(merged_key, {})[slot] = tensor
                    if not all(s in merge_buf[merged_key] for s in all_slots):
                        continue
                    parts = [merge_buf[merged_key][s] for s in all_slots]
                    del merge_buf[merged_key]
                    out = (merged_key, torch.cat(parts, dim=0))

                if config.is_moe and (expert_info := _get_expert_stack_info(out[0])) is not None:
                    # MoE：把逐专家权重堆叠成 [num_experts, ...]
                    packed_key, expert_idx = expert_info
                    slots = expert_buf.setdefault(packed_key, {})
                    slots[expert_idx] = out[1]
                    if len(slots) != config.num_experts:
                        continue
                    experts = [slots[idx] for idx in range(config.num_experts)]
                    del expert_buf[packed_key]
                    yield packed_key, torch.stack(experts, dim=0)
                else:  # 普通稠密模型
                    yield out[0], out[1]

    # 收尾检查：有残留说明 checkpoint 不完整
    assert not merge_buf, f"Incomplete merge groups in checkpoint: {list(merge_buf.keys())}"
    assert not expert_buf, f"Incomplete expert tensors in checkpoint: {list(expert_buf.keys())}"
