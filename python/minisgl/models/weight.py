"""权重加载：流式读取 safetensors，按 TP 切分、合并、堆叠专家。

加载过程不把整个 checkpoint 读进内存：

- 逐文件、逐张量读取（峰值 CPU 内存约等于单个完整张量）；
- 需要合并的投影（q/k/v、gate/up）先缓存，凑齐后 concat；
- MoE 的专家逐个缓存，凑齐后 stack 成 [num_experts, ...]。
"""

from __future__ import annotations  # 延迟注解求值，允许使用较新的类型写法

import glob  # 用通配符查找 checkpoint 目录下的 safetensors 文件
import re  # 正则匹配逐专家存储的权重 key
from typing import Dict, Iterator, Tuple  # 类型注解：缓冲字典、生成器与返回元组

import safetensors  # safetensors 库，支持 mmap 逐张量读取
import torch  # 张量库，用于切分、拼接与堆叠
from minisgl.distributed import get_tp_info  # 获取当前 rank 与 TP world size
from minisgl.utils import cached_load_hf_config, div_ceil, download_hf_weight  # 配置缓存、上取整除法、权重下载工具
from tqdm import tqdm  # 进度条，主 rank 加载时显示进度

# 输出维需要按 TP 切分的投影（列并行）
_SPLIT_DIM_0 = [".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".up_proj"]  # 沿维度 0 切分的投影后缀
# 输入维需要按 TP 切分的投影（行并行）
_SPLIT_DIM_1 = [".o_proj", ".down_proj"]  # 沿维度 1 切分的投影后缀

# 合并规则：HF 中分开的投影 -> MiniSGL 中融合后的投影
# 例如 .q_proj/.k_proj/.v_proj 合并成 .qkv_proj，槽位分别是 q/k/v
_MERGE_GROUPS = {  # 原后缀 -> (融合后缀, 融合张量的槽位顺序)
    ".q_proj": (".qkv_proj", ("q", "k", "v")),  # Q 投影归入 qkv 的 q 槽
    ".k_proj": (".qkv_proj", ("q", "k", "v")),  # K 投影归入 qkv 的 k 槽
    ".v_proj": (".qkv_proj", ("q", "k", "v")),  # V 投影归入 qkv 的 v 槽
    ".gate_proj": (".gate_up_proj", ("gate", "up")),  # gate 投影归入 gate_up 的 gate 槽
    ".up_proj": (".gate_up_proj", ("gate", "up")),  # up 投影归入 gate_up 的 up 槽
}
# 每个被合并投影在融合张量中的槽位名
_SLOT_NAMES = {  # 原后缀 -> 槽位名
    ".q_proj": "q",  # Q 投影对应 q 槽
    ".k_proj": "k",  # K 投影对应 k 槽
    ".v_proj": "v",  # V 投影对应 v 槽
    ".gate_proj": "gate",  # gate 投影对应 gate 槽
    ".up_proj": "up",  # up 投影对应 up 槽
}
# 匹配 HF 中逐专家存储的 key，如 "model.layers.0.mlp.experts.3.gate_proj.weight"
_EXPERT_PATTERN = re.compile(r"^(?P<prefix>.+\.experts)\.(?P<idx>\d+)\.(?P<name>.+)$")  # 捕获专家前缀、下标与权重名


def _shard_tensor(key: str, value: torch.Tensor, r: int, n: int, num_kv_heads: int):  # 从完整张量切出第 r/n 个 TP 分片
    """从完整张量中取出第 r/n 个分片，返回连续拷贝。

    参数:
        key:  权重名，用于判断切分维度与是否 GQA。
        value: 完整张量。
        r: 当前 rank，n: world size。
        num_kv_heads: KV 头数，GQA 下用于按头切分。
    返回示例（n=4, r=1）：
        .q_proj  [4096, 4096] -> [1024, 4096]
        .o_proj  [4096, 4096] -> [4096, 1024]
        embed    [151936, 4096] -> [37984, 4096]
    """
    if any(key.count(sub) for sub in _SPLIT_DIM_0):  # 列并行投影：沿输出维切分
        # K/V 投影在 GQA 下按“头”切分，而不是简单按行数均分
        is_kv_proj = any(key.count(sub) for sub in (".k_proj", ".v_proj"))  # 判断是否为 K/V 投影
        if is_kv_proj and num_kv_heads is not None and num_kv_heads < n:  # KV 头数少于 rank 数时需要特殊处理
            head_dim = value.shape[0] // num_kv_heads  # 由总行数反推单头维度
            # 本 rank 负责的 KV 头区间（允许拷贝，故用整除下取整）
            head_idx = r * num_kv_heads // n  # 将 KV 头尽量均匀分配给各 rank
            return value[head_idx * head_dim : (head_idx + 1) * head_dim].clone()  # 拷贝本 rank 负责的头段
        # Q/gate/up：直接沿输出维均分
        return value.chunk(n, dim=0)[r].clone()  # 沿维度 0 均分后取本 rank 分片
    elif any(key.count(sub) for sub in _SPLIT_DIM_1):  # 行并行投影：沿输入维切分
        # o_proj / down_proj：沿输入维均分
        return value.chunk(n, dim=1)[r].clone()  # 沿维度 1 均分后取本 rank 分片
    elif key.count("lm_head") or key.count("embed_tokens"):  # 词表并行：按行切分词嵌入
        # 词表并行：按行均分，最后一段可能不足
        num_embeddings = value.shape[0]  # 完整词表行数
        num_embeddings_per_partition = div_ceil(num_embeddings, n)  # 每 rank 至少分到的行数（上取整）
        vocab_start_idx = r * num_embeddings_per_partition  # 本 rank 词表起点
        vocab_end_idx = min((r + 1) * num_embeddings_per_partition, num_embeddings)  # 终点截断到词表末尾
        return value[vocab_start_idx:vocab_end_idx, :].clone()  # 拷贝本 rank 词表分片
    else:  # 不参与切分的权重
        # 其余权重（norm、bias 等）不做切分
        return value  # 原样返回，后续仍需保留


def _get_merge_info(key: str):  # 查询某个 key 是否属于需要合并的投影
    """若 key 属于某个合并组，返回 (融合后的 key, 当前槽位, 全部槽位)；否则 None。

    示例：
        "model.layers.0.self_attn.q_proj.weight"
        -> ("model.layers.0.self_attn.qkv_proj.weight", "q", ("q", "k", "v"))
    """
    for suffix, (fused_suffix, slots) in _MERGE_GROUPS.items():  # 逐个合并组匹配
        if key.count(suffix):  # 命中某个原投影后缀
            return key.replace(suffix, fused_suffix), _SLOT_NAMES[suffix], slots  # 返回融合 key、当前槽与全部槽
    return None  # 不属于任何合并组


def _get_expert_stack_info(key: str) -> tuple[str, int] | None:  # 解析逐专家 key，用于后续堆叠
    """把逐专家存储的 key 映射成打包后的 key + 专家下标。

    示例：
        "model.layers.0.mlp.experts.3.gate_up_proj.weight"
        -> ("model.layers.0.mlp.experts.gate_up_proj", 3)
    """
    match = _EXPERT_PATTERN.match(key)  # 尝试匹配 experts.<idx>.<name> 结构
    if match is None:  # 不是逐专家权重
        return None  # 交由普通路径处理

    packed_name = match.group("name")  # 取出专家权重名（如 gate_up_proj.weight）
    # 权重后缀不再需要（运行时属性名就是 gate_up_proj）
    if packed_name.endswith(".weight"):  # 去掉 .weight 后缀
        packed_name = packed_name.removesuffix(".weight")  # 得到运行时属性名
    return f"{match.group('prefix')}.{packed_name}", int(match.group("idx"))  # 返回打包 key 与专家下标


def load_weight(model_path: str, device: torch.device) -> Iterator[Tuple[str, torch.Tensor]]:  # 流式加载并逐项产出权重
    """流式权重加载器，逐个 yield 已完成切分/合并/上卡的 (name, tensor)。

    参数:
        model_path: 本地目录或 HF repo id。
        device: 目标设备，张量直接读到该设备。
    返回:
        生成器，每项为 (权重名, 已切分/合并/堆叠后的张量)；
        例如 ("model.layers.0.self_attn.qkv_proj.weight", Tensor[3*head_dim, hidden])。
    峰值 CPU 内存：一个完整张量 + 少量合并缓冲。
    """
    from .config import ModelConfig  # 局部导入，避免模块级循环依赖

    # repo id 会先下载成本地目录
    model_folder = download_hf_weight(model_path)  # 确保权重在本地，返回目录路径
    config = ModelConfig.from_hf(cached_load_hf_config(model_path))  # 读取 HF 配置并归一化
    files = glob.glob(f"{model_folder}/*.safetensors")  # 收集所有 safetensors 分片
    # 如果只有 consolidated 文件则保留它，否则排除（避免重复加载）
    files = [f for f in files if not f.endswith("consolidated.safetensors")] or files  # 优先排除 consolidated 以避免重复
    tp_info = get_tp_info()  # 当前 rank 与 world size

    # 合并缓冲区：融合 key -> {槽位: 张量}
    merge_buf: Dict[str, Dict[str, torch.Tensor]] = {}  # 缓存待合并的 q/k/v 或 gate/up 分片
    # MoE 专家缓冲区：打包 key -> {专家下标: 张量}
    expert_buf: Dict[str, Dict[int, torch.Tensor]] = {}  # 缓存待堆叠的逐专家权重
    for file in tqdm(files, desc="Loading weights", disable=not tp_info.is_primary()):  # 仅主 rank 显示进度条
        # 用 safetensors 的 mmap 逐张量读取，避免整文件载入
        with safetensors.safe_open(file, framework="pt", device=str(device)) as f:  # 打开分片，按需读取张量
            for name in f.keys():  # 遍历该分片中的所有权重名
                # 跳过多模态模型的视觉塔/投影层，只加载语言模型部分
                if name.startswith(("vision_tower.", "multi_modal_projector.")):  # 非语言模型权重
                    continue  # 直接跳过
                raw = f.get_tensor(name)  # 读取完整张量到目标设备
                # 去掉多模态包装前缀
                name = name.removeprefix("language_model.")  # 统一语言模型权重命名
                # 按 TP 切出本 rank 需要的分片
                tensor = _shard_tensor(name, raw, tp_info.rank, tp_info.size, config.num_kv_heads)  # 切分当前张量
                del raw  # 完整张量已切分，尽快释放

                if (info := _get_merge_info(name)) is None:  # 普通权重，无需合并
                    out = (name, tensor)  # 直接作为输出项
                else:  # 属于需要合并的投影
                    # 先把当前槽位放进缓冲，凑齐 q/k/v 或 gate/up 后再拼接
                    merged_key, slot, all_slots = info  # 解包融合 key、当前槽与全部槽
                    merge_buf.setdefault(merged_key, {})[slot] = tensor  # 把当前分片放入对应槽位
                    if not all(s in merge_buf[merged_key] for s in all_slots):  # 还有槽位未凑齐
                        continue  # 继续读取后续分片
                    parts = [merge_buf[merged_key][s] for s in all_slots]  # 按槽位顺序取出各段
                    del merge_buf[merged_key]  # 融合完成后清空该组缓冲
                    out = (merged_key, torch.cat(parts, dim=0))  # 沿输出维拼接成融合张量

                if config.is_moe and (expert_info := _get_expert_stack_info(out[0])) is not None:  # MoE 且为逐专家权重
                    # MoE：把逐专家权重堆叠成 [num_experts, ...]
                    packed_key, expert_idx = expert_info  # 解包打包 key 与专家下标
                    slots = expert_buf.setdefault(packed_key, {})  # 取该打包 key 的专家缓冲
                    slots[expert_idx] = out[1]  # 放入当前专家权重
                    if len(slots) != config.num_experts:  # 专家尚未凑齐
                        continue  # 等待其余专家
                    experts = [slots[idx] for idx in range(config.num_experts)]  # 按专家下标顺序整理
                    del expert_buf[packed_key]  # 堆叠完成后清空该组缓冲
                    yield packed_key, torch.stack(experts, dim=0)  # 产出 [num_experts, ...] 的堆叠权重
                else:  # 普通稠密模型
                    yield out[0], out[1]  # 直接产出单个权重

    # 收尾检查：有残留说明 checkpoint 不完整
    assert not merge_buf, f"Incomplete merge groups in checkpoint: {list(merge_buf.keys())}"  # 合并缓冲必须清空
    assert not expert_buf, f"Incomplete expert tensors in checkpoint: {list(expert_buf.keys())}"  # 专家缓冲必须清空
