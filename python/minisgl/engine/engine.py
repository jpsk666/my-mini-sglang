"""推理引擎：初始化模型、KV cache、后端、采样器与 CUDA Graph，
并对外提供 ``forward_batch``。

初始化顺序（顺序不能随意调整）：

1. 建立 TP 进程组；
2. 在 meta 设备上建模型骨架，再流式加载权重；
3. 根据剩余显存决定 KV cache 页数并分配；
4. 分配 page table；
5. 创建 attention / MoE 后端与采样器；
6. 捕获 decode 阶段的 CUDA Graph。
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, NamedTuple, Tuple

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, set_global_ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from minisgl.kvcache import create_kvcache_pool
from minisgl.layers import set_rope_device
from minisgl.models import create_model, load_weight
from minisgl.moe import create_moe_backend
from minisgl.utils import div_even, init_logger, is_sm90_supported, is_sm100_supported, torch_dtype

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)


class ForwardOutput(NamedTuple):
    """一次 forward 的输出。

    next_tokens_gpu : [batch] 采样结果（GPU）
    next_tokens_cpu : 同上（CPU，异步拷贝）
    copy_done_event : 标记 H2D 拷贝完成，用于 CPU 侧同步
    """

    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


class Engine:
    """单卡（或单 TP rank）推理引擎。"""

    def __init__(self, config: EngineConfig):
        # 要求调用方在创建 Engine 前没有初始化 CUDA
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        # 按硬件自动调整 backend / page_size 等字段
        _adjust_config(config)

        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        torch.cuda.set_device(self.device)
        # 固定随机种子，保证 dummy 权重/图捕获可复现
        torch.manual_seed(42)
        # Engine 使用独立 stream，和调度器的 stream 可重叠
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        # 记录加载模型前的空闲显存，用于后面计算 KV cache 预算
        init_free_memory = self._sync_get_memory()[1]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= 模型初始化 ========================
        # RoPE 缓存必须在真实设备上构造（meta 设备无法计算）
        set_rope_device(self.device)
        # 先在 meta 设备建结构，避免随机初始化占用显存
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        # 再流式加载真实权重
        self.model.load_state_dict(self._load_weight_state_dict(config))

        # ======================= KV cache 初始化 ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        # +1 页作为 dummy page（CUDA Graph padding 用）
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
        )

        # ======================= Page table 初始化 ========================
        # 说明：1) 每行对齐到 128 字节；2) 存的是原始 token 槽位而非页号
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        # 多一行给 dummy request 使用
        self.ctx.page_table = self.page_table = torch.zeros(
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= Attention / MoE 后端初始化 ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)

        # ======================= 采样器初始化 ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= CUDA Graph 捕获初始化 ========================
        # dummy 请求用于把 batch padding 到固定的 graph size
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # dummy 请求的 page 全部指向 dummy page，避免读写真实 cache
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
        )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        """建立 TP 通信组。

        - tp_size=1 或启用 pynccl：用 gloo 建组，并启用自定义 NCCL 通信器；
        - 否则：用 NCCL 建主组，另建一个 CPU gloo 组做元数据同步。
        """
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            # pynccl 的通信缓冲按单次最大 forward 的 hidden 大小分配
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            # 额外的 CPU 组用于元数据广播
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        """加载权重字典；调试时可改用随机 dummy 权重。"""
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        """根据加载模型后剩余的显存计算 KV cache 页数。

        每页字节数 = 2(K/V) * head_dim * local_kv_heads * page_size * dtype字节 * 层数
        """
        new_free_memory = self._sync_get_memory()[1]
        cache_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * self.dtype.itemsize
            * config.model_config.num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            # 模型本身占用的显存
            model_memory = old_free_memory - new_free_memory
            # 只把 memory_ratio 比例的空闲显存用于 KV cache
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """返回各 TP rank 中最小/最大的空闲显存（字节）。"""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        # all_reduce MIN 同时求最小值和“最小的负值”（即最大值的相反数）
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        # 各卡显存差异过大时直接报错，避免 OOM 发生在某个 rank
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        """执行一个 batch 的前向并采样下一个 token。"""
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            # decode 且 batch 大小已捕获时走 CUDA Graph
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        # 记录每个请求已生成一个 token
        for req in batch.reqs:
            req.complete_one()

        # 只为真实请求（不含 padding）采样
        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        # 异步拷回 CPU，并用 event 标记完成
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def shutdown(self) -> None:
        # 先销毁 CUDA Graph，再释放通信资源（否则可能挂起）
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    """向上对齐到 32 的倍数（page table 行宽按 128 字节对齐）。"""
    return (num + 31) // 32 * 32


def _adjust_config(config: EngineConfig):
    """按硬件与模型类型自动调整配置（frozen dataclass，需 object.__setattr__）。"""

    def override(attr: str, value: Any):  # 危险操作，谨慎使用
        object.__setattr__(config, attr, value)

    if config.attention_backend == "auto":
        # Blackwell 用 TRT-LLM；Hopper 用 FA + FI 混合；其余用 FlashInfer
        backend = "trtllm" if is_sm100_supported() else ("fa,fi" if is_sm90_supported() else "fi")
        override("attention_backend", backend)
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")

    # TRT-LLM kernel 只支持 16/32/64 的 page size
    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:
        override("page_size", 64)
        logger.warning_rank0("Page size is overridden to 64 for TRTLLM backend")

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")
