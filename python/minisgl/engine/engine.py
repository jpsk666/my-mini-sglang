"""推理引擎模块：初始化模型、KV cache、后端、采样器与 CUDA Graph，
并对外提供 ``forward_batch``。

初始化顺序（顺序不能随意调整）：

1. 建立 TP 进程组；
2. 在 meta 设备上建模型骨架，再流式加载权重；
3. 根据剩余显存决定 KV cache 页数并分配；
4. 分配 page table；
5. 创建 attention / MoE 后端与采样器；
6. 捕获 decode 阶段的 CUDA Graph。
"""

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的类型

from datetime import timedelta  # 时间间隔类型，用于设置进程组超时
from typing import Any, Dict, NamedTuple, Tuple  # 通用类型、字典、具名元组与元组类型注解

import torch  # PyTorch 主库，负责张量、CUDA 与分布式
from minisgl.attention import create_attention_backend  # 按名称创建 attention 后端
from minisgl.core import Batch, Context, Req, set_global_ctx  # 核心数据结构：batch、上下文、请求与全局 ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info  # 分布式初始化/销毁与 pynccl 支持
from minisgl.kvcache import create_kvcache_pool  # 创建 KV cache 池
from minisgl.layers import set_rope_device  # 指定 RoPE 缓存所在设备
from minisgl.models import create_model, load_weight  # 模型构建与权重加载入口
from minisgl.moe import create_moe_backend  # 按名称创建 MoE 后端
from minisgl.utils import div_even, init_logger, is_sm90_supported, is_sm100_supported, torch_dtype  # 工具：整除、日志、架构判断与 dtype 上下文

from .config import EngineConfig  # Engine 运行配置
from .graph import GraphRunner, get_free_memory, mem_GB  # CUDA Graph 管理器、空闲显存查询与 GiB 格式化
from .sample import BatchSamplingArgs, Sampler  # 批量采样参数与采样器

logger = init_logger(__name__)  # 初始化本模块日志器


class ForwardOutput(NamedTuple):  # 一次 forward 的输出容器，字段按位置可解包
    """一次 forward 的输出。

    next_tokens_gpu : [batch] 采样结果（GPU）
    next_tokens_cpu : 同上（CPU，异步拷贝）
    copy_done_event : 标记 H2D 拷贝完成，用于 CPU 侧同步
    """

    next_tokens_gpu: torch.Tensor  # GPU 上的下一 token id，形状 [batch]
    next_tokens_cpu: torch.Tensor  # 异步拷到 CPU 的下一 token id，形状 [batch]
    copy_done_event: torch.cuda.Event  # 拷贝完成事件，CPU 侧可据此同步


class Engine:  # 单卡（或单 TP rank）推理引擎
    """单卡（或单 TP rank）推理引擎。"""

    def __init__(self, config: EngineConfig):  # 按配置完成引擎的全部初始化
        # 要求调用方在创建 Engine 前没有初始化 CUDA
        assert not torch.cuda.is_initialized()  # 确保 CUDA 尚未初始化，避免状态污染
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)  # 记录全局 TP 信息
        # 按硬件自动调整 backend / page_size 等字段
        _adjust_config(config)  # 依据 GPU 架构与模型类型自动修正配置

        self.device = torch.device(f"cuda:{config.tp_info.rank}")  # 当前 rank 对应的 CUDA 设备
        torch.cuda.set_device(self.device)  # 将当前进程绑定到该设备
        # 固定随机种子，保证 dummy 权重/图捕获可复现
        torch.manual_seed(42)  # 固定全局随机种子
        # Engine 使用独立 stream，和调度器的 stream 可重叠
        self.stream = torch.cuda.Stream()  # 创建引擎专用 CUDA stream
        torch.cuda.set_stream(self.stream)  # 切换当前 stream 为该专用 stream
        self.dtype = config.dtype  # 保存计算数据类型
        self.ctx = Context(config.page_size)  # 创建全局推理上下文
        set_global_ctx(self.ctx)  # 注册为全局 ctx，供各层访问

        self.tp_cpu_group = self._init_communication(config)  # 建立 TP 通信进程组
        # 记录加载模型前的空闲显存，用于后面计算 KV cache 预算
        init_free_memory = self._sync_get_memory()[1]  # 取各 rank 中最大的空闲显存（字节）
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")  # 仅主 rank 打印初始空闲显存

        # ======================= 模型初始化 ========================
        # RoPE 缓存必须在真实设备上构造（meta 设备无法计算）
        set_rope_device(self.device)  # 指定 RoPE 缓存构造设备
        # 先在 meta 设备建结构，避免随机初始化占用显存
        with torch.device("meta"), torch_dtype(config.dtype):  # 在 meta 设备且指定 dtype 下建模型
            self.model = create_model(config.model_config)  # 仅建立参数结构，不占真实显存
        # 再流式加载真实权重
        self.model.load_state_dict(self._load_weight_state_dict(config))  # 把真实权重灌入模型

        # ======================= KV cache 初始化 ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)  # 依据剩余显存计算页数
        num_tokens = self.num_pages * config.page_size  # 可容纳的 token 总数
        # +1 页作为 dummy page（CUDA Graph padding 用）
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(  # 创建 KV cache 池并挂到 ctx
            model_config=config.model_config,  # 模型结构配置，决定各层 cache 形状
            num_pages=self.num_pages + 1,  # 多分配一页给 dummy request 使用
            page_size=config.page_size,  # 每页 token 数
            device=self.device,  # cache 所在设备
            dtype=self.dtype,  # cache 数据类型
        )

        # ======================= Page table 初始化 ========================
        # 说明：1) 每行对齐到 128 字节；2) 存的是原始 token 槽位而非页号
        self.max_seq_len = min(config.max_seq_len, num_tokens)  # 实际可用最大序列长度取两者较小值
        aligned_max_seq_len = _align_up_32(self.max_seq_len)  # 行宽向上对齐到 32 的倍数
        # 多一行给 dummy request 使用
        self.ctx.page_table = self.page_table = torch.zeros(  # 分配 page table 并挂到 ctx
            (config.max_running_req + 1, aligned_max_seq_len),  # 行数含一条 dummy 行，列数为对齐后的长度
            dtype=torch.int32,  # 以 int32 存储 token 槽位
            device=self.device,  # 放在 GPU 上
        )

        # ======================= Attention / MoE 后端初始化 ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(  # 创建 attention 后端并挂到 ctx
            config.attention_backend, config.model_config  # 后端名称与模型配置
        )
        if config.model_config.is_moe:  # 仅 MoE 模型才初始化 MoE 后端
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)  # 创建 MoE 后端

        # ======================= 采样器初始化 ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)  # 创建批量采样器

        post_free_memory = self._sync_get_memory()[0]  # 取各 rank 中最小的空闲显存
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")  # 打印初始化后空闲显存

        # ======================= CUDA Graph 捕获初始化 ========================
        # dummy 请求用于把 batch padding 到固定的 graph size
        self.dummy_req = Req(  # 构造用于占位的 dummy 请求
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),  # 占位输入，仅一个 token
            table_idx=config.max_running_req,  # 使用 page table 的最后一行（dummy 行）
            cached_len=0,  # 无历史缓存
            output_len=1,  # 只生成一个 token
            uid=-1,  # 特殊 uid，标记为 dummy
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # dummy 请求的 page 全部指向 dummy page，避免读写真实 cache
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # 指向 dummy page，避免读写真实 cache
        self.graph_runner = GraphRunner(  # 创建 CUDA Graph 管理器并捕获所需图
            stream=self.stream,  # 捕获/重放使用的 stream
            device=self.device,  # 所在设备
            model=self.model,  # 被捕获的模型
            attn_backend=self.attn_backend,  # attention 后端，捕获前后需做准备
            cuda_graph_bs=config.cuda_graph_bs,  # 显式指定的 batch size 列表
            cuda_graph_max_bs=config.cuda_graph_max_bs,  # batch size 上限
            free_memory=init_free_memory,  # 初始空闲显存，用于推导列表
            max_seq_len=aligned_max_seq_len,  # 图内最大序列长度
            vocab_size=config.model_config.vocab_size,  # 词表大小，决定 logits 宽度
            dummy_req=self.dummy_req,  # padding 用的 dummy 请求
        )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:  # 建立 TP 通信组
        """建立 TP 通信组。

        - tp_size=1 或启用 pynccl：用 gloo 建组，并启用自定义 NCCL 通信器；
        - 否则：用 NCCL 建主组，另建一个 CPU gloo 组做元数据同步。

        返回：torch.distributed.ProcessGroup，供后续 all_reduce 等集合通信使用。
        """
        if config.tp_info.size == 1 or config.use_pynccl:  # 单卡或启用 pynccl 时走 gloo 主组
            torch.distributed.init_process_group(  # 用 gloo 初始化主进程组
                backend="gloo",  # CPU 通信后端
                rank=config.tp_info.rank,  # 当前 rank
                world_size=config.tp_info.size,  # 总 rank 数
                timeout=timedelta(seconds=config.distributed_timeout),  # 集合通信超时
                init_method=config.distributed_addr,  # rendezvous 地址
            )
            tp_cpu_group = torch.distributed.group.WORLD  # 直接复用全局组作为 CPU 组
            assert tp_cpu_group is not None  # 确保主组已成功创建
            # pynccl 的通信缓冲按单次最大 forward 的 hidden 大小分配
            max_bytes = (  # 计算通信缓冲区字节数
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize  # 最大 token 数 × hidden × 单元素字节
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)  # 启用自定义 NCCL 通信器
        else:  # 多卡且未启用 pynccl 时用 NCCL 建主组
            torch.distributed.init_process_group(  # 用 nccl 初始化主进程组
                backend="nccl",  # GPU 通信后端
                rank=config.tp_info.rank,  # 当前 rank
                world_size=config.tp_info.size,  # 总 rank 数
                timeout=timedelta(seconds=config.distributed_timeout),  # 集合通信超时
                init_method=config.distributed_addr,  # rendezvous 地址
            )
            # 额外的 CPU 组用于元数据广播
            tp_cpu_group = torch.distributed.new_group(backend="gloo")  # 另建 gloo 组做 CPU 侧同步
            assert tp_cpu_group is not None  # 确保 CPU 组创建成功
        return tp_cpu_group  # 返回供后续集合通信用

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:  # 构造权重字典
        """加载权重字典；调试时可改用随机 dummy 权重。

        返回：dict[str, Tensor]，键为参数名，值为对应设备/dtype 的权重张量。
        """
        if config.use_dummy_weight:  # 调试模式：用随机张量替代真实权重
            return {  # 按模型参数结构生成同形状随机权重
                k: torch.randn_like(v, device=self.device)  # 与参数同形状的随机张量
                for k, v in self.model.state_dict().items()  # 遍历所有参数
            }
        else:  # 正常模式：从磁盘加载真实权重
            return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}  # 逐个转成目标 dtype

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:  # 计算 KV cache 页数
        """根据加载模型后剩余的显存计算 KV cache 页数。

        每页字节数 = 2(K/V) * head_dim * local_kv_heads * page_size * dtype字节 * 层数

        返回：int，可分配的 KV cache 页数。
        """
        new_free_memory = self._sync_get_memory()[1]  # 加载模型后各 rank 的最大空闲显存
        cache_per_page = (  # 计算单页 KV cache 的字节数
            2  # key 与 value 两部分
            * config.model_config.head_dim  # 每个 head 的维度
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)  # 本 rank 分到的 KV head 数
            * config.page_size  # 每页 token 数
            * self.dtype.itemsize  # 单元素字节数
            * config.model_config.num_layers  # 层数
        )
        num_pages = config.num_page_override  # 优先使用显式覆盖的页数
        if num_pages is None:  # 未覆盖时按显存自动计算
            # 模型本身占用的显存
            model_memory = old_free_memory - new_free_memory  # 加载模型消耗的显存
            # 只把 memory_ratio 比例的空闲显存用于 KV cache
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory  # 可用于 cache 的字节数
            num_pages = available_memory // cache_per_page  # 按单页字节数换算页数

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"  # 页数过少说明显存不足
        num_tokens = num_pages * config.page_size  # 总 token 容量
        real_kv_size = num_pages * cache_per_page  # KV cache 实际占用字节
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")  # 打印分配结果
        return num_pages  # 返回最终页数

    def _sync_get_memory(self) -> Tuple[int, int]:  # 查询各 rank 的空闲显存
        """返回各 TP rank 中最小/最大的空闲显存（字节）。

        返回：(min_free_memory, max_free_memory)，均为字节整数。
        """
        torch.cuda.synchronize(self.device)  # 等待设备上所有 kernel 完成
        torch.cuda.empty_cache()  # 释放未被引用的缓存块，获得准确空闲值
        torch.cuda.reset_peak_memory_stats(self.device)  # 重置峰值统计，避免污染后续测量
        free_memory = get_free_memory(self.device)  # 读取本 rank 当前空闲显存
        # all_reduce MIN 同时求最小值和“最小的负值”（即最大值的相反数）
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)  # 用一正一负打包最小/最大
        torch.distributed.all_reduce(  # 在所有 rank 间归约
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group  # 取逐元素最小值
        )
        min_free_memory = int(free_mem_tensor[0].item())  # 还原最小空闲显存
        max_free_memory = -int(free_mem_tensor[1].item())  # 取负还原最大空闲显存
        # 各卡显存差异过大时直接报错，避免 OOM 发生在某个 rank
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:  # 差异超过 2GiB 视为不均衡
            logger.error(  # 打印不均衡详情
                f"Memory across TP ranks are imbalanced:"  # 提示信息前半段
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"  # 附上最小/最大显存
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")  # 直接失败，避免后续 OOM

        return min_free_memory, max_free_memory  # 返回最小与最大空闲显存

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:  # 执行一次 batch 前向并采样
        """执行一个 batch 的前向并采样下一个 token。

        返回：ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)，
        next_tokens_* 形状均为 [batch]。
        """
        assert torch.cuda.current_stream() == self.stream  # 要求调用方在引擎 stream 上执行
        with self.ctx.forward_batch(batch):  # 进入 batch 前向上下文，设置全局状态
            # decode 且 batch 大小已捕获时走 CUDA Graph
            if self.graph_runner.can_use_cuda_graph(batch):  # 判断是否满足图重放条件
                logits = self.graph_runner.replay(batch)  # 重放已捕获的图得到 logits
            else:  # 否则走普通 eager 前向
                logits = self.model.forward()  # 执行一次常规前向

        # 记录每个请求已生成一个 token
        for req in batch.reqs:  # 遍历 batch 内所有请求
            req.complete_one()  # 更新请求的已生成长度

        # 只为真实请求（不含 padding）采样
        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)  # 截取真实部分并采样为 int32
        # 异步拷回 CPU，并用 event 标记完成
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)  # 非阻塞拷贝到 CPU
        copy_done_event = torch.cuda.Event()  # 创建用于同步的 CUDA 事件
        copy_done_event.record(self.stream)  # 在引擎 stream 上记录事件
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)  # 打包三个字段返回

    def shutdown(self) -> None:  # 关闭引擎并释放资源
        """销毁 CUDA Graph 与分布式资源。"""
        # 先销毁 CUDA Graph，再释放通信资源（否则可能挂起）
        self.graph_runner.destroy_cuda_graphs()  # 删除图并回收显存
        torch.distributed.destroy_process_group()  # 销毁主进程组
        destroy_distributed()  # 清理自定义分布式状态


def _align_up_32(num: int) -> int:  # 向上对齐到 32 的倍数
    """向上对齐到 32 的倍数（page table 行宽按 128 字节对齐）。

    返回：int，不小于 num 的最小 32 的倍数。
    """
    return (num + 31) // 32 * 32  # 整数上取整到 32 的倍数


def _adjust_config(config: EngineConfig):  # 按硬件与模型类型自动调整配置
    """按硬件与模型类型自动调整配置（frozen dataclass，需 object.__setattr__）。

    就地修改 config，无返回值。
    """

    def override(attr: str, value: Any):  # 绕过 frozen 限制修改字段
        object.__setattr__(config, attr, value)  # 危险操作，谨慎使用

    if config.attention_backend == "auto":  # 仅在用户未显式指定时自动选择
        # Blackwell 用 TRT-LLM；Hopper 用 FA + FI 混合；其余用 FlashInfer
        backend = "trtllm" if is_sm100_supported() else ("fa,fi" if is_sm90_supported() else "fi")  # 按架构挑选后端
        override("attention_backend", backend)  # 写回选定的后端名
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")  # 打印选择结果

    # TRT-LLM kernel 只支持 16/32/64 的 page size
    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:  # 检查 TRT-LLM 的页大小约束
        override("page_size", 64)  # 不合法时强制改为 64
        logger.warning_rank0("Page size is overridden to 64 for TRTLLM backend")  # 提示已覆盖页大小

    if config.model_config.is_moe and config.moe_backend == "auto":  # MoE 模型且未指定后端时自动选择
        override("moe_backend", "fused")  # 默认使用融合后端
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")  # 打印选择结果
