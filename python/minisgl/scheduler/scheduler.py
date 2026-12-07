"""调度器主循环。

调度器与 Engine 分工：
- Scheduler：收消息、选 batch、管理请求生命周期与 KV cache 页；
- Engine：执行模型 forward 并采样。

默认使用 overlap 调度：上一轮 batch 的结果在 CPU 上处理的同时，
GPU 已开始执行下一轮 batch，从而隐藏 CPU 延迟。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用的类型注解

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias  # 类型工具：命名元组、永不返回、类型别名等

import torch  # 张量/CUDA stream 操作
from minisgl.core import Batch, Req  # Batch 为待执行批次；Req 为单个请求
from minisgl.env import ENV  # 环境变量开关，如是否禁用 overlap 调度
from minisgl.message import (  # 后端可接收的消息类型
    AbortBackendMsg,  # 中断请求消息
    BaseBackendMsg,  # 后端消息基类
    BatchBackendMsg,  # 批量消息，内含多条子消息
    DetokenizeMsg,  # 回送给前端的 detokenize 结果
    ExitMsg,  # 退出消息
    UserMsg,  # 新用户请求
)
from minisgl.utils import init_logger, load_tokenizer  # 日志器与 tokenizer 加载工具

from .cache import CacheManager  # KV cache 页与前缀缓存管理器
from .config import SchedulerConfig  # 调度器配置
from .decode import DecodeManager  # decode 阶段管理器
from .io import SchedulerIOMixin  # 与 tokenizer 通信的 mixin
from .prefill import ChunkedReq, PrefillManager  # prefill 管理器与分块请求类
from .table import TableManager  # 请求槽位管理器

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环依赖
    from minisgl.engine import BatchSamplingArgs, ForwardOutput  # 采样参数与 forward 输出类型


logger = init_logger(__name__)  # 本模块日志器

# (行号映射, 位置/长度) 二元组
Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]  # 两个等长张量组成的索引元组


# overlap 调度需要额外缓存一些数据，避免 IMA（非法内存访问）
class ForwardInput(NamedTuple):  # 一次 forward 的完整输入描述
    batch: Batch  # 本批请求
    sample_args: BatchSamplingArgs  # 采样参数（温度、top-k 等）
    input_tuple: Indice2D  # (token_mapping, positions)  # 取输入 token 的索引
    write_tuple: Indice2D  # (req_mapping, seq_lens 或 -1)  # 写回新 token 的索引


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"  # (输入, 输出) 二元组，用于 overlap 延迟处理


class Scheduler(SchedulerIOMixin):  # 调度器主体，继承 I/O 能力
    def __init__(self, config: SchedulerConfig):  # 构建引擎、流、三个管理器与 I/O
        from minisgl.engine import Engine  # 延迟导入，避免循环依赖

        self.engine = Engine(config)  # 创建引擎，持有模型与 KV cache

        # 单独一条 stream 处理元数据，与 Engine 的计算 stream 重叠
        self.device = self.engine.device  # 当前 CUDA 设备
        self.stream = torch.cuda.Stream(device=self.device)  # 调度侧元数据 stream
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)  # 引擎 stream 的上下文
        torch.cuda.set_stream(self.stream)  # 默认切换到调度 stream

        # 初始化三个管理器
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)  # 请求槽位管理器
        self.cache_manager = CacheManager(  # KV cache 页与前缀缓存管理器
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type  # 页数、页大小、共享页表、缓存类型
        )
        self.decode_manager = DecodeManager(config.page_size)  # decode 阶段管理器
        self.prefill_manager = PrefillManager(  # prefill 阶段管理器
            self.cache_manager, self.table_manager, self.decode_manager  # 共享上面三个组件
        )

        # 常用别名
        self.finished_reqs: Set[Req] = set()  # 上一轮刚结束的请求集合，防重复释放
        self.tokenizer = load_tokenizer(config.model_path)  # 加载 tokenizer，用于取 eos id
        self.eos_token_id = self.tokenizer.eos_token_id  # 结束符 id，用于判断生成结束
        self.token_pool = self.table_manager.token_pool  # 每个请求已见 token 的存储池
        self.prefill_budget = config.max_extend_tokens  # 每轮 prefill 的 token 预算
        # self.config = config

        # 初始化 I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)  # 装配收发函数

    def run_when_idle(self) -> None:  # 空闲时的后台维护钩子
        """空闲时执行后台任务；这里顺便做一次 cache 一致性检查。"""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")  # 仅主 rank 提示进入空闲
        self.cache_manager.check_integrity()  # 校验页统计是否自洽

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:  # overlap 调度的一轮
        """overlap 调度主循环。

        同一轮内：
        1. 收消息、调度下一批（CPU）；
        2. 在 engine stream 上启动下一批 forward（GPU）；
        3. 回到 CPU 处理上一批的结果。
        返回本轮启动的 (ForwardInput, ForwardOutput)，供下一轮处理。
        """
        # 没有待处理数据且没有可调度请求时才阻塞等待新消息
        blocking = not (  # 三种情况下都可立即返回、不阻塞
            last_data is not None  # 有上一批要处理就不阻塞
            or self.prefill_manager.runnable  # 有 prefill 请求可调度
            or self.decode_manager.runnable  # 有 decode 请求可调度
        )
        for msg in self.receive_msg(blocking=blocking):  # 收取并处理本轮消息
            self._process_one_msg(msg)  # 逐条分发

        forward_input = self._schedule_next_batch()  # 选批并准备元数据
        ongoing_data = None  # 默认本轮没有新 forward
        if forward_input is not None:  # 有可执行批次
            with self.engine_stream_ctx:  # 在 engine 的 stream 上执行
                # 等调度 stream 上的元数据准备好
                self.engine.stream.wait_stream(self.stream)  # 等待元数据 stream 完成
                ongoing_data = (forward_input, self._forward(forward_input))  # 执行 forward 并暂存结果

        self._process_last_data(last_data)  # CPU 侧处理上一批结果
        return ongoing_data  # 交给下一轮处理

    def normal_loop(self) -> None:  # 不重叠的简单循环
        """不 overlap 的简单循环（调试用）。"""
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)  # 无任务时才阻塞
        for msg in self.receive_msg(blocking=blocking):  # 收取并处理消息
            self._process_one_msg(msg)  # 逐条分发

        forward_input = self._schedule_next_batch()  # 选批
        ongoing_data = None  # 默认没有新 forward
        if forward_input is not None:  # 有可执行批次
            ongoing_data = (forward_input, self._forward(forward_input))  # 同步执行并保存结果

        self._process_last_data(ongoing_data)  # 立即处理本批结果

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:  # 调度器常驻入口
        """调度器常驻循环。"""
        if ENV.DISABLE_OVERLAP_SCHEDULING:  # 环境变量关闭 overlap
            with self.engine_stream_ctx:  # 直接在引擎 stream 上运行
                self.engine.stream.wait_stream(self.stream)  # 先对齐调度 stream
                while True:  # 永不退出，直到 ExitMsg 抛 KeyboardInterrupt
                    self.normal_loop()  # 简单循环
        else:
            assert torch.cuda.current_stream() == self.stream  # overlap 模式要求默认 stream 是调度 stream
            data = None  # 首轮没有上一批数据
            while True:  # 永不退出
                data = self.overlap_loop(data)  # 每轮处理上一批并启动下一批

    def shutdown(self) -> None:  # 优雅关闭调度器
        torch.cuda.synchronize(self.device)  # 等所有 GPU 任务完成
        self.sync_all_ranks()  # 各 rank 对齐后再退出
        self.engine.shutdown()  # 释放引擎资源

    def _process_last_data(self, last_data: ForwardData | None) -> None:  # 处理上一批 forward 的结果
        """处理上一批 forward 的结果：追加 token、判断结束、回复 tokenizer。"""
        if last_data is None:  # 首轮没有上一批
            return  # 直接返回

        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]  # 取出批次与输出中的 CPU token
        # 等 GPU -> CPU 的异步拷贝完成
        copy_done.synchronize()  # 确保 next_tokens_cpu 可用
        reply: List[DetokenizeMsg] = []  # 本轮要回送前端的消息
        new_finished_reqs: Set[Req] = set()  # 本轮新结束的请求
        # 批量释放页，避免反复 cat
        with self.cache_manager.lazy_free_region():  # 区间内页释放延迟合并
            for i, req in enumerate(batch.reqs):  # 逐个请求处理
                if isinstance(req, ChunkedReq):  # 分块 prefill 没有采样结果
                    continue  # 分块 prefill 不产生 token
                next_token = next_tokens_cpu[i]  # 该请求本 step 生成的新 token
                # 追加到请求的 token 序列
                req.append_host(next_token.unsqueeze(0))  # 追加到 host 侧序列
                next_token = int(next_token.item())  # 转成 Python int
                finished = not req.can_decode  # 达到长度上限等情况下已不可继续
                if not req.sampling_params.ignore_eos:  # 未忽略 eos 时检查结束符
                    finished |= next_token == self.eos_token_id  # 命中 eos 也视为结束
                reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))  # 构造回送消息

                # 注意：overlap 调度下请求可能被释放两次，第二次跳过
                if finished and req not in self.finished_reqs:  # 首次结束才释放资源
                    self.decode_manager.remove_req(req)  # 从 decode 集合移除
                    self._free_req_resources(req)  # 释放槽位与缓存页
                    new_finished_reqs.add(req)  # 记录本轮结束
                elif batch.is_prefill:  # prefill 且未分块：缓存前缀
                    self.cache_manager.cache_req(req, finished=False)  # 把前缀写入缓存，保留尾部

        self.finished_reqs = new_finished_reqs  # 更新已结束集合
        self.send_result(reply)  # 回送 tokenizer

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:  # 分发处理一条后端消息
        """分发并处理一条后端消息。"""
        if isinstance(msg, BatchBackendMsg):  # 批量消息
            # 批量消息逐条展开
            for msg in msg.data:  # 递归处理每条子消息
                self._process_one_msg(msg)  # 复用单条处理逻辑
        elif isinstance(msg, ExitMsg):  # 退出消息
            raise KeyboardInterrupt  # 用中断异常跳出常驻循环
        elif isinstance(msg, UserMsg):  # 新用户请求
            logger.debug_rank0("Received user msg: %s", msg)  # 仅主 rank 打印调试日志
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len  # 输入长度与模型上限
            max_output_len = max_seq_len - input_len  # 还能生成多少 token
            if max_output_len <= 0:  # 输入本身已超限
                # 输入本身已经超过模型上限，丢弃
                return logger.warning_rank0(  # 告警并丢弃该请求
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "  # 打印输入与上限
                    f"request {msg.uid} is dropped."  # 指明被丢弃的请求
                )
            if msg.sampling_params.max_tokens > max_output_len:  # 请求的输出上限超过剩余空间
                msg.sampling_params.max_tokens = max_output_len  # 就地收紧到可用上限
                logger.warning_rank0(  # 记录调整日志
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."  # 说明调整后的值
                )
            self.prefill_manager.add_one_req(msg)  # 放入 prefill 队列
        elif isinstance(msg, AbortBackendMsg):  # 中断请求
            logger.debug_rank0("Aborting request %d", msg.uid)  # 打印被中断的 uid
            req_to_free = self.prefill_manager.abort_req(msg.uid)  # 先尝试从 prefill 队列移除
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)  # 否则从 decode 集合移除
            if req_to_free is not None:  # 找到对应请求才释放
                self._free_req_resources(req_to_free)  # 释放槽位与缓存页
        else:  # 未知消息类型
            logger.error(f"Unknown message type: {type(msg)}")  # 记录错误
            raise NotImplementedError  # 抛出未实现异常

    def _free_req_resources(self, req: Req) -> None:  # 释放请求占用的槽位与缓存
        """释放请求占用的槽位与 cache 页。"""
        self.table_manager.free(req.table_idx)  # 归还请求行
        self.cache_manager.cache_req(req, finished=True)  # 结束态写入缓存并释放尾部页

    def _prepare_batch(self, batch: Batch) -> ForwardInput:  # 为一批请求准备 forward 所需元数据
        """补齐 batch、分配页、生成位置/映射等元数据。

        返回 ForwardInput，其中 input_tuple 与 write_tuple 均为 (mapping, positions/lens) 形状的一维张量。
        """
        # decode batch 按 CUDA Graph 粒度 padding
        self.engine.graph_runner.pad_batch(batch)  # 补齐到固定 batch 大小
        # 为新 token 分配物理页并写 page table
        self.cache_manager.allocate_paged(batch.reqs)  # 分配缺失页并更新页表
        # 位置编码：[cached_len, device_len)
        batch.positions = _make_positions(batch, self.device)  # 每个 token 的位置 id
        input_mapping = _make_input_tuple(batch, self.device)  # 取输入 token 的索引元组
        write_mapping = _make_write_tuple(batch, self.device)  # 写回新 token 的索引元组
        # out_loc 是每个 token 在扁平 cache 中的写入位置
        batch.out_loc = self.engine.page_table[input_mapping]  # 由页表查出物理写入位置
        # 让 attention 后端准备 kernel 元数据
        self.engine.attn_backend.prepare_metadata(batch)  # 生成 attention kernel 所需的元数据
        return ForwardInput(  # 打包成本次 forward 的输入
            batch=batch,  # 本批请求
            sample_args=self.engine.sampler.prepare(batch),  # 采样参数
            input_tuple=input_mapping,  # 输入索引
            write_tuple=write_mapping,  # 写回索引
        )

    def _schedule_next_batch(self) -> ForwardInput | None:  # 选择并准备下一批
        # 待办：支持其它策略，例如 decode 优先
        # 当前策略：prefill 优先，没有 prefill 时才做 decode
        batch = (  # 先尝试 prefill，再回退到 decode
            self.prefill_manager.schedule_next_batch(self.prefill_budget)  # prefill 批次
            or self.decode_manager.schedule_next_batch()  # decode 批次
        )
        return self._prepare_batch(batch) if batch else None  # 有批次则准备元数据，否则返回 None

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:  # 执行模型 forward
        """执行模型 forward，并把采样结果写回 token_pool。

        返回 ForwardOutput，其中 next_tokens_cpu 是形状 [batch] 的 CPU 张量。
        """
        batch, sample_args, input_mapping, output_mapping = forward_input  # 解包输入描述
        # 从 token_pool 取出本 step 的输入 token
        batch.input_ids = self.token_pool[input_mapping]  # 按索引取出输入 token
        forward_output = self.engine.forward_batch(batch, sample_args)  # 调用引擎执行 forward 与采样
        # 把新 token 写回对应请求的行
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu  # 散射写回新 token
        # 更新 decode 集合
        self.decode_manager.filter_reqs(forward_input.batch.reqs)  # 合并可继续 decode 的请求
        return forward_output  # 返回引擎输出


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:  # 生成每个 token 的位置 id
    """为 batch 内每个 token 生成位置 id。

    返回形状 [sum(extend_len)] 的 int32 张量。
    示例（请求 A: cached=3, device_len=5；请求 B: cached=0, device_len=2）：
        [3, 4, 0, 1]
    """
    needed_size = sum(r.extend_len for r in batch.padded_reqs)  # padding 后所有请求待处理 token 总数
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)  # pinned 缓冲，便于异步拷贝
    offset = 0  # 当前写入位置
    for req in batch.padded_reqs:  # 逐请求填位置
        length = req.extend_len  # 该请求本 step 的 token 数
        torch.arange(  # 生成连续位置 [cached_len, device_len)
            req.cached_len,  # 起始位置
            req.device_len,  # 结束位置（不含）
            dtype=torch.int32,  # 与索引类型保持一致
            out=indices_host[offset : offset + length],  # 直接写入目标切片
        )
        offset += length  # 推进写指针
    return indices_host.to(device, non_blocking=True)  # 异步拷到设备


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:  # 生成输入 token 的索引元组
    """生成 (token 所属行号, 位置) 的索引元组。

    两个张量等长，均为 [sum(extend_len)]；
    token_mapping 示例（两个请求长度 3、2）：
        [0, 0, 0, 1, 1]
    """
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)  # pinned 行号缓冲
    offset = 0  # 当前写入位置
    for req in batch.padded_reqs:  # 逐请求填行号
        length = req.extend_len  # 该请求本 step 的 token 数
        mapping_host[offset : offset + length].fill_(req.table_idx)  # 整段填该请求的行号
        offset += length  # 推进写指针
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)  # 行号与位置一起返回


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:  # 生成新 token 的写回索引
    """生成新 token 的写回位置。

    mapping 是请求行号；write 是写入列：
        - 可继续 decode 的请求写 device_len（下一个位置）；
        - 否则写 -1（该请求本 step 不产出 token）。
    两个张量形状均为 [len(batch.reqs)]。
    """
    mapping_list = [req.table_idx for req in batch.reqs]  # 每个请求的行号
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)  # 打包成 pinned 张量
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]  # 可写则写下一列，否则 -1
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)  # 打包成 pinned 张量
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)  # 异步拷到设备
