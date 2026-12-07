"""CUDA Graph 捕获与重放模块。

decode 阶段每个 step 的 batch 形状稳定，正是 CUDA Graph 的适用场景。
本文件会为若干 batch size 各捕获一张图，运行时按实际大小选择。

padding 策略：把 batch 补到最接近的已捕获大小，padding 位置指向
dummy request（只写 dummy page，不影响真实结果）。
"""

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的类型

import gc  # 垃圾回收，用于销毁图后主动回收显存
from dataclasses import dataclass  # 数据类装饰器，简化缓冲区结构定义
from typing import TYPE_CHECKING, Dict, List  # 仅类型检查常量、字典与列表类型注解

import torch  # PyTorch 主库，负责 CUDA Graph 与张量
from minisgl.core import Batch, Req, get_global_ctx  # 核心数据结构：batch、请求与全局 ctx
from minisgl.distributed import get_tp_info  # 查询全局 TP 信息
from minisgl.utils import init_logger  # 初始化日志器
from tqdm import tqdm  # 进度条，用于展示图捕获进度

if TYPE_CHECKING:  # 仅在类型检查阶段导入，避免运行时依赖
    from minisgl.attention import BaseAttnBackend  # attention 后端基类，仅用于类型注解
    from minisgl.models import BaseLLMModel  # 模型基类，仅用于类型注解

logger = init_logger(__name__)  # 初始化本模块日志器


@dataclass  # 自动生成 __init__，字段即缓冲张量
class GraphCaptureBuffer:  # 捕获图使用的固定输入/输出张量集合
    """捕获图中的固定输入/输出张量。

    input_ids: [max_bs]   输入 token id
    out_loc  : [max_bs]   每个 token 的 KV 写入位置
    positions: [max_bs]   位置编码
    logits   : [max_bs, vocab_size] 输出 logits
    """

    input_ids: torch.Tensor  # [max_bs] int32，图内固定的输入 token
    out_loc: torch.Tensor  # [max_bs] int32，每个 token 的 KV 写入槽位
    positions: torch.Tensor  # [max_bs] int32，位置编码
    logits: torch.Tensor  # [max_bs, vocab_size] float32，输出 logits

    @classmethod  # 类方法：作为按大小分配缓冲的工厂
    def init(cls, bs: int, vocab_size: int, device: torch.device) -> GraphCaptureBuffer:  # 按最大 batch 分配缓冲区
        """按最大 batch 大小分配一组固定张量。

        返回：GraphCaptureBuffer，各张量形状如类 docstring 所述。
        """
        return GraphCaptureBuffer(  # 逐个分配固定形状张量
            input_ids=torch.zeros(bs, dtype=torch.int32, device=device),  # 输入 token 缓冲
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),  # KV 写入位置缓冲
            positions=torch.zeros(bs, dtype=torch.int32, device=device),  # 位置编码缓冲
            logits=torch.empty(bs, vocab_size, dtype=torch.float32, device=device),  # logits 输出缓冲
        )

    def set_batch(self, batch: Batch) -> None:  # 让 batch 字段指向缓冲区切片（捕获时）
        """让 batch 的输入字段指向 buffer 切片（捕获时使用）。"""  # 无返回值，原地改写 batch 字段
        _slice = slice(batch.padded_size)  # 取前 padded_size 个位置
        batch.input_ids = self.input_ids[_slice]  # 输入指向 buffer 切片
        batch.out_loc = self.out_loc[_slice]  # 写入位置指向 buffer 切片
        batch.positions = self.positions[_slice]  # 位置编码指向 buffer 切片

    def copy_from(self, batch: Batch) -> None:  # 把实际 batch 数据拷进缓冲区（重放前）
        """把实际 batch 的输入拷进 buffer（重放前使用）。"""  # 只拷前 padded_size 个位置
        _slice = slice(batch.padded_size)  # 取前 padded_size 个位置
        self.input_ids[_slice] = batch.input_ids  # 拷贝输入 token
        self.out_loc[_slice] = batch.out_loc  # 拷贝 KV 写入位置
        self.positions[_slice] = batch.positions  # 拷贝位置编码


def _determine_cuda_graph_bs(  # 决定要捕获的 batch size 列表
    cuda_graph_bs: List[int] | None,  # 用户显式指定的列表
    cuda_graph_max_bs: int | None,  # 用户指定的最大 batch size
    free_memory: int,  # 可用空闲显存（字节）
) -> List[int]:  # 返回排序前的 batch size 列表
    """决定要捕获哪些 batch size。

    默认覆盖 1/2/4 以及从 8 开始每 8 个一档；
    显存越大，上限越高。

    返回：List[int]，待捕获的 batch size 升序列表（可能为空）。
    """
    if cuda_graph_bs is not None:  # 用户显式指定时直接采用
        return cuda_graph_bs  # 原样返回

    free_memory_gb = free_memory / (1 << 30)  # 把字节换算成 GiB
    if cuda_graph_max_bs is None:  # 未指定上限时按显存推导
        if free_memory_gb > 80:  # H200 等超大显存卡
            cuda_graph_max_bs = 256  # 大显存卡使用更高上限
        else:  # 普通显存
            cuda_graph_max_bs = 160  # 使用较低上限

    if cuda_graph_max_bs < 1:  # 上限非法时禁用图
        return []  # 返回空列表表示不捕获

    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))  # 小尺寸逐个 + 大尺寸每 8 一档


def mem_GB(size: int) -> str:  # 把字节数格式化成 GiB 字符串
    """把字节数格式化成 GiB 字符串，便于日志阅读。

    返回：str，例如 12.34 GiB。
    """
    return f"{size / (1024**3):.2f} GiB"  # 保留两位小数并带单位


def get_free_memory(device: torch.device) -> int:  # 查询设备空闲显存
    """返回设备当前空闲显存（字节）。

    返回：int，当前可用的空闲字节数。
    """
    return torch.cuda.mem_get_info(device)[0]  # 取 (free, total) 中的 free


class GraphRunner:  # 管理所有已捕获 CUDA Graph 的组件
    """管理所有已捕获的 CUDA Graph。"""  # 负责捕获、重放与按尺寸 padding

    def __init__(  # 按配置推导 batch size 并完成图捕获
        self,  # 实例自身
        stream: torch.cuda.Stream,  # 捕获与重放使用的 stream
        device: torch.device,  # 图所在设备
        model: BaseLLMModel,  # 被捕获的模型
        attn_backend: BaseAttnBackend,  # attention 后端
        cuda_graph_bs: List[int] | None,  # 显式 batch size 列表
        cuda_graph_max_bs: int | None,  # batch size 上限
        free_memory: int,  # 初始空闲显存
        max_seq_len: int,  # 图内最大序列长度
        vocab_size: int,  # 词表大小
        dummy_req: Req,  # padding 用的 dummy 请求
    ) -> None:  # 无返回值；构造末尾即完成全部图的捕获
        cuda_graph_bs = _determine_cuda_graph_bs(  # 推导最终要捕获的 batch size
            cuda_graph_bs=cuda_graph_bs,  # 显式列表
            cuda_graph_max_bs=cuda_graph_max_bs,  # 上限
            free_memory=free_memory,  # 用于推导的空闲显存
        )
        self.attn_backend = attn_backend  # 保存后端引用
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0  # 最大捕获尺寸，空列表时为 0
        self.graph_bs_list = sorted(cuda_graph_bs)  # 升序保存，便于查找最小可容纳尺寸
        self.dummy_req = dummy_req  # 保存 dummy 请求
        self.stream = stream  # 保存 stream
        self.device = device  # 保存设备
        self._capture_graphs(max_seq_len, vocab_size, model)  # 执行实际捕获

    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel):  # 为每个尺寸捕获一张图
        """为 graph_bs_list 中的每个大小捕获一张图。

        无返回值，结果写入 self.graph_map 与 self.buffer。
        """
        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}  # batch size 到图的映射
        if self.max_graph_bs == 0:  # 没有需要捕获的尺寸
            return logger.info_rank0("CUDA graph is disabled.")  # 打印禁用日志后返回

        # 让后端先分配好捕获所需的固定 buffer
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)  # 后端预分配捕获缓冲

        torch.cuda.synchronize(self.device)  # 等待设备任务完成
        torch.cuda.empty_cache()  # 清空未引用缓存，得到准确显存
        torch.cuda.reset_peak_memory_stats(self.device)  # 重置峰值统计

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")  # 打印待捕获尺寸
        free_memory = get_free_memory(self.device)  # 读取捕获前空闲显存
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")  # 打印捕获前显存

        self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)  # 分配固定输入/输出缓冲

        # 从大到小捕获，便于复用内存池
        pbar = tqdm(  # 创建捕获进度条
            sorted(self.graph_bs_list, reverse=True),  # 大尺寸优先
            desc="Preparing for capturing CUDA graphs...",  # 进度条描述
            unit="batch",  # 单位
            disable=not get_tp_info().is_primary(),  # 非主 rank 不显示进度条
        )
        pool = None  # 首个图创建的内存池，后续图复用
        for bs in pbar:  # 逐个尺寸捕获
            free_memory = get_free_memory(self.device)  # 实时读取空闲显存
            pbar.desc = f"Capturing graphs: bs = {bs:<3} | avail_mem = {mem_GB(free_memory)}"  # 更新进度描述
            pbar.refresh()  # 刷新进度条显示
            graph = torch.cuda.CUDAGraph()  # 新建一张空图
            # 用 dummy 请求构造固定大小的 decode batch
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")  # 构造 bs 个 dummy 的 decode batch
            batch.padded_reqs = batch.reqs  # padding 请求即全部 dummy
            self.attn_backend.prepare_for_capture(batch)  # 通知后端准备捕获所需元数据
            self.buffer.set_batch(batch)  # 让 batch 输入指向固定缓冲
            # 先跑一次 warmup，再把同一次计算放进 graph 捕获
            with get_global_ctx().forward_batch(batch):  # 进入该 batch 的前向上下文
                self.buffer.logits[:bs] = model.forward()  # warmup：正常执行一次前向
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):  # 开始捕获图
                    self.buffer.logits[:bs] = model.forward()  # 捕获同一次前向计算
            if pool is None:  # 第一张图创建内存池
                pool = graph.pool()  # 后续图复用同一内存池，降低显存占用
            self.graph_map[bs] = graph  # 记录该尺寸的图

        free_memory = get_free_memory(self.device)  # 读取捕获后空闲显存
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")  # 打印捕获后显存

    def can_use_cuda_graph(self, batch: Batch) -> bool:  # 判断 batch 是否可走图
        """只有 decode 阶段且 batch 不超过最大捕获大小才能用图。"""  # 返回 bool
        return batch.is_decode and batch.size <= self.max_graph_bs  # 同时满足 decode 与尺寸约束

    def replay(self, batch: Batch) -> torch.Tensor:  # 重放对应尺寸的图
        """把输入拷进 buffer、重放对应大小的图，返回 logits。

        返回：logits，形状 [batch.size, vocab_size]。
        """
        assert self.can_use_cuda_graph(batch)  # 确保该 batch 可走图
        self.buffer.copy_from(batch)  # 把实际输入拷入固定缓冲
        g = self.graph_map[batch.padded_size]  # 取出与 padding 后尺寸对应的图
        self.attn_backend.prepare_for_replay(batch)  # 通知后端准备重放所需元数据
        g.replay()  # 重放图计算
        return self.buffer.logits[: batch.size]  # 返回真实部分的 logits

    def pad_batch(self, batch: Batch) -> None:  # 把 batch 补到已捕获尺寸
        """把 batch 补到已捕获的最小可用大小。"""  # 无返回值，原地改写 batch.padded_reqs
        padded_size = (  # 选择第一个不小于当前 batch 的已捕获大小
            next(bs for bs in self.graph_bs_list if bs >= batch.size)  # 取最小可容纳尺寸
            if self.can_use_cuda_graph(batch)  # 仅在图可用时补齐
            else batch.size  # 否则不改变大小
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)  # 用 dummy 请求填满差额

    # 注意：必须在释放 NCCL 资源之前调用，否则程序可能挂起
    def destroy_cuda_graphs(self) -> None:  # 销毁所有已捕获图
        """删除图映射并强制垃圾回收，释放图占用的显存。"""  # 无返回值
        del self.graph_map  # 删除图引用，触发释放
        gc.collect()  # 主动回收 Python 对象
