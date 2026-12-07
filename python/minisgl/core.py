"""推理核心数据结构：请求、batch 与全局上下文。

Context 是进程级单例，持有 page_table、KV cache、attention / MoE 后端；
forward 期间通过 ``forward_batch`` 上下文把当前 Batch 暴露给各层，
这样各层无需层层传参就能拿到 batch 元数据。

数据流概览：
    Req（单请求） -> 调度器打包成 Batch（一次 forward 的请求集合）
    -> Context.forward_batch(batch) 暴露给各层读取 positions / attn_metadata。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用尚未定义的类型

from contextlib import contextmanager  # 提供上下文管理器装饰器，用于 forward_batch
from dataclasses import dataclass, field  # dataclass 自动生成初始化，field 声明不参与构造的字段
from typing import TYPE_CHECKING, List, Literal  # 类型工具：条件导入、列表类型、字面量约束

import torch  # PyTorch，用于张量与 CPU/GPU 内存管理

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环导入
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata  # 注意力后端与批次元数据类型
    from minisgl.kvcache import BaseCacheHandle, BaseKVCachePool  # KV cache 句柄与存储池类型
    from minisgl.moe import BaseMoeBackend  # MoE 后端类型


@dataclass  # 自动生成 __init__/__repr__ 等样板方法
class SamplingParams:  # 单个请求的采样配置
    """单请求的采样参数。

    字段含义：
        temperature : 采样温度，<=0 视为 greedy；
        top_k       : 只保留概率最高的 k 个候选，-1 表示不限制；
        top_p       : nucleus 采样的累计概率阈值；
        ignore_eos  : 是否忽略 EOS 继续生成；
        max_tokens  : 单请求最多生成的 token 数。
    """

    temperature: float = 0.0  # 温度；0 表示 argmax（greedy）
    top_k: int = -1  # top-k 截断；-1 表示关闭该限制
    top_p: float = 1.0  # nucleus 阈值；1.0 表示关闭
    ignore_eos: bool = False  # 是否无视结束符继续生成
    max_tokens: int = 1024  # 生成上限，防止无限输出

    @property  # 以属性方式暴露，调用侧无需加括号
    def is_greedy(self) -> bool:  # 判断该配置是否等价于贪心解码
        """是否等价于 greedy（argmax）。

        当温度为 0（或 top_k=1）且 top_p=1.0 时可退化为 argmax。
        """
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0  # 三个条件同时决定是否贪心


@dataclass(eq=False)  # 生成初始化/表示；eq=False 表示用对象身份比较（请求不可按值去重）
class Req:  # 一个推理请求的运行时状态
    """一个推理请求。

    input_ids : CPU 上的 token 序列
    table_idx : 该请求在 page_table / token_pool 中的行号
    cached_len: 已经进入 KV cache 的前缀长度
    output_len: 计划生成的 token 数

    生命周期：调度器创建 Req -> 每步 forward 后 complete_one 前进 ->
    到达 max_tokens 或 EOS 后由调度器回收。
    """

    input_ids: torch.Tensor  # CPU 张量，形状 [device_len]，保存已确认的 token
    table_idx: int  # 在全局 page_table 中的行号
    cached_len: int  # 已写入 KV cache 的前缀长度
    output_len: int  # 计划生成的 token 总数
    uid: int  # 请求唯一标识，用于日志与去重
    sampling_params: SamplingParams  # 采样配置
    cache_handle: BaseCacheHandle  # KV cache 句柄，负责实际显存 slot 的管理

    def __post_init__(self) -> None:  # dataclass 初始化后自动调用，派生缓存字段
        assert self.input_ids.is_cpu  # 断言输入序列在 CPU 上，避免隐式 H2D 拷贝
        self.device_len = len(self.input_ids)  # 当前实际 token 数（初始等于 prompt 长度）
        self.max_device_len = len(self.input_ids) + self.output_len  # 序列最终可能达到的最大长度
        # cached_len 必须落在 [0, device_len) 内（至少留 1 个 token 要算）
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len  # 校验长度关系自洽

    @property  # 只读派生属性
    def remain_len(self) -> int:  # 距离上限还剩多少 token 可生成
        """还可生成多少 token。"""  # 返回 max_device_len - device_len，非负整数
        return self.max_device_len - self.device_len  # 上限减去当前实际长度

    @property  # 只读派生属性
    def extend_len(self) -> int:  # 本次 forward 需要新计算的 token 数
        """本次 forward 需要新计算的 token 数。"""  # 等于未缓存的增量长度 device_len - cached_len
        return self.device_len - self.cached_len  # 实际长度减去已缓存前缀

    def complete_one(self) -> None:  # 每生成一个 token 后推进请求状态
        """完成一个 step：已有前缀扩展到当前位置，并前进一位。"""  # 无返回值，只推进 cached_len/device_len
        self.cached_len = self.device_len  # 原实际长度现已全部写入 KV cache
        self.device_len += 1  # 新 token 加入后实际长度 +1

    def append_host(self, next_token: torch.Tensor) -> None:  # 把新 token 拼到 CPU 序列尾部
        """把新采样出的 token 追加到 CPU 侧序列。"""  # next_token 形状 [1]，拼接后 input_ids 长度 +1
        self.input_ids = torch.cat([self.input_ids, next_token])  # 拼接得到新序列张量

    @property  # 只读派生属性
    def can_decode(self) -> bool:  # 是否还能继续生成
        return self.remain_len > 0  # 剩余额度为正才可继续

    def __repr__(self) -> str:  # 自定义调试表示，避免打印整个张量
        return (  # 拼接多行、仅包含标量关键信息
            f"{type(self)}(table_idx={self.table_idx}, "  # 类型名与表行号
            f"cached_len={self.cached_len}, device_len={self.device_len}, "  # 缓存长度与当前长度
            f"max_device_len={self.max_device_len})"  # 最大长度收尾
        )


@dataclass  # 自动生成初始化样板
class Batch:  # 一次 forward 打包的请求集合
    """一次 forward 的请求集合。

    input_ids / positions / out_loc / padded_reqs 由调度器填充；
    attn_metadata 由 attention 后端填充。

    字段说明：
        reqs        : 真实的 Req 列表（不含 CUDA Graph 的 padding）；
        phase       : "prefill" 或 "decode"，决定 kernel 路径；
        input_ids   : [num_tokens] 展平后的输入 token；
        positions   : [num_tokens] 每个 token 的位置 id；
        out_loc     : [num_tokens] 采样结果写回位置的索引；
        padded_reqs : 补齐到固定大小后的请求列表（CUDA Graph 用）。
    """

    reqs: List[Req]  # 真实请求列表
    phase: Literal["prefill", "decode"]  # 当前阶段
    # 以下字段由 scheduler 设置
    input_ids: torch.Tensor = field(init=False)  # 展平输入 token，[num_tokens]
    positions: torch.Tensor = field(init=False)  # 位置 id，[num_tokens]
    out_loc: torch.Tensor = field(init=False)  # 输出写回位置索引
    padded_reqs: List[Req] = field(init=False)  # 补齐后的请求列表
    # 以下字段由 attention backend 设置
    attn_metadata: BaseAttnMetadata = field(init=False)  # 后端所需的 attention 元数据

    @property  # 只读派生属性
    def is_prefill(self) -> bool:  # 是否处于 prefill 阶段
        return self.phase == "prefill"  # 直接比较阶段字符串

    @property  # 只读派生属性
    def is_decode(self) -> bool:  # 是否处于 decode 阶段
        return self.phase == "decode"  # 直接比较阶段字符串

    @property  # 只读派生属性
    def size(self) -> int:  # 真实请求数
        """真实请求数（不含 padding）。"""  # 返回 len(self.reqs) 整数
        return len(self.reqs)  # 统计真实请求列表长度

    @property  # 只读派生属性
    def padded_size(self) -> int:  # 补齐后的请求数
        """padding 后的请求数（CUDA Graph 用）。"""  # 返回 len(self.padded_reqs)，用于固定形状调度
        return len(self.padded_reqs)  # 统计补齐列表长度


@dataclass  # 自动生成初始化样板
class Context:  # 进程级全局上下文
    """进程级全局上下文。

    整个进程只应有一个实例，通过 set_global_ctx/get_global_ctx 访问；
    各层在 forward 时从这里读取 page_table、KV cache 与后端实现。
    """

    page_size: int  # 分页大小（每页 token 数）
    # NOTE: 全局 page_table 始终按 page_size=1 维护
    page_table: torch.Tensor = field(init=False)  # 全局页表，[num_reqs, max_pages]
    attn_backend: BaseAttnBackend = field(init=False)  # 注意力后端实例
    moe_backend: BaseMoeBackend = field(init=False)  # MoE 后端实例
    kv_cache: BaseKVCachePool = field(init=False)  # KV cache 存储池
    _batch: Batch | None = field(default=None, init=False)  # 当前活跃 batch；下划线开头表示内部状态

    @property  # 以属性方式安全访问当前 batch
    def batch(self) -> Batch:  # 读取当前正在 forward 的 batch
        """当前正在 forward 的 batch。"""  # 未设置时断言失败，否则返回 Batch 实例
        assert self._batch is not None, "No active batch in context"  # 未进入 forward_batch 时直接失败
        return self._batch  # 返回已挂载的 batch

    @contextmanager  # 把生成器包装成上下文管理器
    def forward_batch(self, batch: Batch):  # with 块内把 batch 暴露给各层
        """在 with 块内把 batch 暴露给各层；不允许嵌套。"""  # 生成器 yield 一次，退出时清理 _batch
        assert self._batch is None, "Nested forward_batch is not allowed"  # 禁止嵌套，防止状态被覆盖
        try:  # 保证异常时也能清理状态
            self._batch = batch  # 挂载当前 batch
            yield  # 交出控制权，执行 with 块内的各层 forward
        finally:  # 无论正常退出还是异常都执行
            self._batch = None  # 清空挂载，避免残留脏状态


_GLOBAL_CTX: Context | None = None  # 模块级单例槽位；初始化前为 None


def set_global_ctx(ctx: Context):  # 设置全局 Context（只允许一次）
    """设置全局 Context（只能设置一次）。"""  # 重复调用会触发断言，防止状态被覆盖
    global _GLOBAL_CTX  # 声明要修改模块级变量
    assert _GLOBAL_CTX is None, "Global context is already set"  # 防止重复初始化
    _GLOBAL_CTX = ctx  # 写入单例


def get_global_ctx() -> Context:  # 读取全局 Context
    """读取全局 Context。"""  # 返回唯一 Context 实例，未初始化时断言失败
    assert _GLOBAL_CTX is not None, "Global context is not set"  # 未初始化时立即报错
    return _GLOBAL_CTX  # 返回单例
