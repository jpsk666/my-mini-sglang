"""词表并行（vocab parallel）的 embedding 与 LM head。

词表维按 TP 切分：每 rank 只保存自己负责的那一段词向量。

- embedding 前向：每 rank 只查自己词表段内的 token，段外返回 0，
  最后跨 rank all_reduce 得到完整 embedding；
- lm_head 前向：每 rank 只算自己词表段的 logits，最后 all_gather 拼回完整词表。

设计目的：把大词表（十万级）摊到多卡，降低单卡显存与 GEMM 规模。
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用未定义类型

from typing import Dict  # 类型工具：状态字典键值类型

import torch  # PyTorch，用于张量分配与 reshape
import torch.nn.functional as F  # 函数式接口，用于 F.linear 计算 logits
from minisgl.core import get_global_ctx  # 读取全局 Context（batch 元数据）
from minisgl.distributed import DistributedCommunicator, get_tp_info  # 通信器与 TP 信息
from minisgl.utils import div_ceil, nvtx_annotate  # 向上取整切分与 NVTX 标注装饰器

from .base import BaseOP  # 带参数算子基类


class VocabParallelEmbedding(BaseOP):  # 按词表维切分的 embedding 表
    """按词表维切分的 embedding 表。

    每 rank 持有 [num_embeddings_tp, embedding_dim] 的权重；
    ``vocab_range`` 记录本 rank 负责的 [起始 token id, 长度]。
    """

    def __init__(  # 按 TP rank 计算本卡的词表区间并分配权重
        self,  # 当前 embedding 实例
        num_embeddings: int,  # 完整词表大小
        embedding_dim: int,  # 词向量维度
    ):  # 按 TP rank 计算本卡的词表区间并分配权重
        super().__init__()  # 初始化基类
        tp_info = get_tp_info()  # 获取 TP 拓扑信息
        tp_rank = tp_info.rank  # 当前 rank
        self.tp_size = tp_info.size  # TP world size
        self.num_embeddings = num_embeddings  # 保存完整词表大小
        # 向上取整，保证每 rank 分到的行数一致（最后一段可能含 padding）
        self.num_embeddings_tp = div_ceil(num_embeddings, self.tp_size)  # 每 rank 分到的行数
        start_idx = self.num_embeddings_tp * tp_rank  # 本 rank 起始 token id
        # 最后一段不能越过真实词表大小
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)  # 本 rank 结束 token id
        self.vocab_range = (start_idx, finish_idx - start_idx)  # (起始, 长度) 供查表 kernel 使用
        self.weight = torch.empty(self.num_embeddings_tp, embedding_dim)  # 本 rank 的局部词向量矩阵
        self._comm = DistributedCommunicator()  # 跨 rank 通信器（下划线属性不导出）

    @nvtx_annotate("Embedding")  # 在 profiler 中标注为 Embedding 区间
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 查表得到 token 向量
        """x: [tokens] 的 token id -> y: [tokens, embedding_dim]"""  # 段外 token 贡献 0，汇总后即完整向量
        from minisgl.kernel import indexing  # 延迟导入索引 kernel，避免无 GPU 环境 import 失败

        # 只在本 rank 的词表段内查表；段外 token 返回 0
        y = indexing(  # 调用自定义查表 kernel
            weights=self.weight,  # 本 rank 的词向量
            indices=x,  # [tokens] 的 token id
            vocab_range=self.vocab_range if self.tp_size > 1 else None,  # 单卡时无需区间裁剪
        )

        # 各 rank 的非零区段互补，求和即得到完整 embedding
        return self._comm.all_reduce(y) if self.tp_size > 1 else y  # 多卡时求和汇总


class ParallelLMHead(VocabParallelEmbedding):  # 词表并行的输出头
    """词表并行的输出头：把 hidden state 投影到词表 logits。

    支持 tie_word_embeddings：此时复用 embedding 权重，不单独加载
    lm_head.weight。
    """

    def __init__(  # 构造输出头
        self,  # 当前输出头实例
        num_embeddings: int,  # 完整词表大小
        embedding_dim: int,  # 隐藏维（等于词向量维度）
        bias: bool = False,  # 是否带输出偏置
        tie_word_embeddings: bool = False,  # 是否与 embedding 共享权重
        tied_embedding: VocabParallelEmbedding | None = None,  # 被共享的 embedding 实例
    ):  # 构造输出头
        super().__init__(num_embeddings, embedding_dim)  # 复用词表切分逻辑
        self.bias = torch.empty(self.num_embeddings_tp) if bias else None  # 可选偏置，长度为本 rank 词表段
        self.tied_embedding = tied_embedding  # 保存共享的 embedding 引用
        # 共享词嵌入时，tied_embedding 必须存在；反之为空
        assert (tied_embedding is not None) == tie_word_embeddings  # 校验两者一致

    def load_state_dict(  # 加载输出头权重，共享时丢弃冗余 key
        self,  # 当前输出头实例
        state_dict: Dict[str, torch.Tensor],  # 待加载的状态字典
        *,  # 以下为仅关键字参数
        prefix: str = "",  # 参数名前缀
        _internal: bool = False,  # 是否由递归调用进入
    ) -> None:  # 加载输出头权重，共享时丢弃冗余 key
        if not self.tied_embedding:  # 未共享权重，走常规加载
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)  # 交给父类处理
        else:  # 共享权重时忽略 checkpoint 中的 lm_head 权重
            # 权重共享：直接丢弃 checkpoint 里的 lm_head.weight/bias
            possible_weight = f"{prefix}.weight"  # 可能存在的权重 key
            possible_bias = f"{prefix}.bias"  # 可能存在的偏置 key
            if possible_weight in state_dict:  # 若存在则弹出
                state_dict.pop(possible_weight)  # 丢弃冗余权重
            if possible_bias in state_dict:  # 若存在则弹出
                state_dict.pop(possible_bias)  # 丢弃冗余偏置

    def state_dict(  # 导出输出头权重
        self,  # 当前输出头实例
        *,  # 以下为仅关键字参数
        prefix: str = "",  # 参数名前缀
        result: Dict[str, torch.Tensor] | None = None,  # 复用外部结果字典
    ) -> Dict[str, torch.Tensor]:  # 导出输出头权重
        # 共享 embedding 时，lm_head 不额外导出权重
        if not self.tied_embedding:  # 未共享则正常导出
            return super().state_dict(prefix=prefix, result=result)  # 交给父类
        return {} if result is None else result  # 共享时导出空字典

    @nvtx_annotate("LMHead")  # 在 profiler 中标注为 LMHead 区间
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 计算词表 logits
        """x: [tokens, hidden] -> logits: [tokens, vocab_size]"""  # 内部按 TP 拼接回完整词表
        ctx = get_global_ctx()  # 取得全局 Context
        batch = ctx.batch  # 当前 batch
        bs = batch.size  # 真实请求数
        # prefill 只保留每个请求的最后一个 token 计算 logits
        if batch.is_prefill:  # prefill 阶段做裁剪
            indices = batch.attn_metadata.get_last_indices(bs)  # 每个请求末 token 的位置
            x = x[indices].contiguous()  # 取出末 token 并保证连续
            del indices  # 及时释放索引张量

        # 共享词嵌入时用 embedding 的权重做投影
        module = self.tied_embedding or self  # 选择权重来源
        logits = F.linear(x, module.weight, self.bias)  # [tokens, local_vocab] 局部 logits
        if self.tp_size == 1:  # 单卡无需 gather
            return logits  # 直接返回局部即完整结果
        # 词表并行：收集各 rank 的局部 logits
        input_shape = logits.shape  # 记录局部形状 [tokens, local_vocab]
        output_tensor = self._comm.all_gather(logits)  # 收集后为 [tp*tokens, local_vocab]

        # 单请求时直接切片，省一次 reshape/permute
        if bs == 1:  # 单请求特例
            return output_tensor.view(1, -1)[:, : self.num_embeddings]  # 拼成一维并截到真实词表

        # 多请求：[tp_size, batch, local_vocab] -> [batch, tp_size*local_vocab]
        output_tensor = output_tensor.view((self.tp_size,) + input_shape)  # 还原 TP 维度
        output_tensor = output_tensor.permute(1, 0, 2).contiguous()  # 调整为 [batch, tp, local_vocab]
        output_tensor = output_tensor.reshape(input_shape[:1] + (self.tp_size * input_shape[1],))  # 合并词表维
        # 去掉最后一段的 padding，截到真实词表大小
        return output_tensor[:, : self.num_embeddings]  # 裁掉 padding 列
