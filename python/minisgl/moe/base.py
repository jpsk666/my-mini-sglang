"""MoE 后端的抽象接口模块。

后端接收专家权重和路由 logits，完成 top-k 选择、token 分派、
专家 MLP 计算与加权汇总，返回与输入同形状的张量。
"""

from abc import ABC, abstractmethod  # 抽象基类与抽象方法装饰器

import torch  # PyTorch 主库，用于张量类型注解


class BaseMoeBackend(ABC):  # 所有 MoE 后端的抽象基类
    """MoE 后端基类：约束统一的 forward 接口。"""  # 子类只实现计算，不关心路由细节

    @abstractmethod  # 子类必须实现该方法
    def forward(  # 执行 MoE 前向计算
        self,  # 当前后端实例
        hidden_states: torch.Tensor,  # [tokens, hidden] 输入隐状态
        w1: torch.Tensor,  # [num_experts, 2*intermediate, hidden] gate/up 权重
        w2: torch.Tensor,  # [num_experts, hidden, intermediate] down 权重
        gating_output: torch.Tensor,  # [tokens, num_experts] 路由分数
        topk: int,  # 每个 token 选中的专家数
        renormalize: bool,  # 是否对 top-k 权重重新归一化
        activation: str,  # 激活函数名，如 silu / gelu
        apply_router_weight_on_input: bool,  # 是否在输入侧就乘路由权重
    ) -> torch.Tensor:  # 返回 [tokens, hidden] 的专家输出
        """执行融合 MoE 前向。

        参数含义见各形参注释；返回张量形状与 hidden_states 相同，为
        [tokens, hidden]，表示各 token 经 top-k 专家加权汇总后的结果。
        """
        ...  # 抽象方法无实现，由具体后端覆盖
