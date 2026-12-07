"""模型架构注册表：把 HF 的 architectures 字符串映射到 MiniSGL 实现类。

采用延迟导入，避免 import 阶段就把所有模型模块加载进来。
"""

import importlib  # 标准库动态导入模块，实现按需加载模型实现

from .config import ModelConfig  # 传入模型类的配置快照类型

# architectures 名称 -> (相对模块路径, 类名)
_MODEL_REGISTRY = {  # HF 架构名到 MiniSGL 实现位置的映射
    "LlamaForCausalLM": (".llama", "LlamaForCausalLM"),  # Llama 稠密模型
    "Qwen2ForCausalLM": (".qwen2", "Qwen2ForCausalLM"),  # Qwen2 稠密模型
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),  # Qwen3 稠密模型
    "Qwen3MoeForCausalLM": (".qwen3_moe", "Qwen3MoeForCausalLM"),  # Qwen3 MoE 模型
    "MistralForCausalLM": (".mistral", "MistralForCausalLM"),  # Mistral 稠密模型
    # 多模态 Mistral 复用同一套语言模型实现
    "Mistral3ForConditionalGeneration": (".mistral", "MistralForCausalLM"),  # 仅取语言模型部分
}


def get_model_class(model_architecture: str, model_config: ModelConfig):  # 按架构名构造并返回模型实例
    """按 HF architectures 名称实例化对应模型。

    参数:
        model_architecture: HF 配置中的 architectures 字符串，如 "LlamaForCausalLM"。
        model_config: 已归一化的 ModelConfig，作为模型构造参数。
    返回:
        模型对象，例如 LlamaForCausalLM(config)；已调用构造函数完成权重层注册。
    异常:
        ValueError: 架构名不在注册表中时抛出。
    """
    if model_architecture not in _MODEL_REGISTRY:  # 注册表未收录该架构
        raise ValueError(f"Model architecture {model_architecture} not supported")  # 尽早报错，避免误加载
    module_path, class_name = _MODEL_REGISTRY[model_architecture]  # 取出模块相对路径与类名
    # 相对当前包导入，如 .llama
    module = importlib.import_module(module_path, package=__package__)  # 延迟导入，避免所有模型在启动时加载
    model_cls = getattr(module, class_name)  # 按类名取出模型类
    return model_cls(model_config)  # 用配置实例化模型


__all__ = ["get_model_class"]  # 对外仅暴露模型工厂函数
