"""模型架构注册表：把 HF 的 architectures 字符串映射到 MiniSGL 实现类。

采用延迟导入，避免 import 阶段就把所有模型模块加载进来。
"""

import importlib

from .config import ModelConfig

# architectures 名称 -> (相对模块路径, 类名)
_MODEL_REGISTRY = {
    "LlamaForCausalLM": (".llama", "LlamaForCausalLM"),
    "Qwen2ForCausalLM": (".qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
    "Qwen3MoeForCausalLM": (".qwen3_moe", "Qwen3MoeForCausalLM"),
    "MistralForCausalLM": (".mistral", "MistralForCausalLM"),
    # 多模态 Mistral 复用同一套语言模型实现
    "Mistral3ForConditionalGeneration": (".mistral", "MistralForCausalLM"),
}


def get_model_class(model_architecture: str, model_config: ModelConfig):
    """按 HF architectures 名称实例化对应模型。

    返回: 模型对象，例如 LlamaForCausalLM(config)
    """
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {model_architecture} not supported")
    module_path, class_name = _MODEL_REGISTRY[model_architecture]
    # 相对当前包导入，如 .llama
    module = importlib.import_module(module_path, package=__package__)
    model_cls = getattr(module, class_name)
    return model_cls(model_config)


__all__ = ["get_model_class"]
