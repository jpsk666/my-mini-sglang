"""命令行参数定义与解析。

把 CLI 参数落成不可变的 ServerArgs（继承 SchedulerConfig），
并在解析阶段处理 dtype、TP 信息、ModelScope 下载等副作用。
"""

from __future__ import annotations  # 启用延迟注解求值，允许在注解中使用尚未定义的类型

import argparse  # 命令行参数解析器
import os  # 路径处理与目录判断
from dataclasses import dataclass  # 定义不可变配置数据类
from typing import List, Tuple  # 类型注解工具

import torch  # 提供 dtype 常量（float16/bfloat16/float32）
from minisgl.distributed import DistributedInfo  # 分布式信息，记录 rank 与 world_size
from minisgl.scheduler import SchedulerConfig  # 调度器配置基类，提供大部分参数字段
from minisgl.utils import init_logger  # 初始化日志器工具函数


@dataclass(frozen=True)  # 不可变数据类：解析完成后禁止修改
class ServerArgs(SchedulerConfig):  # 服务端配置，继承调度器配置
    """服务端配置（在调度器配置之上增加 HTTP / 进程相关字段）。

    字段: server_host/server_port 为 HTTP 监听地址；
    num_tokenizer 为额外 tokenizer 进程数（0 表示与 detokenizer 共用）；
    silent_output 为 True 时关闭 INFO 日志。
    """

    server_host: str = "127.0.0.1"  # HTTP 监听地址
    server_port: int = 1919  # HTTP 监听端口
    # 额外的 tokenizer 进程数；0 表示与 detokenizer 共用
    num_tokenizer: int = 0  # tokenizer 进程数量
    # 为 True 时关闭 INFO 日志（shell 模式使用）
    silent_output: bool = False  # 是否静默 INFO 日志

    @property  # 只读属性
    def share_tokenizer(self) -> bool:  # 是否共用 tokenizer 进程
        """是否让 tokenizer 与 detokenizer 共用同一个进程。

        返回:
            bool：num_tokenizer 为 0 时为 True。
        """
        return self.num_tokenizer == 0  # 0 表示共用进程

    @property  # 只读属性
    def zmq_frontend_addr(self) -> str:  # tokenizer -> 前端 的队列地址
        # tokenizer -> 前端 的回复队列
        return "ipc:///tmp/minisgl_3" + self._unique_suffix  # IPC 地址 + 唯一后缀

    @property  # 只读属性
    def zmq_tokenizer_addr(self) -> str:  # 前端 -> tokenizer 的队列地址
        # 前端 -> tokenizer 的请求队列；共用进程时直接复用 detokenizer 地址
        if self.share_tokenizer:  # 共用进程时
            return self.zmq_detokenizer_addr  # 复用 detokenizer 地址
        result = "ipc:///tmp/minisgl_4" + self._unique_suffix  # 独立队列地址
        assert result != self.zmq_detokenizer_addr  # 确保与 detokenizer 地址不冲突
        return result  # 返回独立地址

    @property  # 只读属性
    def tokenizer_create_addr(self) -> bool:  # tokenizer 是否负责创建队列
        # 共用进程时由 detokenizer 负责创建队列
        return self.share_tokenizer  # 共用时返回 True

    @property  # 只读属性
    def backend_create_detokenizer_link(self) -> bool:  # 后端是否创建 detokenizer 链路
        return not self.share_tokenizer  # 不共用时由后端创建

    @property  # 只读属性
    def frontend_create_tokenizer_link(self) -> bool:  # 前端是否创建 tokenizer 链路
        return not self.share_tokenizer  # 不共用时由前端创建

    @property  # 只读属性
    def distributed_addr(self) -> str:  # TP rendezvous 地址
        # 用 HTTP 端口 +1 作为 TP rendezvous 端口
        return f"tcp://127.0.0.1:{self.server_port + 1}"  # 端口加一避免与 HTTP 冲突


def parse_args(args: List[str], run_shell: bool = False) -> Tuple[ServerArgs, bool]:  # 解析命令行参数
    """解析命令行参数并返回 (ServerArgs, 是否进入 shell 模式)。

    Args:
        args: 命令行参数（通常是 sys.argv[1:]）。
        run_shell: 初始是否以 shell 模式运行（最终值可能被 --shell-mode 覆盖）。

    Returns:
        tuple：``(ServerArgs, run_shell)``，例如 ``(ServerArgs(...), False)``。
    """
    from minisgl.attention import validate_attn_backend  # 注意力后端校验/解析函数
    from minisgl.kvcache import SUPPORTED_CACHE_MANAGER  # 支持的 KV cache 管理器集合
    from minisgl.moe import SUPPORTED_MOE_BACKENDS  # 支持的 MoE 后端集合

    parser = argparse.ArgumentParser(description="MiniSGL Server Arguments")  # 创建参数解析器

    parser.add_argument(  # 模型路径参数
        "--model-path",  # 长选项名
        "--model",  # 别名
        type=str,  # 字符串类型
        required=True,  # 必填
        help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # dtype 参数
        "--dtype",  # 选项名
        type=str,  # 字符串类型
        default="auto",  # 默认自动推断
        choices=["auto", "float16", "bfloat16", "float32"],  # 可选值
        help="Data type for model weights and activations. 'auto' will use FP16 for FP32/FP16 models and BF16 for BF16 models.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 张量并行大小参数
        "--tensor-parallel-size",  # 长选项名
        "--tp-size",  # 别名
        type=int,  # 整数类型
        default=1,  # 默认单卡
        help="The tensor parallelism size.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 最大并发请求数参数
        "--max-running-requests",  # 选项名
        type=int,  # 整数类型
        dest="max_running_req",  # 写入的字段名
        default=ServerArgs.max_running_req,  # 默认沿用配置类默认值
        help="The maximum number of running requests.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 最大序列长度覆盖参数
        "--max-seq-len-override",  # 选项名
        type=int,  # 整数类型
        default=ServerArgs.max_seq_len_override,  # 默认沿用配置类默认值
        help="The maximum sequence length override.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 显存占用比例参数
        "--memory-ratio",  # 选项名
        type=float,  # 浮点类型
        default=ServerArgs.memory_ratio,  # 默认沿用配置类默认值
        help="The fraction of GPU memory to use for KV cache.",  # 帮助文本（运行时输出，保持英文）
    )

    assert ServerArgs.use_dummy_weight == False  # 默认不使用 dummy 权重，故提供开启开关
    parser.add_argument(  # dummy 权重开关
        "--dummy-weight",  # 选项名
        action="store_true",  # 出现即为 True
        dest="use_dummy_weight",  # 写入的字段名
        help="Use dummy weights for testing.",  # 帮助文本（运行时输出，保持英文）
    )

    assert ServerArgs.use_pynccl == True  # 默认启用 PyNCCL，故提供关闭开关
    parser.add_argument(  # 关闭 PyNCCL 开关
        "--disable-pynccl",  # 选项名
        action="store_false",  # 出现即为 False
        dest="use_pynccl",  # 写入的字段名
        help="Disable PyNCCL for tensor parallelism.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 服务监听地址参数
        "--host",  # 选项名
        type=str,  # 字符串类型
        dest="server_host",  # 写入的字段名
        default=ServerArgs.server_host,  # 默认沿用配置类默认值
        help="The host address for the server.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 服务监听端口参数
        "--port",  # 选项名
        type=int,  # 整数类型
        dest="server_port",  # 写入的字段名
        default=ServerArgs.server_port,  # 默认沿用配置类默认值
        help="The port number for the server to listen on.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # CUDA graph 最大 batch 参数
        "--cuda-graph-max-bs",  # 长选项名
        "--graph",  # 别名
        type=int,  # 整数类型
        default=ServerArgs.cuda_graph_max_bs,  # 默认沿用配置类默认值
        help="The maximum batch size for CUDA graph capture. None means auto-tuning based on the GPU memory.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # tokenizer 进程数参数
        "--num-tokenizer",  # 长选项名
        "--tokenizer-count",  # 别名
        type=int,  # 整数类型
        default=ServerArgs.num_tokenizer,  # 默认沿用配置类默认值
        help="The number of tokenizer processes to launch. 0 means the tokenizer is shared with the detokenizer.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 单次 prefill 最大长度参数
        "--max-prefill-length",  # 长选项名
        "--max-extend-length",  # 别名
        type=int,  # 整数类型
        dest="max_extend_tokens",  # 写入的字段名
        default=ServerArgs.max_extend_tokens,  # 默认沿用配置类默认值
        help="Chunk Prefill maximum chunk size in tokens.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # KV cache 页数覆盖参数
        "--num-pages",  # 选项名
        dest="num_page_override",  # 写入的字段名
        type=int,  # 整数类型
        default=ServerArgs.num_page_override,  # 默认沿用配置类默认值
        help="Set the maximum number of pages for KVCache.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 页大小参数
        "--page-size",  # 选项名
        type=int,  # 整数类型
        default=ServerArgs.page_size,  # 默认沿用配置类默认值
        help="Set the page size for system management.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # 注意力后端参数
        "--attention-backend",  # 长选项名
        "--attn",  # 别名
        type=validate_attn_backend,  # 用校验函数解析
        default=ServerArgs.attention_backend,  # 默认沿用配置类默认值
        help="The attention backend to use. If two backends are specified,"  # 帮助文本前半（运行时输出，保持英文）
        " the first one is used for prefill and the second one for decode.",  # 帮助文本后半，隐式拼接
    )

    parser.add_argument(  # 模型下载源参数
        "--model-source",  # 选项名
        type=str,  # 字符串类型
        default="huggingface",  # 默认 HuggingFace
        choices=["huggingface", "modelscope"],  # 可选源
        help="The source to download model from. Either 'huggingface' or 'modelscope'.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # KV cache 管理策略参数
        "--cache-type",  # 选项名
        type=str,  # 字符串类型
        default=ServerArgs.cache_type,  # 默认沿用配置类默认值
        choices=SUPPORTED_CACHE_MANAGER.supported_names(),  # 可选策略名
        help="The KV cache management strategy.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # MoE 后端参数
        "--moe-backend",  # 选项名
        default=ServerArgs.moe_backend,  # 默认沿用配置类默认值
        choices=["auto"] + SUPPORTED_MOE_BACKENDS.supported_names(),  # 可选后端
        help="The MoE backend to use.",  # 帮助文本（运行时输出，保持英文）
    )

    parser.add_argument(  # shell 模式开关
        "--shell-mode",  # 选项名
        action="store_true",  # 出现即为 True
        help="Run the server in shell mode.",  # 帮助文本（运行时输出，保持英文）
    )

    # 解析参数
    kwargs = parser.parse_args(args).__dict__.copy()  # 解析为命名空间并转成可变 dict

    # 处理几个需要联动的参数
    run_shell |= kwargs.pop("shell_mode")  # 合并 --shell-mode 并移除该字段
    if run_shell:  # shell 模式下
        # shell 模式只需要单请求能力
        kwargs["cuda_graph_max_bs"] = 1  # CUDA graph 只需 1 的 batch
        kwargs["max_running_req"] = 1  # 同时只跑一个请求
        kwargs["silent_output"] = True  # 静默 INFO 日志，避免干扰终端

    # 展开 ~ 路径
    if kwargs["model_path"].startswith("~"):  # 路径以 ~ 开头
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])  # 展开为用户家目录

    # ModelScope 源：非本地目录则先下载
    if kwargs["model_source"] == "modelscope":  # 选择 ModelScope 源
        model_path = kwargs["model_path"]  # 取出模型路径
        if not os.path.isdir(model_path):  # 不是本地目录则需下载
            from modelscope import snapshot_download  # 延迟导入，避免无依赖时启动失败

            ignore_patterns = []  # 默认不忽略任何文件
            if kwargs["use_dummy_weight"]:  # dummy 模式下
                # dummy 模式不需要真实权重文件
                ignore_patterns = ["*.bin", "*.safetensors", "*.pt", "*.ckpt"]  # 跳过权重文件下载
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)  # 下载到本地缓存
            kwargs["model_path"] = model_path  # 用本地路径覆盖
    del kwargs["model_source"]  # 该字段不属于 ServerArgs，删除

    # dtype=auto 时从 HF config 读取
    if (dtype_str := kwargs["dtype"]) == "auto":  # 自动推断 dtype
        from minisgl.utils import cached_load_hf_config  # 延迟导入 HF 配置读取函数

        dtype_str = cached_load_hf_config(kwargs["model_path"]).dtype  # 从 config 读取实际 dtype

    DTYPE_MAP = {  # 字符串 dtype 到 torch 类型的映射
        "float16": torch.float16,  # 半精度
        "bfloat16": torch.bfloat16,  # bfloat16
        "float32": torch.float32,  # 单精度
    }
    kwargs["dtype"] = DTYPE_MAP[dtype_str] if isinstance(dtype_str, str) else dtype_str  # 字符串则查表，否则已是 torch 类型
    # 命令行给的是 world size，rank 由各子进程启动时替换
    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])  # 构造初始分布式信息（rank=0）
    del kwargs["tensor_parallel_size"]  # 该字段已被 tp_info 取代，删除

    result = ServerArgs(**kwargs)  # 用解析结果构造不可变配置
    logger = init_logger(__name__)  # 初始化本模块日志器
    logger.info(f"Parsed arguments:\n{result}")  # 记录最终配置，便于排查
    return result, run_shell  # 返回配置与 shell 标志
