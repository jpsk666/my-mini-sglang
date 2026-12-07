from __future__ import annotations  # 启用延迟注解求值，允许在类型注解中使用尚未定义的类型

import logging  # 标准库日志模块，用于禁用/控制日志输出
import multiprocessing as mp  # 多进程模块，用于启动调度器、tokenizer 等子进程
import sys  # 用于读取命令行参数 sys.argv
from dataclasses import replace  # 用于创建 dataclass 的副本并替换部分字段（这里替换 tp_info）
from typing import TYPE_CHECKING  # 仅用于类型检查的常量，避免运行时导入

from minisgl.distributed import DistributedInfo  # 分布式信息类，记录 rank 与 world_size
from minisgl.utils import init_logger  # 初始化日志器的工具函数

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环导入
    from .args import ServerArgs  # 服务器参数类型，仅用于类型注解


def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:  # 子进程入口：运行单个调度器实例
    import torch  # 在子进程内导入 torch，避免主进程提前初始化 CUDA 等
    from minisgl.scheduler import Scheduler  # 调度器类，负责实际的推理调度

    with torch.inference_mode():  # 进入推理模式，关闭 autograd，减少显存与开销
        scheduler = Scheduler(args)  # 用给定参数构造调度器
        scheduler.sync_all_ranks()  # 在所有 TP rank 之间同步，确保各 rank 就绪

        if args.tp_info.is_primary():  # 只有主 rank 负责向父进程发送就绪信号
            ack_queue.put("Scheduler is ready")  # 通知父进程该调度器已就绪

        if args.silent_output:  # 如果配置为静默输出
            logging.disable(logging.INFO)  # 禁用 INFO 级别日志

        try:
            scheduler.run_forever()  # 调度器主循环，持续处理请求
        except KeyboardInterrupt:  # 捕获 Ctrl+C 中断
            logger = init_logger(__name__)  # 初始化本模块日志器
            if args.tp_info.is_primary():  # 仅主 rank 打印退出信息，避免重复
                print()  # 输出空行，使 ^C 后的日志更整洁
                logger.info("Scheduler exiting gracefully...")  # 记录优雅退出日志
            scheduler.shutdown()  # 关闭调度器，释放资源


def launch_server(run_shell: bool = False) -> None:  # 启动服务器的总入口
    from .api_server import run_api_server  # 导入 API 服务器运行函数
    from .args import parse_args  # 导入命令行参数解析函数

    server_args, run_shell = parse_args(sys.argv[1:], run_shell)  # 解析命令行参数，得到服务器参数与是否运行 shell
    logger = init_logger(__name__, "initializer")  # 初始化初始化器日志器

    def start_subprocess() -> None:  # 内部函数：启动所有子进程并等待就绪
        import multiprocessing as mp  # 再次导入 mp（局部作用域内使用）

        from minisgl.tokenizer import tokenize_worker  # 导入 tokenizer 工作进程函数

        mp.set_start_method("spawn", force=True)  # 强制使用 spawn 启动方式，避免 fork 带来的 CUDA 问题

        world_size = server_args.tp_info.size  # 获取张量并行 world size
        # a multiprocessing queue to receive ack from subprocesses  # 注释：用于接收子进程就绪确认的队列
        # so that we can guarantee all subprocesses are ready  # 注释：以便保证所有子进程都已就绪
        ack_queue: mp.Queue[str] = mp.Queue()  # 创建多进程队列，用于收集就绪消息

        for i in range(world_size):  # 为每个 TP rank 启动一个调度器进程
            new_args = replace(  # 复制 server_args 并替换 tp_info
                server_args,  # 原始服务器参数
                tp_info=DistributedInfo(i, world_size),  # 为当前 rank 构造分布式信息
            )
            mp.Process(  # 创建调度器子进程
                target=_run_scheduler,  # 子进程目标函数
                args=(new_args, ack_queue),  # 传入参数：该 rank 的参数与确认队列
                daemon=False,  # 非守护进程，确保能正常退出
                name=f"minisgl-TP{i}-scheduler",  # 进程名，便于调试
            ).start()  # 启动进程

        num_tokenizers = server_args.num_tokenizer  # 获取 tokenizer 进程数量
        # DeTokenizer, only 1  # 注释：Detokenizer 只启动 1 个
        mp.Process(  # 创建 detokenizer 进程
            target=tokenize_worker,  # 使用同一个 tokenize_worker 函数
            kwargs={  # 关键字参数
                "tokenizer_path": server_args.model_path,  # 模型路径（tokenizer 文件所在）
                "addr": server_args.zmq_detokenizer_addr,  # detokenizer 的 ZMQ 地址
                "backend_addr": server_args.zmq_backend_addr,  # 后端 ZMQ 地址
                "frontend_addr": server_args.zmq_frontend_addr,  # 前端 ZMQ 地址
                "local_bs": 1,  # 本地 batch size
                "create": server_args.tokenizer_create_addr,  # 创建用的地址
                "tokenizer_id": num_tokenizers,  # detokenizer 的 id 设为 num_tokenizers（区别于普通 tokenizer）
                "ack_queue": ack_queue,  # 就绪确认队列
            },
            daemon=False,  # 非守护进程
            name="minisgl-detokenizer-0",  # 进程名
        ).start()  # 启动 detokenizer 进程
        for i in range(num_tokenizers):  # 为每个 tokenizer 启动一个进程
            mp.Process(  # 创建 tokenizer 子进程
                target=tokenize_worker,  # 目标函数
                kwargs={  # 关键字参数
                    "tokenizer_path": server_args.model_path,  # 模型路径
                    "addr": server_args.zmq_tokenizer_addr,  # tokenizer 的 ZMQ 地址
                    "backend_addr": server_args.zmq_backend_addr,  # 后端 ZMQ 地址
                    "frontend_addr": server_args.zmq_frontend_addr,  # 前端 ZMQ 地址
                    "local_bs": 1,  # 本地 batch size
                    "create": server_args.tokenizer_create_addr,  # 创建地址
                    "tokenizer_id": i,  # 当前 tokenizer 的 id
                    "ack_queue": ack_queue,  # 就绪确认队列
                },
                daemon=False,  # 非守护进程
                name=f"minisgl-tokenizer-{i}",  # 进程名
            ).start()  # 启动进程

        # Wait for acknowledgments from all worker processes:  # 注释：等待所有工作进程的就绪确认
        # - world_size schedulers (but only primary rank sends ack)  # 注释：world_size 个调度器，但只有主 rank 发送 ack
        # - num_tokenizers tokenizers  # 注释：num_tokenizers 个 tokenizer
        # - 1 detokenizer  # 注释：1 个 detokenizer
        # Total acks expected: 1 + num_tokenizers + 1 = num_tokenizers + 2  # 注释：预期 ack 总数为 num_tokenizers + 2
        for _ in range(num_tokenizers + 2):  # 循环等待预期数量的就绪消息
            logger.info(ack_queue.get())  # 阻塞获取 ack 并记录日志

    run_api_server(server_args, start_subprocess, run_shell=run_shell)  # 运行 API 服务器，传入参数与子进程启动回调


if __name__ == "__main__":  # 当作为脚本直接运行时
    launch_server()  # 调用服务器启动入口