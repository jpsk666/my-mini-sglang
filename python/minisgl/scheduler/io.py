"""调度器的 I/O mixin：与 tokenizer 进程通信。

单 rank 时直接收发；多 rank 时由 rank0 从 tokenizer 取消息，
再通过 ZMQ PUB/SUB 广播给其它 rank，保证各 rank 看到的 batch 一致。
离线模式下则改为调用子类实现的 offline_receive_msg / offline_send_result。
"""

from __future__ import annotations  # 启用延迟注解求值，避免运行时导入类型

from typing import TYPE_CHECKING, Final, List  # TYPE_CHECKING 做仅类型导入；Final 标注只读属性；List 为类型注解

import torch  # 张量库，用于 TP rank 之间的广播
from minisgl.message import (  # 后端/前端消息类型
    BaseBackendMsg,  # 后端消息基类，含编码/解码器
    BaseTokenizerMsg,  # 前端消息基类
    BatchTokenizerMsg,  # 批量前端消息，用于打包多条回复
    DetokenizeMsg,  # 单条 detokenize 结果
)
from minisgl.utils import (  # ZMQ 队列封装与日志工具
    ZmqPubQueue,  # 发布端队列，一对多广播
    ZmqPullQueue,  # 拉取端队列，阻塞/非阻塞取消息
    ZmqPushQueue,  # 推送端队列，发送消息
    ZmqSubQueue,  # 订阅端队列，接收广播
    init_logger,  # 初始化带 rank 前缀的日志器
)

if TYPE_CHECKING:  # 仅在类型检查时导入，避免运行时循环依赖
    from .config import SchedulerConfig  # 调度器配置类型

logger = init_logger(__name__)  # 本模块日志器


class SchedulerIOMixin:  # 为 Scheduler 提供与 tokenizer 通信的能力
    """调度器 I/O 接口。

    公共入口（构造后赋值到实例属性，便于按 rank/模式切换实现）：
        receive_msg : 从 tokenizer 收取消息，返回 List[BaseBackendMsg]
        send_result : 把结果发回 tokenizer，入参 List[DetokenizeMsg]
        sync_all_ranks : CPU 侧同步所有 TP rank
    """

    def __init__(self, config: SchedulerConfig, tp_cpu_group: torch.distributed.ProcessGroup):  # 按 rank 与运行模式装配收发函数
        tp_info = config.tp_info  # 当前进程的并行信息（rank 与 size）
        self.tp_cpu_group: Final = tp_cpu_group  # CPU 侧进程组，用于 barrier/broadcast
        if config.offline_mode:  # 离线模式不建 ZMQ
            # 离线模式不需要 ZMQ，改用子类实现的方法
            self.receive_msg = self.offline_receive_msg  # 绑定到子类的离线收消息实现
            self.send_result = self.offline_send_result  # 绑定到子类的离线回送实现
            return  # 提前返回，跳过 ZMQ 初始化

        if tp_info.is_primary():  # 只有主 rank 直接与 tokenizer 建链
            # 主 rank 与 tokenizer 双向通信
            self._recv_from_tokenizer: Final = ZmqPullQueue(  # 接收 tokenizer 发来的请求
                config.zmq_backend_addr,  # 前端 -> 后端地址
                create=True,  # 主 rank 负责创建该队列
                decoder=BaseBackendMsg.decoder,  # 用后端消息解码器还原对象
            )
            self._send_into_tokenizer: Final = ZmqPushQueue(  # 向 tokenizer 回送结果
                config.zmq_detokenizer_addr,  # 后端 -> 前端地址
                create=config.backend_create_detokenizer_link,  # 由配置决定是否创建
                encoder=BaseTokenizerMsg.encoder,  # 用前端消息编码器序列化
            )

        recv = self._recv_msg_single_rank  # 默认单 rank 收消息实现
        send = self._reply_tokenizer_rank0  # 默认由主 rank 回复 tokenizer
        if tp_info.size > 1:  # 多 rank 需要额外广播路径
            if tp_info.is_primary():  # 主 rank：广播给其它 rank
                # 主 rank：收消息后广播给其它 rank；并回复 tokenizer
                recv = self._recv_msg_multi_rank0  # 切换为主 rank 的收消息实现
                self._send_into_ranks: Final = ZmqPubQueue(  # 广播队列，一对多
                    config.zmq_scheduler_broadcast_addr, create=True, encoder=BaseBackendMsg.encoder  # 地址、创建权、编码器
                )
            else:  # 从 rank：从广播队列收消息
                # 从 rank：从广播队列收消息；不回复 tokenizer
                recv = self._recv_msg_multi_rank1  # 切换为从 rank 的收消息实现
                send = self._reply_tokenizer_rank1  # 从 rank 不回复 tokenizer
                self._recv_from_rank0: Final = ZmqSubQueue(  # 订阅主 rank 的广播
                    config.zmq_scheduler_broadcast_addr,  # 与主 rank 相同的广播地址
                    create=False,  # 从 rank 不创建，只连接
                    decoder=BaseBackendMsg.decoder,  # 用后端消息解码器还原
                )

        self.receive_msg = recv  # 暴露统一收消息入口
        self.send_result = send  # 暴露统一回送入口

    def run_when_idle(self):  # 空闲时的钩子，由 Scheduler 覆写
        raise NotImplementedError("should be implemented")  # 基类不提供实现

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:  # 离线收消息，由子类实现
        raise NotImplementedError("should be implemented")  # 基类不提供实现

    def offline_send_result(self, reply: List[DetokenizeMsg]) -> None:  # 离线回送结果，由子类实现
        raise NotImplementedError("should be implemented")  # 基类不提供实现

    def sync_all_ranks(self) -> None:  # 所有 rank 在 CPU 侧对齐进度
        """CPU 侧 barrier，确保所有 rank 进度一致。"""
        self.tp_cpu_group.barrier().wait()  # 阻塞等待所有 rank 到达

    def _recv_msg_single_rank(self, blocking: bool = False) -> List[BaseBackendMsg]:  # 单 rank 下的收消息逻辑
        """单 rank：阻塞取一条，再非阻塞清空队列。

        返回本轮收到的消息列表，可能为空。
        """
        pending_msgs: List[BaseBackendMsg] = []  # 本轮消息收集列表
        if blocking:  # 阻塞模式先确保至少拿到一条
            self.run_when_idle()  # 空闲钩子，可做后台维护
            pending_msgs.append(self._recv_from_tokenizer.get())  # 阻塞取一条消息
        while not self._recv_from_tokenizer.empty():  # 再非阻塞抽干队列
            pending_msgs.append(self._recv_from_tokenizer.get())  # 取出一条消息
        return pending_msgs  # 返回本轮全部消息

    def _recv_msg_multi_rank0(self, blocking: bool = False) -> List[BaseBackendMsg]:  # 主 rank 收消息并广播
        """主 rank：取消息后原样广播给其它 rank。

        返回本轮收到的消息列表；从 rank 会通过广播拿到相同的消息。
        """
        pending_msgs: List[BaseBackendMsg] = []  # 本轮消息收集列表
        if blocking:  # 阻塞模式先确保至少拿到一条
            self.run_when_idle()  # 空闲钩子，可做后台维护
            raw = self._recv_from_tokenizer.get_raw()  # 以原始字节取出，便于原样转发
            self._send_into_ranks.put_raw(raw)  # 立即广播给从 rank
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))  # 本地解码成对象

        pending_raw_msgs: List[bytes] = []  # 剩余消息的原始字节
        while not self._recv_from_tokenizer.empty():  # 非阻塞抽干队列
            pending_raw_msgs.append(self._recv_from_tokenizer.get_raw())  # 取出原始字节

        # 广播本轮消息数量，让从 rank 知道要收几条
        src_tensor = torch.tensor(len(pending_raw_msgs))  # 把消息条数打包成张量
        self.tp_cpu_group.broadcast(src_tensor, root=0).wait()  # 广播条数并对齐各 rank

        for raw in pending_raw_msgs:  # 逐条广播剩余消息
            self._send_into_ranks.put_raw(raw)  # 原始字节直接转发
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))  # 本地解码成对象
        return pending_msgs  # 返回本轮全部消息

    def _recv_msg_multi_rank1(self, blocking: bool = False) -> List[BaseBackendMsg]:  # 从 rank 按主 rank 指示收消息
        """从 rank：按主 rank 广播的数量收取消息。

        返回消息列表，长度与主 rank 本轮收到的条数一致。
        """
        pending_msgs: List[BaseBackendMsg] = []  # 本轮消息收集列表
        if blocking:  # 阻塞模式先确保至少拿到一条
            self.run_when_idle()  # 空闲钩子，可做后台维护
            pending_msgs.append(self._recv_from_rank0.get())  # 阻塞取一条广播消息

        # 先接收主 rank 发来的消息数量
        dst_tensor = torch.tensor(-1)  # 占位张量，用于接收条数
        self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()  # 从主 rank 广播中取得条数
        dst_length = int(dst_tensor.item())  # 转成 Python int

        for _ in range(dst_length):  # 按条数收齐本轮消息
            pending_msgs.append(self._recv_from_rank0.get())  # 阻塞取一条广播消息
        return pending_msgs  # 返回本轮全部消息

    def _reply_tokenizer_rank0(self, reply: List[DetokenizeMsg]) -> None:  # 主 rank 向 tokenizer 回送结果
        """主 rank 把结果发回 tokenizer；多条时打包成 BatchTokenizerMsg。"""
        num_reply = len(reply)  # 本轮回复条数
        logger.debug_rank0(f"Replying to tokenizer: {num_reply} messages")  # 仅主 rank 打印调试日志
        if num_reply == 1:  # 单条直接发送
            self._send_into_tokenizer.put(reply[0])  # 发送单条 detokenize 消息
        elif num_reply > 1:  # 多条打包发送，减少 IPC 次数
            self._send_into_tokenizer.put(BatchTokenizerMsg(data=reply))  # type: ignore  # 打包为批量消息

    def _reply_tokenizer_rank1(self, reply: List[DetokenizeMsg]) -> None:  # 从 rank 不回复 tokenizer
        _ = reply  # 非主 rank 不回复 tokenizer，显式消费参数避免未使用告警
