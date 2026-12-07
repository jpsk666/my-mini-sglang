"""请求槽位管理：把请求映射到 page_table / token_pool 的固定行。

每个并发请求独占一行，行号即 table_idx；
槽位用后即还，_free_slots 以栈式 pop/append 维护。
"""

import torch  # 张量库，用于创建 token_pool


class TableManager:  # 管理固定数量的请求槽位（行）
    """管理固定数量的请求槽位。

    page_table 形状为 [max_running_reqs, max_seq_len]，每行属于一个请求；
    token_pool 与 page_table 同形状，记录每个请求已见 token id。
    """

    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:  # 初始化空闲槽位与 token 池
        self._max_running_reqs = max_running_reqs  # 最大并发请求数，也是行数上限
        # 空闲槽位列表，分配时 pop，释放时 append
        self._free_slots = list(range(max_running_reqs))  # 初始所有行都空闲
        self.page_table = page_table  # 外部传入的共享页表
        # token_pool 与 page_table 同形状，存放每个请求已见 token id
        # 注意：dummy 请求也会从这里取 id，因此必须初始化为合法值（0）
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)  # 与页表同形状的 token 存储

    @property  # 只读属性：剩余槽位数
    def available_size(self) -> int:  # 当前剩余可分配槽位数
        return len(self._free_slots)  # 空闲列表长度即剩余槽位

    def allocate(self) -> int:  # 分配一个槽位
        """分配一个槽位，返回行号。"""  # 返回的整数即 page_table/token_pool 的行下标
        return self._free_slots.pop()  # 从栈顶弹出一个空闲行号

    def free(self, slot: int) -> None:  # 归还一个槽位
        """释放槽位。"""  # 归还行号后该槽位可被后续请求复用
        self._free_slots.append(slot)  # 把行号压回空闲栈
