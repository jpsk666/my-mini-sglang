"""请求槽位管理：把请求映射到 page_table / token_pool 的固定行。

每个并发请求独占一行，行号即 table_idx。
"""

import torch


class TableManager:
    """管理固定数量的请求槽位。"""

    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        # 空闲槽位列表，分配时 pop，释放时 append
        self._free_slots = list(range(max_running_reqs))
        self.page_table = page_table
        # token_pool 与 page_table 同形状，存放每个请求已见 token id
        # NOTE: dummy 请求也会从这里取 id，因此必须初始化为合法值（0）
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    def allocate(self) -> int:
        """分配一个槽位，返回行号。"""
        return self._free_slots.pop()

    def free(self, slot: int) -> None:
        """释放槽位。"""
        self._free_slots.append(slot)
