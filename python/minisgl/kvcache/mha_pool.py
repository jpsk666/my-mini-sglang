"""MHA 的物理 KV cache 实现。

一次性分配一块大张量，形状：
    [2, num_layers, num_pages, page_size, local_kv_heads, head_dim]
第一维区分 K / V，其余维按层、页、页内槽位、头、头维度组织。
"""

from __future__ import annotations

import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    """按页管理的 MHA KV cache。

    K 和 V 共用同一块底层存储，只差第一维的下标。
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        tp_info = get_tp_info()
        # KV 头按 TP 切分；头数不足时允许复制
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        # 一块连续显存同时容纳 K 与 V
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        # K/V 是同一块存储的两个切片
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        # 写入时把每个 page 展平成 page_size 个槽位
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        """返回第 index 层的 K cache，形状 [num_pages, page_size, heads, dim]。"""
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        """返回第 index 层的 V cache，形状同 K。"""
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        """按 out_loc 把当前 token 的 K/V 散射写入 cache。

        k/v: [tokens, heads, dim]
        out_loc: [tokens] 每个 token 对应的扁平槽位下标
        """
        from minisgl.kernel import store_cache

        store_cache(
            # 按 [num_pages*page_size, heads, dim] 视图写入
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
