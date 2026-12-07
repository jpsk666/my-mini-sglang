"""MHA 的物理 KV cache 实现。

一次性分配一块大张量，形状：
    [2, num_layers, num_pages, page_size, local_kv_heads, head_dim]
第一维区分 K / V，其余维按层、页、页内槽位、头、头维度组织。
"""

from __future__ import annotations  # 启用延迟注解求值

import torch  # 分配与操作基础张量
from minisgl.distributed import get_tp_info  # 获取张量并行信息以切分 KV 头
from minisgl.utils import div_even  # 头数按 TP 均分工具

from .base import BaseKVCachePool  # 物理 KV cache 接口


class MHAKVCache(BaseKVCachePool):  # 按页管理的 MHA KV cache 实现
    """按页管理的 MHA KV cache。

    K 和 V 共用同一块底层存储，只差第一维的下标。
    """

    def __init__(  # 分配一块同时容纳 K/V 的连续显存
        self,  # 当前 KV cache 实例
        num_kv_heads: int,  # KV 头总数
        num_layers: int,  # 模型层数
        head_dim: int,  # 每个头的维度
        num_pages: int,  # 页数
        page_size: int,  # 每页 token 数
        dtype: torch.dtype,  # cache 数据类型
        device: torch.device,  # 存放设备
    ) -> None:  # 仅完成显存分配与视图切分，不初始化内容
        tp_info = get_tp_info()  # 取张量并行信息
        # KV 头按 TP 切分；头数不足时允许复制
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)  # 本 rank 负责的 KV 头数
        # 一块连续显存同时容纳 K 与 V
        self._kv_buffer = torch.empty(  # 分配底层大张量
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),  # [KV, 层, 页, 页内槽, 头, 维]
            device=device,  # 放在目标设备
            dtype=dtype,  # 指定数据类型
        )
        self._num_layers = num_layers  # 记录层数
        # K/V 是同一块存储的两个切片
        self._k_buffer = self._kv_buffer[0]  # K 部分视图
        self._v_buffer = self._kv_buffer[1]  # V 部分视图
        self._device = device  # 记录设备
        # 写入时把每个 page 展平成 page_size 个槽位
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)  # 散射写入用的一维槽位形状

    def k_cache(self, index: int) -> torch.Tensor:  # 返回某层 K cache
        """返回第 index 层的 K cache，形状 [num_pages, page_size, heads, dim]。"""  # 是底层大张量的视图
        return self._k_buffer[index]  # 切出第 index 层

    def v_cache(self, index: int) -> torch.Tensor:  # 返回某层 V cache
        """返回第 index 层的 V cache，形状同 K。"""  # 与 K 共享底层存储，仅第一维下标不同
        return self._v_buffer[index]  # 切出第 index 层

    def store_kv(  # 按 out_loc 把当前 token 的 K/V 写入 cache
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int  # 实例、K/V 张量与目标槽位
    ) -> None:  # 原地散射写入，无返回值
        """按 out_loc 把当前 token 的 K/V 散射写入 cache。

        k/v: [tokens, heads, dim]
        out_loc: [tokens] 每个 token 对应的扁平槽位下标
        """
        from minisgl.kernel import store_cache  # 延迟导入散射写入 kernel

        store_cache(  # 调用 kernel 完成写入
            # 按 [num_pages*page_size, heads, dim] 视图写入
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),  # 第 layer_id 层 K 的扁平视图
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),  # 第 layer_id 层 V 的扁平视图
            indices=out_loc,  # 每个 token 的目标槽位下标
            k=k,  # 当前 token 的 K
            v=v,  # 当前 token 的 V
        )

    @property  # 只读属性：设备
    def device(self) -> torch.device:  # 返回 cache 设备
        return self._device  # 构造时记录的设备

    @property  # 只读属性：数据类型
    def dtype(self) -> torch.dtype:  # 返回 cache 数据类型
        return self._kv_buffer.dtype  # 直接读底层张量 dtype

    @property  # 只读属性：层数
    def num_layers(self) -> int:  # 返回模型层数
        return self._num_layers  # 构造时记录的层数
