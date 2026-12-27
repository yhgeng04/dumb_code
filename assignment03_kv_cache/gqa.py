"""Assignment 02 复用件。四个无偏置投影与之前的参数名一致。

保留五维分组和连续头映射。full_forward 用整段因果注意力和 RoPE
计算基准输出。此文件无需修改，且不依赖 kv_cache.py。
"""

import math

import torch
from torch import nn

from rope import apply_rope


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, t, f = x.shape
    if num_heads <= 0 or f % num_heads:
        raise ValueError("特征宽度必须能被正头数整除")
    return x.reshape(b, t, num_heads, f // num_heads).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape(b, t, h * d)


def grouped_attention(q, k, v, *, causal=True):
    """Assignment 02 的等长版本。只为 Tq = Tk = Tv 的情况设计。"""
    b, hq, t, d = q.shape
    hk = k.shape[1]
    if hk <= 0 or hq <= 0 or hq % hk:
        raise ValueError("不合法的查询头与 KV 头配置")
    if k.shape != (b, hk, t, d) or k.shape != v.shape:
        raise ValueError("这里只支持等长 Q、K、V")
    groups = q.reshape(b, hk, hq // hk, t, d)
    scores = groups @ k.unsqueeze(2).transpose(-1, -2) / math.sqrt(d)
    if causal:
        blocked = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(blocked, -torch.inf)
    return (scores.softmax(-1) @ v.unsqueeze(2)).reshape(b, hq, t, d)


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        if min(d_model, num_q_heads, num_kv_heads) <= 0:
            raise ValueError("模型宽度与头数必须为正")
        if d_model % num_q_heads or num_q_heads % num_kv_heads:
            raise ValueError("要求 C 能被 Hq 整除，Hq 能被 Hkv 整除")
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        kv_width = self.head_dim * num_kv_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(d_model, kv_width, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, *, causal=True, position_ids=None, rope_fn=None):
        q = split_heads(self.q_proj(x), self.num_q_heads)
        k = split_heads(self.k_proj(x), self.num_kv_heads)
        v = split_heads(self.v_proj(x), self.num_kv_heads)
        if rope_fn is not None:
            q, k = rope_fn(q, k, position_ids)
        heads = grouped_attention(q, k, v, causal=causal)
        return self.o_proj(merge_heads(heads))

    @torch.no_grad()
    def full_forward(self, x):
        """仅用于整段对照。显式调用父类版本，避免落入子类的缓存路径。"""
        ids = torch.arange(x.size(1), device=x.device)
        return GroupedQueryAttention.forward(
            self, x, causal=True, position_ids=ids, rope_fn=apply_rope
        )
