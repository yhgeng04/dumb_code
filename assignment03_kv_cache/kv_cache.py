"""Assignment 03 · KV Cache

复用 Assignment 01 的 RoPE 和 Assignment 02 的 GQA。
P 表示历史长度，N 表示本轮新增长度，S = P + N 表示有效 KV 长度。
"""

import math

import torch

from gqa import GroupedQueryAttention, merge_heads, split_heads
from rope import apply_rope


def causal_mask(
    past_len: int, new_len: int, *, device: torch.device | None = None
) -> torch.Tensor:
    """返回 bool [N,P+N]。True 表示允许访问，P=past_len，N=new_len。

    P=3、N=2 时，第 0 行看 0..3，第 1 行看 0..4。
    """
    if past_len < 0 or new_len <= 0:
        raise ValueError("past_len 必须非负，new_len 必须为正")
    # 第 i 行对应绝对位置 P+i，所以保留列 j <= P+i。只分配 N 行。
    mask = torch.ones(new_len, past_len + new_len, dtype=torch.bool, device=device)
    return mask.tril_(diagonal=past_len)


class KVCache:
    """单个注意力层、一个等长 batch 的预分配缓存。"""

    def __init__(
        self, batch_size: int, num_kv_heads: int, max_seq_len: int, head_dim: int,
        *, device: torch.device | None = None, dtype: torch.dtype = torch.float32,
    ):
        if min(batch_size, num_kv_heads, max_seq_len, head_dim) <= 0:
            raise ValueError("缓存各轴的大小必须为正")
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.length = 0

        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty_like(self.k)
        self.device = self.k.device

    def reset(self) -> None:
        """逻辑清空，保留两个缓冲区。下次从位置 0 开始。"""
        self.length = 0

    def _check_append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """在任何写入前验证，避免无效输入改变缓存。"""
        if k_new.ndim != 4 or k_new.shape != v_new.shape:
            raise ValueError("K 和 V 必须是同形的四维张量")
        b, h, n, d = k_new.shape
        if (b, h, d) != (self.batch_size, self.num_kv_heads, self.head_dim):
            raise ValueError("写入数据的 batch、KV 头数或单头宽度不匹配")
        if n <= 0 or self.length + n > self.max_seq_len:
            raise ValueError("写入长度必须为正且不能超过剩余容量")
        if k_new.device != self.k.device or v_new.device != self.v.device:
            raise ValueError("输入与缓存必须位于同一设备")
        if k_new.dtype != self.k.dtype or v_new.dtype != self.v.dtype:
            raise ValueError("输入和缓存的 dtype 必须匹配")

    @torch.no_grad()
    def append(
        self, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """原地追加 [B,Hkv,N,D]，返回写完后全部有效 K、V 的两个视图。

        k_new 已经旋转，v_new 未旋转。这里仅负责存取。
        """
        self._check_append(k_new, v_new)
        start = self.length
        end = start + k_new.size(2)
        self.k[:, :, start:end, :] = k_new
        self.v[:, :, start:end, :] = v_new
        self.length = end
        # 返回共享底层存储的有效前缀，排除尚未写入的部分。
        return self.k[:, :, :end, :], self.v[:, :, :end, :]

    @torch.no_grad()
    def fork(self) -> "KVCache":
        """选做。复制有效前缀，返回容量相同、存储完全独立的新缓存。"""
        branch = KVCache(
            self.batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim,
            device=self.device, dtype=self.k.dtype,
        )
        if self.length:
            branch.append(self.k[:, :, :self.length], self.v[:, :, :self.length])
        return branch


@torch.no_grad()
def cached_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """矩形因果注意力。这里的 K/V 已经包含本轮新写入的部分。

    q [B,Hq,N,D]，k/v [B,Hkv,S,D]，返回 [B,Hq,N,D]。
    S >= N，Q 对应整个序列最后 N 个位置。不要在这里做 RoPE。
    """
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("期待四维 Q、K、V，且 K/V 同形")
    b, hq, n, d = q.shape
    bk, hkv, s, dk = k.shape
    if (b, d) != (bk, dk) or min(b, hq, hkv, n, d) <= 0 or s < n or hq % hkv:
        raise ValueError("Q、K、V 形状不合法")

    # 拆分头维度。每组 Hq/Hkv 个查询头共享一组 KV，分数形状为 [B,Hkv,Hq/Hkv,N,S]。
    groups = q.reshape(b, hkv, hq // hkv, n, d)
    scores = groups @ k.unsqueeze(2).transpose(-1, -2) / math.sqrt(d)

    # 单步解码时唯一的查询位于最后，整个有效前缀都可见。
    if n > 1:
        visible = causal_mask(s - n, n, device=q.device)
        scores.masked_fill_(~visible, -torch.inf)
    probs = torch.softmax(scores, dim=-1)
    qkv = probs @ v.unsqueeze(2)
    return qkv.reshape(b, hq, n, d)


class CachedGQA(GroupedQueryAttention):
    """带缓存的因果注意力层。沿用 Assignment 02 的四个投影和头数属性。"""

    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__(d_model, num_q_heads, num_kv_heads)
        if self.head_dim % 2:
            raise ValueError("相邻配对 RoPE 需要偶数 head_dim")

    def new_cache(self, batch_size: int, max_seq_len: int) -> KVCache:
        """先设置模型的设备和精度，再调用此方法为该层创建缓存。"""
        weight = self.k_proj.weight
        return KVCache(
            batch_size, self.num_kv_heads, max_seq_len, self.head_dim,
            device=weight.device, dtype=weight.dtype,
        )

    @torch.no_grad()
    def forward(self, x_new: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """只传入本轮新增的 [B,N,C]，原地更新 cache，只返回 [B,N,C]。

        第一次调用和以后的调用共用这个接口。每层、每条独立请求各用自己的缓存。
        """
        if x_new.ndim != 3 or x_new.shape[-1] != self.d_model:
            raise ValueError("x_new 应为 [B,N,d_model]")
        b, n, _ = x_new.shape
        if n <= 0 or cache.length + n > cache.max_seq_len:
            raise ValueError("本次输入为空或将超过容量")
        if (b, self.num_kv_heads, self.head_dim) != (
            cache.batch_size, cache.num_kv_heads, cache.head_dim
        ):
            raise ValueError("缓存与本次输入或注意力层不匹配")
        if x_new.device != self.q_proj.weight.device or x_new.dtype != self.q_proj.weight.dtype:
            raise ValueError("x_new 和模型必须使用相同的设备与 dtype")

        # 写入前的长度正好是本轮第一个 token 的绝对位置。
        past_len = cache.length
        q_out = self.q_proj(x_new)
        k_out = self.k_proj(x_new)
        v_out = self.v_proj(x_new)
        q_out = split_heads(q_out, self.num_q_heads)
        k_out = split_heads(k_out, self.num_kv_heads)
        v_out = split_heads(v_out, self.num_kv_heads)

        # 只旋转新增的 Q 和 K，历史 K 已经有位置信息。
        ids = torch.arange(past_len, past_len + n, device=x_new.device)
        q_out, k_out = apply_rope(q_out, k_out, ids)

        # Q 的序列长度为 N，K 和 V 包含历史与新增位置，长度均为 P + N。
        cache_k, cache_v = cache.append(k_out, v_out)
        qkv = cached_attention(q_out, cache_k, cache_v)
        return self.o_proj(merge_heads(qkv))


# 思考 1　已有 3 个 token，本轮一次输入 2 个。请列出两行查询的绝对
#         位置、各自能看到的键编号。若直接沿用左上角对齐的下三角掩码，
#         第一行会漏掉哪些键？为什么旧 K 不需要再做一次 RoPE？
# 位置 3 能看到键 0、1、2、3，位置 4 能看到键 0、1、2、3、4。
# 左上角对齐时第一行只能看到键 0，会漏掉 1、2、3。
# 历史 K 已按原位置旋转并写入缓存，再次旋转会改变它与新 Q 的相对角度。

# 思考 2　假设 B=1、24 层、Hq=16、Hkv=4、D=64，每元素 2 字节。
#         容量为 8192，已写入 2048 个 token。分别算全部层已分配和
#         有效 K/V 的 MiB。若改为 MHA（Hkv=16），这两个值怎样变化？
#         为什么单步解码仍然需要读取历史信息？
# 全部层的 K、V 共占 2 * B * 层数 * Hkv * T * D * 每元素字节数。
# GQA 已分配 2 * 1 * 24 * 4 * 8192 * 64 * 2 / 1024**2 = 192 MiB。
# 有效长度为 2048，因此有效部分占 192 * 2048 / 8192 = 48 MiB。
# MHA 的 KV 头数变为 4 倍，已分配 768 MiB，有效部分占 192 MiB。
# 单步解码只输入一个新 token。它的 Q 仍需与历史 K 打分，再对相应的 V 加权求和。
