"""Assignment 02　MHA、MQA 与 GQA

只提交本文件。先读 README.md，依次完成 5 个 TODO 和末尾的两道思考题。
可以自行写辅助函数。只用 PyTorch 基础运算，不调用封装好的注意力实现。
"""

import math
from typing import Callable

import torch
from torch import nn

RopeFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]


def _check_head_counts(num_q_heads: int, num_kv_heads: int) -> None:
    """每个 KV 头都需要对应相同数量的查询头。"""
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            f"头数必须为正，收到 Hq={num_q_heads}, Hkv={num_kv_heads}"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Hq={num_q_heads} 必须能被 Hkv={num_kv_heads} 整除"
        )


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """将 [B, T, F] 拆成 [B, H, T, D]，其中 H=num_heads，D=F//H。

    每个头取最后一维中连续的 D 个特征，保持 token 的顺序。
    H 非正或 F 不能被 H 整除时抛出 ValueError。
    """
    # TODO 1　先分出 head 轴，再检查 head 和 token 的相对位置。
    B, T, F = x.shape
    if num_heads <= 0:
        raise ValueError(f"num_heads 必须为正，收到 {num_heads}")
    if F % num_heads != 0:
        raise ValueError(f"特征宽度 F={F} 必须能被 num_heads={num_heads} 整除")
    D = F // num_heads
    return x.reshape(B, T, num_heads, D).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """将 [B, H, T, D] 合并为 [B, T, H*D]，与 split_heads 互逆。"""
    # TODO 2　只合并同一个 token 下的不同头。输入可能不连续。
    B, H, T, D = x.shape
    return x.transpose(1, 2).reshape(B, T, H*D)


def grouped_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """对已经拆好头的 Q、K、V 做注意力计算。

    输入 q 为 [B, Hq, T, D]，k、v 为 [B, Hkv, T, D]。
    返回 [B, Hq, T, D]。每个 Q 头都拥有独立的注意力分布。
    头数均为正，Hq 不能被 Hkv 整除时抛出 ValueError。
    causal=True 时位置 i 只能访问位置 0 到 i，含 i。
    """
    # TODO 3a　确定每组有几个 Q 头，为它们匹配连续分组的 K、V。
    B, Hq, T, D = q.shape
    Hkv = k.shape[1]
    _check_head_counts(Hq, Hkv)
    if Hq > Hkv and Hkv > 1:
        qk = q.reshape(B, Hkv, Hq//Hkv, T, D) @ k.unsqueeze(2).transpose(-1, -2)
        qk = qk.reshape(B, Hq, T, T)
    else:
        qk = q @ k.transpose(-1, -2)
    qk /= math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        qk = qk.masked_fill(mask, float('-inf'))
    qk = torch.softmax(qk, dim=-1)
    if Hq > Hkv and Hkv > 1:
        qkv = qk.reshape(B, Hkv, Hq//Hkv, T, T) @ v.unsqueeze(2)
        qkv = qkv.reshape(B, Hq, T, D)
    else:
        qkv = qk @ v
    return qkv
    # TODO 3b　计算缩放点积。明确分数矩阵的最后两维各代表什么。
    # TODO 3c　按 causal 处理可见性，归一化后对 V 加权。


class GroupedQueryAttention(nn.Module):
    """统一的多头自注意力层。输入输出都是 [B, T, d_model]。"""

    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model 必须为正，收到 {d_model}")
        _check_head_counts(num_q_heads, num_kv_heads)
        if d_model % num_q_heads != 0:
            raise ValueError(
                f"d_model={d_model} 必须能被 num_q_heads={num_q_heads} 整除"
            )

        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads

        # TODO 4　先检查三个参数均为正，以及 README 中的两个整除条件。
        self.head_dim = self.d_model // self.num_q_heads
        # 非法配置抛出 ValueError。设置 self.head_dim，注册四个无偏置 nn.Linear。
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        # 名称固定为 self.q_proj、self.k_proj、self.v_proj、self.o_proj。
        

    def forward(
        self,
        x: torch.Tensor,
        *,
        causal: bool = True,
        position_ids: torch.Tensor | None = None,
        rope_fn: RopeFn | None = None,
    ) -> torch.Tensor:
        """输入输出均为 [B, T, d_model]，默认执行因果自注意力。

        必做部分的 position_ids 和 rope_fn 均为 None，可以先忽略。
        选做时二者一起传入。拆头后、分组前，调用一次
        rope_fn(q, k, position_ids)，用返回的两个张量更新 Q、K。
        """
        # TODO 5　投影与拆头 → 可选 RoPE → 注意力 → 合头 → 输出投影。
        # 注意将 causal 传给 grouped_attention。
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q_m = split_heads(q, self.num_q_heads)
        v_m = split_heads(v, self.num_kv_heads)
        k_m = split_heads(k, self.num_kv_heads)
        qkv = grouped_attention(q_m, k_m, v_m,causal=causal)
        qkv = merge_heads(qkv)
        return self.o_proj(qkv)


# 思考 1　Hq=12、Hkv=3。Q7 和 Q8 各自使用哪组 K/V（从 0 编号）？
#         同组两个 Q 头的输出一定相同吗？请用点积或一个小例子说明。
# 答：每组有 12/3=4 个 Q 头；Q7 用第 1 组 K/V，Q8 用第 2 组 K/V。
# 同组两个 Q 头的输出不一定相同：它们虽共享 K、V，但 Q 不同，点积
# QK^T 和 softmax 权重可以不同。例如 D=1，K=V=[0,1]，Q 分别为 0 和 1，
# 输出分别为 1/2 和 e/(1+e)。

# 思考 2　单条序列有 4096 个 token，模型有 24 层，Hq=16，D=64。
#         仅缓存 K、V，按每元素 2 字节、缓存内不复制共享头计算。
#         Hkv 从 16 改到 4 后总缓存分别为多少 MiB？写出计算过程。
#         如果显式创建完整的注意力分数矩阵，它的元素数量会同比减少吗？
# 答：缓存字节数 = 2(K、V) × 24 层 × 4096 × Hkv × 64 × 2 字节。
# Hkv=16：2×24×4096×16×64×2 / 1024^2 = 384 MiB。
# Hkv=4：2×24×4096×4×64×2 / 1024^2 = 96 MiB，降为原来的 1/4。
# 不会同比减少。完整分数矩阵按 Q 头计算，每层形状为 [1,16,4096,4096]；
# Hq 和序列长度不变，所以元素数不变，变化的是共享的 K/V 缓存。
