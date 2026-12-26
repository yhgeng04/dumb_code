"""Assignment 00　单头因果注意力

完成 causal_attention，在文件末尾回答四道思考题。只需提交这个文件。
"""

import math

import torch


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """计算单头因果缩放点积注意力。

    参数
        q, k, v 的形状均为 [B, T, D]，三者的设备和浮点类型相同。
        B 是批大小，T 是序列长度，D 是单个头的特征维度。

    返回
        形状为 [B, T, D] 的注意力输出，保留输入的设备、dtype 与梯度。
        位置 i 只能读取同一样本中满足 j <= i 的位置。
    """
    # TODO 1　计算每个查询与各个键的匹配分数。检查最后两个轴的含义。
    qk = torch.bmm(q, k.transpose(1, 2))
    # TODO 2　按题面公式缩放分数。
    qk = qk / math.sqrt(q.shape[2])
    # TODO 3　构造并应用因果掩码。当前位置也可以被读取。
    m_fill = torch.triu(torch.ones(q.shape[1], q.shape[1], dtype=torch.bool), diagonal=1)
    m = torch.zeros((q.shape[1], q.shape[1]))
    m = m.masked_fill(m_fill, float('-inf'))
    qk += m
    # TODO 4　使用 softmax 得到每个查询的注意力权重。
    qk = torch.softmax(qk, dim=-1)
    # TODO 5　对 V 做加权求和并返回结果。
    o = torch.bmm(qk, v)
    return o


# 思考 1　为什么打分使用 QKᵀ 而非 QᵀK？请写出两者的形状及含义。
# 答：Q、K 均为 [B, T, D]。QK^T 为 [B, T, T]，其中 (i, j) 是 q_i 与 k_j 的点积，
# 表示查询位置 i 对键位置 j 的匹配分数。Q^T K 为 [B, D, D]，沿序列维度汇总，
# 表示特征维度之间的乘积，不是位置之间的分数，不能直接用于逐位置注意力。

# 思考 2　如果先做 softmax，再把未来位置的权重直接置零，且不重新归一化，
#         与在 softmax 前施加因果掩码有什么区别？请举一个小例子。
# 答：先 softmax 再置零时，未来位置仍参与分母，剩余权重之和通常小于 1，
# 而且合法位置的权重会受未来分数影响；先掩码则只在允许的位置上归一化，权重之和为 1。
# 例如分数为 [1, 1]，第二项是未来位置：后置零得到 [0.5, 0]，输出为 0.5*v_0；
# 先将第二项设为 -inf 再 softmax 得到 [1, 0]，输出为 v_0。

# 思考 3　固定 Q 和 K，只改变 V，注意力权重与最终输出会分别怎样变化？
# 答：权重只由 Q、K 和掩码决定，因此不变；输出是权重对 V 的加权和，
# 改变 V 通常会改变输出，但特定变化也可能相互抵消。

# 思考 4　保持 B 和 D 不变，T 从 1024 增至 4096。
#         完整注意力分数矩阵的元素数量变为原来的几倍？请写出计算过程。
# 答：完整分数矩阵的形状为 [B, T, T]，元素数为 B*T*T。
# B 不变时，比例为 (4096/1024)^2 = 4^2 = 16，因此增至原来的 16 倍。
