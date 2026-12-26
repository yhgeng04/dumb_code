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
# 答：打分是需要知道当前位置与其他位置之前的关系，关系是使用每个位置的embedding做卷积运算，所以使用QK, 而QK没有什么道理可言，形状是(D,D).

# 思考 2　如果先做 softmax，再把未来位置的权重直接置零，且不重新归一化，
#         与在 softmax 前施加因果掩码有什么区别？请举一个小例子。
# 答：这样就相当于每个位置i已经接触到了i后面的信息，即使再把未来位置置0也没法避免已经接触的事实，而在softmax之前加掩码就避免了未来信息泄漏，
# 在softmax运算时不会有未来的信息参与运算，比如当前的qk匹配矩阵是[[1, 1], [1, 1]],先做softmax, 变成[[0.5, 0.5], [0.5, 0.5]], 再把未来置0
# 得到[[0.5, 0],[0.5, 0.5]], 显然对于第一个位置而言，只能得到自己一半的信息，这显然不合理，正确的应该是[[1, 0],[0.5, 0.5]].

# 思考 3　固定 Q 和 K，只改变 V，注意力权重与最终输出会分别怎样变化？
# 答：注意力权重不变，而输出会改变

# 思考 4　保持 B 和 D 不变，T 从 1024 增至 4096。
#         完整注意力分数矩阵的元素数量变为原来的几倍？请写出计算过程。
# 答：16倍，注意力分数矩阵是(T, T), 4*4=16.
