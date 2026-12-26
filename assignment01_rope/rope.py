"""Assignment 01   旋转位置编码 RoPE

完成 apply_rope，再在文件末尾回答两个小问题。只需提交本文件。
"""

import torch


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    base: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按相邻维配对，分别旋转 Q 和 K。

    q              [B, Hq, T, D]
    k              [B, Hk, T, D]，Hk 可能与 Hq 不同
    position_ids   [T] 或 [B, T]，torch.long，与 q、k 同设备
    base           大于 1 的浮点数

    返回 (q_rot, k_rot)。各自保持形状、设备和 dtype，保留梯度。
    D 为奇数时抛出 ValueError。其他输入保证满足题面约定。
    """
    # TODO 1   确定每对特征的频率，构造每个位置的旋转角度。
    B, Hq, T, D = q.shape
    B, Hk, T, D = k.shape
    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    if D % 2 != 0:
        raise ValueError("Head dimension must be even")
    w = torch.pow(base, -2*torch.arange(D//2)/D)
    q_even = q.reshape(B, Hq, T, D//2, 2).transpose(-1,-2)[:, :, :, 0, :]
    q_odd = q.reshape(B, Hq, T, D//2, 2).transpose(-1,-2)[:, :, :, 1, :]
    k_even = k.reshape(B, Hk, T, D//2, 2).transpose(-1, -2)[:, :, :, 0, :]
    k_odd = k.reshape(B, Hk, T, D//2, 2).transpose(-1, -2)[:, :, :, 1, :]
    angle = (position_ids.unsqueeze(-1) * w).unsqueeze(1)
    xq_even = q_even * torch.cos(angle) - q_odd * torch.sin(angle)
    xq_odd = q_even * torch.sin(angle) + q_odd * torch.cos(angle)
    xk_even = k_even * torch.cos(angle) - k_odd * torch.sin(angle)
    xk_odd = k_even * torch.sin(angle) + k_odd * torch.cos(angle)
    xq_new = torch.stack([xq_even, xq_odd], dim=3).transpose(-1,-2).reshape(B, Hq, T, D)
    xk_new = torch.stack([xk_even, xk_odd], dim=3).transpose(-1,-2).reshape(B, Hk, T, D)
    # TODO 2   让同一样本的所有注意力头共享角度。
    # TODO 3   旋转相邻特征，按原有顺序放回最后一维。
    return (xq_new, xk_new)


# 思考 1   某实现保持了向量长度，所有位置同时平移后分数也不变。
#          这足以证明它正确吗？请给出理由和一个能区分对错的测试。
# 答：不够。长度不变和平移不变是 RoPE 的性质，但不能唯一确定旋转角度和频率。
# 例如恒等映射也满足这两点，却没有编码位置。
# 可取 D=2，输入 q=k=(1,0)、position_id=1，检查输出是否为 (cos(1), sin(1))；恒等映射会输出 (1,0)。

# 思考 2   已缓存位置 0 至 127 的旋转后 K。第 129 个 token 单独到达。
#          新 Q 和新 K 应使用什么位置？旧 K 还需要旋转吗？为什么？
# 答：新 Q 和新 K 都使用位置 128。旧 K 已按各自的 0 至 127 位置旋转并缓存，
# 位置没有变化，因此不需要再次旋转；将新旋转后的 K 追加到缓存即可。
