"""Assignment 01 复用件。相邻维配对，Q 与 K 可有不同的头数。无需修改。"""

import torch


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    base: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """只处理传入的那一段。position_ids 为 [N] 或 [B,N]。"""
    d = q.shape[-1]
    if d % 2:
        raise ValueError("RoPE 要求每个头的维度为偶数")
    if position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)

    # 保留 float64 输入的计算精度，其他输入至少用 float32 算角度。
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    idx = torch.arange(d // 2, dtype=dtype, device=q.device)
    freqs = torch.pow(base, -2 * idx / d)
    angles = position_ids[:, None, :, None].to(dtype) * freqs
    cos, sin = angles.cos(), angles.sin()

    def rotate(x):
        a, b = x[..., 0::2], x[..., 1::2]
        y = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        return y.flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)
