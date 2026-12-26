"""Assignment 00 公开测试。请在本目录执行 python -m pytest -q。"""

import math

import torch
import torch.nn.functional as F

from attention import causal_attention


def inputs(b, t, d, *, seed=42, dtype=torch.float32):
    """固定随机种子，保证重复运行时能复现同一个失败样例。"""
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn(b, t, d, generator=generator, dtype=dtype) for _ in range(3)
    )


def reference(q, k, v):
    """仅在测试里使用 PyTorch 官方实现作为对照。"""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)


def check(actual, expected, hint):
    """先检查返回值的结构，再给出带有排查提示的数值误差。"""
    assert isinstance(actual, torch.Tensor), "请返回单个 Tensor。"
    assert actual.shape == expected.shape, (
        f"期望形状 {tuple(expected.shape)}，实际为 {tuple(actual.shape)}。{hint}"
    )
    assert actual.dtype == expected.dtype, "输出 dtype 和输入不同。"
    assert actual.device == expected.device, "输出和输入必须在同一设备上。"
    assert torch.isfinite(actual).all(), f"输出中有 NaN 或 Inf。{hint}"
    tol = 1e-9 if expected.dtype == torch.float64 else 2e-5
    torch.testing.assert_close(
        actual, expected, rtol=tol, atol=tol, msg=lambda detail: hint + "\n" + detail
    )


def test_01_single_token():
    """只有一个位置时，唯一可读取的值就是它自己。"""
    q, k, v = inputs(2, 1, 5)
    check(causal_attention(q, k, v), v.clone(), "检查是否错误遮住了对角线。")


def test_02_equal_scores_prefix_mean():
    """相同分数下，四个位置的输出应依次等于各自可见前缀的均值。"""
    q = torch.zeros(1, 4, 1)
    k = torch.ones_like(q)
    v = torch.tensor([[[2.], [6.], [1.], [11.]]])
    expected = torch.tensor([[[2.], [4.], [3.], [5.]]])
    check(causal_attention(q, k, v), expected, "检查掩码方向和 softmax 的归一化轴。")


def test_03_classroom_example():
    """复现课堂中“小明 / 说 / 他 / 饿了”的第三个位置。"""
    q = torch.tensor([[[0., 1.], [1., 1.], [1., 0.], [0., -1.]]])
    q = q * (math.sqrt(2) * math.log(2))
    k = torch.tensor([[[1., 0.], [0., 1.], [0., -1.], [2., 1.]]])
    v = torch.tensor([[[2., 0.], [0., 2.], [2., 2.], [0., 4.]]])
    result = causal_attention(q, k, v)
    check(result[:, 2, :], torch.tensor([[1.5, 1.0]]), "核对课堂里“他”这一行的分数与权重。")


def test_04_scale_uses_feature_dimension():
    """T=2、D=4。用两个不同的 V 分量直接读出最后一行的权重。"""
    q = torch.zeros(1, 2, 4)
    q[0, 1, 0] = 2 * math.log(3)
    k = torch.zeros_like(q)
    k[0, 1, 0] = 1.
    v = torch.eye(4)[:2].unsqueeze(0)
    expected = torch.tensor([[[1., 0., 0., 0.], [.25, .75, 0., 0.]]])
    check(causal_attention(q, k, v), expected, "核对缩放因子，注意 T 与 D 不相等。")


def test_05_future_cannot_change_past():
    """只改动序列后半段，前半段的输出必须保持不变。"""
    q, k, v = inputs(2, 6, 5, seed=91)
    out = causal_attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, 3:] = -10 * k2[:, 3:]
    v2[:, 3:] += 100
    changed = causal_attention(q, k2, v2)
    check(changed[:, :3], out[:, :3], "后面三个位置的信息泄露到了前面。")


def test_06_original_pytorch_example():
    """与课程里相同的 B=2、T=10、D=64 形状，核对整个输出。"""
    q, k, v = inputs(2, 10, 64)
    expected = reference(q, k, v)
    check(causal_attention(q, k, v), expected, "检查 Q、K 的顺序和 V 的加权方式。")


def test_07_independent_batches_and_unchanged_inputs():
    """更改另一个样本不得影响第一个样本，也不应原地修改输入。"""
    q, k, v = inputs(2, 5, 3, seed=17)
    before = tuple(x.clone() for x in (q, k, v))
    out = causal_attention(q, k, v)
    for name, x, saved in zip("QKV", (q, k, v), before):
        assert torch.equal(x, saved), f"请勿原地修改 {name}。"
    q2, k2, v2 = (x.clone() for x in (q, k, v))
    q2[1] *= -4
    k2[1] += 2
    v2[1] -= 100
    out2 = causal_attention(q2, k2, v2)
    check(out2[0], out[0], "检查是否混合了 batch 中不同样本的信息。")


def test_08_noncontiguous_float64():
    """非连续的双精度张量，形状 [3, 7, 5]。"""
    q, k, v = (x.transpose(1, 2) for x in inputs(3, 5, 7, dtype=torch.float64))
    expected = reference(q, k, v)
    check(causal_attention(q, k, v), expected, "保持双精度，并检查非连续输入。")


def test_09_large_scores_stay_finite():
    """较大的正负分数不应导致数值溢出。"""
    q = torch.tensor([[[100., 0.], [100., 0.], [-100., 0.]]])
    k = torch.tensor([[[100., 0.], [-100., 0.], [100., 0.]]])
    v = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]])
    expected = reference(q, k, v)
    check(causal_attention(q, k, v), expected, "检查 softmax 的数值稳定性。")


def test_10_backward_matches_pytorch():
    """使用相同的上游梯度，分别核对 Q、K 和 V 的梯度。"""
    xs = tuple(x.requires_grad_() for x in inputs(2, 4, 3, dtype=torch.float64))
    ref_xs = tuple(x.detach().clone().requires_grad_() for x in xs)
    upstream = inputs(2, 4, 3, seed=75, dtype=torch.float64)[0]
    actual = causal_attention(*xs)
    assert actual.requires_grad, "输出没有保留计算图，请检查 detach 或 no_grad。"
    grads = torch.autograd.grad(actual, xs, upstream, allow_unused=True)
    expected = torch.autograd.grad(reference(*ref_xs), ref_xs, upstream)
    for name, grad, target in zip("QKV", grads, expected):
        assert grad is not None, f"{name} 没有收到梯度。"
        check(grad, target, f"请检查流向 {name} 的梯度。")
