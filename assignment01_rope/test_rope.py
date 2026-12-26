"""公开测试。请保留原样，在作业目录运行 python -m pytest -q。"""
import math

import pytest
import torch

from rope import apply_rope


def sample(*shape, seed=12):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float32)


def test_zero_position_is_identity():
    q = sample(2, 3, 1, 8)
    k = sample(2, 3, 1, 8, seed=17)
    qr, kr = apply_rope(q, k, torch.tensor([0]))
    torch.testing.assert_close(qr, q)
    torch.testing.assert_close(kr, k)


def test_known_rotation_both_inputs():
    # D=4 时，位置 1 对应的两对角度为 1 和 0.01 弧度。
    q = torch.tensor([[[[1., 0., 0., 1.]]]])
    k = torch.tensor([[[[0., 1., 1., 0.]]]])
    qr, kr = apply_rope(q, k, torch.tensor([1]))
    c, s = math.cos, math.sin
    expected_q = torch.tensor([[[[c(1.), s(1.), -s(.01), c(.01)]]]])
    expected_k = torch.tensor([[[[-s(1.), c(1.), c(.01), s(.01)]]]])
    torch.testing.assert_close(qr, expected_q)
    torch.testing.assert_close(kr, expected_k)


def test_per_sample_positions_and_different_head_counts():
    q = sample(2, 4, 3, 8)
    k = sample(2, 2, 3, 8, seed=34)
    p = torch.tensor([[0, 1, 2], [9, 9, 4]])
    q0, k0 = q.clone(), k.clone()
    qr, kr = apply_rope(q, k, p)
    assert qr.shape == q.shape and kr.shape == k.shape
    for b in range(2):
        one_q, one_k = apply_rope(q[b:b+1], k[b:b+1], p[b])
        torch.testing.assert_close(qr[b:b+1], one_q)
        torch.testing.assert_close(kr[b:b+1], one_k)
    torch.testing.assert_close(q, q0)
    torch.testing.assert_close(k, k0)


def test_lengths_are_preserved():
    q = sample(2, 3, 5, 12)
    k = sample(2, 3, 5, 12, seed=9)
    qr, kr = apply_rope(q, k, torch.tensor([3, 1, 4, 1, 5]))
    for x, y in [(q, qr), (k, kr)]:
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1),
                                   rtol=1e-5, atol=1e-6)


def test_full_attention_scores_are_shift_invariant():
    q = sample(1, 2, 4, 8)
    k = sample(1, 2, 4, 8, seed=5)
    p = torch.tensor([2, 5, 9, 12])
    qr, kr = apply_rope(q, k, p)
    qs, ks = apply_rope(q, k, p + 13)
    torch.testing.assert_close(qr @ kr.transpose(-1, -2),
                               qs @ ks.transpose(-1, -2),
                               rtol=2e-5, atol=2e-5)


def test_odd_head_dimension():
    q = sample(1, 2, 3, 7)
    k = sample(1, 1, 3, 7, seed=1)
    with pytest.raises(ValueError):
        apply_rope(q, k, torch.arange(3))
