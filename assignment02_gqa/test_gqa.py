"""Assignment 02 公开测试。只在此文件中借助 PyTorch SDPA 验算。

从当前目录执行 python -m pytest -q -x。所有输入在 CPU 上，无需模型权重。
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gqa import GroupedQueryAttention, grouped_attention, merge_heads, split_heads


def check(actual, expected):
    assert isinstance(actual, torch.Tensor), "函数应返回一个 Tensor"
    tol = 1e-9 if expected.dtype == torch.float64 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def sample(hq, hkv, t=5, d=4, *, dtype=torch.float32, grad=False):
    rng = torch.Generator().manual_seed(4026 + hq)
    return tuple(
        torch.randn(2, t, h, d, generator=rng, dtype=dtype)
        .transpose(1, 2).requires_grad_(grad)
        for h in (hq, hkv, hkv)
    )


def trusted(q, k, v, head_ids, causal):
    # 仅限测试。由调用者给出每个 Q 头对应的 KV 编号。
    ids = torch.tensor(head_ids, device=q.device)
    return F.scaled_dot_product_attention(
        q, k.index_select(1, ids), v.index_select(1, ids),
        dropout_p=0.0, is_causal=causal,
    )


# A　拆头与合头

def test_01_split_exact_order():
    x = torch.arange(12.0).reshape(1, 3, 4)
    expected = torch.tensor([[
        [[0., 1.], [4., 5.], [8., 9.]],
        [[2., 3.], [6., 7.], [10., 11.]],
    ]])
    check(split_heads(x, 2), expected)


def test_02_merge_noncontiguous():
    original = torch.arange(120.0).reshape(2, 5, 12)
    heads = torch.stack(original.chunk(3, dim=-1), dim=2).transpose(1, 2)
    assert not heads.is_contiguous()
    check(merge_heads(heads), original)


def test_03_split_invalid_heads():
    for heads in (0, -1, 3):
        with pytest.raises(ValueError):
            split_heads(torch.zeros(1, 4, 8), heads)


# B　先把分组、共享和因果性分开验证

def test_04_contiguous_groups_one_token():
    q = torch.zeros(1, 6, 1, 1)
    k = torch.zeros(1, 2, 1, 1)
    v = torch.tensor([10., 20.]).reshape(1, 2, 1, 1)
    y = grouped_attention(q, k, v)
    check(y, torch.tensor([10., 10., 10., 20., 20., 20.]).reshape_as(q))


def test_05_shared_kv_distinct_queries():
    # 同一个 KV 头，Q 的符号相反。只核对第二个 token 的输出。
    a = math.log(3)
    q = torch.tensor([[[[0.], [a]], [[0.], [-a]]]])
    k = torch.tensor([[[[0.], [1.]]]])
    v = torch.tensor([[[[0.], [8.]]]])
    y = grouped_attention(q, k, v)
    check(y[0, :, 1, 0], torch.tensor([6., 2.]))


def test_06_causal_and_full_uniform():
    q = torch.zeros(1, 2, 4, 1)
    k = torch.zeros(1, 1, 4, 1)
    v = torch.tensor([1., 3., 5., 7.]).reshape(1, 1, 4, 1)
    check(grouped_attention(q, k, v), torch.tensor([1., 2., 3., 4.]).view(1, 1, 4, 1).expand_as(q))
    check(grouped_attention(q, k, v, causal=False), torch.full_like(q, 4.))


# C　数值、掩码、梯度

def test_07_mha():
    q, k, v = sample(3, 3, d=7)
    check(grouped_attention(q, k, v), trusted(q, k, v, [0, 1, 2], True))


def test_08_mqa_unmasked():
    q, k, v = sample(4, 1, t=3, d=5)
    check(grouped_attention(q, k, v, causal=False), trusted(q, k, v, [0]*4, False))


def test_09_gqa_double_noncontiguous_inputs_unchanged():
    q, k, v = sample(6, 3, dtype=torch.float64)
    assert all(not x.is_contiguous() for x in (q, k, v))
    before = [x.clone() for x in (q, k, v)]
    expected = trusted(q, k, v, [0, 0, 1, 1, 2, 2], True)
    check(grouped_attention(q, k, v), expected)
    for actual, old in zip((q, k, v), before):
        torch.testing.assert_close(actual, old, rtol=0, atol=0)


def test_10_no_future_or_batch_leakage():
    q, k, v = sample(4, 2, t=5)
    y = grouped_attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[0, :, 3:] = 37
    v2[0, :, 3:] = -100
    z = grouped_attention(q, k2, v2)
    check(z[0, :, :3], y[0, :, :3])
    check(z[1], y[1])


def test_11_gradient_accumulates_for_shared_heads():
    xs = sample(6, 2, d=3, dtype=torch.float64, grad=True)
    y = grouped_attention(*xs, causal=False)
    expected = trusted(*xs, [0, 0, 0, 1, 1, 1], False)
    check(y, expected)
    weight = torch.linspace(-1, 1, y.numel(), dtype=y.dtype).reshape_as(y)
    grads = torch.autograd.grad(y, xs, weight)
    ref_grads = torch.autograd.grad(expected, xs, weight)
    for actual, ref in zip(grads, ref_grads):
        check(actual, ref)


def test_12_uneven_groups():
    with pytest.raises(ValueError):
        grouped_attention(*sample(5, 2))


def test_13_stable_softmax():
    q, k, v = sample(4, 2, t=3)
    q, k = q * 120., k * 120.
    y = grouped_attention(q, k, v)
    assert torch.isfinite(y).all()
    check(y, trusted(q, k, v, [0, 0, 1, 1], True))


# D　投影层与端到端行为

def test_14_projection_shapes():
    for kv in (1, 2, 6):
        layer = GroupedQueryAttention(24, 6, kv)
        assert layer.head_dim == 4
        projs = (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj)
        for proj, width in zip(projs, (24, 4*kv, 4*kv, 24)):
            assert isinstance(proj, nn.Linear)
            assert proj.bias is None
            assert proj.weight.shape == (width, 24)
        assert len({id(p.weight) for p in projs}) == 4
        assert sum(p.numel() for p in layer.parameters()) == 2*24*24 + 2*24*4*kv


def test_15_invalid_configs():
    for args in [(10, 3, 1), (20, 5, 2), (16, 2, 4), (16, 0, 1),
                 (16, 4, 0), (0, 4, 2), (16, 4, -2)]:
        with pytest.raises(ValueError):
            GroupedQueryAttention(*args)


def test_16_layer_hand_computed():
    # 打分全为零。V 投影取第 0、2 项，输出投影颠倒特征顺序。
    layer = GroupedQueryAttention(4, 4, 2)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.k_proj.weight.zero_()
        layer.v_proj.weight.copy_(torch.eye(4)[[0, 2]])
        layer.o_proj.weight.copy_(torch.eye(4).flip(0))
    x = torch.tensor([[[2., 9., 10., 7.], [6., 9., 20., 7.]]])
    first = [10., 10., 2., 2.]
    avg = [15., 15., 4., 4.]
    check(layer(x), torch.tensor([[first, avg]]))
    check(layer(x, causal=False), torch.tensor([[avg, avg]]))


def test_17_layer_numeric_all_modes():
    # 用小型单头 SDPA 逐个核对。测试可用循环，提交的实现需向量化。
    rng = torch.Generator().manual_seed(812)
    x = torch.randn(2, 12, 5, generator=rng, dtype=torch.float64).transpose(1, 2)
    for kv, ids in [(1, [0]*4), (2, [0, 0, 1, 1]), (4, [0, 1, 2, 3])]:
        layer = GroupedQueryAttention(12, 4, kv).double()
        with torch.no_grad():
            for p in layer.parameters():
                p.copy_(torch.randn(p.shape, generator=rng, dtype=x.dtype) / 4)
        q_parts = layer.q_proj(x).chunk(4, -1)
        k_parts = layer.k_proj(x).chunk(kv, -1)
        v_parts = layer.v_proj(x).chunk(kv, -1)
        for causal in (True, False):
            outputs = [
                F.scaled_dot_product_attention(qh, k_parts[j], v_parts[j], is_causal=causal)
                for qh, j in zip(q_parts, ids)
            ]
            check(layer(x, causal=causal), layer.o_proj(torch.cat(outputs, -1)))


def test_18_layer_backward():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        layer = GroupedQueryAttention(24, 6, 2).double()
        x = torch.randn(2, 5, 24, dtype=torch.float64, requires_grad=True)
        old = x.detach().clone()
        y = layer(x)
        assert y.shape == x.shape
        loss = (y * torch.randn_like(y)).sum()
        loss.backward()
        torch.testing.assert_close(x, old, rtol=0, atol=0)
        for p in (x, *layer.parameters()):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().sum() > 0
