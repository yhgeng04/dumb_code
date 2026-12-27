"""Assignment 03 · 20 个公开测试。按编号递进，可用 -k test_02 单独运行。"""

import pytest
import torch
from torch.nn import functional as F

from gqa import split_heads
from kv_cache import CachedGQA, KVCache, cached_attention, causal_mask
from rope import apply_rope


def close(got, ref):
    assert isinstance(got, torch.Tensor), "这里需要返回一个 Tensor"
    tol = 1e-9 if ref.dtype == torch.float64 else 2e-5
    torch.testing.assert_close(got, ref, atol=tol, rtol=tol)


def rng_data(*shape, seed=3, dtype=torch.float32):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def make_layer(hq=6, hkv=2, d=4, *, seed=4, dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return CachedGQA(hq * d, hq, hkv).to(dtype=dtype).eval()


def ptr(c):
    return c.k.data_ptr(), c.v.data_ptr()


def compare_chunks(layer, x, chunks, *, capacity=None):
    """只把新增片段传给缓存路径，逐段与同一套权重的整段输出对齐。"""
    b, t, _ = x.shape
    assert sum(chunks) == t
    cache = layer.new_cache(b, t if capacity is None else capacity)
    expected = layer.full_forward(x)
    outputs = []
    start = 0
    for n in chunks:
        out = layer(x[:, start:start+n], cache)
        assert cache.length == start + n, "每次调用只能把 length 增加 N"
        assert out.shape == (b, n, layer.d_model), "只返回新 token 的输出"
        close(out, expected[:, start:start+n])
        outputs.append(out)
        start += n
    close(torch.cat(outputs, dim=1), expected)
    return cache


# A　矩形因果掩码

def test_01_mask_prefill_and_single_decode():
    first = causal_mask(0, 3)
    close(first, torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool))
    close(causal_mask(4, 1), torch.ones(1, 5, dtype=torch.bool))


def test_02_mask_with_history():
    expected = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    close(causal_mask(3, 2, device=torch.device("cpu")), expected)
    rows = causal_mask(5, 3).sum(dim=-1)
    close(rows, torch.tensor([6, 7, 8]))


# B　缓存的容量、写入区间和有效前缀

def test_03_storage_layout_and_precision():
    c = KVCache(2, 3, 7, 4, device=torch.device("cpu"), dtype=torch.float64)
    assert c.length == 0 and c.max_seq_len == 7
    assert c.k.data_ptr() != c.v.data_ptr()
    for buf in (c.k, c.v):
        assert buf.shape == (2, 3, 7, 4)
        assert buf.dtype == torch.float64 and buf.device.type == "cpu"


def test_04_append_two_chunks_in_place():
    c = KVCache(2, 2, 7, 4)
    pointers = ptr(c)
    k = rng_data(2, 5, 2, 4).transpose(1, 2)
    v = rng_data(2, 5, 2, 4, seed=6).transpose(1, 2)
    for left, right in [(0, 3), (3, 5)]:
        keys, values = c.append(k[:, :, left:right], v[:, :, left:right])
        assert c.length == right
        assert ptr(c) == pointers, "追加不能更换预分配的存储"
        assert (keys.data_ptr(), values.data_ptr()) == pointers, "返回前缀视图"
        close(keys, k[:, :, :right])
        close(values, v[:, :, :right])


def test_05_reset_and_overwrite():
    c = KVCache(1, 1, 4, 2)
    pointers = ptr(c)
    old = torch.full((1, 1, 4, 2), 99.)
    c.append(old, -old)
    c.reset()
    assert c.length == 0 and ptr(c) == pointers
    z = torch.tensor([[[[1., 2.]]]])
    k, v = c.append(z, -z)
    assert c.length == 1 and ptr(c) == pointers
    close(k, z)
    close(v, -z)


def test_06_full_capacity_and_overflow_are_atomic():
    c = KVCache(1, 2, 4, 2)
    c.k.fill_(-10.)
    c.v.fill_(10.)
    x = rng_data(1, 2, 3, 2)
    c.append(x, -x)
    before = (c.k.clone(), c.v.clone(), ptr(c))
    with pytest.raises(ValueError):
        c.append(x, -x)
    assert c.length == 3 and ptr(c) == before[2]
    close(c.k, before[0])
    close(c.v, before[1])
    c.append(x[:, :, :1], -x[:, :, :1])
    assert c.length == c.max_seq_len == 4


def test_07_invalid_write_leaves_both_buffers_untouched():
    c = KVCache(2, 2, 6, 4)
    c.k.fill_(9.)
    c.v.fill_(-9.)
    x = rng_data(2, 2, 2, 4)
    for k, v in [(x, x.double()), (x, x[:, :1]), (x[:1], x[:1]),
                 (x[:, :1], x[:, :1]), (x[:, :, :0], x[:, :, :0])]:
        with pytest.raises(ValueError):
            c.append(k, v)
    assert c.length == 0 and (c.k == 9).all() and (c.v == -9).all()


# C　矩形注意力。K 和 V 的长度都是已经写入的总长度。

def test_08_hand_computed_offset():
    # P=3、N=2。匹配分数全为 0，输出就是各自可见位置的均值。
    q = torch.zeros(1, 2, 2, 1)
    k = torch.zeros(1, 1, 5, 1)
    v = torch.tensor([1., 3., 5., 7., 9.]).reshape(1, 1, 5, 1)
    expected = torch.tensor([4., 5.]).view(1, 1, 2, 1).expand_as(q)
    close(cached_attention(q, k, v), expected)


def test_09_one_token_contiguous_kv_groups():
    q = torch.zeros(1, 6, 1, 1)
    k = torch.zeros(1, 2, 4, 1)
    v = torch.tensor([[1., 3., 5., 7.], [10., 20., 30., 40.]]).view_as(k)
    expected = torch.tensor([4., 4., 4., 25., 25., 25.]).reshape_as(q)
    close(cached_attention(q, k, v), expected)


def test_10_rectangular_double_matches_single_head_reference():
    q = rng_data(2, 3, 4, 5, dtype=torch.float64).transpose(1, 2)
    k = rng_data(2, 7, 2, 5, seed=7, dtype=torch.float64).transpose(1, 2)
    v = rng_data(2, 7, 2, 5, seed=8, dtype=torch.float64).transpose(1, 2)
    # 仅在测试中借助 PyTorch 的封装，以物理截断验证掩码。
    refs = []
    for h, group in enumerate([0, 0, 1, 1]):
        rows = [
            F.scaled_dot_product_attention(
                q[:, h, i:i+1], k[:, group, :end], v[:, group, :end]
            )
            for i, end in enumerate([5, 6, 7])
        ]
        refs.append(torch.cat(rows, dim=1))
    close(cached_attention(q, k, v), torch.stack(refs, dim=1))


def test_11_future_suffix_cannot_change_earlier_rows():
    q = rng_data(2, 3, 3, 4)
    k = rng_data(2, 3, 5, 4, seed=5)
    v = rng_data(2, 3, 5, 4, seed=6)
    y = cached_attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[0, :, -1] = 90.
    v2[0, :, -1] = -130.
    z = cached_attention(q, k2, v2)
    close(z[0, :, :2], y[0, :, :2])
    close(z[1], y[1])


# D　端到端。以下各例使用同一层的 full_forward 作为独立整段路径。

def test_12_gqa_prefill_only():
    m = make_layer()
    c = compare_chunks(m, rng_data(2, 5, 24), [5], capacity=9)
    assert c.k.shape == c.v.shape == (2, 2, 9, 4), "缓存中保留原始 Hkv 个头"


def test_13_prefill_then_single_tokens():
    m = make_layer()
    compare_chunks(m, rng_data(2, 8, 24), [3, 1, 1, 1, 1, 1])


def test_14_store_rotated_k_and_unrotated_v():
    m = make_layer(dtype=torch.float64)
    x = rng_data(2, 7, 24, dtype=torch.float64)
    c = m.new_cache(2, 10)
    m(x[:, :3], c)
    before = c.k[:, :, :3].clone()
    m(x[:, 3:], c)
    torch.testing.assert_close(c.k[:, :, :3], before, atol=0, rtol=0)
    raw_k = split_heads(m.k_proj(x), m.num_kv_heads)
    _, expected_k = apply_rope(raw_k, raw_k, torch.arange(7))
    close(c.k[:, :, :7], expected_k)
    close(c.v[:, :, :7], split_heads(m.v_proj(x), m.num_kv_heads))


def test_15_irregular_chunks_all_modes():
    for hkv in (6, 2, 1):
        m = make_layer(hkv=hkv, dtype=torch.float64)
        x = rng_data(2, 24, 10, dtype=torch.float64).transpose(1, 2)
        assert not x.is_contiguous()
        compare_chunks(m, x, [3, 1, 4, 2])


def test_16_ignore_unwritten_storage_and_reset_between_requests():
    m = make_layer()
    c = m.new_cache(2, 12)
    c.k.fill_(float("nan"))
    c.v.fill_(float("nan"))
    x = rng_data(2, 8, 24, seed=10)
    close(m(x, c), m.full_forward(x))
    c.reset()
    z = rng_data(2, 3, 24, seed=11)
    close(m(z, c), m.full_forward(z))
    assert c.length == 3


def test_17_project_and_rotate_only_new_tokens(monkeypatch):
    import kv_cache as student

    m = make_layer()
    x, c = rng_data(2, 6, 24), m.new_cache(2, 6)
    projected = {name: [] for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    handles = []
    for name, calls in projected.items():
        def record(module, args, output, log=calls):
            log.append(tuple(args[0].shape))
        handles.append(getattr(m, name).register_forward_hook(record))

    rotations = []
    def trace(q, k, position_ids, *args, **kwargs):
        rotations.append((q.shape[1:3], k.shape[1:3], position_ids.clone()))
        return apply_rope(q, k, position_ids, *args, **kwargs)

    monkeypatch.setattr(student, "apply_rope", trace)
    try:
        for part in x.split([3, 1, 2], dim=1):
            m(part, c)
    finally:
        for handle in handles:
            handle.remove()
    for name, shapes in projected.items():
        assert shapes == [(2, 3, 24), (2, 1, 24), (2, 2, 24)], name
    assert len(rotations) == 3, "每次仅对新增 Q、K 调用一次 kv_cache.apply_rope"
    for (qshape, kshape, ids), positions in zip(rotations, [[0, 1, 2], [3], [4, 5]]):
        n = len(positions)
        assert qshape == (6, n) and kshape == (2, n)
        assert ids.shape in ((n,), (2, n))
        torch.testing.assert_close(ids.expand(2, n), torch.tensor(positions).expand(2, n))


def test_18_two_layers_need_separate_caches():
    first = make_layer(seed=11)
    second = make_layer(hkv=1, seed=12)
    a, b = first.new_cache(2, 8), second.new_cache(2, 8)
    x = rng_data(2, 8, 24)
    ref = second.full_forward(first.full_forward(x))
    pieces = []
    for part in x.split([4, 1, 3], 1):
        h = first(part, a)
        assert a.length == b.length + part.size(1)
        pieces.append(second(h, b))
        assert a.length == b.length
    close(torch.cat(pieces, dim=1), ref)


def test_19_interleaved_requests_on_one_layer():
    m = make_layer()
    a, b = m.new_cache(2, 6), m.new_cache(2, 6)
    x, z = rng_data(2, 6, 24), rng_data(2, 6, 24, seed=18)
    m(x[:, :4], a)
    m(z[:, :1], b)
    close(m(x[:, 4:], a), m.full_forward(x)[:, 4:])
    close(m(z[:, 1:], b), m.full_forward(z)[:, 1:])


def test_20_layer_rejects_overflow_and_can_continue():
    m = make_layer()
    c = m.new_cache(2, 5)
    x = rng_data(2, 6, 24)
    m(x[:, :4], c)
    before = c.k[:, :, :4].clone(), c.v[:, :, :4].clone()
    with pytest.raises(ValueError):
        m(x[:, 4:], c)
    assert c.length == 4
    close(c.k[:, :, :4], before[0])
    close(c.v[:, :, :4], before[1])
    close(m(x[:, 4:5], c), m.full_forward(x[:, :5])[:, 4:])
