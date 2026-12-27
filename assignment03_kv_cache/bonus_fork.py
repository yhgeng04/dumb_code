"""选做。显式运行 python -m pytest -q bonus_fork.py。"""

import torch

from test_kv_cache import close, make_layer, ptr, rng_data


def test_fork_empty_and_partial():
    m = make_layer(dtype=torch.float64)
    a = m.new_cache(2, 9)
    for n in (0, 4):
        if n:
            m(rng_data(2, n, 24, dtype=torch.float64), a)
        b = a.fork()
        assert a.length == b.length == n
        assert a.max_seq_len == b.max_seq_len == 9
        assert set(ptr(a)).isdisjoint(ptr(b))
        for x, y in [(a.k, b.k), (a.v, b.v)]:
            assert x.shape == y.shape
            close(x[:, :, :n], y[:, :, :n])
        b.reset()
        assert a.length == n


def test_fork_two_continuations():
    m = make_layer()
    start, x, z = (rng_data(2, n, 24, seed=s) for n, s in [(3, 1), (3, 2), (3, 3)])
    a = m.new_cache(2, 6)
    m(start, a)
    b = a.fork()
    m(x[:, :2], a)
    m(z[:, :2], b)
    for cache, tail in [(a, x), (b, z)]:
        y = m(tail[:, 2:], cache)
        close(y, m.full_forward(torch.cat([start, tail], dim=1))[:, -1:])
