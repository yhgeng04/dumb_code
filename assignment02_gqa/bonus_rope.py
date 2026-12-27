"""选做测试。请显式执行 python -m pytest -q bonus_rope.py。

测试自带一个只适用于 D=2 的旋转回调。无需下载或导入上次作业。
"""

import pytest
import torch

from gqa import GroupedQueryAttention
from test_gqa import check, trusted


@pytest.mark.parametrize("per_sample", [False, True], ids=["shared", "per_sample"])
def test_optional_rope(per_sample):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2401)
        layer = GroupedQueryAttention(8, 4, 2).double()
        x = torch.randn(2, 3, 8, dtype=torch.float64)
    ids = torch.tensor([[2, 3, 7], [9, 4, 4]]) if per_sample else torch.tensor([2, 3, 7])
    q0 = torch.stack(layer.q_proj(x).chunk(4, -1), 1)
    k0 = torch.stack(layer.k_proj(x).chunk(2, -1), 1)
    v0 = torch.stack(layer.v_proj(x).chunk(2, -1), 1)
    phase = torch.exp(1j * ids.double().reshape(-1, 1, 3))

    def turn(z):
        pair = torch.complex(z[..., 0], z[..., 1])
        return torch.view_as_real(pair * phase)

    calls = []

    def probe(q, k, position_ids):
        calls.append(True)
        check(q, q0)
        check(k, k0)
        torch.testing.assert_close(position_ids, ids)
        return turn(q), turn(k)

    y = layer(x, position_ids=ids, rope_fn=probe)
    assert len(calls) == 1, "请对原始头数的 Q 和 K 共同调用一次 rope_fn"
    ref = trusted(turn(q0), turn(k0), v0, [0, 0, 1, 1], True)
    check(y, layer.o_proj(torch.cat(ref.unbind(1), -1)))
