"""python demo.py 只演示位置与整段基准。完成作业后加 --check 对比增量路径。"""

import argparse

import torch

from kv_cache import CachedGQA


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="运行你的 KV Cache 实现")
    parser.add_argument("--chunks", type=int, nargs="+", default=[3, 1, 2],
                        help="例如 --chunks 3 1 2 或 --chunks 2 2 2")
    args = parser.parse_args()
    if min(args.chunks) < 1 or sum(args.chunks) > 128:
        parser.error("演示要求每段长度为正，总长度不超过 128")

    torch.manual_seed(3)
    m = CachedGQA(d_model=24, num_q_heads=6, num_kv_heads=2).eval()
    x = torch.randn(2, sum(args.chunks), 24)
    expected = m.full_forward(x)
    print("同一层，同一份输入，B=2，Hq=6，Hkv=2，D=4")
    print("整段基准输出", tuple(expected.shape))
    print("每个头的分数矩阵只列 token 轴，元素数按掩码前计算。")
    cache = m.new_cache(2, x.size(1) + 2) if args.check else None
    before = 0
    for n in args.chunks:
        end = before + n
        print(f"\n已有 {before}，新增 {n}，位置 {list(range(before, end))}")
        print(f"每头分数 {n} × {end}，有效 K/V 各为 [2, 2, {end}, 4]")
        if end <= 12:
            for i in range(before, end):
                print(f"  Q{i} 可见的键", list(range(i + 1)))
        if args.check:
            y = m(x[:, before:end], cache)
            ref = expected[:, before:end]
            assert cache.length == end
            assert y.shape == ref.shape
            print(f"实际有效长度 {cache.length}，当前块最大绝对误差 {(y-ref).abs().max().item():.3g}")
            torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-5)
        before = end
    if args.check:
        print("\n所有块均与整段输出一致。")
    else:
        print("\n以上是预期形状与可见范围。写完后用 python demo.py --check 验证自己的代码。")


if __name__ == "__main__":
    main()
