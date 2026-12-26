"""How does the GPU round when the Triton kernel adds products to its fp32 accumulator?

Part 1 sends small crafted products through the real kernel. Each case has an exact answer that
lies between two fp32 values, so the result shows which way the hardware rounds.
Part 2 repeats random multiplies in fp64 under the rounding model below, and counts how many
accumulators match the GPU bit for bit. The model has no fitted constants per input type.

Model of one bf16 or fp16 tensor core step on an RTX A4000: 8 products and the accumulator are
lined up at the largest exponent, every term is cut toward zero after 26 bits, the terms are added,
and the sum is cut toward zero to fp32. Nothing is rounded to nearest.

  python benchmarks/probe_rounding.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from sdcwatch import triton_abft as ta

ULP = 2.0 ** -23  # spacing of fp32 just above 1
TILE = 64


def accumulators(x, w):
    """The kernel's fp32 accumulators, one per output. Each output gets a column tile of its own,
    so the tile sum is the accumulator itself."""
    wide = torch.zeros(w.shape[0] * TILE, w.shape[1], dtype=w.dtype, device=w.device)
    wide[::TILE] = w
    c, cabs = ta.column_sums(wide)
    return ta.abft_linear(x, wide, None, c, cabs, config=cv.check_config())[1]


def crafted(dt, dev):
    def run(products, k=64):  # {position: product}; w is 1, so x holds the products
        x = torch.zeros(1, k, dtype=dt, device=dev)
        for i, p in products.items():
            x[0, i] = p
            assert float(x[0, i]) == p, "not exact in this dtype"
        return float(accumulators(x, torch.ones(1, k, dtype=dt, device=dev))[0, 0].double())

    print(" one product of f ulp, added in a later step to an accumulator of +1 or -1 (result in ulp)")
    for f in (0.25, 0.5, 0.75, 1.25, 1.5, 1.75):
        r = [(run({0: s, 32: t * f * ULP}) - s) / ULP for s, t in ((1, 1), (-1, -1), (1, -1), (-1, 1))]
        print(f"  f={f:<5} 1+f: {r[0]:+.2f}   -1-f: {r[1]:+.2f}   1-f: {r[2]:+.2f}   -1+f: {r[3]:+.2f}")
    print(" accumulator 1, then products of 0.75 ulp at positions 32 and 32+j: 1 = added together first, 0 = one by one")
    print("  " + " ".join(f"j={j}:{(run({0: 1, 32: .75 * ULP, 32 + j: .75 * ULP}) - 1) / ULP:+.0f}"
                           for j in (1, 2, 3, 4, 5, 7, 8, 15, 16, 31)))
    print(" products 1, and f ulp in the same step (accumulator starts at 0)")
    print("  " + " ".join(f"f={f}:{(run({0: 1, 1: f * ULP}) - 1) / ULP:+.2f}" for f in (.5, .75, 1.5, 1.75)))


def _exponent(v):
    return torch.where(v == 0, -999, torch.frexp(v)[1])


def _cut(v, e, bits):
    s = torch.ldexp(torch.ones_like(v), e.clamp_min(-400) - bits)
    return torch.trunc(v / s) * s


def emulate(x, w, nearest=False):
    """The model above in fp64. nearest=True rounds each step to nearest instead (for comparison)."""
    x, w = x.double(), w.double()
    acc = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float64, device=x.device)
    for k in range(0, x.shape[1], 8):
        a, b = x[:, None, k:k + 8], w[None, :, k:k + 8]
        p = a * b
        if nearest:
            acc = (acc + p.sum(-1)).float().double()
            continue
        e = torch.where(p == 0, -999, _exponent(a) + _exponent(b)).amax(-1)  # products are not normalised
        e = torch.maximum(e, _exponent(acc) + 1)
        t = _cut(p, e[..., None], 26).sum(-1) + _cut(acc, e, 26)
        acc = _cut(t, _exponent(t), 24)
    return acc


def match(dt, dev):
    for dist in cv.DISTS:
        cells = []
        for k in (8, 64, 512, 2048):
            g = torch.Generator().manual_seed(51_000_000 + k)
            x, w = (cv.DISTS[dist]((64, k), g).to(dt).to(dev) for _ in range(2))
            real, exact = accumulators(x, w).double(), x.double() @ w.double().t()
            sim, near = emulate(x, w), emulate(x, w, nearest=True)
            size = exact.abs().sum()
            cells.append(f"K={k}: {float((sim == real).double().mean()):.2%} equal, error {float((real - exact).sum() / size):+.1e} "
                         f"(model {float((sim - exact).sum() / size):+.1e}, nearest {float((near - exact).sum() / size):+.1e})")
        print(f"  {dist:<17}" + "\n                   ".join(cells), flush=True)


def main():
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(dev))
    with torch.no_grad():
        for name in ("bf16", "fp16", "fp32"):
            print(name)
            if name != "fp16":  # the crafted products are too small for fp16, so it has part 2 only
                crafted(cv.DTYPES[name], dev)
            if name != "fp32":
                print(" random inputs: accumulators equal to the model, and summed error / sum of |outputs|")
                match(cv.DTYPES[name], dev)


if __name__ == "__main__":
    main()
