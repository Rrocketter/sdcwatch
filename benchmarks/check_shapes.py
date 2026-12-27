"""Does the full-row limit stay free of false alarms on narrow, wide and long layers?

Clean multiplies only. Each score is the largest |difference| / limit over the rows, so over 1 is a
false alarm. The pairs take turns over every tile configuration that sdcwatch can pick on an NVIDIA GPU.

  python benchmarks/check_shapes.py --dtype bf16                  # development seeds
  python benchmarks/check_shapes.py --dtype bf16 --final-test     # the seeds of the pre-registered test

With a bias, the limit gets one more term, eps32 * sqrt(K + N) * sum|b|. In those runs one row of x is
zero, because there the bias term is all that is left of the limit.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from record_runs import pair
from sdcwatch import triton_abft as ta

SHAPES = [(k, n) for k in (1024, 4096, 16384, 65536) for n in (1, 8, 64, 256)] + [(64, 4096)]
BIASES = {"none": None, "normal": lambda n, g, d: torch.randn(n, generator=g, device=d),
          "constant": lambda n, g, d: torch.full((n,), 0.1, device=d)}
DEV_SEED, FINAL_SEED = 59_000_000, 400_000_000


def score(x, w, b, config):
    """Largest |difference| / limit over the rows of one clean multiply."""
    k, n, dt = x.shape[1], w.shape[0], x.dtype
    c, cabs = ta.column_sums(w)
    _, part, exp, _, _ = ta.abft_linear(x, w, b, c, cabs, config=config)
    e = exp.sum(1)
    bsum, babs = (b.float().sum(), b.float().abs().sum()) if b is not None else (0.0, 0.0)
    q = (x.float() ** 2 @ (w.float() ** 2).sum(0)).sqrt()
    (ca, cb), (ma, mb) = cv.full_row_coefficients(dt, k), cv.FULL_MARGINS
    lim = ma * ca * e.abs() + mb * cb * q + torch.finfo(torch.float32).eps * math.sqrt(k + n) * babs + 1e-30
    r = (part.sum(1) - (e + bsum)).abs() / lim
    return float(torch.where(torch.isfinite(r), r, torch.full_like(r, float("inf"))).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), required=True)
    ap.add_argument("--shapes", nargs="+", help="K,N pairs instead of the registered shapes")
    ap.add_argument("--pairs", type=int, default=40, help="clean pairs per shape, input type and bias")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    shapes = [tuple(map(int, s.split(","))) for s in a.shapes] if a.shapes else SHAPES
    if a.final_test and (a.shapes or a.pairs != 40 or a.rows != 256):
        ap.error("--final-test runs the registered shapes, pairs and rows only")
    dt, dev, t0, res = cv.DTYPES[a.dtype], torch.device("cuda"), time.time(), []
    print(f"{a.dtype}, {'final' if a.final_test else 'development'} seeds. Largest score, false alarms / pairs")
    with torch.no_grad():
        for si, (k, n) in enumerate(shapes):
            cells = []
            for bi, (bn, bf) in enumerate(BIASES.items()):
                top, fa = 0.0, 0
                for di, d in enumerate(cv.DISTS):
                    s = []
                    for i in range(a.pairs):
                        seed = (FINAL_SEED if a.final_test else DEV_SEED) + 100_000 * bi + 10_000 * di + 200 * si + i
                        x, w = pair(d, a.rows, k, n, dt, seed, dev)
                        b = bf(n, torch.Generator(dev).manual_seed(seed + 1_000_000), dev).to(dt) if bf else None
                        if bf:
                            x[7] = 0
                        s.append(score(x, w, b, ta.GPU_CONFIGS[i % len(ta.GPU_CONFIGS)]))
                    res.append({"K": k, "N": n, "bias": bn, "dist": d, "pairs": len(s), "largest": max(s),
                                "false_alarms": sum(not v <= 1 for v in s)})
                    top, fa = max(top, *s), fa + res[-1]["false_alarms"]
                cells.append(f"{bn} {top:.2f} {fa}/{a.pairs * len(cv.DISTS)}")
            print(f"  K={k:<6} N={n:<5} " + " | ".join(cells), flush=True)
    print(f"false alarms {sum(r['false_alarms'] for r in res)} of {sum(r['pairs'] for r in res)}, "
          f"largest {max(r['largest'] for r in res):.2f}, {time.time() - t0:.0f} s")
    if a.out:
        with open(a.out + ".json", "w") as fh:
            json.dump({"dtype": a.dtype, "final": a.final_test, "results": res}, fh, indent=1)


if __name__ == "__main__":
    main()
