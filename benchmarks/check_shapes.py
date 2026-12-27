"""Does the full-row limit stay free of false alarms on other layer shapes and on offsets?

Clean multiplies only. Each score is the largest |difference| / limit over the rows, so over 1 is a
false alarm. The pairs take turns over every tile configuration that sdcwatch can pick on an NVIDIA GPU.

  python benchmarks/check_shapes.py --dtype bf16                  # development seeds
  python benchmarks/check_shapes.py --dtype bf16 --final-test     # the seeds of the pre-registered test

With a bias, the limit gets one more term, eps32 * sqrt(K + N) * sum|b|. In those runs one row of x is
zero, because there the bias term is all that is left of the limit.

Offsets in w only go up to 10 times the spread of the weights. Offsets in both x and w stop at 0.14
for w, the largest offset of one output found in SmolLM2-360M. The limit is known to fail for larger ones.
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

SHAPES = [(k, n) for k in (1024, 4096) for n in (1, 8, 64, 256)] + [(64, 4096)] + [(k, n) for k in (1, 4, 8) for n in (1, 64, 4096)]
BIASES = {"none": None, "normal": lambda n, g, d: torch.randn(n, generator=g, device=d),
          "constant": lambda n, g, d: torch.full((n,), 0.1, device=d)}
OFFSETS = {  # of w: one offset for all, one per input, one per output
    "same": lambda s, g, f: f,
    "per input": lambda s, g, f: f * (torch.randint(0, 2, (1, s[1]), generator=g) * 2 - 1),
    "per input, uniform": lambda s, g, f: f * (torch.rand((1, s[1]), generator=g) * 2 - 1),
    "per output": lambda s, g, f: f * (torch.randint(0, 2, (s[0], 1), generator=g) * 2 - 1),
    "per output, uniform": lambda s, g, f: f * (torch.rand((s[0], 1), generator=g) * 2 - 1)}
CENTERED = {"normal": cv.DISTS["N(1e-6,1)"], "uniform": cv.DISTS["U(-1,1)"], "heavy tail": cv.DISTS["heavy tail (t3)"]}
SHIFTED = {"normal + 0.3": lambda s, g: torch.randn(s, generator=g) + 0.3, "normal + 1": cv.DISTS["N(1,1)"],
           "normal + 3": lambda s, g: torch.randn(s, generator=g) + 3, "|normal|": cv.DISTS["|N(0,1)|"],
           "ReLU": lambda s, g: torch.randn(s, generator=g).relu()}
GROUPS = {"offset in w only": (CENTERED, (0.1, 0.5, 2.0, 10.0)), "offset in x and w": (SHIFTED, (0.03, 0.07, 0.14))}
DEV_SEED, FINAL_SEED = 59_000_000, 400_000_000


def score(x, w, b, config):
    """Largest |difference| / limit over the rows of one clean multiply."""
    k, n, dt = x.shape[1], w.shape[0], x.dtype
    c, cabs = ta.column_sums(w)
    _, part, exp, _, _ = ta.abft_linear(x, w, b, c, cabs, config=config)
    e = exp.sum(1)
    bsum, babs = (b.float().sum(), b.float().abs().sum()) if b is not None else (0.0, 0.0)
    q = (x.float() ** 2 @ ((w.float() ** 2).sum(0) + cv.FULL_SHARE * w.float().sum(0) ** 2)).sqrt()
    (ca, cb), (ma, mb) = cv.full_row_coefficients(dt, k), cv.FULL_MARGINS
    lim = ma * ca * e.abs() + mb * cb * q + torch.finfo(torch.float32).eps * math.sqrt(k + n) * babs + 1e-30
    r = (part.sum(1) - (e + bsum)).abs() / lim
    return float(torch.where(torch.isfinite(r), r, torch.full_like(r, float("inf"))).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), required=True)
    ap.add_argument("--shapes", nargs="+", help="K,N pairs instead of the registered shapes")
    ap.add_argument("--pairs", type=int, default=40, help="clean pairs per shape, input type and bias")
    ap.add_argument("--offset-pairs", type=int, default=4, help="clean pairs per shape and kind of offset")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    shapes = [tuple(map(int, s.split(","))) for s in a.shapes] if a.shapes else SHAPES
    if a.final_test and (a.shapes or a.pairs != 40 or a.offset_pairs != 4 or a.rows != 256):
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
            for gi, (gn, (xs, sizes)) in enumerate(GROUPS.items()):
                top, fa, kinds = 0.0, 0, [(xn, on, f) for xn in xs for on in OFFSETS for f in sizes]
                for ki, (xn, on, f) in enumerate(kinds):
                    s = []
                    for i in range(a.offset_pairs):
                        seed = (FINAL_SEED if a.final_test else DEV_SEED) + 2_000_000 * (gi + 1) + 10_000 * ki + 200 * si + i
                        g = torch.Generator(dev).manual_seed(seed)
                        with torch.device(dev):
                            x = xs[xn]((a.rows, k), g).to(dt)
                            w = (torch.randn((n, k), generator=g) + OFFSETS[on]((n, k), g, f)).to(dt)
                        s.append(score(x, w, None, ta.GPU_CONFIGS[(ki + i) % len(ta.GPU_CONFIGS)]))
                    res.append({"K": k, "N": n, "group": gn, "x": xn, "offset": on, "size": f, "pairs": len(s),
                                "largest": max(s), "false_alarms": sum(not v <= 1 for v in s)})
                    top, fa = max(top, *s), fa + res[-1]["false_alarms"]
                cells.append(f"{gn} {top:.2f} {fa}/{a.offset_pairs * len(kinds)}")
            print(f"  K={k:<5} N={n:<5} " + " | ".join(cells), flush=True)
    print(f"false alarms {sum(r['false_alarms'] for r in res)} of {sum(r['pairs'] for r in res)}, "
          f"largest {max(r['largest'] for r in res):.2f}, {time.time() - t0:.0f} s")
    if a.out:
        with open(a.out + ".json", "w") as fh:
            json.dump({"dtype": a.dtype, "final": a.final_test, "results": res}, fh, indent=1)


if __name__ == "__main__":
    main()
