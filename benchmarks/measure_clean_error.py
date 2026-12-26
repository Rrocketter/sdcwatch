"""Signed clean error of the row checksum, and how it grows with K and N.

For y = x w^T with x [M, K] and w [N, K], this compares three values for every row:
  got       row sum of the fp32 accumulator, as the kernel adds it up
  expected  x . c in fp32, the value the check compares with
  exact     the same row sum in fp64, from the exact input values
No fault is injected. Only development seeds are used (50,000,000 and up), never the final ones.

  python benchmarks/measure_clean_error.py --dtype bf16 --out results/clean_error_bf16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv

SEED = 50_000_000


def make_rect(dist, m, k, n, dt, seed, dev):
    """x [m, k] and w [n, k], drawn on the GPU, so not the same values as make_pair."""
    g = torch.Generator(dev).manual_seed(seed)
    with torch.device(dev):
        return cv.DISTS[dist]((m, k), g).to(dt), cv.DISTS[dist]((n, k), g).to(dt)


def measure(x, w):
    """Per row: signed errors in fp64, and the sizes they may scale with."""
    c = cv.Case(x, w, "triton")
    exact = x.double() @ w.double().sum(0)
    got, exp = c.part.sum(1).double(), c.exp.double()
    return {"err": got - exp, "got_err": got - exact, "exp_err": exp - exact,
            "exact": exact.abs(), "absprod": x.double().abs() @ w.double().abs().sum(0),
            "absout": c.y.double().abs().sum(1)}


def slope(rows, key, dim):
    """Least squares growth exponents of |value| in K and N (log-log fit over all shapes)."""
    a = torch.tensor([[1.0, math.log(r["K"]), math.log(r["N"])] for r in rows], dtype=torch.float64)
    b = torch.tensor([[math.log(abs(r[key]) + 1e-300)] for r in rows], dtype=torch.float64)
    return float(torch.linalg.lstsq(a, b).solution[dim, 0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), default="bf16")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096], help="all pairs of K and N")
    ap.add_argument("--rows", type=int, default=1024, help="M; the error of a row does not depend on it")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev, rep = torch.device("cuda"), {"dtype": a.dtype, "rows": a.rows, "pairs": a.pairs, "dists": {}}
    with torch.no_grad():
        for di, dist in enumerate(cv.DISTS):
            rows = []
            for si, (k, n) in enumerate((k, n) for k in a.sizes for n in a.sizes):
                ms = [measure(*make_rect(dist, a.rows, k, n, cv.DTYPES[a.dtype],
                                         SEED + 100_000 * di + 1000 * si + i, dev)) for i in range(a.pairs)]
                v = {q: torch.cat([m[q] for m in ms]) for q in ms[0]}
                r = {"K": k, "N": n, "below": float((v["err"] < 0).double().mean())}
                for q in ("err", "got_err", "exp_err"):
                    r[q + "_mean"], r[q + "_std"] = float(v[q].mean()), float(v[q].std())
                    r[q + "_max"] = float(v[q].abs().max())
                for q in ("exact", "absprod", "absout"):
                    r[q] = float(v[q].mean())
                rows.append(r)
            g = {f"{q}_{s}": slope(rows, f"err_{s}", d) for s in ("mean", "std") for d, q in ((1, "K"), (2, "N"))}
            rep["dists"][dist] = {"shapes": rows, "growth": g}
            print(f"{a.dtype} {dist}: std grows as K^{g['K_std']:.2f} N^{g['N_std']:.2f}, "
                  f"mean as K^{g['K_mean']:.2f} N^{g['N_mean']:.2f}")
            for r in rows:
                print(f"  K={r['K']:<5}N={r['N']:<5} mean {r['err_mean']:+.3e} std {r['err_std']:.3e} "
                      f"max {r['err_max']:.3e} below {r['below']:.0%} | accumulator {r['got_err_mean']:+.2e} "
                      f"expected {r['exp_err_mean']:+.2e} | mean/sum|x||w| {r['err_mean'] / r['absprod']:+.2e} "
                      f"mean/sum|y| {r['err_mean'] / r['absout']:+.2e} per K {r['err_mean'] / r['absout'] / r['K']:+.2e}",
                      flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out + ".json", "w") as f:
            json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
