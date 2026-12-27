"""Record clean and fault runs on development seeds, so limits can be compared without the GPU.

Saves, for every row (and every block of 256 columns), the checksum difference and the terms the
limits are built from. It uses seeds from 60,000,000 on. The final seeds are never used here.

  python benchmarks/record_runs.py --dtype bf16 --dist "N(1,1)" --clean 256 --out results/dev/bf16_1.pt
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv

EXTRA = {"emax": lambda s, g: (torch.randn(s, generator=g) + 1).abs(),  # V-ABFT calibration inputs
         "U(0,1)": lambda s, g: torch.rand(s, generator=g)}
NAMES = list(cv.DISTS) + list(EXTRA)
CALIBRATION, CHECK = 60_000_000, 70_000_000


def pair(name, m, k, n, dt, seed, dev):
    g = torch.Generator(dev).manual_seed(seed)
    fn = EXTRA.get(name) or cv.DISTS[name]
    with torch.device(dev):
        return fn((m, k), g).to(dt), fn((n, k), g).to(dt)


def clean_record(c):
    ratio, e, eb = c.diffs(c.part)
    tf, tb = c.bounds()
    t = {f"{f} {i}": v for f, pair_ in c.terms().items() for i, v in enumerate(pair_)}
    return dict(t, ratio=ratio, e=e, eb=eb, tf=tf, tb=tb, exp=c.exp.abs(), expb=c.exp_b.abs())


def fault_records(c, rec, n, rng, index):
    """Faults that change the stored output: the hit row's differences, next to that row's terms."""
    out = []
    for _ in range(n):
        row, col, bit = rng.randrange(c.m), rng.randrange(c.n), rng.randrange(32)
        part, visible = c.fault(row, col, bit, rng.random())
        if visible:
            ratio, e, eb = c.diffs(part, row)
            v = {q: t[row] for q, t in rec.items() if q[0] in "BCt"}
            out.append(dict(v, ratio=ratio, e=e, eb=eb, bit=torch.tensor(bit), pair=torch.tensor(index)))
    return out


def stack(rows):
    return {q: torch.stack([r[q].cpu() for r in rows]) for q in rows[0]} if rows else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), required=True)
    ap.add_argument("--dist", choices=NAMES, required=True)
    ap.add_argument("--shape", type=int, nargs=3, default=[2048, 2048, 2048], metavar=("M", "K", "N"))
    ap.add_argument("--calibration", type=int, default=0, help="calibration pairs")
    ap.add_argument("--clean", type=int, default=0, help="check pairs")
    ap.add_argument("--faults", type=int, default=0, help="faults, spread over the first 16 check pairs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt, di, t0 = torch.device("cuda"), cv.DTYPES[a.dtype], NAMES.index(a.dist), time.time()
    rng, res = random.Random(60_000 + di), {"args": vars(a)}
    with torch.no_grad():
        for key, base, n in (("calibration", CALIBRATION, a.calibration), ("clean", CHECK, a.clean)):
            recs, faults = [], []
            for i in range(n):
                c = cv.Case(*pair(a.dist, *a.shape, dt, base + 100_000 * di + i, dev), "triton")
                rec = clean_record(c)
                if key == "clean" and i < 16 and a.faults:
                    faults += fault_records(c, rec, a.faults // 16, rng, i)
                recs.append({q: v.cpu() for q, v in rec.items()})
            res[key] = stack(recs)
            if faults:
                res["faults"] = stack(faults)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(res, a.out)
    print(f"{a.dtype} {a.dist} {a.shape}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
