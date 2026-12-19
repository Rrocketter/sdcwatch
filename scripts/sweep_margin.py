"""Measure the false-alarm headroom and detection rate of the calibrated limit, per margin.

The health check sets each limit to MARGIN x the clean checksum noise measured in the
warm-up (default 8, at most 8). This script shows what that margin buys on your GPU:

1. Repeat drift. A healthy GPU should give the exact same ratio for the same inputs on
   every run. Any drift is the only thing the margin has to cover inside one check.
2. Cross-input headroom. Calibrate on one set of random inputs, then check fresh
   inputs against that limit. This is harsher than the real check (which checks the
   inputs it calibrated on), so it is a safe upper bound on false alarms.
3. Detection. Flip one random bit in a random output of fresh inputs and see how
   often the checksum goes over the limit at each margin.

Usage (one GPU is enough):
    python scripts/sweep_margin.py --dtype bf16 --size 2048 --pairs 256 --flips 2000
    python scripts/sweep_margin.py --backend torch --device cpu --size 256 --pairs 32 --flips 200
"""
from __future__ import annotations

import argparse
import json
import random

import torch

from sdcwatch.backends import InjectedFault, get_backend
from sdcwatch.healthcheck import DTYPES, MAX_THRESHOLD, MIN_THRESHOLD

MARGINS = (2, 4, 8, 16, 32, 64)


def gaussian_pair(size: int, dt: torch.dtype, seed: int):
    g = torch.Generator().manual_seed(10_000 + seed)
    x = torch.randn(size, size, generator=g)
    w = torch.randn(size, size, generator=g) / size ** 0.5
    return x.to(dt), w.to(dt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default=None, help="device type, e.g. cuda or cpu")
    ap.add_argument("--index", type=int, default=0, help="which device of that type")
    ap.add_argument("--dtype", default="bf16", choices=sorted(DTYPES))
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--calib-pairs", type=int, default=4, help="input pairs used to calibrate (the check uses 4)")
    ap.add_argument("--pairs", type=int, default=256, help="fresh clean pairs for the false-alarm test")
    ap.add_argument("--flips", type=int, default=2000, help="single-bit flips for the detection test")
    ap.add_argument("--json", help="also write the results here")
    a = ap.parse_args()

    be = get_backend(a.backend, a.device)
    dev = [d for d in be.devices() if d.index == a.index][0]
    dt = DTYPES[a.dtype]

    def run(x, w, fault=None):
        xd, wd = x.to(dev.torch_device), w.to(dev.torch_device)
        _, r = be.checked_matmul(xd, wd, be.prepare(wd), fault)
        return r

    calib = [gaussian_pair(a.size, dt, s) for s in range(a.calib_pairs)]
    noise = max(run(x, w) for x, w in calib)
    drift = max(abs(run(x, w) - run(x, w)) for x, w in calib)

    clean = [run(*gaussian_pair(a.size, dt, 1000 + s)) for s in range(a.pairs)]

    rng = random.Random(0)
    flips = []
    nbits = 32 if be.name == "triton" or dt == torch.float32 else 16
    for s in range(a.flips):
        x, w = gaussian_pair(a.size, dt, 5000 + s % 64)
        f = InjectedFault(rng.randrange(a.size), rng.randrange(a.size), rng.randrange(nbits))
        flips.append(run(x, w, f))

    rows = []
    for m in MARGINS:
        lim = min(MAX_THRESHOLD, max(MIN_THRESHOLD, m * noise))
        fa = sum(1 for r in clean if not r <= lim)
        caught = sum(1 for r in flips if not r <= lim)
        rows.append({"margin": m, "limit": lim, "false_alarms": fa, "clean_pairs": len(clean),
                     "caught": caught, "flips": len(flips)})

    print(f"{dev.name}, backend {be.name}, {a.dtype}, size {a.size}")
    print(f"calibrated noise {noise:.4g} on {a.calib_pairs} pairs, repeat drift {drift:.3g} "
          f"(0 means a healthy GPU repeats its ratio exactly)")
    print(f"worst clean ratio on {len(clean)} fresh pairs: {max(clean):.4g} = {max(clean) / noise:.2f}x the noise")
    print()
    print(f"{'Margin':>6} {'Limit':>10} {'False alarms':>14} {'Flips caught':>14}")
    for r in rows:
        print(f"{r['margin']:>5}x {r['limit']:>10.4g} {r['false_alarms']:>6}/{r['clean_pairs']:<7} "
              f"{100 * r['caught'] / r['flips']:>7.1f}%  ")
    print()
    print("Most single flips land in low mantissa bits and change the output by less than rounding,")
    print("so no checksum can see them. Compare margins with each other, not with 100%.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"device": dev.name, "backend": be.name, "dtype": a.dtype, "size": a.size,
                       "noise": noise, "drift": drift, "max_clean": max(clean), "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
