"""Clean runs on awkward inputs that no limit was calibrated on: how close do the new limits come?

Prints the largest clean difference over the limit, margins included. Over 1 is a false alarm.
Coefficients come from calibration pairs of the same shape. Development seeds only (55,000,000 on).

  python benchmarks/stress_limits.py --dtype bf16
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from record_runs import pair


def outliers(s):
    v = torch.randn(s)
    v[:, :4] *= 300  # the same few columns are large in x and in w, as in language models
    return v


INPUTS = {
    "|N(1,1)|": lambda s: (torch.randn(s) + 1).abs(), "U(0,1)": torch.rand,
    "N(1,0.1)": lambda s: torch.randn(s) * 0.1 + 1, "N(0.3,1)": lambda s: torch.randn(s) + 0.3,
    "exponential": lambda s: -torch.log1p(-torch.rand(s)), "relu(N(0,1))": lambda s: torch.randn(s).relu(),
    "log-normal": lambda s: torch.randn(s).exp(), "log-normal, sigma 2": lambda s: (2 * torch.randn(s)).exp(),
    "Cauchy": lambda s: torch.randn(s) / torch.randn(s).abs().clamp_min(1e-2),
    "5% dense": lambda s: torch.rand(s) * (torch.rand(s) < 0.05), "shared outlier columns": outliers,
    "constant 1.3": lambda s: torch.full(s, 1.3), "constant 0.9": lambda s: torch.full(s, 0.9),
    "constant x, normal w": None,
    "constant rows": lambda s: torch.randn(s[0], 1).expand(s).contiguous(),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), required=True)
    ap.add_argument("--pairs", type=int, default=6)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), cv.DTYPES[a.dtype]
    shapes = ((2048, 2048), (4096, 1024), (1024, 4096))
    print(f"{a.dtype}, margins {cv.NEW_MARGINS}\n{'K, N':<24}" + " | ".join(f"{f'{k}, {n}':^31}" for k, n in shapes))
    print(" " * 24 + " | ".join(" ".join(f"{f:>7}" for f in cv.FORMS) for _ in shapes))
    with torch.no_grad(), torch.device(dev):
        coef = {}
        for k, n in shapes:
            cal = [[cv.Case(*pair(d, 1024, k, n, dt, 56_000_000 + i, dev), "triton") for i in range(16)]
                   for d in ("|N(0,1)|", "N(1e-6,1)")]
            coef[k, n] = cv.coefficients(*cal)
        for j, (name, f) in enumerate(INPUTS.items()):
            cells = []
            for k, n in shapes:
                worst = dict.fromkeys(cv.FORMS, 0.0)
                for i in range(a.pairs):
                    torch.cuda.manual_seed(55_000_000 + 1000 * j + i)
                    fx, fw = (f, f) if f else (INPUTS["constant rows"], torch.randn)
                    c = cv.Case(fx((1024, k)).to(dt), fw((n, k)).to(dt), "triton")
                    _, e, eb = c.diffs(c.part)
                    for q, s in cv.new_scores(e, eb, c.terms(), coef[k, n]).items():
                        worst[q] = max(worst[q], float(s.max()))
                cells.append(" ".join(f"{v:7.2f}" for v in worst.values()))
            print(f"{name:<24}" + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
