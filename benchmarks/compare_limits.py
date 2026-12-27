"""Compare candidate limits on the recorded development runs (see record_runs.py). Runs on the CPU.

For each candidate: the coefficients from the calibration pairs, the margin that would give no false
alarm on the clean check pairs, and the share of visible faults caught at a set of margins.

  python benchmarks/compare_limits.py --dtype bf16 --dir results/dev
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from record_runs import NAMES

POSITIVE, ZERO = ["|N(0,1)|"], ["N(1e-6,1)"]  # default calibration inputs


KINDS = ["A full", "A 256", "B full", "B 256", "C full", "C 256"]


def parts(r, kind):
    """(difference, drift term, random term). A is B with one coefficient."""
    f = kind.replace("A", "B")
    return r["e" if kind.endswith("full") else "eb"].double(), r[f + " 0"].double(), r[f + " 1"].double()


def score(r, kind, coef):
    e, d, q = parts(r, kind)
    s = e / (coef[0] * d + coef[1] * q + 1e-30)
    return torch.where(torch.isfinite(e), s, math.inf)


def coefficients(rec, kind, pos, zero):
    cal = {n: rec[n]["calibration"] for n in pos + zero}
    if kind.startswith("A"):
        c = max(float(score(r, kind, (1.0, 1.0)).max()) for r in cal.values())
        return c, c

    def largest(n, i):
        p = parts(cal[n], kind)
        return float((p[0] / p[i]).max())
    return max(largest(n, 1) for n in pos), max(largest(n, 2) for n in zero)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), required=True)
    ap.add_argument("--dir", default="results/dev")
    ap.add_argument("--positive", nargs="+", default=POSITIVE)
    ap.add_argument("--zero", nargs="+", default=ZERO)
    ap.add_argument("--margins", type=float, nargs="+", default=[1.5, 2, 3])
    ap.add_argument("--split", nargs="+", default=["1.25:3", "1.5:3", "1.5:4", "2:4", "2.5:4"],
                    help="separate margins DRIFT:RANDOM for B and C")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    a = ap.parse_args()
    rec = {n: torch.load(f"{a.dir}/{a.dtype}_{i}.pt") for i, n in enumerate(NAMES)
           if os.path.exists(f"{a.dir}/{a.dtype}_{i}.pt")}
    dists = [d for d in cv.DISTS if d in rec]
    print(f"{a.dtype}: calibrated on {a.positive} and {a.zero}")
    print(f"{'':34}" + "".join(f"{d[:16]:>20}" for d in dists))

    def line(name, f):
        print(f"{name:<34}" + "".join(f"{f(d):>20}" for d in dists), flush=True)

    def shares(caught, false):
        return f"{100 * caught.double().mean():.1f}% {int(false.sum())}/{len(false)}"

    def current(d):
        c, f = rec[d]["clean"], rec[d]["faults"]
        worst = c["ratio"].amax(1).view(-1, cv.GROUP).amax(1)
        lim = torch.tensor([cv.limit(cv.CALIBRATION_MARGIN, float(w)) for w in worst])
        return shares(~(f["ratio"] <= lim[f["pair"] // cv.GROUP]),
                      ~(c["ratio"].amax(1) <= lim.repeat_interleave(cv.GROUP)))

    em = rec["emax"]["calibration"]
    e_full = cv.SAFETY * float((em["e"] / em["exp"]).max())
    e_block = cv.SAFETY * float((em["eb"] / em["expb"]).max())
    line("sdcwatch, same input", current)
    line("V-ABFT, full row", lambda d: shares(~(rec[d]["faults"]["e"] <= e_full * rec[d]["faults"]["tf"]),
                                            (rec[d]["clean"]["e"] > e_full * rec[d]["clean"]["tf"]).any(1)))
    line("V-ABFT, 256 columns", lambda d: shares(~(rec[d]["faults"]["eb"] <= e_block * rec[d]["faults"]["tb"]).all(1),
                                               (rec[d]["clean"]["eb"] > e_block * rec[d]["clean"]["tb"]).flatten(1).any(1)))
    for kind in a.kinds:
        coef = coefficients(rec, kind, a.positive, a.zero)
        clean = {d: score(rec[d]["clean"], kind, coef).view(len(rec[d]["clean"]["ratio"]), -1).amax(1) for d in dists}
        fault = {}
        for d in dists:
            s = score(rec[d]["faults"], kind, coef)
            fault[d] = s.reshape(len(rec[d]["faults"]["ratio"]), -1).amax(1)
        print(f"{kind}: drift {coef[0]:.3g}, random {coef[1]:.3g}")
        line("  largest clean / calibration", lambda d: f"{float(clean[d].max()):.2f}")  # noqa: B023
        for m in a.margins:
            line(f"  frozen, margin {m:g}", lambda d: shares(~(fault[d] <= m), ~(clean[d] <= m)))  # noqa: B023
        for m in (2, 3):  # the same split between the terms, scaled to the 4 clean pairs it then judges
            def same(d):
                lim = m * clean[d].view(-1, cv.GROUP).amax(1)  # noqa: B023
                return shares(~(fault[d] <= lim[rec[d]["faults"]["pair"] // cv.GROUP]),  # noqa: B023
                              ~(clean[d] <= lim.repeat_interleave(cv.GROUP)))  # noqa: B023
            line(f"  same input, margin {m}", same)
        for sp in () if kind.startswith("A") else a.split:
            ma, mb = map(float, sp.split(":"))
            both = (ma * coef[0], mb * coef[1])
            cl = {d: score(rec[d]["clean"], kind, both).flatten(1).amax(1) for d in dists}
            fl = {d: score(rec[d]["faults"], kind, both).reshape(len(fault[d]), -1).amax(1) for d in dists}
            line(f"  frozen, drift x{ma:g} random x{mb:g}",
                 lambda d: shares(~(fl[d] <= 1), ~(cl[d] <= 1)) + f" {float(cl[d].max()):.2f}")  # noqa: B023


if __name__ == "__main__":
    main()
