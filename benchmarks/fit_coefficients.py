"""How do the two coefficients of the full-row limit depend on K and N? Development seeds only.

  a = largest |E| / |x . c| on |N(0,1)| inputs,  b = largest |E| / sqrt(x^2 . c2) on N(1e-6,1) inputs
E is the accumulator row sum minus x . c. "tf32" is fp32 input multiplied in TF32 on tensor cores.

  python benchmarks/fit_coefficients.py --dtype bf16
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from record_runs import pair
from sdcwatch import triton_abft as ta

SEED = 57_000_000


def ratios(x, w, tf32=False, config=None):
    """(largest |E| / |x . c|, largest |E| / sqrt(x^2 . c2)) over the rows of one clean multiply."""
    c, cabs = ta.column_sums(w, tf32=tf32)
    _, part, exp, _, _ = ta.abft_linear(x, w, None, c, cabs, tf32=tf32, config=config or cv.check_config())
    e = exp.sum(1)
    err = (part.sum(1) - e).abs()
    q = (x.float() ** 2 @ (w.float() ** 2).sum(0)).sqrt()
    return float((err / e.abs()).max()), float((err / q).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=[*sorted(cv.DTYPES), "tf32"], required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 512, 2048, 4096])
    ap.add_argument("--pairs", type=int, default=6)
    a = ap.parse_args()
    dev, tf32 = torch.device("cuda"), a.dtype == "tf32"
    dt = torch.float32 if tf32 else cv.DTYPES[a.dtype]
    print(f"{a.dtype}: a and b for N = {a.ns}")
    with torch.no_grad():
        for k in a.ks:
            cells = []
            for n in a.ns:
                ab = [max(ratios(*pair(d, 1024, k, n, dt, SEED + 100 * k + n + s, dev), tf32=tf32)[i]
                          for s in range(a.pairs)) for i, d in enumerate(("|N(0,1)|", "N(1e-6,1)"))]
                cells.append(f"{ab[0]:.2e} {ab[1]:.2e}")
            print(f"  K={k:<5}" + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
