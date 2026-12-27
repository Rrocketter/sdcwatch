"""Check an NVIDIA GPU model that sdcwatch has not been tested on.

It does two things with clean multiplies only (no faults are injected):
1. It checks how the GPU rounds in bf16 and fp16. The real kernel is compared bit for bit with a model.
2. It checks that the new limit of the full-row check raises no false alarm. It also prints the
   fp32 error in the units of the old limit, for information only.

It saves one JSON file and sends nothing over a network. The first run compiles the kernels.

  python scripts/check_new_gpu.py
  python scripts/check_new_gpu.py --device 1 --out my_gpu.json

Exit code: 0 pass, 1 a difference, 2 no usable CUDA GPU with Triton, or the run did not finish.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sdcwatch
from sdcwatch import triton_abft as ta
from sdcwatch.backends.triton_gpu import check_config

CHECKED = {"bf16": torch.bfloat16, "fp16": torch.float16}
ROWS, PAIRS, SEED = 256, 4, 700_000_000
# (K, N): K is the summed dimension, N the number of outputs
SHAPES = [(1024, 1024), (2048, 2048), (4096, 4096), (4096, 64), (1024, 8), (64, 4096), (8, 4096)]


# --- copied from benchmarks/compare_vabft.py ---
FULL_MARGINS = (1.5, 3.0)  # (Ma, Mb) of the full-row rule
FULL_SHARE = 0.1  # the share of c^2 in the random term of the full-row rule


def _trunc(shape, g):
    return torch.nn.init.trunc_normal_(torch.empty(shape), 0, 1, -1, 1, generator=g)


def _heavy(shape, g):  # Student t, 3 degrees of freedom: a few large outliers per row
    z = torch.randn(shape, generator=g)
    chi = sum(torch.randn(shape, generator=g) ** 2 for _ in range(3))
    return z / (chi / 3).sqrt()


DISTS = {
    "N(1e-6,1)": lambda s, g: torch.randn(s, generator=g) + 1e-6,
    "N(1,1)": lambda s, g: torch.randn(s, generator=g) + 1,
    "U(-1,1)": lambda s, g: torch.rand(s, generator=g) * 2 - 1,
    "truncated N(0,1)": _trunc,
    "|N(0,1)|": lambda s, g: torch.randn(s, generator=g).abs(),
    "heavy tail (t3)": _heavy,
}


def full_row_coefficients(dt, k):
    """(a, b) without the margins, for bf16 and fp16."""
    if dt == torch.bfloat16:
        return 2e-7 + 1.4e-5 * (k / 2048) ** 1.3, 6e-7 + 9.5e-6 * (k / 2048) ** 1.1
    return 2e-7 + 1.27e-8 * k, 8e-7 + 6.6e-9 * k


# --- copied from benchmarks/check_shapes.py, without the bias term (no run here has a bias) ---
def score(x, w, config):
    """Largest |difference| / limit over the rows of one clean multiply."""
    k, dt = x.shape[1], x.dtype
    c, cabs = ta.column_sums(w)
    _, part, exp, _, _ = ta.abft_linear(x, w, None, c, cabs, config=config)
    e = exp.sum(1)
    q = (x.float() ** 2 @ ((w.float() ** 2).sum(0) + FULL_SHARE * w.float().sum(0) ** 2)).sqrt()
    (ca, cb), (ma, mb) = full_row_coefficients(dt, k), FULL_MARGINS
    lim = ma * ca * e.abs() + mb * cb * q + 1e-30
    r = (part.sum(1) - e).abs() / lim
    return float(torch.where(torch.isfinite(r), r, torch.full_like(r, float("inf"))).max())


def old_units(x, w, config):
    """Largest clean |difference| over the rows, in the units of the old limit (ta.acc_ratio)."""
    c, cabs = ta.column_sums(w)
    _, part, exp, bound, _ = ta.abft_linear(x, w, None, c, cabs, config=config)
    return float(ta.acc_ratio(part, exp, bound, 0.0, 0.0, x.shape[1], w.shape[0]).max())


# --- copied from benchmarks/probe_rounding.py ---
def accumulators(x, w):
    """The kernel's fp32 accumulators, one per output. Each output gets a column tile of its own,
    so the tile sum is the accumulator itself."""
    config = check_config()
    tile = config.block_n
    wide = torch.zeros(w.shape[0] * tile, w.shape[1], dtype=w.dtype, device=w.device)
    wide[::tile] = w
    c, cabs = ta.column_sums(wide)
    return ta.abft_linear(x, wide, None, c, cabs, config=config)[1]


def _exponent(v):
    return torch.where(v == 0, -999, torch.frexp(v)[1])


def _cut(v, e, bits):
    s = torch.ldexp(torch.ones_like(v), e.clamp_min(-400) - bits)
    return torch.trunc(v / s) * s


def emulate(x, w):
    """The rounding model in fp64: 8 products and the accumulator are lined up at the largest
    exponent, every term is cut toward zero after 26 bits, and the sum is cut toward zero to fp32."""
    x, w = x.double(), w.double()
    acc = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float64, device=x.device)
    for k in range(0, x.shape[1], 8):
        a, b = x[:, None, k:k + 8], w[None, :, k:k + 8]
        p = a * b
        e = torch.where(p == 0, -999, _exponent(a) + _exponent(b)).amax(-1)  # products are not normalised
        e = torch.maximum(e, _exponent(acc) + 1)
        t = _cut(p, e[..., None], 26).sum(-1) + _cut(acc, e, 26)
        acc = _cut(t, _exponent(t), 24)
    return acc


# --- inputs ---
def cases():
    """(input type, make x, make w). Each make function takes (shape, generator)."""
    def shifted(f):  # normal weights with one offset for all of them
        return lambda s, g: torch.randn(s, generator=g) + f

    def per_output(f):  # from benchmarks/check_shapes.py: one offset per output, +f or -f
        return lambda s, g: torch.randn(s, generator=g) + f * (torch.randint(0, 2, (s[0], 1), generator=g) * 2 - 1)

    out = [(name, fn, fn) for name, fn in DISTS.items()]
    out += [(f"offset in w only, {f} for all weights", DISTS["N(1e-6,1)"], shifted(f)) for f in (0.5, 2.0, 10.0)]
    for name, fx in (("normal + 1", DISTS["N(1,1)"]), ("|normal|", DISTS["|N(0,1)|"]),
                     ("ReLU", lambda s, g: torch.randn(s, generator=g).relu())):
        out.append((f"offset in x and w, x {name}, w +-0.14 per output", fx, per_output(0.14)))
    return out


def pair(fx, fw, k, n, dt, seed, dev):
    """x [ROWS, k] and w [n, k], drawn on the device (as in benchmarks/record_runs.py)."""
    g = torch.Generator(dev).manual_seed(seed)
    with torch.device(dev):
        return fx((ROWS, k), g).to(dt), fw((n, k), g).to(dt)


# --- the checks ---
def usable_configs(dt, dev):
    """A few of the tile configurations that sdcwatch can pick, and the ones that did not run."""
    g = ta.GPU_CONFIGS
    good, skipped = [check_config()], []
    x, w = pair(DISTS["N(1e-6,1)"], DISTS["N(1e-6,1)"], 64, 64, dt, SEED, dev)
    score(x, w, good[0])  # must work: an error here ends the run
    for config in (g[0], g[1], g[9]):
        try:
            score(x, w, config)
            good.append(config)
        except Exception as e:  # does not fit this GPU. Keep the type only: messages can hold paths.
            skipped.append({"config": name_of(config), "error": type(e).__name__})
    return good, skipped


def name_of(config):
    return f"{config.block_m}x{config.block_n}x{config.block_k}"


def check_rounding(dt, dev):
    out = []
    for dist in ("N(1e-6,1)", "N(1,1)", "U(-1,1)", "heavy tail (t3)"):
        for k in (8, 64, 512, 2048):
            g = torch.Generator().manual_seed(51_000_000 + k)
            x, w = (DISTS[dist]((64, k), g).to(dt).to(dev) for _ in range(2))
            real = accumulators(x, w).double()
            sim = emulate(x, w)
            if real.shape != sim.shape:
                raise RuntimeError("unexpected accumulator shape")
            out.append({"dist": dist, "K": k, "equal": int((sim == real).sum()), "total": real.numel()})
    return out


def number(v):
    return v if math.isfinite(v) else "inf"  # JSON has no infinity


def run(dev):
    rounding, scores, fp32, configs = {}, [], [], {}
    for name, dt in CHECKED.items():
        configs[name] = usable_configs(dt, dev)

    print("\n1. Rounding model: share of kernel accumulators that are bit-equal to the model")
    for name, dt in CHECKED.items():
        rounding[name] = check_rounding(dt, dev)
        equal, total = (sum(r[q] for r in rounding[name]) for q in ("equal", "total"))
        # cut, not rounded, so one mismatch never shows as 100%
        print(f"  {name}: {math.floor(1e5 * equal / total) / 1e3:.3f}% bit-equal ({equal} of {total})", flush=True)

    print("\n2. New limit: largest clean error / limit. Over 1 is a false alarm.")
    for name, dt in CHECKED.items():
        good, skipped = configs[name]
        for s in skipped:
            print(f"  {name}: tile configuration {s['config']} did not run here ({s['error']})")
        for si, (k, n) in enumerate(SHAPES):
            top = 0.0
            for ci, (kind, fx, fw) in enumerate(cases()):
                values = []
                for i in range(PAIRS):
                    x, w = pair(fx, fw, k, n, dt, SEED + 10_000 * ci + 100 * si + i, dev)
                    values.append((score(x, w, good[i % len(good)]), name_of(good[i % len(good)])))
                bad = [v for v in values if not v[0] <= 1]
                largest, config = max(values)
                scores.append({"dtype": name, "K": k, "N": n, "input": kind, "pairs": PAIRS,
                               "largest": number(largest), "config": config, "false_alarms": len(bad)})
                top = max(top, largest)
            print(f"  {name} K={k:<5} N={n:<5} largest {top:.3f}", flush=True)
        overall = max(float(s["largest"]) for s in scores if s["dtype"] == name)
        print(f"  {name} largest of all: {overall:.3f}", flush=True)

    print("\n3. fp32, for information only: largest clean error in the units of the OLD limit.")
    print("   The new limit does not cover fp32. These numbers do not change the result.")
    config = check_config()
    for si, (k, n) in enumerate(SHAPES):
        top = 0.0
        for ci, (kind, fx, fw) in enumerate(cases()):
            values = []
            for i in range(PAIRS):
                x, w = pair(fx, fw, k, n, torch.float32, SEED + 10_000 * ci + 100 * si + i, dev)
                values.append(old_units(x, w, config))
            largest = max(values)
            fp32.append({"K": k, "N": n, "input": kind, "pairs": PAIRS, "largest_old_units": number(largest)})
            top = max(top, largest)
        print(f"  fp32 K={k:<5} N={n:<5} largest {top:.3f} (old limit units)", flush=True)

    return {"rounding": rounding, "scores": scores, "fp32_old_limit_units": fp32,
            "configs": {name: {"used": [name_of(c) for c in good], "skipped": skipped}
                        for name, (good, skipped) in configs.items()}}


def differences(rep):
    out = []
    for name, rows in rep["rounding"].items():
        wrong = [r for r in rows if r["equal"] != r["total"]]
        if wrong:
            n = sum(r["total"] - r["equal"] for r in wrong)
            out.append(f"rounding, {name}: {n} accumulators differ from the model, in {len(wrong)} of {len(rows)} tests")
    for name in CHECKED:
        over = [s for s in rep["scores"] if s["dtype"] == name and s["false_alarms"]]
        if over:
            first = over[0]
            out.append(f"limit, {name}: false alarms in {len(over)} cases. First: K={first['K']} N={first['N']}, "
                       f"{first['input']}, error / limit {first['largest']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0, help="GPU number (default 0)")
    ap.add_argument("--out", default="sdcwatch_gpu_check.json", help="where to save the result")
    a = ap.parse_args()

    if not (ta.HAVE_TRITON and not ta.INTERPRET and not ta.is_rocm() and torch.cuda.is_available()
            and 0 <= a.device < torch.cuda.device_count()):
        print("No usable CUDA GPU with Triton. This check needs an NVIDIA GPU, PyTorch with CUDA and Triton,")
        print("a valid --device number, and TRITON_INTERPRET not set.")
        return 2

    t0 = time.time()
    try:
        dev = torch.device("cuda", a.device)
        torch.cuda.set_device(dev)  # Triton compiles and launches on the current device
        torch.backends.cuda.matmul.allow_tf32 = False
        gpu = torch.cuda.get_device_name(dev)
        print(f"{gpu}, torch {torch.__version__}, triton {ta.triton.__version__}, sdcwatch {sdcwatch.__version__}")
        print("Compiling kernels as needed. This can take a few minutes.", flush=True)
        with torch.no_grad():
            result = run(dev)
        rep = {"gpu": gpu,
               "driver": None,  # torch has no call for the driver version
               "torch": torch.__version__, "triton": ta.triton.__version__, "cuda": torch.version.cuda,
               "sdcwatch": sdcwatch.__version__, "seconds": round(time.time() - t0, 1)}
        rep.update(result)
        diff = differences(rep)
        rep["pass"] = not diff
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1, allow_nan=False)
            f.write("\n")
    except Exception as e:  # exit code 1 means a difference only, so an error must not end with 1
        print(f"\nThe check did not finish: {type(e).__name__}: {e}")
        return 2

    print(f"\nResult after {rep['seconds']:.0f} s:")
    if diff:
        print("DIFFERENCE")
        for line in diff:
            print(f"  {line}")
    else:
        print("PASS. The rounding model is bit-equal, and no bf16 or fp16 run is over the limit.")
    print(f"Nothing was sent. The result is in {a.out}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
