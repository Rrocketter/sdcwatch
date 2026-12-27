"""Look for clean inputs that give false alarms with the full-row limit (bf16 and fp16).

  limit = 1.5 a |x . c| + 3 b sqrt(x^2 . (c2 + g c^2))      c = column sums of w, c2 = column sums of w^2

Each score is the largest |difference| / limit over the rows of one clean multiply, so over 1 is a
false alarm. Every multiply is scored with g = 0.03, 0.1 and 0.3. sdcwatch uses 0.1.

  python benchmarks/break_limit.py --dtype bf16 --part offsets
  python benchmarks/break_limit.py --dtype bf16 --part model --model PATH --text DIR   # needs transformers, pyarrow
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
from sdcwatch import triton_abft as ta

G = (0.03, 0.1, 0.3)
SEED = 64_000_000
BIG = [(1024, 1024), (4096, 4096), (4096, 64), (1024, 32768), (16384, 1024), (64, 4096)]
SMALL = [(k, n) for k in (1, 2, 4, 8, 16) for n in (1, 64, 4096, 32768)] + [(k, 1) for k in (64, 1024, 16384, 65536)]


def rn(s, g):
    return torch.randn(s, generator=g)


def signs(s, g):
    return torch.randint(0, 2, s, generator=g) * 2.0 - 1


def few(s, g, scale):
    """Normal values, with about one column in 200 made scale times larger."""
    m = (torch.rand((1, s[1]), generator=g) < 0.005).float()
    m[0, 0] = 1
    return rn(s, g) * (1 + (scale - 1) * m)


def rank(s, g, r):
    return rn((s[0], r), g) @ rn((r, s[1]), g) / r ** 0.5


def one_hot(s, g):
    return torch.zeros(s).scatter_(1, torch.randint(0, s[1], (s[0], 1), generator=g), rn((s[0], 1), g))


# every generator makes a matrix [rows, K]; K is the summed dimension for x and for w
OFFSET = {"same offset": lambda f: lambda s, g: rn(s, g) + f,
          "column offsets, mixed signs": lambda f: lambda s, g: rn(s, g) + f * signs((1, s[1]), g),
          "column offsets, normal": lambda f: lambda s, g: rn(s, g) + f * rn((1, s[1]), g),
          "row offsets, normal": lambda f: lambda s, g: rn(s, g) + f * rn((s[0], 1), g)}
SIZES = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
SPECIAL = {"ReLU": lambda s, g: rn(s, g).relu(), "ReLU, 16% on": lambda s, g: (rn(s, g) - 1).relu(),
           "99% zeros": lambda s, g: rn(s, g) * (torch.rand(s, generator=g) < 0.01),
           "one-hot rows": one_hot, "few columns 100x": lambda s, g: few(s, g, 100.0),
           "few columns 1000x": lambda s, g: few(s, g, 1000.0),
           "rank 1": lambda s, g: rank(s, g, 1), "rank 4": lambda s, g: rank(s, g, 4),
           "rank 4 plus offset": lambda s, g: rank(s, g, 4) + 1}
PLAIN = {"normal": rn, "normal + 1": lambda s, g: rn(s, g) + 1, "column offsets 1": OFFSET["column offsets, normal"](1),
         "heavy tail": cv.DISTS["heavy tail (t3)"], "|normal|": lambda s, g: rn(s, g).abs()}
KNOWN = {"log-normal, sigma 2": lambda s, g: (2 * rn(s, g)).exp().clamp(max=6e4),
         "constant": lambda s, g: torch.full(s, 0.7), "constant rows": lambda s, g: rn((s[0], 1), g).expand(s).clone()}


def scores(x, w, config=None, share=G):
    """{g: largest |difference| / limit over the rows} of one clean multiply."""
    c, cabs = ta.column_sums(w)
    _, part, exp, _, _ = ta.abft_linear(x, w, None, c, cabs, config=config or cv.check_config())
    e = exp.sum(1).double()
    d = (part.sum(1).double() - e).abs()
    x2, wd = x.double() ** 2, w.double()  # float64: small gradients must not underflow here
    q2, qc = x2 @ (wd ** 2).sum(0), x2 @ wd.sum(0) ** 2
    (a, b), (ma, mb) = cv.full_row_coefficients(x.dtype, x.shape[1]), cv.FULL_MARGINS
    out = {}
    for g in share:
        r = d / (ma * a * e.abs() + mb * b * (q2 + g * qc).sqrt() + 1e-30)
        out[g] = float(torch.where(torch.isfinite(r), r, torch.full_like(r, math.inf)).max())
    return out


def cases(part):
    """(kind, label, x generator, w generator, shapes)."""
    if part == "offsets":
        for name, make in OFFSET.items():
            for f in SIZES:
                yield f"offset in w only: {name}", f, rn, make(f), BIG
                yield f"offset in x only: {name}", f, make(f), rn, BIG
                for other, make2 in OFFSET.items():
                    yield "offset in x and w", f"{name} / {other} {f}", make(f), make2(f), BIG
    elif part == "special":
        for name, fn in SPECIAL.items():
            for other, fn2 in {**PLAIN, **SPECIAL}.items():
                yield f"x: {name}", other, fn, fn2, BIG
                yield f"w: {name}", other, fn2, fn, BIG
    elif part == "small":
        every = {**PLAIN, "ReLU": SPECIAL["ReLU"], "column offsets 10": OFFSET["column offsets, mixed signs"](10)}
        for name, fn in every.items():
            for other, fn2 in every.items():
                yield "small K, and N = 1", f"{name} / {other}", fn, fn2, SMALL
    else:
        for name, fn in KNOWN.items():
            for other, fn2 in {"normal": rn, name: fn}.items():
                yield f"known extreme: {name} in x, {other} in w", "", fn, fn2, BIG


def model_cases(a, dt, dev):
    """Every matmul of chosen Linear layers in real training steps: forward, dL/dx and dL/dW."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model_limits import windows
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()  # no dropout in this model
    mods = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
            and (n == "lm_head" or int(n.split(".")[2]) in a.layers)}
    xs, gs = {}, {}
    for n, m in mods.items():
        m.register_forward_pre_hook(lambda _, args, n=n: xs.__setitem__(n, args[0].detach()))
        m.register_full_backward_hook(lambda _, gi, go, n=n: gs.__setitem__(n, go[0].detach()))
    text = windows(tok, f"{a.text}/test-00000-of-00001.parquet", a.first, a.windows, 1024)
    for wi, ids in enumerate(text):
        for tokens in a.tokens:
            ids_ = ids[:tokens + 1][None].to(dev)
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(ids_[:, :-1]).logits.float()
                loss = torch.nn.functional.cross_entropy(logits[0], ids_[0, 1:])
                (loss * (1024.0 if dt == torch.float16 else 1.0)).backward()  # loss scaling, as fp16 training does
            for n, m in mods.items():
                x, gy = xs[n].flatten(0, -2), gs[n].flatten(0, -2).contiguous()
                w, label = m.weight.detach(), f"{n}, window {a.first + wi}, {tokens} tokens"
                yield "model: forward", label, x, w
                yield "model: dL/dx", label, gy, w.t()
                yield "model: dL/dW", label, gy.t(), x.t()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), required=True)
    ap.add_argument("--part", choices=("offsets", "special", "small", "known", "model"), required=True)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model")
    ap.add_argument("--text")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 3, 8, 13, 19, 24, 31])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 16, 128, 1023])
    ap.add_argument("--out")
    a = ap.parse_args()
    dt, dev, t0, kinds = cv.DTYPES[a.dtype], torch.device("cuda"), time.time(), {}

    def add(kind, label, s):
        k = kinds.setdefault(kind, {"multiplies": 0, "over_1": 0, "worst": {g: (0.0, "") for g in G}})
        k["multiplies"] += 1
        k["over_1"] += not s[0.1] <= 1
        for g in G:
            k["worst"][g] = max(k["worst"][g], (s[g], label))

    with torch.no_grad():
        if a.part == "model":
            for kind, label, x, w in model_cases(a, dt, dev):
                add(kind, label, scores(x, w))
        else:
            for ci, (kind, label, fx, fw, shapes) in enumerate(cases(a.part)):
                for si, (k, n) in enumerate(shapes):
                    for i in range(a.pairs):
                        g = torch.Generator(dev).manual_seed(a.seed + 10_000 * ci + 100 * si + i)
                        with torch.device(dev):
                            x, w = fx((a.rows, k), g).to(dt), fw((n, k), g).to(dt)
                        add(kind, f"{label} K={k} N={n}", scores(x, w))
    print(f"{a.dtype} {a.part}: largest clean score for g = 0.03 / 0.1 / 0.3, false alarms at 0.1")
    for kind, v in kinds.items():
        s = v["worst"]
        print(f"  {kind}: {s[0.03][0]:.2f} / {s[0.1][0]:.2f} / {s[0.3][0]:.2f}, {v['over_1']}/{v['multiplies']}  [{s[0.1][1].strip()}]")
    print(f"  {time.time() - t0:.0f} s")
    if a.out:
        with open(a.out + ".json", "w") as fh:
            json.dump(kinds, fh, indent=1)


if __name__ == "__main__":
    main()
