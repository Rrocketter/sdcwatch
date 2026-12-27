"""Compare the limits on real weights and activations of a small language model.

The model runs in bf16. Forward hooks take the input of some of its Linear layers, and every
(input, weight) pair goes through the same kernel and the same rules as in compare_vabft.py.
Calibration text is the WikiText-2 validation split, test text is the test split.

"synthetic" limits are set on random inputs of the same shape and never see the model.
"text" limits are set per layer on the calibration text.

Needs transformers and pyarrow, which sdcwatch itself does not use.
  python benchmarks/model_limits.py --dtype bf16 --model PATH --text DIR --out results/model_bf16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from record_runs import pair

SEED = 90_000_000
MODULES = {  # by model type: where the layers are, and four Linear layers of each
    "llama": ("model.layers", ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")),
    "gpt_neox": ("gpt_neox.layers", ("attention.query_key_value", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"))}
OLD = ["sdcwatch, same input", "sdcwatch, frozen synthetic", "V-ABFT, 256, synthetic"]
RULES = OLD + ["V-ABFT, full, synthetic", cv.FULL_RULE] + [f"new {f}, synthetic" for f in cv.FORMS] + [f"new {f}, text" for f in cv.FORMS]


def windows(tok, path, first, n, length):
    import pyarrow.parquet as pq
    ids = tok("".join(pq.read_table(path)["text"].to_pylist()), return_tensors="pt").input_ids[0]
    ids = ids[first * length:]
    if len(ids) < n * length:
        sys.exit(f"{path} is too short: {len(ids)} tokens are left")
    return ids[:n * length].view(n, length)


def synthetic(m, k, n, dt, dev):
    """Limits set on random inputs of this shape: (new coefficients, V-ABFT e_max per block and full row, frozen limit)."""
    def cases(name, count):
        for s in range(count):
            yield cv.Case(*pair(name, m, k, n, dt, SEED + 1000 * k + n + 100_000 * len(name) + s, dev), "triton")

    em = [0.0, 0.0]  # V-ABFT: per block, full row
    for c in cases("emax", 32):
        _, e, eb = c.diffs(c.part)
        em = [max(em[0], float((eb / c.exp_b.abs()).max())), max(em[1], float((e / c.exp.abs()).max()))]
    fro = max(float(c.diffs(c.part)[0].max()) for c in cases("N(1e-6,1)", cv.GROUP))
    coef = cv.coefficients(cases("|N(0,1)|", 16), cases("N(1e-6,1)", 16))
    return coef, [v * cv.SAFETY for v in em], cv.limit(cv.CALIBRATION_MARGIN, fro)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), default="bf16")
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True, help="folder with the WikiText-2 parquet files")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 8, 16, 24, 31])
    ap.add_argument("--calibration", type=int, default=8, help="windows of calibration text")
    ap.add_argument("--test", type=int, default=32, help="windows of test text")
    ap.add_argument("--first", type=int, default=0, help="skip this many windows of both texts")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--faults", type=int, default=6, help="per layer and window, on the first 16 test windows")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev, dt = torch.device("cuda"), cv.DTYPES[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    where, names = MODULES[model.config.model_type]
    mods = {f"{i}.{m}": model.get_submodule(f"{where}.{i}.{m}") for i in a.layers for m in names}
    seen = {}
    for name, mod in mods.items():
        mod.register_forward_pre_hook(lambda _, args, name=name: seen.__setitem__(name, args[0].detach()[0]))
    text = {s: windows(tok, f"{a.text}/{s}-00000-of-00001.parquet", a.first, n, a.tokens)
            for s, n in (("validation", a.calibration), ("test", a.test))}

    def cases(ids):
        model.base_model(ids[None].to(dev))
        for name, mod in mods.items():
            yield name, cv.Case(seen[name].to(dt).contiguous(), mod.weight.detach().to(dt), "triton")

    syn, scale, rows, rng = {}, {}, {n: [] for n in mods}, random.Random(SEED)
    with torch.no_grad():
        for ids in text["validation"]:
            for name, c in cases(ids):
                shape = (c.m, c.k, c.n)
                if shape not in syn:
                    syn[shape] = synthetic(*shape, dt, dev)
                _, e, eb = c.diffs(c.part)
                s = cv.new_scores(e, eb, c.terms(), syn[shape][0])
                for q in s:
                    scale[name, q] = max(scale.get((name, q), 0.0), float(s[q].max()))
        for wi, ids in enumerate(text["test"]):
            for name, c in cases(ids):
                coef, em, fro = syn[c.m, c.k, c.n]
                terms, full, (tf, tb) = c.terms(), c.full_terms(), c.bounds()

                def measure(part, row=slice(None)):
                    ratio, e, eb = c.diffs(part, row)  # noqa: B023
                    hit = {f: (t[0][row], t[1][row]) for f, t in terms.items()}  # noqa: B023
                    new = [float(q.max()) for q in cv.new_scores(e, eb, hit, coef).values()]  # noqa: B023
                    return [float(ratio.max()), float(ratio.max()) / fro, float((eb / (em[0] * tb[row])).max()),  # noqa: B023
                            float((e / (em[1] * tf[row])).max()),  # noqa: B023
                            float(cv.full_row_score(e, (full[0][row], full[1][row]), dt, c.k).max()),  # noqa: B023
                            *new, *(v / (cv.NEW_SAME * scale[name, f]) for f, v in zip(terms, new))]  # noqa: B023

                rec = {"clean": measure(c.part), "faults": []}
                for _ in range(a.faults if wi < 16 else 0):
                    row = rng.randrange(c.m)
                    part, visible = c.fault(row, rng.randrange(c.n), rng.randrange(32), rng.random())
                    if visible:
                        rec["faults"].append(measure(part, row))
                rows[name].append(rec)
    out = {"dtype": a.dtype, "layers": {}}
    for name, recs in rows.items():
        r = {q: {"caught": 0, "false": 0, "largest_clean": 0.0} for q in RULES}
        for g in range(0, len(recs), cv.GROUP):
            group = recs[g:g + cv.GROUP]
            same = cv.limit(cv.CALIBRATION_MARGIN, max(x["clean"][0] for x in group))
            for x in group:
                for i, q in enumerate(RULES):
                    lim = same if i == 0 else 1.0
                    r[q]["false"] += not x["clean"][i] <= lim
                    r[q]["largest_clean"] = max(r[q]["largest_clean"], x["clean"][i] / lim)
                    r[q]["caught"] += sum(not f[i] <= lim for f in x["faults"])
        out["layers"][name] = {"windows": len(recs), "visible": sum(len(x["faults"]) for x in recs), "rules": r}
    print(f"{a.dtype}: caught / false alarms / largest clean difference over its limit")
    groups = {"all": list(rows)} | {m: [n for n in rows if n.endswith(m)] for m in names}
    for label, names in groups.items():
        ls = [out["layers"][n] for n in names]
        nv, nw = sum(v["visible"] for v in ls), sum(v["windows"] for v in ls)
        print(f" {label} ({nv} visible faults)")
        for q in RULES:
            k, f = (sum(v["rules"][q][z] for v in ls) for z in ("caught", "false"))
            print(f"   {q:<28} {100 * k / max(nv, 1):5.1f}%  {f}/{nw}  {max(v['rules'][q]['largest_clean'] for v in ls):.2f}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out + ".json", "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
