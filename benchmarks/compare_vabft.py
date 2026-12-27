"""Compare the sdcwatch limit with the V-ABFT threshold on the same runs and the same faults.

Both methods look at the same number: the row sum of the fp32 accumulator minus the
expected row sum. They differ in how large that difference may get before they raise an
alarm. So this script runs each multiply once and lets every rule judge that one run.

V-ABFT: Gao, Hua, Chen, "V-ABFT: Variance-Based Adaptive Threshold for Fault-Tolerant Matrix
Multiplication in Mixed-Precision Deep Learning", arXiv:2602.08043. This is our own
implementation of Algorithm 1 from the paper. It is not the authors' code, and it says
nothing about how fast their fused kernel is.

Rules
  sdcwatch, same input   8x the clean noise of the inputs it then checks (the health check)
  sdcwatch, frozen       8x the clean noise of 4 Gaussian pairs, then used on everything
                         (what happens when an in-run limit meets data it was not set on)
  sdcwatch, frozen 64x   the same with the old 64x margin (0.3.0 and earlier)
  V-ABFT, full row       Algorithm 1 over all N columns
  V-ABFT, 256 columns    Algorithm 1 on blocks of 256 columns, one check per block
  V-ABFT, paper e_max    Algorithm 1 over all N columns with the paper's GPU e_max for fp32,
                         5.0e-9 sqrt(N) + 1.2e-7, instead of our calibrated one (fp32 only)

New rules (--new-rules), candidates for sdcwatch. limit = Ma a (drift term) + Mb b (random term)
  new B   drift N |mean x| sum|mean w|, random term from the true variances of x and w (see limit_terms).
          The split into terms follows V-ABFT, with the true variance in place of its bound.
  new C   drift |x . c|, the expected row sum; random sqrt(x^2 . c2), c2 = sum of w^2 per column
  a = largest |E| / drift term on |N(0,1)| pairs, b = largest |E| / random term on N(1e-6,1) pairs,
  set once and then used on everything. Ma and Mb are the margins in NEW_MARGINS.
  "same input" uses the same split, scaled to 3x the noise of the inputs it then checks.

Full-row rule (--full-row): "new C full" with c2 + 0.1 c^2 in place of c2, and with coefficients
that come from a formula in K and the dtype (full_row_coefficients), so nothing is calibrated.
--fresh-seeds 1 and 2 are the seeds of the two tests that confirm this rule, drawn on the device. The first
test ran without the c^2 part (commit cf8865c).

e_max for V-ABFT is calibrated as in section 3.6 of the paper: positive |N(1,1)| inputs,
the largest |E| / |checksum| over all rows, plus 20%. Calibration, clean and fault runs
use different seeds.

Faults: one bit flip in the fp32 accumulator of one output, after a random step of the sum.
A fault is "visible" if it changes the stored output. No method can be blamed for missing a
fault that rounding removes, so the main number is the share of visible faults caught.

Backends
  triton   the real sdcwatch kernel, fault injected inside it (NVIDIA GPU)
  torch    the fp32 accumulator is emulated with a PyTorch fp32 matmul (any device)

  python benchmarks/compare_vabft.py --sizes 1024 2048 4096 --out results/vabft_a4000
  python benchmarks/compare_vabft.py --backend torch --device cpu --sizes 512 --pairs 32
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sdcwatch
from sdcwatch import triton_abft as ta
from sdcwatch.backends.triton_gpu import check_config
from sdcwatch.healthcheck import (
    CALIBRATION_MARGIN,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
EPS32 = torch.finfo(torch.float32).eps
C_SIGMA = 2.5   # confidence factor used in the paper
SAFETY = 1.2    # the paper's 20% margin on e_max
BLOCK = 256     # columns per block for the blocked variant
GROUP = 4       # the health check calibrates on 4 random pairs
RULES = ["sdcwatch, same input", "sdcwatch, frozen", "sdcwatch, frozen 64x",
         "V-ABFT, full row", "V-ABFT, 256 columns"]
PAPER_RULE = "V-ABFT, paper e_max"  # extra rule, fp32 only
FORMS = ["B 256", "B full", "C 256", "C full"]
NEW_RULES = [f"new {f}" for f in FORMS] + [f"new {f}, same input" for f in FORMS]
NEW_MARGINS = {"B 256": (2.0, 6.0), "B full": (1.5, 3.0), "C 256": (2.0, 4.0), "C full": (2.0, 3.0)}  # (Ma, Mb)
FULL_MARGINS = (1.5, 3.0)  # (Ma, Mb) of the full-row rule
NEW_SAME = 3.0        # margin of the same-input form
NEW_CALIBRATION = 32  # pairs of each kind
FULL_RULE = "new limit, full row"
KERNEL_RULE = "new limit, in the kernel"
FULL_SHARE = 0.1  # the share of c^2 in the random term of the full-row rule
FRESH_SEEDS = 300_000_000  # seeds from here on are drawn on the device
FRESH_SETS = {1: 300_000_000, 2: 500_000_000}  # added to every seed by --fresh-seeds
DEV_SEEDS = 80_000_000  # added to every seed by --dev-seeds, so nothing overlaps with the final test
BITS = [("sign", range(31, 32)), ("exponent", range(23, 31)),
        ("mantissa, high 7", range(16, 23)), ("mantissa, low 16", range(16))]


def _trunc(shape, g):
    return torch.nn.init.trunc_normal_(torch.empty(shape), 0, 1, -1, 1, generator=g)


def _heavy(shape, g):  # Student t, 3 degrees of freedom: a few large outliers per row
    z = torch.randn(shape, generator=g)
    chi = sum(torch.randn(shape, generator=g) ** 2 for _ in range(3))
    return z / (chi / 3).sqrt()


DISTS = {  # the first four are the paper's; the last two are extra stress cases
    "N(1e-6,1)": lambda s, g: torch.randn(s, generator=g) + 1e-6,
    "N(1,1)": lambda s, g: torch.randn(s, generator=g) + 1,
    "U(-1,1)": lambda s, g: torch.rand(s, generator=g) * 2 - 1,
    "truncated N(0,1)": _trunc,
    "|N(0,1)|": lambda s, g: torch.randn(s, generator=g).abs(),
    "heavy tail (t3)": _heavy,
}


def make_pair(dist, size, dt, seed, dev):
    fn = (lambda s, g: (torch.randn(s, generator=g) + 1).abs()) if dist == "emax" else DISTS[dist]
    if seed >= FRESH_SEEDS:  # much faster on a GPU; the older seeds keep their CPU values
        g = torch.Generator(dev).manual_seed(seed)
        with torch.device(dev):
            return fn((size, size), g).to(dt), fn((size, size), g).to(dt)
    g = torch.Generator().manual_seed(seed)
    return fn((size, size), g).to(dt).to(dev), fn((size, size), g).to(dt).to(dev)


def row_stats(t, dim):
    """mean and the paper's variance bound (max - mean)(mean - min), in fp32."""
    t = t.float()
    mu = t.mean(dim)
    return mu, ((t.amax(dim) - mu) * (mu - t.amin(dim))).clamp_min(0)


def vabft_bound(x, w):
    """Algorithm 1 of arXiv:2602.08043 without the e_max factor, one value per row of x.

    The paper computes A B with B [K, N]. Here y = x w^T, so A = x and row k of B is column k of w.
    """
    n = w.shape[0]
    mu_a, var_a = row_stats(x, 1)
    mu_b, var_b = row_stats(w, 0)
    t_det = n * mu_a.abs() * mu_b.abs().sum()
    t_23 = C_SIGMA * (n * mu_a ** 2 * var_b.sum() + n ** 2 * var_a * (mu_b ** 2).sum()).sqrt()
    t_4 = C_SIGMA * math.sqrt(n) * var_a.sqrt() * var_b.sum().sqrt()
    return t_det + t_23 + t_4


def limit_terms(x, w):
    """(drift term, random term) of the candidate sdcwatch limits, one value each per row of x.

    The split into terms follows V-ABFT (Yiheng Gao and co-authors, arXiv:2602.08043). The change is
    the true variance in place of the bound (max - mean)(mean - min), which one extreme value inflates.
    """
    n = w.shape[0]
    x, w = x.float(), w.float()
    va, ma = torch.var_mean(x, 1, correction=0)
    vb, mb = torch.var_mean(w, 0, correction=0)
    drift = n * ma.abs() * mb.abs().sum()
    random_ = C_SIGMA * ((n * ma ** 2 * vb.sum() + n ** 2 * va * (mb ** 2).sum()).sqrt()
                         + (n * va * vb.sum()).sqrt())
    return drift, random_


class Case:
    """One multiply: clean checksum data, everything the rules need, and fault runs."""

    def __init__(self, x, w, backend):
        self.x, self.w, self.backend = x, w, backend
        self.m, self.k, self.n = x.shape[0], x.shape[1], w.shape[0]
        self.xf = x.float()
        self.tile = check_config().block_n if backend == "triton" else 64
        self.c, self.cabs = ta.column_sums(w)
        if backend == "triton":
            self.y, part, exp, bound, _ = ta.abft_linear(x, w, None, self.c, self.cabs, config=check_config())
            self.exp, self.bound = exp.sum(1), bound.sum(1)
        else:
            self.wf = w.float()
            self.acc = self.xf @ self.wf.t()
            self.y = self.acc.to(x.dtype)
            part = self._tiles(self.acc)
            self.exp, self.bound = self.xf @ self.c, self.xf.abs() @ self.cabs
        self.part = part
        starts = range(0, self.n, BLOCK)
        self.cb = torch.stack([ta.column_sums(w[s:s + BLOCK])[0] for s in starts], 1)  # [K, blocks]
        self.exp_b = self.xf @ self.cb

    def _tiles(self, acc):
        n = acc.shape[-1]
        pad = (-n) % self.tile
        return torch.nn.functional.pad(acc, (0, pad)).unflatten(-1, (-1, self.tile)).sum(-1)

    def _blocks(self, part):
        per = BLOCK // self.tile
        pad = (-part.shape[-1]) % per
        return torch.nn.functional.pad(part, (0, pad)).unflatten(-1, (-1, per)).sum(-1)

    def diffs(self, part, rows=slice(None)):
        """(sdcwatch ratio per row, |E| per row, |E| per row and block) for these partial sums."""
        e = (part.sum(-1) - self.exp[rows]).abs()
        ratio = e / (EPS32 * math.sqrt(self.k + self.n) * self.bound[rows] + 1e-30)
        return ratio, e, (self._blocks(part) - self.exp_b[rows]).abs()

    def bounds(self):
        b = torch.stack([vabft_bound(self.x, self.w[s:s + BLOCK]) for s in range(0, self.n, BLOCK)], 1)
        return vabft_bound(self.x, self.w), b

    def terms(self):
        """{form: (drift term, random term)}, per row, or per row and block of 256 columns."""
        starts = range(0, self.n, BLOCK)
        b = [limit_terms(self.x, self.w[s:s + BLOCK]) for s in starts]
        c2 = torch.stack([(self.w[s:s + BLOCK].float() ** 2).sum(0) for s in starts], 1)  # [K, blocks]
        q = self.xf ** 2 @ c2
        return {"B 256": tuple(torch.stack(t, 1) for t in zip(*b)), "B full": limit_terms(self.x, self.w),
                "C 256": (self.exp_b.abs(), q.sqrt()), "C full": (self.exp.abs(), q.sum(1).sqrt())}

    def full_terms(self):
        """(drift term, random term) of the full-row rule, per row."""
        w = self.w.float()
        return self.exp.abs(), (self.xf ** 2 @ ((w ** 2).sum(0) + FULL_SHARE * w.sum(0) ** 2)).sqrt()

    def kernel_ratio(self, fault=None):
        """Worst ratio of the tight limit, computed and compared inside sdcwatch's kernel. Over 1 is an alarm."""
        res = torch.zeros(1, device=self.x.device)
        if not hasattr(self, "norms"):
            self.norms = ta.tight_norms(self.w)
        ta.abft_linear(self.x, self.w, None, self.c, self.norms, config=check_config(), res=res, fault=fault,
                       tight=ta.tight_coefficients(self.x.dtype, self.k))
        return float(res)

    def fault(self, row, col, bit, frac):
        """(partial sums of the hit row, did the stored output change?)"""
        if self.backend == "triton":
            y, part, *_ = ta.abft_linear(self.x, self.w, None, self.c, self.cabs, config=check_config(),
                                         fault=ta.AccFault(row, col, bit, frac))
            a, b = y[row, col], self.y[row, col]
            return part[row], not bool(a == b)
        k = max(1, round(frac * self.k))
        before = (self.xf[row, :k] * self.wf[col, :k]).sum()
        flipped = (before.view(torch.int32) ^ torch.tensor(
            (1 << bit) - (1 << 32 if bit == 31 else 0), dtype=torch.int32, device=before.device)).view(torch.float32)
        acc = self.acc[row].clone()
        # the rest of the sum continues from the flipped value
        acc[col] = flipped + (self.xf[row, k:] * self.wf[col, k:]).sum() if k < self.k else flipped
        clean = (before + (self.xf[row, k:] * self.wf[col, k:]).sum()) if k < self.k else before
        return self._tiles(acc), not bool(acc[col].to(self.x.dtype) == clean.to(self.x.dtype))


def paper_e_max(n):
    """The paper's fp32 e_max on a GPU, for rows of n columns."""
    return 5.0e-9 * math.sqrt(n) + 1.2e-7


def limit(margin, noise):
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, margin * noise))


def full_row_coefficients(dt, k):
    """(a, b) without the margins, fitted to benchmarks/fit_coefficients.py for K from 32 to 8192."""
    if dt == torch.bfloat16:
        return 2e-7 + 1.4e-5 * (k / 2048) ** 1.3, 6e-7 + 9.5e-6 * (k / 2048) ** 1.1
    if dt == torch.float16:
        return 2e-7 + 1.27e-8 * k, 8e-7 + 6.6e-9 * k
    return 2.4e-7, 5e-7 + 6.8e-8 * math.sqrt(k)


def full_row_score(e, terms, dt, k):
    """|difference| / limit per row for the full-row rule. terms is Case.full_terms()."""
    (a, b), (ma, mb) = full_row_coefficients(dt, k), FULL_MARGINS
    q = e / (ma * a * terms[0] + mb * b * terms[1] + 1e-30)
    return torch.where(torch.isfinite(q), q, torch.full_like(q, float("inf")))


def coefficients(positive, zero):
    """{form: (a, b)} without the margins, from positive cases and from cases that average to zero."""
    out = {f: [0.0, 0.0] for f in FORMS}
    for i, cases in enumerate((positive, zero)):
        for c in cases:
            _, e, eb = c.diffs(c.part)
            for f, t in c.terms().items():
                out[f][i] = max(out[f][i], float(((e if f.endswith("full") else eb) / t[i]).max()))
    return {f: tuple(v) for f, v in out.items()}


def new_coefficients(size, dt, backend, dev, offset):
    def cases(dist, seed):
        return (Case(*make_pair(dist, size, dt, offset + seed + s, dev), backend) for s in range(NEW_CALIBRATION))
    return coefficients(cases("|N(0,1)|", 4_000_000), cases("N(1e-6,1)", 5_000_000))


def new_scores(e, eb, terms, coef):
    """{form: |difference| / limit}, margins included, so over 1 is an alarm."""
    out = {}
    for f, (d, r) in terms.items():
        (a, b), (ma, mb) = coef[f], NEW_MARGINS[f]
        q = (e if f.endswith("full") else eb) / (ma * a * d + mb * b * r + 1e-30)
        out[f] = torch.where(torch.isfinite(q), q, torch.full_like(q, float("inf")))
    return out


def wilson(k, n):
    if not n:
        return (0.0, 1.0)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def run_size(size, a, dt, dev):
    t0 = time.time()
    rules = RULES + [PAPER_RULE] if dt == torch.float32 else RULES
    rules = rules + NEW_RULES if a.new_rules else rules
    rules = rules + [FULL_RULE] if a.full_row else rules
    rules = rules + [KERNEL_RULE] if a.real_kernel else rules
    off = FRESH_SETS[a.fresh_seeds] if a.fresh_seeds else DEV_SEEDS if a.dev_seeds else 0
    # --- calibration: e_max for V-ABFT, one frozen limit for sdcwatch
    em = em_b = 0.0
    for s in range(a.emax_pairs):
        c = Case(*make_pair("emax", size, dt, off + 1_000_000 + s, dev), a.backend)
        _, e, eb = c.diffs(c.part)
        em = max(em, float((e / c.exp.abs()).max()))
        em_b = max(em_b, float((eb / c.exp_b.abs()).max()))
    em, em_b = em * SAFETY, em_b * SAFETY
    frozen = 0.0
    for s in range(GROUP):
        c = Case(*make_pair("N(1e-6,1)", size, dt, off + 2_000_000 + s, dev), a.backend)
        frozen = max(frozen, float(c.diffs(c.part)[0].max()))
    lim_fro, lim_64 = limit(CALIBRATION_MARGIN, frozen), limit(64.0, frozen)
    out = {"size": size, "e_max_full": em, "e_max_block": em_b, "frozen_noise": frozen, "dists": {}}
    if PAPER_RULE in rules:
        out["e_max_paper"] = paper_e_max(size)
    if a.new_rules:
        coef = new_coefficients(size, dt, a.backend, dev, off)
        out["new_coefficients"], out["new_margins"] = coef, NEW_MARGINS
        print(f"new limit, coefficients without margin (drift, random): {coef}")
    print(f"\nsize {size}: e_max {em:.3g} (full row), {em_b:.3g} (256 columns), frozen noise {frozen:.3g}", flush=True)

    for dist in a.dists:
        di = list(DISTS).index(dist)  # not the position in --dists, so a part of the run uses the same seeds
        largest = dict.fromkeys(FORMS, 0.0)
        full_largest = 0.0
        same_verdict = [0, 0]  # with --real-kernel: comparisons, and how many disagree
        rng = random.Random(off + 7000 + di)
        fa = {r: 0 for r in rules}
        hits = {r: {b: 0 for b, _ in BITS} for r in rules}
        vis = {b: 0 for b, _ in BITS}
        flips = 0
        pairs = max(GROUP, a.pairs - a.pairs % GROUP)
        fault_pairs = min(pairs, a.fault_pairs - a.fault_pairs % GROUP or GROUP)
        for g0 in range(0, pairs, GROUP):
            group = [Case(*make_pair(dist, size, dt, off + 3_000_000 + 10_000 * di + g0 + i, dev), a.backend)
                     for i in range(GROUP)]
            clean = [c.diffs(c.part) for c in group]
            lim_same = limit(CALIBRATION_MARGIN, max(float(r.max()) for r, _, _ in clean))

            if a.new_rules:
                terms = [c.terms() for c in group]
                scores = [new_scores(e, eb, t, coef) for (_, e, eb), t in zip(clean, terms)]
                same = {k: NEW_SAME * max(float(s[k].max()) for s in scores) for k in FORMS}
                for k in FORMS:
                    largest[k] = max(largest[k], same[k] / NEW_SAME)

            if a.full_row:
                full = [c.full_terms() for c in group]
                full_largest = max(full_largest, *(float(full_row_score(e, t, dt, size).max())
                                                   for (_, e, _), t in zip(clean, full)))

            def judge(ratio, e, eb, tf, tb, t, u):
                bad = not bool(torch.isfinite(e).all())
                worst = float("inf") if bad else float(ratio.max())
                v = {RULES[0]: not worst <= lim_same, RULES[1]: not worst <= lim_fro,  # noqa: B023
                     RULES[2]: not worst <= lim_64,
                     RULES[3]: bad or bool((e > em * tf).any()),
                     RULES[4]: bad or bool((eb > em_b * tb).any())}
                if PAPER_RULE in rules:
                    v[PAPER_RULE] = bad or bool((e > paper_e_max(size) * tf).any())
                if a.full_row:
                    v[FULL_RULE] = not float(full_row_score(e, u, dt, size).max()) <= 1
                if a.new_rules:
                    s = {k: float(q.max()) for k, q in new_scores(e, eb, t, coef).items()}
                    v.update(zip(NEW_RULES, [not s[k] <= 1 for k in FORMS] + [not s[k] <= same[k] for k in FORMS]))  # noqa: B023
                return v

            for j, (c, d) in enumerate(zip(group, clean)):
                tf, tb = c.bounds()
                t = terms[j] if a.new_rules else None
                u = full[j] if a.full_row else None
                verdict = judge(*d, tf, tb, t, u)
                if a.real_kernel:
                    verdict[KERNEL_RULE] = not c.kernel_ratio() <= 1
                    same_verdict[0] += 1
                    same_verdict[1] += verdict[KERNEL_RULE] != verdict[FULL_RULE]
                for r, v in verdict.items():
                    fa[r] += v
                if g0 >= fault_pairs:
                    continue
                for _ in range(math.ceil(a.flips / fault_pairs)):
                    row, col, bit = rng.randrange(size), rng.randrange(size), rng.randrange(32)
                    frac = rng.random()
                    part, visible = c.fault(row, col, bit, frac)
                    flips += 1
                    if not visible:
                        continue
                    name = next(b for b, r in BITS if bit in r)
                    vis[name] += 1
                    verdict = judge(*c.diffs(part, row), tf[row], tb[row], t and {k: (q[0][row], q[1][row]) for k, q in t.items()},
                                    u and (u[0][row], u[1][row]))
                    if a.real_kernel:
                        verdict[KERNEL_RULE] = not c.kernel_ratio(ta.AccFault(row, col, bit, frac)) <= 1
                        same_verdict[0] += 1
                        same_verdict[1] += verdict[KERNEL_RULE] != verdict[FULL_RULE]
                    for r, v in verdict.items():
                        hits[r][name] += v
        nv = sum(vis.values())
        res = {"clean_pairs": pairs, "flips": flips, "visible": nv, "visible_by_bits": vis, "rules": {}}
        print(f"  {dist}: {nv} of {flips} faults visible")
        for r in rules:
            k = sum(hits[r].values())
            res["rules"][r] = {"caught": k, "caught_ci": wilson(k, nv), "caught_by_bits": hits[r],
                               "false_alarms": fa[r]}
            print(f"    {r:<22} caught {100 * k / max(nv, 1):5.1f}%   false alarms {fa[r]}/{pairs}", flush=True)
        if a.new_rules:
            res["new_largest_clean"] = largest  # 1 would be an alarm
            print("    largest clean difference / limit: " + ", ".join(f"{k} {v:.2f}" for k, v in largest.items()))
        if a.full_row:
            res["full_row_largest_clean"] = full_largest
            print(f"    largest clean difference / limit, {FULL_RULE}: {full_largest:.2f}")
        if a.real_kernel:
            res["kernel_verdicts"], res["kernel_disagrees"] = same_verdict
            print(f"    kernel and Python disagree on {same_verdict[1]} of {same_verdict[0]} verdicts")
        out["dists"][dist] = res
    out["seconds"] = round(time.time() - t0, 1)
    return out


def markdown(rep):
    L = ["# sdcwatch and V-ABFT on the same faults", "",
         f"{rep['device']}, backend `{rep['backend']}`, {rep['dtype']}, sdcwatch {rep['sdcwatch']}, torch {rep['torch']}.",
         "V-ABFT is our implementation of Algorithm 1 in arXiv:2602.08043, not the authors' code.", ""]
    for s in rep["sizes"]:
        rules = list(next(iter(s["dists"].values()))["rules"])
        L += [f"## Size {s['size']}", "", "Visible faults caught (95% interval), and clean pairs with a false alarm:", "",
              "| Inputs | " + " | ".join(rules) + " |", "|---|" + "---|" * len(rules)]
        for d, r in s["dists"].items():
            cells = []
            for q in rules:
                v = r["rules"][q]
                lo, hi = v["caught_ci"]
                cells.append(f"{100 * v['caught'] / max(r['visible'], 1):.1f}% ({100 * lo:.0f} to {100 * hi:.0f}), "
                             f"{v['false_alarms']}/{r['clean_pairs']} false")
            L.append(f"| {d.replace('|', chr(92) + '|')} ({r['visible']} visible) | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048])
    ap.add_argument("--dists", nargs="+", choices=list(DISTS), default=list(DISTS))
    ap.add_argument("--pairs", type=int, default=128, help="clean pairs per distribution")
    ap.add_argument("--flips", type=int, default=2000, help="faults per distribution")
    ap.add_argument("--fault-pairs", type=int, default=16, help="pairs the faults are spread over")
    ap.add_argument("--emax-pairs", type=int, default=100, help="each pair gives one trial per row")
    ap.add_argument("--new-rules", action="store_true", help="also judge with the candidate sdcwatch limit")
    ap.add_argument("--full-row", action="store_true", help="also judge with the full-row limit")
    ap.add_argument("--real-kernel", action="store_true",
                    help="with --full-row: also judge every case with the limit inside sdcwatch's kernel")
    ap.add_argument("--fresh-seeds", type=int, choices=FRESH_SETS, help="use the seeds of a test that confirms the full-row limit")
    ap.add_argument("--dev-seeds", action="store_true", help="use development seeds, not the final ones")
    ap.add_argument("--final-test", action="store_true", help="allow the new rules on the final seeds (one time)")
    ap.add_argument("--out", help="write OUT.json and OUT.md")
    a = ap.parse_args()
    if a.real_kernel and not (a.full_row and a.backend != "torch" and a.dtype != "fp32"):
        ap.error("--real-kernel needs --full-row, the triton backend, and bf16 or fp16")
    if a.dev_seeds and a.fresh_seeds:
        ap.error("choose one of --dev-seeds and --fresh-seeds")
    if (a.new_rules or a.full_row) and not (a.dev_seeds or a.final_test or a.fresh_seeds):
        ap.error("the new rules may see the final seeds only once: use --dev-seeds, or --final-test for the final run")
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.backend == "auto":
        a.backend = "triton" if ta.available(dev) else "torch"
    if a.backend == "triton" and not ta.available(dev):
        sys.exit("the triton backend needs Triton and an NVIDIA GPU (or TRITON_INTERPRET=1 on the CPU)")
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else f"{platform.machine()} CPU"
    print(f"{name}, backend {a.backend}, {a.dtype}")
    rep = {"device": name, "backend": a.backend, "dtype": a.dtype, "sdcwatch": sdcwatch.__version__,
           "torch": torch.__version__, "c_sigma": C_SIGMA, "e_max_safety": SAFETY, "emax_pairs": a.emax_pairs,
           "dev_seeds": a.dev_seeds, "fresh_seeds": a.fresh_seeds,
           "sizes": []}
    with torch.no_grad():
        for size in a.sizes:
            rep["sizes"].append(run_size(size, a, DTYPES[a.dtype], dev))
            if a.out:  # save after every size, so a stopped run keeps its results
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                with open(a.out + ".json", "w") as f:
                    json.dump(rep, f, indent=1)
                with open(a.out + ".md", "w") as f:
                    f.write(markdown(rep) + "\n")


if __name__ == "__main__":
    main()
