"""Benchmark: how many injected faults does each detector catch, how many false
alarms does it raise on clean runs, and what does it cost in speed?

CPU:  python benchmarks/run_benchmark.py --out results/cpu_fp32.md
GPU:  python benchmarks/run_benchmark.py --device cuda --dtype bf16 --size medium --fused --out results/gpu_bf16_medium.md
CPU, fused kernel in the Triton interpreter (slow, for correctness only):
      TRITON_INTERPRET=1 python benchmarks/run_benchmark.py --size tiny --fused --trials 100

--fused adds the fused Triton kernel: every nn.Linear runs through a matmul
that checks the fp32 accumulator before rounding ("fused"), and the
"accumulator" fault kind flips a bit inside the kernel, like a bad tensor core
result. The unfused checks keep running on the same outputs, so each fault is
scored by both.
"""
from __future__ import annotations

import argparse
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import (ABFTMonitor, ActivationStats, CanaryCheck, EventLog, FaultInjector,  # noqa: E402
                      WeightFingerprint, output_sizes, random_fault)
from sdcwatch.distributed import param_digest  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {  # d, layers, heads, vocab, ctx, batch
    "tiny": (64, 2, 2, 200, 16, 2),
    "small": (256, 4, 4, 1000, 64, 4),
    "medium": (1024, 8, 16, 8000, 256, 8),
    "large": (2048, 16, 16, 32000, 512, 4),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
BIT_GROUPS = {
    torch.float32: [("sign (31)", range(31, 32)), ("exponent (23-30)", range(23, 31)),
                    ("mantissa high (16-22)", range(16, 23)), ("mantissa low (0-15)", range(0, 16))],
    torch.bfloat16: [("sign (15)", range(15, 16)), ("exponent (7-14)", range(7, 15)),
                     ("mantissa (0-6)", range(0, 7))],
    torch.float16: [("sign (15)", range(15, 16)), ("exponent (10-14)", range(10, 15)),
                    ("mantissa high (5-9)", range(5, 10)), ("mantissa low (0-4)", range(0, 5))],
}


def group_of(dtype, bit: int) -> str:
    for name, r in BIT_GROUPS[dtype]:
        if bit in r:
            return name
    raise ValueError(bit)


def classify_harm(clean: torch.Tensor, out: torch.Tensor, rel: float) -> str:
    """severe: NaN/Inf or some logit moves by more than 1% of the logit scale.
    minor: some logit moves by more than `rel` of the scale. benign: otherwise.
    (Magnitude-based on purpose: a randomly initialized model has near-tied logits,
    so counting top-1 flips would overstate harm, especially in bf16.)"""
    out, clean = out.float(), clean.float()
    if not bool(torch.isfinite(out).all()):
        return "severe"
    change = (out - clean).abs().max().item()
    scale = clean.abs().max().item()
    if change > 1e-2 * scale:
        return "severe"
    if change > rel * scale:
        return "minor"
    return "benign"


def timed(fn, reps: int, device: str) -> float:
    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    fn(); sync()
    t = []
    for _ in range(reps):
        sync(); s = time.perf_counter()
        fn(); sync()
        t.append(time.perf_counter() - s)
    return statistics.median(t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--clean-runs", type=int, default=100)
    ap.add_argument("--calib-runs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls on Ampere+ GPUs")
    ap.add_argument("--fused", action="store_true", help="add the fused Triton accumulator check")
    ap.add_argument("--no-store-check", action="store_true", help="fused: skip the stored-output row-sum check")
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--harm-rel", type=float, default=1e-5)
    ap.add_argument("--canary-atol", type=float, default=0.0)
    ap.add_argument("--timing-reps", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev, dtype = args.device, DTYPES[args.dtype]
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    tag = "_fused" if args.fused else ""
    out_path = args.out or f"results/{dev.split(':')[0]}_{args.dtype}_{args.size}{tag}.md"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to(dev, dtype).eval()
    rand_in = lambda: torch.randint(0, vocab, (batch, ctx), device=dev)  # noqa: E731
    x = rand_in()
    canary_in = torch.randint(0, vocab, (1, ctx), device=dev)

    log = EventLog()
    fused = None
    if args.fused:  # attach first, so every forward pass below runs through the kernel
        fused = ABFTMonitor(model, log, name="fused", fused=True, check_store=not args.no_store_check,
                            tf32=args.tf32)
    abft = ABFTMonitor(model, log)
    abft_cal = ABFTMonitor(model, log, name="abft_cal")
    act = ActivationStats(model, log)
    cal_mons = [abft_cal] + ([fused] if fused else [])
    for mon in cal_mons:
        mon.start_calibration()
    with torch.no_grad():
        for _ in range(args.calib_runs):
            model(rand_in())
    act.freeze()
    taus = abft_cal.finish_calibration(margin=args.margin)
    ftaus = fused.finish_calibration(margin=args.margin) if fused else {}

    def flush():
        for mon in (abft, abft_cal, act) + ((fused,) if fused else ()):
            mon.flush()
    log.clear()
    fp = WeightFingerprint(model)
    canary = CanaryCheck(model, canary_in, atol=args.canary_atol)
    with torch.no_grad():
        clean = model(x).clone()

    fp_counts = defaultdict(int)
    for _ in range(args.clean_runs):
        log.clear()
        with torch.no_grad():
            model(rand_in())
        flush()
        fp.check(log)
        canary.check(log)
        for det in log.detectors():
            fp_counts[det] += 1

    sizes = output_sizes(model, x)
    fdets = (["fused"] + ([] if args.no_store_check else ["fused_store"])) if fused else []
    detectors_by_kind = {"activation": ["abft", "abft_cal", "actstats"] + fdets,
                         "accumulator": ["abft", "abft_cal", "actstats"] + fdets,
                         "weight": ["abft", "abft_cal", "actstats"] + fdets + ["fingerprint", "canary"]}
    kinds = ["accumulator", "activation", "weight"] if fused else ["activation", "weight"]
    rows = []
    for kind in kinds:
        for _ in range(args.trials):
            f = random_fault(model, kind, rng, sizes)
            log.clear()
            with FaultInjector(model, f):
                with torch.no_grad():
                    out = model(x)
                flush()
                if kind == "weight":
                    fp.check(log)
                    canary.check(log)
            if not f.fired:
                raise RuntimeError(f"fault did not fire: {f}")
            rows.append((kind, f.bit, classify_harm(clean, out, args.harm_rel), log.detectors()))

    # ---- overhead
    def plain():
        with torch.no_grad():
            model(x)
    for mon in (abft, abft_cal, act) + ((fused,) if fused else ()):
        mon.remove()
    reps = args.timing_reps
    t_plain = timed(plain, reps, dev)
    a2 = ABFTMonitor(model, EventLog())
    a2.layer_tau = dict(abft_cal.layer_tau)
    t_abft = timed(lambda: (plain(), a2.flush()), reps, dev); a2.remove()
    s2 = ActivationStats(model, EventLog()); s2.stats = dict(act.stats); s2.freeze()
    t_act = timed(lambda: (plain(), s2.flush()), reps, dev); s2.remove()
    t_fp = timed(fp.compute, max(reps // 3, 3), dev)
    t_dig = timed(lambda: param_digest(model), reps, dev)
    t_can = timed(lambda: canary.check(EventLog()), reps, dev)
    if fused:
        f2 = ABFTMonitor(model, EventLog(), fused=True, check_store=False, tf32=args.tf32)
        f2.layer_tau = dict(fused.layer_tau)
        f2.kernel_check = False
        t_tri = timed(lambda: (plain(), f2.flush()), reps, dev)
        f2.kernel_check = True
        t_fus = timed(lambda: (plain(), f2.flush()), reps, dev)
        f2.check_store = True
        t_fst = timed(lambda: (plain(), f2.flush()), reps, dev)
        f2.remove()

    hw = torch.cuda.get_device_name(dev) if dev.startswith("cuda") else (platform.processor() or platform.machine()) + " CPU"
    if fused and dev == "cpu":
        hw += " (Triton interpreter: timings are not meaningful)"
    nparam = sum(p.numel() for p in model.parameters())
    lines = ["# sdcwatch benchmark", "",
             f"Model: TinyGPT {args.size} (d={d}, {layers} layers, vocab {vocab}, ctx {ctx}, batch {batch}), "
             f"{nparam/1e6:.1f}M params, {args.dtype}{' with TF32' if args.tf32 else ''}.",
             f"Hardware: {hw}, torch {torch.__version__}. Seed {args.seed}. {args.trials} faults per kind, "
             f"{args.clean_runs} clean runs, {args.calib_runs} calibration runs.", "",
             "Fault model: one random bit flip in one random element of a random Linear layer. "
             "**activation** = flip in the stored output after the matmul (store path or memory); "
             "**weight** = flip in a stored weight (persistent memory fault)"
             + ("; **accumulator** = flip in the fp32 accumulator inside the fused kernel, after a random K step, "
                "before rounding (bad ALU or tensor core result). Accumulator bits are fp32 bits." if fused else ".")
             + " Bits chosen uniformly.", "",
             f"Harm classes: **severe** = output has NaN/Inf or some logit moves by more than 1% of the logit scale; "
             f"**minor** = some logit moves by more than {args.harm_rel:g} of the scale; **benign** = smaller or no change.", "",
             "Detectors: **abft** = row-sum checksum on the stored output, analytic tolerance; **abft_cal** = the same "
             f"with per-layer thresholds calibrated on clean batches ({args.margin:g}x margin; thresholds "
             f"{min(taus.values()):.4g} to {max(taus.values()):.4g} of the analytic bound); "
             + ("**fused** = checksum on the fp32 accumulator inside the Triton matmul, calibrated "
                f"(thresholds {min(ftaus.values()):.3g} to {max(ftaus.values()):.3g} of fp32 noise scale); "
                "**fused_store** = re-read of the stored output compared with the row sum the kernel wrote; " if fused else "")
             + "**actstats** = outlier check on layer output magnitude; **fingerprint** = exact hash of all weights; "
             "**canary** = known-answer input compared to its recorded output.", ""]

    for kind in kinds:
        kr = [r for r in rows if r[0] == kind]
        bdt = torch.float32 if kind == "accumulator" else dtype
        lines += [f"## {kind.capitalize()} faults", ""]
        hc = {h: sum(1 for r in kr if r[2] == h) for h in ("severe", "minor", "benign")}
        lines.append("Harm mix: " + ", ".join(f"{h} {c} ({100*c/len(kr):.0f}%)" for h, c in hc.items()))
        lines += ["", "| Detector | Recall on severe | Recall on minor | Flags on benign | False alarms on clean runs |",
                  "|---|---|---|---|---|"]
        for det in detectors_by_kind[kind] + ["any"]:
            def hit(r, det=det):
                return bool(r[3]) if det == "any" else det in r[3]
            cells = []
            for h in ("severe", "minor", "benign"):
                sub = [r for r in kr if r[2] == h]
                k = sum(hit(r) for r in sub)
                cells.append(f"{k}/{len(sub)}" + (f" ({100*k/len(sub):.0f}%)" if sub else ""))
            fa = "n/a" if det == "any" else f"{fp_counts.get(det, 0)}/{args.clean_runs}"
            lines.append(f"| {det} | {cells[0]} | {cells[1]} | {cells[2]} | {fa} |")
        main_dets = ["abft", "abft_cal"] + (["fused"] if fused else [])
        lines += ["", "By bit position (recall on faults that change the output at all):", "",
                  "| Bits | Faults | Share harmful | " + " | ".join(f"{m} recall" for m in main_dets) + " |",
                  "|---|---|---|" + "---|" * len(main_dets)]
        for g, _ in BIT_GROUPS[bdt]:
            sub = [r for r in kr if group_of(bdt, r[1]) == g]
            harm = [r for r in sub if r[2] != "benign"]
            cells = [f"{sum(m in r[3] for r in harm)}/{len(harm)}" if harm else "-" for m in main_dets]
            lines.append(f"| {g} | {len(sub)} | {100*len(harm)/max(len(sub), 1):.0f}% | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Overhead", "", "| Check | Median time | vs plain forward |", "|---|---|---|",
              f"| Plain forward pass (PyTorch nn.Linear) | {1e3*t_plain:.2f} ms | 1.00x |",
              f"| + unfused ABFT on every Linear | {1e3*t_abft:.2f} ms | {t_abft/t_plain:.2f}x |"]
    if fused:
        lines += [f"| Triton matmul, checks off | {1e3*t_tri:.2f} ms | {t_tri/t_plain:.2f}x |",
                  f"| + fused accumulator ABFT | {1e3*t_fus:.2f} ms | {t_fus/t_plain:.2f}x |",
                  f"| + fused ABFT and stored-output check | {1e3*t_fst:.2f} ms | {t_fst/t_plain:.2f}x |"]
    lines += [f"| + Activation stats | {1e3*t_act:.2f} ms | {t_act/t_plain:.2f}x |",
              f"| Weight fingerprint, host hash (separate) | {1e3*t_fp:.2f} ms | {t_fp/t_plain:.2f}x of one pass |",
              f"| Weight digest on device (separate) | {1e3*t_dig:.2f} ms | {t_dig/t_plain:.2f}x of one pass |",
              f"| Canary known-answer run (separate) | {1e3*t_can:.2f} ms | {t_can/t_plain:.2f}x of one pass |", ""]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
