"""What does sdcwatch.Capture cost in a training step?

GPU:  python benchmarks/capture_overhead.py --dtype bf16 --size medium

One step is forward, backward and an SGD update, plus refresh() and flush() when
the monitor is on. Four layers are captured. The rows take turns, so that a busy
host slows all of them alike:

- plain PyTorch
- monitor: the fused forward check, read once per step
- monitor + capture: the mismatch trigger armed on four layers, nothing saved
- capture, scheduled: every=N without a monitor, on the steps that save nothing

It also times the steps that do save, and reports peak GPU memory.
Prints a table and saves results/capture_<dtype>_<size>.md.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import ABFTMonitor, Capture, EventLog  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {"small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 8, 16, 8000, 256, 8),
         "large": (2048, 16, 16, 32000, 512, 4)}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
LAYERS = ["blocks.1.qkv", "blocks.1.proj", "blocks.1.fc1", "blocks.1.fc2"]
ROWS = ("plain PyTorch", "monitor", "monitor + capture", "capture, scheduled")
NEVER = 10 ** 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--size", choices=list(SIZES), default="medium")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=8, help="timed steps per row and round")
    ap.add_argument("--dir", default=None, help="where the temporary captures go")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    torch.manual_seed(0)
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to("cuda", DTYPES[args.dtype])
    opt = torch.optim.SGD(model.parameters(), lr=1e-6)
    x = torch.randint(0, vocab, (batch, ctx), device="cuda")
    y = torch.randint(0, vocab, (batch, ctx), device="cuda")

    def step(mon=None, cap=None):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x).float().reshape(-1, vocab), y.reshape(-1)).backward()
        if cap is not None:
            cap.step()
        opt.step()
        if mon is not None:
            mon.refresh(model)
            if cap is None:  # cap.step() reads the monitor itself
                mon.flush()

    def timed(*a):
        torch.cuda.synchronize()
        s = time.perf_counter()
        step(*a)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - s)

    times = {r: [] for r in ROWS}
    saving, peak = [], {}
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp:
        for rnd in range(args.rounds + 1):  # round 0 warms up and is not counted
            for row in ROWS:
                mon = cap = None
                if row.startswith("monitor"):
                    mon = ABFTMonitor(model, EventLog(), fused=True)
                    mon.layer_tau = {k: 1e9 for k in mon._slots}  # never flags; timing only
                if "capture" in row:
                    cap = Capture(model, LAYERS, os.path.join(tmp, f"{rnd}-{row[:4]}"), monitor=mon,
                                  every=NEVER if mon is None else None)
                for _ in range(2):
                    step(mon, cap)
                torch.cuda.reset_peak_memory_stats()
                got = [timed(mon, cap) for _ in range(args.reps)]
                if rnd:
                    times[row] += got
                    peak[row] = torch.cuda.max_memory_allocated() / 2 ** 20
                if rnd and row == ROWS[3]:
                    cap.every = 1
                    saving.append(timed(mon, cap))
                    if len(cap._existing()) != len(LAYERS):
                        raise SystemExit(f"a capture was not saved, so its time means nothing: {cap.skipped}")
                if cap is not None:
                    cap.close()
                if mon is not None:
                    mon.remove()
    med = {r: statistics.median(t) for r, t in times.items()}
    base = med[ROWS[0]]
    lines = [f"# Capture overhead in training: TinyGPT {args.size}, {args.dtype}, {torch.cuda.get_device_name()}, "
             f"median of {args.rounds * args.reps} steps, 4 layers captured", "",
             "| Run | ms per step | middle half | vs plain | peak GPU memory |", "|---|---|---|---|---|"]
    for r in ROWS:
        q = statistics.quantiles(times[r], n=4)
        lines.append(f"| {r} | {med[r]:.2f} | {q[0]:.2f} to {q[2]:.2f} | {med[r] / base:.2f}x | {peak[r]:.0f} MiB |")
    lines += ["", f"A step that saves all 4 layers: {statistics.median(saving):.0f} ms, {statistics.median(saving) - base:.0f} ms "
              f"more than a plain step (median of {len(saving)})."]
    text = "\n".join(lines) + "\n"
    print(text)
    out = args.out or f"results/capture_{args.dtype}_{args.size}.md"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
