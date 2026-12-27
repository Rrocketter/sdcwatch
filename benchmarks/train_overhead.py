"""What does ABFTMonitor cost in a training step?

GPU:  python benchmarks/train_overhead.py --dtype bf16 --size medium

One step is forward, backward, an SGD update and monitor.refresh() (the weights
change every step, so the stored checksums must follow). Compares plain PyTorch
with the fused forward check, and with the forward and backward checks.
Prints a table and saves results/train_<dtype>_<size>.md.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import ABFTMonitor, EventLog  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {"small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 8, 16, 8000, 256, 8),
         "large": (2048, 16, 16, 32000, 512, 4)}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--size", choices=list(SIZES), default="medium")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--limit", choices=("standard", "tight"), default="standard")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    torch.manual_seed(0)
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to("cuda", DTYPES[args.dtype])
    opt = torch.optim.SGD(model.parameters(), lr=1e-6)
    x = torch.randint(0, vocab, (batch, ctx), device="cuda")
    y = torch.randint(0, vocab, (batch, ctx), device="cuda")
    rows = []
    for label, mode in (("plain PyTorch", None), ("forward check", False), ("forward + backward check", True)):
        mon = None
        if mode is not None:
            mon = ABFTMonitor(model, EventLog(), fused=True, check_backward=mode,
                              **({"limit": args.limit} if args.limit != "standard" else {}))
            mon.layer_tau = {k: 1e9 for k in mon._slots}  # never log; timing only

        def step():
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x).float().reshape(-1, vocab), y.reshape(-1)).backward()
            opt.step()
            if mon is not None:
                mon.refresh(model)
                mon.flush()

        for _ in range(3):  # tunes tiles for every shape
            step()
        times = []
        for _ in range(args.reps):
            torch.cuda.synchronize()
            s = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - s))
        rows.append((label, statistics.median(times)))
        if mon is not None:
            mon.remove()
    base = rows[0][1]
    lines = [f"# Training step overhead: TinyGPT {args.size}, {args.dtype}, {args.limit} limit, {torch.cuda.get_device_name()}, "
             f"median of {args.reps}", "", "| Run | ms per step | vs plain |", "|---|---|---|"]
    lines += [f"| {label} | {ms:.2f} | {ms / base:.2f}x |" for label, ms in rows]
    text = "\n".join(lines) + "\n"
    print(text)
    out = args.out or f"results/train_{args.dtype}_{args.size}{'_tight' if args.limit == 'tight' else ''}.md"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
