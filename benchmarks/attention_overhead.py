"""What does AttentionCheck cost in a forward pass?

GPU:  python benchmarks/attention_overhead.py --dtype bf16 --size medium

Times TinyGPT inference with and without AttentionCheck (every call checked,
and one call in 4), after calibrating its limits on clean runs. Prints a table
and saves results/attention_<dtype>_<size>.md.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import AttentionCheck, EventLog  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {"small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 8, 16, 8000, 256, 8),
         "large": (2048, 16, 16, 32000, 512, 4)}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--size", choices=list(SIZES), default="medium")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    torch.manual_seed(0)
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to("cuda", DTYPES[args.dtype]).eval()
    x = torch.randint(0, vocab, (batch, ctx), device="cuda")

    def timed(chk):
        def run():
            with torch.no_grad():
                model(x)
            if chk is not None:
                chk.flush()
        for _ in range(5):
            run()
        times = []
        for _ in range(args.reps):
            torch.cuda.synchronize()
            s = time.perf_counter()
            run()
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - s))
        return statistics.median(times)

    rows = [("plain PyTorch", timed(None), None, None)]
    for label, every in (("AttentionCheck, every call", 1), ("AttentionCheck, every=4", 4)):
        log = EventLog()
        chk = AttentionCheck(log, every=every)
        chk.start_calibration()
        timed(chk)
        limits = chk.finish_calibration()
        rows.append((label, timed(chk), len(log.events), max(limits.values())))
        chk.remove()
    base = rows[0][1]
    lines = [f"# AttentionCheck overhead: TinyGPT {args.size}, {args.dtype}, {torch.cuda.get_device_name()}, "
             f"inference, median of {args.reps}", "",
             "| Run | ms per forward | vs plain | false alarms | calibrated limit |", "|---|---|---|---|---|"]
    for label, ms, events, lim in rows:
        extra = "| - | - |" if events is None else f"| {events} | {lim:.2f} |"
        lines.append(f"| {label} | {ms:.2f} | {ms / base:.2f}x {extra}")
    text = "\n".join(lines) + "\n"
    print(text)
    out = args.out or f"results/attention_{args.dtype}_{args.size}.md"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
