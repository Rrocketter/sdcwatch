"""Where does the fused check's overhead go?

GPU:  python benchmarks/profile_overhead.py --dtype bf16 --size medium
      python benchmarks/profile_overhead.py --dtype bf16 --size medium --cuda-graph
Takes about 2 minutes each. --cuda-graph captures each forward pass in a CUDA graph
(as production inference servers do), which removes Python and launch overhead.
Prints a table and saves results/profile_<dtype>_<size>.md.

It runs the same forward pass four ways and splits the extra time into:
- matmul kernel slowdown from CHECK=True (in-kernel x . c),
- the finalize kernels (one per Linear, only with the store check),
- the stored-output re-read (finalize with STORE),
- host time (Python and kernel launches) that the GPU does not hide.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import ABFTMonitor, EventLog  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {"small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 8, 16, 8000, 256, 8),
         "large": (2048, 16, 16, 32000, 512, 4)}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def wall(fn, reps):
    fn(); torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        torch.cuda.synchronize(); s = time.perf_counter()
        fn(); torch.cuda.synchronize()
        t.append(time.perf_counter() - s)
    return 1e3 * statistics.median(t)


def gpu_times(fn, reps):
    """Per-forward GPU time by kernel group (ms), from the PyTorch profiler."""
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    out = defaultdict(float)
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = e.self_cuda_time_total
        if t <= 0:
            continue
        name = e.key
        if "_abft_linear_kernel" in name:
            g = "matmul (Triton)"
        elif "_abft_finalize_kernel" in name:
            g = "finalize"
        elif "gemm" in name.lower() or "cutlass" in name.lower() or "sm80" in name.lower() or "ampere" in name.lower():
            g = "matmul (cuBLAS)"
        else:
            g = "other kernels"
        out[g] += t / 1e3 / reps
    out["GPU busy total"] = sum(v for k, v in out.items())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--size", choices=list(SIZES), default="medium")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--cuda-graph", action="store_true", help="replay each forward pass from a CUDA graph")
    ap.add_argument("--limit", choices=("standard", "tight"), default="standard")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    dev = "cuda"
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    torch.manual_seed(0)
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to(dev, DTYPES[args.dtype]).eval()
    x = torch.randint(0, vocab, (batch, ctx), device=dev)

    def fwd():
        with torch.no_grad():
            model(x)

    mon = None

    def make_runner():
        if not args.cuda_graph:
            def run():
                fwd()
                if mon is not None:
                    mon.flush()
            return run
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):  # warm up: tunes tiles and allocates the workspace outside capture
                fwd()
        torch.cuda.current_stream().wait_stream(s)
        if mon is not None:
            mon.flush()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fwd()

        def run():
            g.replay()
            if mon is not None:
                mon.flush()
        return run

    rows = []
    configs = [("plain PyTorch", None), ("Triton, checks off", (False, False)),
               ("fused check", (True, False)), ("fused check + store re-read", (True, True))]
    for label, cfg in configs:
        if mon is not None:
            mon.remove()
            mon = None
        if cfg is not None:
            mon = ABFTMonitor(model, EventLog(), fused=True, check_store=cfg[1], tf32=args.tf32,
                              **({"limit": args.limit} if args.limit != "standard" else {}))
            mon.kernel_check = cfg[0]
            mon.layer_tau = {k: 1e9 for k in mon._slots}  # never log; timing only
        run = make_runner()
        run()  # tune tiles for every shape before timing
        rows.append((label, wall(run, args.reps), gpu_times(run, max(args.reps // 3, 5))))
    if mon is not None:
        mon.remove()

    n_lin = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    base = rows[0][1]
    groups = ["matmul (cuBLAS)", "matmul (Triton)", "finalize", "other kernels", "GPU busy total"]
    lines = [f"# Overhead profile: TinyGPT {args.size}, {args.dtype}{' TF32' if args.tf32 else ''}, {args.limit} limit, "
             f"{torch.cuda.get_device_name()}, {n_lin} Linear layers, median of {args.reps}"
             f"{', CUDA graph replay' if args.cuda_graph else ''}", "",
             "| Run | Wall ms | vs plain | " + " | ".join(f"GPU {g} ms" for g in groups) + " | Host-bound ms (wall - GPU busy) |",
             "|---|---|---|" + "---|" * (len(groups) + 1)]
    for label, w, g in rows:
        lines.append(f"| {label} | {w:.2f} | {w / base:.2f}x | " + " | ".join(f"{g.get(k, 0.0):.2f}" for k in groups)
                     + f" | {max(w - g['GPU busy total'], 0.0):.2f} |")
    off, chk, st = rows[1][2], rows[2][2], rows[3][2]
    lines += ["", "Split of the fused check's extra time (vs Triton, checks off):", "",
              f"- matmul kernel slowdown from CHECK=True: {chk['matmul (Triton)'] - off['matmul (Triton)']:+.2f} ms",
              f"- finalize kernels: {chk['finalize']:+.2f} ms ({1e3 * chk['finalize'] / n_lin:.1f} us per layer)",
              f"- store re-read (extra finalize time): {st['finalize'] - chk['finalize']:+.2f} ms",
              f"- extra wall time not explained by GPU work (host, launches, sync): "
              f"{(rows[2][1] - rows[1][1]) - (chk['GPU busy total'] - off['GPU busy total']):+.2f} ms", ""]
    text = "\n".join(lines)
    print(text)
    out = args.out or (f"results/profile_{args.dtype}{'_tf32' if args.tf32 else ''}_{args.size}"
                       f"{'_graph' if args.cuda_graph else ''}{'_tight' if args.limit == 'tight' else ''}.md")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        fh.write(text)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
