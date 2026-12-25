"""Does `sdcwatch replay` tell healthy GPUs from faulty ones on real hardware?

    python scripts/replay_check.py --dir /tmp

1. Controls. A fault injected once while a job runs must end as WRONG AT CAPTURE
   (exit code 3). A fault simulated on one GPU during replay must end as FAIL
   (exit code 1) and name that GPU. Without these, a clean result means nothing.
2. Clean jobs. Small training jobs in every dtype, through plain PyTorch and
   through the monitor's kernel, save about 1,800 captures. Replay runs them in a
   new process on all GPUs, the way a user would. Everything that is not a PASS is
   a false result. Two kinds matter: INCONCLUSIVE on the torch path, and WRONG AT
   CAPTURE or FAIL, which accuse a healthy GPU.
3. Each GPU alone must give the same bits as all GPUs together.

Some jobs multiply inputs that cancel, where a healthy GPU is furthest from the
exact answer. Every fourth step of a job uses a smaller batch, so the kernel also meets shapes
that it has not tuned yet. Exits with 1 if a control fails, a healthy GPU is
accused, any capture is not a PASS, a job saves fewer captures than it should, or
bits differ in step 3.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sdcwatch import ABFTMonitor, Capture, EventLog, Fault, FaultInjector  # noqa: E402
from sdcwatch import replay as rp  # noqa: E402
from sdcwatch.capture import gpu_identity  # noqa: E402
from sdcwatch.inject import flip_bit  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
LAYERS = ["blocks.1.qkv", "blocks.1.proj", "blocks.1.fc1", "blocks.1.fc2"]
SIZES = {"small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 4, 16, 8000, 256, 8)}
# name, job options, size, steps (4 captures per step)
CLEAN = [
    ("torch bf16", ["--dtype", "bf16"], "small", 32),
    ("torch fp16", ["--dtype", "fp16"], "small", 32),
    ("torch fp32", ["--dtype", "fp32"], "small", 32),
    ("torch fp32 tf32", ["--dtype", "fp32", "--tf32"], "small", 32),
    ("torch bf16 autocast", ["--dtype", "bf16", "--autocast"], "small", 32),
    ("torch bf16 second stream", ["--dtype", "bf16", "--stream"], "small", 32),
    ("kernel bf16", ["--dtype", "bf16", "--fused"], "small", 32),
    ("kernel fp16", ["--dtype", "fp16", "--fused"], "small", 32),
    ("kernel fp32 tf32", ["--dtype", "fp32", "--tf32", "--fused"], "small", 32),
    ("torch bf16 cancelling", ["--dtype", "bf16", "--cancel"], "small", 32),
    ("torch fp16 cancelling", ["--dtype", "fp16", "--cancel"], "small", 32),
    ("torch fp32 tf32 cancelling", ["--dtype", "fp32", "--tf32", "--cancel"], "small", 32),
    ("kernel bf16 cancelling", ["--dtype", "bf16", "--cancel", "--fused"], "small", 32),
    ("kernel fp16 cancelling", ["--dtype", "fp16", "--cancel", "--fused"], "small", 32),
    ("torch bf16 medium", ["--dtype", "bf16"], "medium", 6),
    ("kernel bf16 medium", ["--dtype", "bf16", "--fused"], "medium", 6),
]


class Cancelling(torch.nn.Module):
    """Four layers whose weights sum to about zero per output, fed inputs with a large mean.

    sum |x||w| is then far larger than the output, which is the hard case for the
    rounding bound and for cuBLAS adding partial sums in bf16 or fp16.
    """
    OFFSETS = (3, 10, 30, 100)

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(1024, 768) for _ in self.OFFSETS)
        with torch.no_grad():
            for m in self.layers:
                m.weight -= m.weight.mean(1, keepdim=True)

    def forward(self, x):
        return [m(x + o) for m, o in zip(self.layers, self.OFFSETS)]


def cancelling_job(args, dtype) -> int:
    model = Cancelling().to("cuda", dtype)
    names = [f"layers.{i}" for i in range(4)]
    mon = None
    if args.fused:
        mon = ABFTMonitor(model, EventLog(), fused=True)
        mon.start_calibration()
        with torch.no_grad():
            for _ in range(10):
                model(torch.randn(512, 1024, device="cuda", dtype=dtype))
        mon.finish_calibration()
    cap = Capture(model, names, args.out, every=1, monitor=mon, max_captures=10 ** 6)
    for s in range(1, args.steps + 1):
        with torch.no_grad():
            model(torch.randn(384 if s % 4 == 0 else 512, 1024, device="cuda", dtype=dtype))
        cap.step()
    cap.close()
    print("skipped:", cap.skipped) if cap.skipped else None
    return 1 if cap.skipped else 0


# ---------------------------------------------------------------- the job (its own process, one GPU)
def job(args) -> int:
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.manual_seed(args.seed)
    dtype = DTYPES[args.dtype]
    if args.cancel:
        return cancelling_job(args, dtype)
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    model = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to(
        "cuda", torch.float32 if args.autocast else dtype)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    side = torch.cuda.Stream() if args.stream else None

    def data(b=batch, t=ctx):
        return torch.randint(0, vocab, (b, t), device="cuda")

    mon = None
    if args.fused or args.fault:
        mon = ABFTMonitor(model, EventLog(), fused=args.fused)
        mon.start_calibration()
        with torch.no_grad():
            for _ in range(10):
                model(data())
        mon.finish_calibration()
    cap = Capture(model, LAYERS, args.out, every=None if args.fault else 1, monitor=mon, max_captures=10 ** 6)
    for s in range(1, args.steps + 1):
        x = data(batch - 1, ctx - 16) if s % 4 == 0 else data()
        if side is not None:  # a data loader or logger that uses the GPU at the same time
            with torch.cuda.stream(side):
                z = torch.randn(512, 512, device="cuda", dtype=dtype)
                for _ in range(20):
                    z = z @ z * 1e-3
        fault = None
        if args.fault and s == 3:
            kind = "accumulator" if args.fused else "activation"
            fault = FaultInjector(model, Fault(kind, "blocks.1.fc1", 4321, {"fp32": 30, "bf16": 14, "fp16": 14}[args.dtype]
                                               if kind == "activation" else 29)).__enter__()
        with torch.autocast("cuda", dtype, enabled=args.autocast):
            logits = model(x)
        if fault is not None:
            fault.__exit__()
        F.cross_entropy(logits.float().reshape(-1, vocab), x.reshape(-1)).backward()
        cap.step()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if mon is not None:
            mon.refresh(model)
    cap.close()
    if cap.skipped:
        print("skipped:", cap.skipped)
        return 1
    return 0


def start_job(out, options, size, steps, gpu) -> subprocess.Popen:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--job", "--out", out, "--size", size,
                             "--steps", str(steps), *options], env=env)


def replay(path, seconds, gpus=None):
    """`sdcwatch replay` in a new process: (exit code, report)."""
    out = path + f"-replay-{gpus or 'all'}.json"
    r = subprocess.run([sys.executable, "-m", "sdcwatch", "replay", path, "--seconds", str(seconds), "--json", out,
                        *(["--gpus", gpus] if gpus else [])], cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(out):
        raise SystemExit(f"replay wrote no report (exit code {r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    with open(out) as fh:
        return r.returncode, json.load(fh)


# ---------------------------------------------------------------- 1. controls
def one_time_faults(tmp, gpus) -> int:
    print("\n## A fault that happened once, while the job ran (must be exit code 3, WRONG AT CAPTURE)")
    bad = 0
    todo = [(dt, fused) for fused in (False, True) for dt in DTYPES]
    for i in range(0, len(todo), len(gpus)):
        jobs = []
        for (dt, fused), gpu in zip(todo[i:], gpus):
            out = os.path.join(tmp, f"once-{dt}-{'kernel' if fused else 'torch'}")
            jobs.append((out, start_job(out, ["--dtype", dt, "--fault", *(["--fused"] if fused else [])], "small", 5, gpu)))
        for out, p in jobs:
            if p.wait():
                raise SystemExit(f"the job for {out} failed")
            code, rep = replay(out, 4)
            hit = [c["status"] for c in rep["captures"] if (c["step"], c["layer"]) == (3, "blocks.1.fc1")]
            # the bad output can make the job diverge, and then the monitor flags its NaNs as well
            rest = collections.Counter(c["status"] for c in rep["captures"])
            rest.subtract(hit)
            ok = code == 3 and hit == [rp.WRONG_AT_CAPTURE] and set(+rest) <= {rp.INCONCLUSIVE}
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {os.path.basename(out):<18} exit {code}, {hit}, later calls: {dict(+rest)}")
    return bad


def faulty_gpu(tmp) -> int:
    print("\n## A GPU that is wrong during replay (must be exit code 1 and name only that GPU)")
    n = torch.cuda.device_count()
    target, bad, real = n - 1, 0, dict(rp.PATHS)
    if n < 3:
        print("fewer than 3 GPUs: a low bit that only the vote can see cannot be pinned on one GPU, so it is left out")
    # what happens on the faulty GPU: which bit flips, on one run in how many
    kinds = [("large error, every run", 14, 1), ("lowest bit, one run in 50", 0, 50)]
    kinds += [("lowest bit, every run", 0, 1)] if n >= 3 else []
    for dt in ("bf16",):
        path = os.path.join(tmp, f"once-{dt}-kernel")
        for label, bit, one_in in kinds:
            for name in real:
                calls = collections.Counter()

                def broken(c, t, fn=real[name]):
                    y = fn(c, t)
                    if t["index"] == target:
                        calls["n"] += 1
                        if calls["n"] % one_in == 0:
                            y = y.contiguous().clone()
                            flip_bit(y, 777, bit)
                    return y
                rp.PATHS.update(real)
                rp.PATHS[name] = broken
                rep = rp.run_replay(path, seconds=2)
                named = sorted({r.index for c in rep.captures for r in c.runs if r.reasons})
                ok = rep.exit_code == 1 and named == [target]
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {name:<6} {label:<26} exit {rep.exit_code}, named {named}, faulty {target}")
    rp.PATHS.update(real)
    return bad


# ---------------------------------------------------------------- 2. and 3. healthy GPUs
def clean(tmp, gpus, per_capture) -> int:
    print("\n## Healthy GPUs")
    accused, totals, solo = 0, collections.Counter(), []
    reasons = collections.Counter()
    steps = {c[0]: c[3] for c in CLEAN}
    print(f"{'job':<28} {'captures':>8} {'PASS':>5} {'INCONCL.':>8} {'accused':>8}  excess median/worst")
    for i in range(0, len(CLEAN), len(gpus)):
        jobs = []
        for (name, options, size, n_steps), gpu in zip(CLEAN[i:], gpus):
            out = os.path.join(tmp, name.replace(" ", "-"))
            jobs.append((name, out, start_job(out, [*options, "--seed", str(i)], size, n_steps, gpu)))
        done = [(name, out, p.wait()) for name, out, p in jobs]
        for name, out, code in done:
            if code:
                raise SystemExit(f"the job {name!r} failed")
            n = len([d for d in os.listdir(out) if d[0].isdigit()])
            if n != 4 * steps[name]:
                raise SystemExit(f"the job {name!r} saved {n} captures, not {4 * steps[name]}")
            code, rep = replay(out, per_capture * n)
            by = collections.Counter(c["status"] for c in rep["captures"])
            other = n - by[rp.PASS] - by[rp.INCONCLUSIVE]
            accused += other
            totals += collections.Counter({"captures": n, "pass": by[rp.PASS], "inconclusive": by[rp.INCONCLUSIVE],
                                           "other": other})
            for c in rep["captures"]:
                for d in c["details"]:
                    reasons[f"{name}, {c['status']}: {d.split('[')[0][:150]}"] += 1
            for d in rep["damaged"]:
                reasons[f"{name}, damaged: {d}"] += 1
            med = sorted(c["excess_median"] for c in rep["captures"])[len(rep["captures"]) // 2]
            print(f"{name:<28} {n:>8} {by[rp.PASS]:>5} {by[rp.INCONCLUSIVE]:>8} {other:>8}  "
                  f"{med:.2f} / {max(c['excess_worst'] for c in rep['captures']):.2f}   exit {code}", flush=True)
            if name in ("torch bf16", "kernel bf16"):
                solo.append((name, out, rep))
    print("total:", dict(totals))
    print(f"accused {accused}, inconclusive {totals['inconclusive']}, of {totals['captures']} captures "
          f"from {len(CLEAN)} jobs on {torch.cuda.device_count()} GPUs")
    for r, k in reasons.most_common(20):
        print(f"  {k}x {r}")

    print("\n## Each GPU alone against all GPUs together")
    differ = 0
    for name, out, together in solo:
        want = {(c["name"], r["path"], r["index"]): r["digest"] for c in together["captures"] for r in c["runs"]}
        for g in range(torch.cuda.device_count()):
            code, rep = replay(out, 5, str(g))
            got = {(c["name"], r["path"], r["index"]): r["digest"] for c in rep["captures"] for r in c["runs"]}
            bad = sum(not v or want[k] != v for k, v in got.items())  # no digest: it did not run
            bad += len(together["captures"]) * len({k[1] for k in want}) - len(got)
            differ += bad
            print(f"{name:<12} GPU {g} alone: {len(got)} outputs, {bad} with other bits, exit {code}, "
                  f"{dict(collections.Counter(c['status'] for c in rep['captures']))}")
    return accused + totals["inconclusive"] + differ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="where the temporary captures go (about 6 GB)")
    ap.add_argument("--per-capture", type=float, default=0.1, help="seconds of repeated runs per capture")
    ap.add_argument("--only", default="", help="run only the clean jobs whose name contains this, and no controls")
    ap.add_argument("--job", action="store_true", help=argparse.SUPPRESS)
    for flag in ("--tf32", "--autocast", "--stream", "--fused", "--fault", "--cancel"):
        ap.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16", help=argparse.SUPPRESS)
    ap.add_argument("--size", choices=list(SIZES), default="small", help=argparse.SUPPRESS)
    ap.add_argument("--steps", type=int, default=32, help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.job:
        return job(args)
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if gpus == [""]:
        gpus = [str(i) for i in range(torch.cuda.device_count())]
    ids = [gpu_identity(torch.device("cuda", i)) for i in range(torch.cuda.device_count())]
    print("GPUs:", ids)
    if not ids or any(g["uuid"] is None for g in ids):
        raise SystemExit("needs GPUs and a PyTorch that reports their UUIDs: without them every replay is INCONCLUSIVE")
    CLEAN[:] = [c for c in CLEAN if args.only in c[0]]
    if not CLEAN:
        raise SystemExit(f"no job is called {args.only!r}")
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp:
        bad = 0 if args.only else one_time_faults(tmp, gpus) + faulty_gpu(tmp)
        bad += clean(tmp, gpus, args.per_capture)
    print("\nresult:", ("OK" + (" (controls not run)" if args.only else "")) if not bad else f"{bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
