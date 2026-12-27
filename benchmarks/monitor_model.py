"""Run the whole ABFTMonitor on a real language model: false alarms, and what calibration costs.

Every Linear layer is checked, forward and backward, on clean WikiText-2 training steps.
Needs transformers and pyarrow, which sdcwatch itself does not use.

  python benchmarks/monitor_model.py --dtype bf16 --limit tight --model PATH --text DIR
"""
import argparse
import inspect
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_vabft as cv
from model_limits import windows
from sdcwatch import ABFTMonitor, EventLog
from sdcwatch import triton_abft as ta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=sorted(cv.DTYPES), default="bf16")
    ap.add_argument("--limit", choices=("standard", "tight"), default="tight")
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--calibration", type=int, default=8, help="batches")
    ap.add_argument("--test", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--forward-only", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dt, dev = cv.DTYPES[a.dtype], torch.device("cuda")
    ta._pick_config = lambda *args, **kw: cv.check_config()  # tuning time is not what this measures
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()
    text = {s: windows(tok, f"{a.text}/{s}-00000-of-00001.parquet", 0, n, a.tokens).to(dev)
            for s, n in (("validation", a.calibration), ("test", a.test))}

    def step(ids):
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(not a.forward_only):
            loss = model(ids[None], labels=ids[None]).loss.float()
            if not a.forward_only:
                (loss * (1024.0 if dt == torch.float16 else 1.0)).backward()

    log = EventLog()
    new = "limit" in inspect.signature(ABFTMonitor).parameters  # so that it also runs with sdcwatch 0.3.5
    mon = ABFTMonitor(model, log, fused=True, check_backward=not a.forward_only, **({"limit": a.limit} if new else {}))

    def steps(batches):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for ids in batches:
            step(ids)
            mon.flush()
        torch.cuda.synchronize()
        return time.perf_counter() - t

    steps(text["test"][:2])  # compiles the kernels
    alarms = {}
    for e in log.events:
        alarms[e.detector] = alarms.get(e.detector, 0) + 1
    log.clear()
    mon.start_calibration()
    cal = steps(text["validation"])
    limits = mon.finish_calibration()  # raises if the CPU check finds a wrong result
    cal_errors = len(log.events)
    run = steps(text["test"])
    checks = len(mon._slots) * a.test
    print(f"{os.path.basename(os.path.dirname(os.path.dirname(a.model)))} {a.dtype} {a.limit if new else '0.3.5'}: "
          f"{len(mon._mods)} layers, {len(mon._slots)} checks per step")
    print(f"  uncalibrated alarms in 2 steps: {alarms}")
    print(f"  calibration: {cal:.1f} s for {a.calibration} steps, checked steps take {run / a.test * a.calibration:.1f} s; "
          f"events {cal_errors}")
    print(f"  after calibration: {len(log.events)} false alarms in {checks} checks")
    for e in log.events[:8]:
        print(f"    {e}")
    if new and a.limit == "tight":
        tight = {k: limits[k] for k, v in mon.limits().items() if v["limit"] == "tight" and k in limits}
        print(f"  tight limit on {len(tight)} layers, widened by calibration on {sum(v > 1 for v in tight.values())}, "
              f"largest {max(tight.values()):.2f}")


if __name__ == "__main__":
    main()
