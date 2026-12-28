"""Burn-in: run the health check for hours, the way a new node should be tested.

A burn-in is a series of check cycles, back to back. Each cycle is one run of
the health check (every dtype and pattern by default) at one matrix size; the
sizes take turns, so the GPU sees different memory and cache pressure. The
first cycle at each size sets that size's limits from the clean noise, as the
check always does, and later cycles at that size keep them: a GPU that drifts
as it heats up cannot loosen its own limits.

Each cycle writes one JSON line (optional), and the burn-in stops at the first
failing cycle unless keep_going is set. Ctrl-C ends it with a summary of the
cycles that finished.
"""
from __future__ import annotations

import json
import signal
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .healthcheck import (PATTERNS, STATUS_TEXT, Report, device_label, format_report, run_check, skipped_groups,
                          status_text, verdict)
from .preflight import GPU, Plan, Problem, describe, make_plan

SIZES = (1024, 2048, 4096)


@dataclass
class BurninSummary:
    cycles: int = 0
    seconds: float = 0.0
    interrupted: bool = False
    failed_cycles: List[int] = field(default_factory=list)
    first_failure: Optional[dict] = None  # cycle, seconds since start, failing devices and reasons
    untested_cycles: List[int] = field(default_factory=list)  # no GPU failed, but one could not be tested
    first_untested: Optional[dict] = None  # the same for the first of these
    error: Optional[str] = None  # an error that ended the burn-in, not tied to one device
    notice: Optional[str] = None  # why the torch backend was used instead of the Triton kernel
    device_type: str = "cuda"  # what was tested: cuda (also ROCm), mps or cpu
    devices: Dict[int, dict] = field(default_factory=dict)  # per device: runs, failed cycles, sensor maxima

    @property
    def ok(self) -> bool:
        return not self.failed_cycles and not self.untested_cycles and self.error is None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def _cycle_record(cycle: int, rep: Report, elapsed: float) -> dict:
    return {
        "cycle": cycle, "size": rep.size, "elapsed_s": round(elapsed, 1), "ok": rep.ok,
        "dtype": rep.dtype, "patterns": rep.patterns, "limits": rep.limits, "limit_source": rep.threshold_source,
        "device_type": rep.device_type, "skipped": rep.skipped, "backend": rep.backend, "notice": rep.notice,
        "devices": [{
            "index": d.index, "name": d.name, "status": d.status, "runs": d.iterations,
            "tflops": round(d.tflops, 2), "max_ratio": d.max_ratio,
            "max_ratio_by_group": {g: s["max_ratio"] for g, s in d.by_pattern.items()},
            "reasons": d.reasons, "sensors": d.sensors,
        } for d in rep.devices],
    }


def _update(summary: BurninSummary, rec: dict) -> None:
    summary.device_type = rec["device_type"]
    for d in rec["devices"]:
        s = summary.devices.setdefault(d["index"], {"name": d["name"], "runs": 0, "failed_cycles": 0,
                                                     "untested_cycles": 0, "max_temp_c": None, "max_power_w": None})
        s["runs"] += d["runs"]
        s["failed_cycles"] += d["status"] == "fail"
        s["untested_cycles"] += d["status"] in STATUS_TEXT
        sens = d["sensors"] or {}
        for key, out in (("temp_c", "max_temp_c"), ("power_w", "max_power_w")):
            hi = (sens.get(key) or {}).get("max")
            if hi is not None:
                s[out] = hi if s[out] is None else max(s[out], hi)


def run_burnin(hours: float, cycle_seconds: float = 300.0, sizes: Sequence[int] = SIZES, dtype: str = "all",
               patterns: Optional[List[str]] = None, backend: str = "auto", device_type: Optional[str] = None,
               devices: Optional[List[int]] = None, keep_going: bool = False, jsonl: Optional[str] = None,
               inject_on: Optional[int] = None, inject_cycle: Optional[int] = None,
               on_cycle: Optional[Callable[[dict, Report], None]] = None,
               on_notice: Optional[Callable[[str], None]] = None) -> BurninSummary:
    """Run check cycles until `hours` have passed (a cycle that has started is finished).

    inject_on / inject_cycle (tests and demos): flip a bit on that device in that
    cycle, as `sdcwatch selftest` does.
    on_cycle(record, report) is called after each cycle.
    on_notice(text) is called once if the Triton kernel does not compile and the torch
    backend takes over. The backend is picked at the start. A GPU that shows a fault in the
    tiny run at the start fails every cycle.
    """
    if hours <= 0 or cycle_seconds <= 0 or not sizes:
        raise ValueError("hours and cycle_seconds must be positive, and sizes not empty")
    patterns = list(patterns or PATTERNS)
    summary = BurninSummary()
    limits: Dict[int, Dict[str, float]] = {}
    plans: Dict[int, Plan] = {}
    faults: Dict[int, Problem] = {}  # GPUs with a fault in a tiny run: no later cycle may forget them

    def plan_for(size: int) -> Plan:
        old = plans.get(size)
        if old is None or any(p.kind != GPU for p in old.problems.values()):  # a GPU without memory gets another try
            plans[size] = new = make_plan(backend, device_type, devices, dtype, size)
            if old is not None and old.backend.name != new.backend.name:
                limits.pop(size, None)  # they belong to the other backend
            faults.update({i: p for i, p in new.problems.items() if p.kind == GPU})
            if new.notice and summary.notice is None:
                summary.notice = new.notice
                if on_notice is not None:
                    on_notice(new.notice)
        plans[size].problems.update(faults)
        return plans[size]

    for size in sizes:  # refuse a size with nothing to test now, not hours into the run
        plan = plan_for(size)
        if plan.usable:
            skipped_groups(plan.backend, plan.usable, size, plan.dtypes, patterns, plan.unsupported)
    start = time.time()
    out = open(jsonl, "a") if jsonl else None
    # SIGTERM (what systemd, Kubernetes and Slurm send to stop a job) ends the
    # burn-in like Ctrl-C: the cycle stops, and the summary is still returned.
    old_term = None
    if threading.current_thread() is threading.main_thread():
        old_term = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while time.time() - start < hours * 3600:
            cycle = summary.cycles
            size = sizes[cycle % len(sizes)]
            try:
                plan = plan_for(size)
                rep = run_check(seconds=cycle_seconds, size=size, patterns=patterns, limits=limits.get(size),
                                inject_on=inject_on if cycle == inject_cycle else None, plan=plan)
            except Exception as e:
                if cycle == 0:
                    raise
                summary.error = f"cycle {cycle} (size {size}) could not run: {describe(e)}"  # keep what was found
                break
            if size not in limits and rep.ok:
                limits[size] = dict(rep.limits)  # calibrated on a clean cycle: keep for this size
            elapsed = time.time() - start
            rec = _cycle_record(cycle, rep, elapsed)
            summary.cycles += 1
            _update(summary, rec)
            if out is not None:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            if on_cycle is not None:
                on_cycle(rec, rep)
            if not rep.ok:
                first = {"cycle": cycle, "size": size, "seconds_since_start": round(elapsed, 1),
                         "devices": {d.index: d.reasons for d in rep.devices
                                     if d.status == "fail" or not rep.failed and d.status != "pass"}}
                if rep.failed:
                    summary.failed_cycles.append(cycle)
                    summary.first_failure = summary.first_failure or first
                else:
                    summary.untested_cycles.append(cycle)
                    summary.first_untested = summary.first_untested or first
                if not keep_going:
                    break
    except KeyboardInterrupt:
        summary.interrupted = True
    finally:
        summary.seconds = time.time() - start
        if out is not None:
            out.close()
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    return summary


def format_cycle(rec: dict, rep: Report) -> str:
    """One line per passing cycle; the full report for a failing one."""
    m, s = divmod(int(rec["elapsed_s"]), 60)
    h, m = divmod(m, 60)
    parts = [f"cycle {rec['cycle']:>3}  size {rec['size']:>5}  {h:d}:{m:02d}:{s:02d}"]
    for d in rec["devices"]:
        temp = ((d["sensors"] or {}).get("temp_c") or {}).get("max")
        parts.append(f"{device_label(rep.device_type, d['index'])} {status_text(d['status'])} {d['tflops']:.1f} TFLOP/s"
                     + (f" {temp:.0f}C" if temp is not None else ""))
    if rep.skipped:
        parts.append(f"(not tested: {', '.join(rep.skipped)})")
    line = "  ".join(parts)
    return line if rep.ok else line + "\n" + format_report(rep)


def format_summary(s: BurninSummary) -> str:
    h = s.seconds / 3600
    stopped = " (stopped early by Ctrl-C or SIGTERM)" if s.interrupted else ""
    lines = ["", f"Burn-in: {s.cycles} cycles in {h:.2f} h{stopped}"]
    for i, d in sorted(s.devices.items()):
        extra = []
        if d["max_temp_c"] is not None:
            extra.append(f"max {d['max_temp_c']:.0f} C")
        if d["max_power_w"] is not None:
            extra.append(f"max {d['max_power_w']:.0f} W")
        lines.append(f"  {device_label(s.device_type, i)} {d['name']}: {d['runs']} runs, "
                     f"{d['failed_cycles']} failed cycles"
                     + (f", {d['untested_cycles']} cycles not tested" if d["untested_cycles"] else "")
                     + (", " + ", ".join(extra) if extra else ""))
    failed = sum(d["failed_cycles"] > 0 for d in s.devices.values())
    untested = sum(d["untested_cycles"] > 0 and not d["failed_cycles"] for d in s.devices.values())
    result = verdict(s.device_type, len(s.devices), failed, untested)
    if s.notice:
        lines.append(f"NOTE: {s.notice}")
    if s.error:
        lines.append(f"Stopped by an error: {s.error}")
    if s.first_failure or s.first_untested:
        f = s.first_failure or s.first_untested
        lines.append(f"First {'failure' if s.first_failure else 'cycle that could not finish'}: cycle {f['cycle']} (size {f['size']}), {f['seconds_since_start'] / 60:.1f} min "
                     f"after the start, on {', '.join(device_label(s.device_type, i) for i in f['devices'])}.")
        lines.append(f"{'FAILED' if s.first_failure else 'NOT FINISHED'}: {result} See the cycle report above.")
    elif s.error:
        lines.append("NOT FINISHED: the burn-in stopped early. This is not a pass.")
    elif s.cycles:
        lines.append(f"PASSED: every cycle passed. {result}")
    return "\n".join(lines)
