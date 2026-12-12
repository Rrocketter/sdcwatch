"""Active health check: a few minutes of checked matmuls on every GPU.

Each GPU runs the same fixed set of matrix multiplications over and over until
the time budget runs out. Three independent checks look at every result:

1. Checksum. The row sums of the output must match x . c, where c holds the
   column sums of the weights. A wrong multiply or add anywhere in a row moves
   the row sum (algorithm-based fault tolerance, ABFT).
2. Repeatability. The kernel config is fixed, so the same inputs must give
   bit-identical outputs every time. Any change between runs is a fault.
3. Cross-GPU vote. GPUs of the same model run the same kernel on the same
   inputs, so they must agree bit for bit. With 3 or more, the odd one out is
   named. With 2 that disagree, both are flagged for a human to look at.

The check only reads and writes its own GPU memory. It needs no root access
and changes nothing on the machine.
"""
from __future__ import annotations

import hashlib
import platform
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

from . import __version__
from .backends import Backend, DeviceInfo, InjectedFault, get_backend

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
N_PATTERNS = 4
CALIBRATION_MARGIN = 64.0   # limit = this x the clean checksum noise measured at the start
MAX_THRESHOLD = 8.0         # never looser than this
MIN_THRESHOLD = 1e-4        # if clean runs are exact, still allow fp32 noise


@dataclass
class DeviceResult:
    index: int
    name: str
    iterations: int = 0
    seconds: float = 0.0
    tflops: float = 0.0
    max_ratio: float = 0.0
    checksum_failures: int = 0
    repeat_mismatches: int = 0
    digests: List[str] = field(default_factory=list)
    status: str = "pass"
    reasons: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class Report:
    sdcwatch_version: str
    backend: str
    dtype: str
    size: int
    seconds_budget: float
    threshold: float
    started_at: float
    host: Dict[str, str]
    devices: List[DeviceResult]
    injected_on: Optional[int] = None
    clean_noise: Optional[float] = None
    threshold_source: str = "fixed"

    @property
    def ok(self) -> bool:
        return all(d.status == "pass" for d in self.devices)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def _patterns(size: int, dtype: torch.dtype) -> List[tuple]:
    """Fixed inputs, made on the CPU so every GPU gets the same bits."""
    out = []
    for p in range(N_PATTERNS):
        g = torch.Generator().manual_seed(1234 + p)
        scale = 16.0 if p == N_PATTERNS - 1 else 1.0  # one pattern with larger exponents
        x = (torch.randn(size, size, generator=g) * scale).to(dtype)
        w = (torch.randn(size, size, generator=g) / size ** 0.5).to(dtype)
        out.append((x, w))
    return out


def _digest(y: torch.Tensor) -> str:
    raw = y.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    iv = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[a.dtype]
    return torch.equal(a.view(iv), b.view(iv))


def _run_device(backend: Backend, dev: DeviceInfo, patterns, deadline: float, threshold: float,
                inject: bool, size: int, result: DeviceResult) -> None:
    try:
        if dev.torch_device.type == "cuda":
            torch.cuda.set_device(dev.torch_device)
        data = []
        for x, w in patterns:
            xd, wd = x.to(dev.torch_device), w.to(dev.torch_device)
            data.append((xd, wd, backend.prepare(wd)))
        golden: List[Optional[torch.Tensor]] = [None] * len(data)
        start = time.perf_counter()
        it = 0
        while True:
            p = it % len(data)
            xd, wd, st = data[p]
            fault = None
            if inject and it == len(data) + 1:  # after every pattern has its reference output
                bit = 28 if (backend.name == "triton" or xd.dtype == torch.float32) else 13
                fault = InjectedFault(row=size // 3, col=size // 5, bit=bit)
            y, ratio = backend.checked_matmul(xd, wd, st, fault)
            result.max_ratio = max(result.max_ratio, ratio)
            if not ratio <= threshold:  # also true for NaN
                result.checksum_failures += 1
            if golden[p] is None:
                golden[p] = y.clone()
            elif not _same_bits(y, golden[p]):
                result.repeat_mismatches += 1
            it += 1
            if it >= 2 * len(data) and time.time() >= deadline:
                break
        backend.synchronize(dev.torch_device)
        result.seconds = time.perf_counter() - start
        result.iterations = it
        result.tflops = 2.0 * size ** 3 * it / max(result.seconds, 1e-9) / 1e12
        result.digests = [_digest(g) for g in golden]
    except Exception as e:  # report the error, keep checking the other devices
        result.error = f"{type(e).__name__}: {e}"


def _warmup(backend: Backend, devs: List[DeviceInfo], patterns) -> tuple:
    """Run every pattern once per device, one device at a time, before the timed run.

    Two jobs:
    1. The first call on each GPU compiles the Triton kernel. Doing that from
       several threads at once can race in Triton's compile cache, so it happens
       here, in order, on the main thread, and outside the time budget.
    2. It measures the clean checksum noise. The kernel config is fixed, so a
       healthy GPU gives the exact same ratio for a pattern on every run, and the
       noise measured here is the noise for the whole check.

    Returns (errors, noise): devices that failed with the error, and each
    device's worst clean ratio.
    """
    errors: Dict[int, str] = {}
    noise: Dict[int, float] = {}
    for d in devs:
        try:
            if d.torch_device.type == "cuda":
                torch.cuda.set_device(d.torch_device)
            worst = 0.0
            for x, w in patterns:
                xd, wd = x.to(d.torch_device), w.to(d.torch_device)
                _, ratio = backend.checked_matmul(xd, wd, backend.prepare(wd))
                worst = max(worst, ratio) if ratio == ratio else float("inf")
            backend.synchronize(d.torch_device)
            noise[d.index] = worst
        except Exception as e:
            errors[d.index] = f"{type(e).__name__}: {e}"
    return errors, noise


def _calibrate(noise: Dict[int, float]) -> float:
    """Checksum limit from the clean noise of all devices.

    Uses the median device, so one faulty GPU cannot loosen the limit for the
    others. The noise estimate in the kernel grows with matrix size much faster
    than the real rounding error does, so a fixed limit that is safe for small
    matrices misses real faults at size 2048. A limit tied to the measured noise
    works at any size.
    """
    finite = sorted(v for v in noise.values() if v == v and v != float("inf"))
    if not finite:
        return MAX_THRESHOLD
    median = finite[len(finite) // 2]
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, CALIBRATION_MARGIN * median))


def _cross_device_vote(results: List[DeviceResult]) -> None:
    by_model: Dict[str, List[DeviceResult]] = defaultdict(list)
    for r in results:
        if r.error is None and r.digests:
            by_model[r.name].append(r)
    for group in by_model.values():
        if len(group) < 2:
            continue
        for p in range(len(group[0].digests)):
            counts: Dict[str, int] = defaultdict(int)
            for r in group:
                counts[r.digests[p]] += 1
            if len(counts) == 1:
                continue
            top, n = max(counts.items(), key=lambda kv: kv[1])
            if n > len(group) // 2:
                for r in group:
                    if r.digests[p] != top:
                        r.reasons.append(f"pattern {p}: output differs from the other {n} GPUs of this model")
            else:
                others = ", ".join(str(r.index) for r in group)
                for r in group:
                    r.reasons.append(f"pattern {p}: GPUs {others} disagree and there is no majority")


def run_check(seconds: float = 120.0, size: Optional[int] = None, dtype: str = "bf16",
              backend: str = "auto", device_type: Optional[str] = None,
              devices: Optional[List[int]] = None, threshold: Optional[float] = None,
              inject_on: Optional[int] = None) -> Report:
    """Run the health check on every visible device (or the listed ones).

    threshold: checksum limit in fp32 noise units. None (default) sets it from
    the clean noise measured at the start (64x the median device, at most 8).
    """
    be = get_backend(backend, device_type)
    devs = be.devices()
    if devices is not None:
        devs = [d for d in devs if d.index in devices]
    if not devs:
        raise RuntimeError(f"no devices found for backend {be.name!r}")
    if size is None:
        size = 2048 if devs[0].torch_device.type == "cuda" else 256
    if be.name == "triton" and devs[0].torch_device.type == "cpu":
        size = min(size, 128)  # Triton interpreter: correctness only
    patterns = _patterns(size, DTYPES[dtype])
    results = [DeviceResult(d.index, d.name) for d in devs]
    warm_errors, noise = _warmup(be, devs, patterns)
    source = "fixed"
    if threshold is None:
        threshold, source = _calibrate(noise), "calibrated"
    clean_noise = sorted(noise.values())[len(noise) // 2] if noise else None
    started = time.time()
    deadline = started + seconds
    threads = [threading.Thread(target=_run_device,
                                args=(be, d, patterns, deadline, threshold, inject_on == d.index, size, r))
               for d, r in zip(devs, results) if d.index not in warm_errors]
    for r in results:
        if r.index in warm_errors:
            r.error = warm_errors[r.index]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for r in results:
        if r.error:
            r.reasons.append(f"error: {r.error}")
        if r.checksum_failures:
            r.reasons.append(f"checksum mismatch on {r.checksum_failures} of {r.iterations} runs "
                             f"(worst {r.max_ratio:.3g}x noise, limit {threshold:.3g}x)")
        if r.repeat_mismatches:
            r.reasons.append(f"same inputs gave different outputs on {r.repeat_mismatches} runs")
    _cross_device_vote(results)
    for r in results:
        r.status = "fail" if r.reasons else "pass"

    host = {"python": platform.python_version(), "torch": torch.__version__,
            "os": platform.system(), "machine": platform.machine()}
    try:
        import triton
        host["triton"] = triton.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        host["cuda"] = str(torch.version.cuda)
    return Report(__version__, be.name, dtype, size, seconds, threshold, started, host, results, inject_on,
                  clean_noise, source)


def format_report(rep: Report) -> str:
    lines = [f"sdcwatch {rep.sdcwatch_version} health check: backend {rep.backend}, {rep.dtype}, "
             f"{rep.size}x{rep.size} matmuls, {rep.seconds_budget:g} s budget", ""]
    lines.append(f"{'Dev':<4} {'Model':<28} {'Runs':>7} {'TFLOP/s':>8} {'Worst ratio':>12}  Result")
    for d in rep.devices:
        lines.append(f"{d.index:<4} {d.name[:28]:<28} {d.iterations:>7} {d.tflops:>8.2f} "
                     f"{d.max_ratio:>12.3g}  {d.status.upper()}")
        for reason in d.reasons:
            lines.append(f"     - {reason}")
    how = (f"set to {CALIBRATION_MARGIN:g}x the clean noise measured at the start ({rep.clean_noise:.3g})"
           if rep.threshold_source == "calibrated" and rep.clean_noise is not None else "set by --threshold")
    lines += ["", "Worst ratio is the largest checksum error seen, in units of fp32 rounding noise. "
              f"The limit is {rep.threshold:.3g}, {how}."]
    if rep.injected_on is not None:
        lines.append(f"Self-test: one bit was flipped on purpose on device {rep.injected_on}.")
    lines.append("")
    lines.append("All devices passed." if rep.ok else "At least one device FAILED. See the reasons above.")
    return "\n".join(lines)
