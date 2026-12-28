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

import contextlib
import hashlib
import os
import pickle
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Collection, Dict, List, Optional

import torch

from . import __version__
from .backends import DTYPES, Backend, DeviceInfo, InjectedFault, get_backend
from .preflight import (GPU, KILLED, MEMORY, SOFTWARE, STALL_SECONDS, UNKNOWN, Plan, Problem, answer, child_command,
                        classify, describe, make_plan, parse_dtypes, stuck, time_step)
from .sensors import INTERVAL as SENSOR_INTERVAL
from .sensors import SensorLog, format_sensors

N_PATTERNS = 4              # input pairs in the "random" pattern
PATTERNS = ("random", "ones", "alternating", "large", "small", "denormal")
DEFAULT_PATTERNS = ("random",)
CALIBRATION_MARGIN = 8.0    # limit = this x the clean checksum noise measured at the start (see _calibrate)
MAX_THRESHOLD = 8.0         # never looser than this
MIN_THRESHOLD = 1e-4        # if clean runs are exact, still allow fp32 noise
SYNC_EVERY = 32             # runs between reads of the results from the GPU
FULL_VERIFY_SIZE = 2048     # warm-up: up to this size, every output is checked against a CPU reference
VERIFY_ROWS = 32            # warm-up: above it, only this many rows are, ranked by the sums of ...
VERIFY_BLOCK = 64           # ... blocks of this many columns

# Power-of-two scale for x and w in the "large" and "small" patterns, per dtype. Exact,
# so the mantissas are the same as in the random inputs. Picked so the outputs stay in
# the dtype's normal range (fp16 overflows at 65504) and the fp32 checksum sums of
# size x size products can neither overflow nor sink to the 1e-30 floor of the ratio.
_EXPONENT = {"large": {"bf16": 24, "fp16": 5, "fp32": 24},
             "small": {"bf16": -28, "fp16": -6, "fp32": -28}}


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
    status: str = "pass"  # pass, fail, not_run (no memory, or the software cannot) or not_finished (unknown error)
    reasons: List[str] = field(default_factory=list)
    error: Optional[str] = None
    error_kind: Optional[str] = None  # what kind of error it was, see preflight.py
    # per pattern group ("bf16/random"): runs, max_ratio, checksum_failures
    by_pattern: Dict[str, Dict[str, float]] = field(default_factory=dict)
    vote_flagged: bool = False  # the cross-GPU vote flagged this device
    # NVML readings during the run: samples, and min/max of temp_c, sm_clock_mhz,
    # mem_clock_mhz, power_w. None without NVML (see sensors.py).
    sensors: Optional[Dict[str, object]] = None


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
    patterns: List[str] = field(default_factory=lambda: list(DEFAULT_PATTERNS))
    cases: List[str] = field(default_factory=list)          # one label per digest
    limits: Dict[str, float] = field(default_factory=dict)  # checksum limit per pattern group
    noise: Dict[str, float] = field(default_factory=dict)   # clean noise (median device) per group
    sensors_note: Optional[str] = None  # why there are no GPU sensor readings, if there are none
    device_type: str = "cuda"  # what was tested: cuda (also ROCm), mps or cpu
    skipped: Dict[str, str] = field(default_factory=dict)  # pattern groups that were not tested, and why
    notice: Optional[str] = None  # why the torch backend was used instead of the Triton kernel

    @property
    def ok(self) -> bool:
        return all(d.status == "pass" for d in self.devices)

    @property
    def failed(self) -> bool:
        return any(d.status == "fail" for d in self.devices)

    @property
    def exit_code(self) -> int:
        """0: every device passed. 1: a device failed. 2: none failed, but one could not be tested."""
        return 0 if self.ok else 1 if self.failed else 2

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


def pattern_inputs(name: str, size: int, dtype: str) -> List[tuple]:
    """The (x, w) input pairs of one named pattern, made on the CPU.

    random       4 pairs of Gaussian inputs, one with larger exponents (the default)
    ones         x and w all ones: every output is exactly size
    alternating  signs alternate along K, so each dot product cancels, and along N,
                 so each row sum of the output cancels
    large        Gaussian inputs scaled up by a power of two (see _EXPONENT)
    small        Gaussian inputs scaled down by a power of two
    denormal     half the entries of x and of w are subnormal in the input dtype
    """
    dt = DTYPES[dtype]
    if name == "random":
        return _patterns(size, dt)
    if name not in PATTERNS:
        raise ValueError(f"unknown pattern {name!r} (use {', '.join(PATTERNS)})")
    g = torch.Generator().manual_seed(2000 + PATTERNS.index(name))
    x = torch.randn(size, size, generator=g)
    w = torch.randn(size, size, generator=g) / size ** 0.5
    if name == "ones":
        x, w = torch.ones(size, size), torch.ones(size, size)
    elif name == "alternating":
        i = torch.arange(size)
        x = x.abs() * (1 - 2 * ((i[:, None] + i[None, :]) % 2))  # x[m, k]: sign (-1)^(m+k)
        w = w.abs() * (1 - 2 * (i[:, None] % 2))                 # w[n, k]: sign (-1)^n
    elif name in _EXPONENT:
        scale = 2.0 ** _EXPONENT[name][dtype]
        x, w = x * scale, w * scale
    elif name == "denormal":
        # Products with a subnormal factor are far below the checksum noise, so a GPU
        # that flushes subnormals to zero in one unit and not in another still passes.
        # In fp16 the subnormals are normal fp32 numbers, so there they count in full.
        tiny = torch.finfo(dt).tiny  # smallest normal number of the input dtype

        def subnormal(t):
            u = torch.rand(t.shape, generator=g, dtype=torch.float64)
            pick = torch.rand(t.shape, generator=g) < 0.5
            return torch.where(pick, torch.sign(t).double() * u * tiny, t.double())
        x, w = subnormal(x), subnormal(w)
    return [(x.to(dt), w.to(dt))]


@dataclass
class Case:
    """One input pair of one pattern in one dtype."""
    dtype: str
    pattern: str
    index: int
    x: torch.Tensor
    w: torch.Tensor

    @property
    def group(self) -> str:
        """Limits, counts and the self-test are per group: dtype and pattern."""
        return f"{self.dtype}/{self.pattern}"

    @property
    def label(self) -> str:
        return f"{self.group}#{self.index}"


def make_cases(size: int, dtypes: List[str], patterns: List[str], skip: Collection[str] = ()) -> List[Case]:
    """The cases of every dtype and pattern, without the groups ("dtype/pattern") in skip."""
    return [Case(dt, name, i, x, w) for dt in dtypes for name in patterns if f"{dt}/{name}" not in skip
            for i, (x, w) in enumerate(pattern_inputs(name, size, dt))]


def skipped_groups(be: Backend, devs: List[DeviceInfo], size: int, dtypes: List[str],
                   patterns: List[str], unsupported: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The pattern groups that the backend cannot check at this size, and why.

    unsupported: dtypes that do not work here at all, with the error (Plan.unsupported).

    Raises RuntimeError if nothing would be left to test."""
    skipped: Dict[str, str] = {}
    for dt in dtypes:
        if unsupported and dt in unsupported:
            why = f"PyTorch {torch.__version__} cannot multiply {dt} matrices on this device: {unsupported[dt]}"
            skipped.update({f"{dt}/{name}": why for name in patterns})
            continue
        for name in patterns:
            for d in devs:
                why = be.cannot_check(d.torch_device, DTYPES[dt], size, name)
                if why:
                    skipped[f"{dt}/{name}"] = why
                    break
    if skipped and len(skipped) == len(set(dtypes)) * len(set(patterns)):
        raise RuntimeError(f"nothing to test at size {size}. {_format_skipped(skipped)}")
    return skipped


def _format_skipped(skipped: Dict[str, str]) -> str:
    by_reason: Dict[str, List[str]] = defaultdict(list)
    for g, why in skipped.items():
        by_reason[why].append(g)
    return " ".join(f"Not tested: {', '.join(gs)} ({why})." for why, gs in by_reason.items())


def _digest(y: torch.Tensor) -> str:
    raw = y.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def _bits_differ(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0-d bool tensor on the device: True if any bit differs. Does not wait for the device."""
    iv = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[a.dtype]
    return (a.view(iv) != b.view(iv)).any()


def _fault_site(case: Case, backend: str) -> InjectedFault:
    """Where the self-test flips a bit for this case: the largest output of row size // 3.

    A flip that makes a small output smaller moves the row sum by little, so where
    the bit lands decides how far over the limit the checksum goes. Taking the
    largest output of the row makes the self-test result the same on every GPU and
    for every pattern, instead of depending on the value that happens to sit at a
    fixed position. How often random flips are caught is measured by the benchmarks.

    Which bit: the Triton backend flips a bit of the fp32 accumulator in every
    dtype, the torch backend a bit of an fp32 output. Either way the flip shrinks
    the output by 2^32 or more, so it nearly vanishes: the hard case that 0.1.1
    found on real GPUs, where a flip that makes an output huge would pass even a
    loose limit. That is bit 28 when it is set (the 0.1.x flip), else the highest
    exponent bit that is set. The torch backend flips a bit of the rounded
    bf16 or fp16 output. Where it also sums the rounded outputs (everything but CUDA
    with PyTorch 2.8 or newer), a flip that shrinks the output stays under the limit at
    large sizes. So in these dtypes it flips the highest exponent bit that is 0, which
    makes the output larger.
    """
    row = case.x.shape[0] // 3
    y_row = case.x[row].double() @ case.w.double().t()
    col = int(y_row.abs().argmax())
    if backend == "triton" or case.x.dtype == torch.float32:
        v = int(y_row[col].float().view(torch.int32).item())
        bit = 28 if (v >> 28) & 1 else next((b for b in range(30, 22, -1) if (v >> b) & 1), 28)
        return InjectedFault(row=row, col=col, bit=bit)
    v = int(y_row[col].to(case.x.dtype).view(torch.int16).item()) & 0xFFFF
    low = 10 if case.x.dtype == torch.float16 else 7  # lowest exponent bit
    bit = next((b for b in range(14, low - 1, -1) if not (v >> b) & 1), 13)
    return InjectedFault(row=row, col=col, bit=bit)


def _inject_plan(cases: List[Case], backend: Backend) -> Dict[int, InjectedFault]:
    """One injected fault per pattern group, on the group's first case."""
    plan: Dict[int, InjectedFault] = {}
    seen = set()
    for i, case in enumerate(cases):
        if case.group not in seen:
            seen.add(case.group)
            plan[i] = _fault_site(case, backend.name)
    return plan


def _stall_limit(size: int) -> float:
    """Seconds without a sign of life after which a GPU counts as not responding.

    A batch of 32 runs at size 4096 is 4.4e12 operations, which takes about a second."""
    return STALL_SECONDS * max(1.0, (size / 4096) ** 3)


def _set_error(result: DeviceResult, problem: Problem) -> None:
    result.error, result.error_kind = problem.text, problem.kind


def _run_device(backend: Backend, dev: DeviceInfo, cases: List[Case], deadline: float,
                limits: Dict[str, float], inject: Dict[int, InjectedFault], size: int,
                result: DeviceResult, sync_every: int = SYNC_EVERY,
                beat: Callable[[], None] = lambda: None) -> None:
    """Run the cases in turn until the deadline, checking every run.

    Every run's checksum ratio and repeat-test result stay on the GPU, in slot k
    of two small buffers. The host reads both buffers once every sync_every runs
    and only then counts failures. Waiting for the GPU after every run used to
    leave it idle while Python launched the next one. Each run is still checked,
    with the same limits. beat() is called after every read, as a sign of life.
    """
    try:
        if dev.torch_device.type == "cuda":
            torch.cuda.set_device(dev.torch_device)
        data = []
        for case in cases:
            xd, wd = case.x.to(dev.torch_device), case.w.to(dev.torch_device)
            data.append((xd, wd, backend.prepare(wd)))
        n = len(data)
        stats = {c.group: {"runs": 0, "max_ratio": 0.0, "checksum_failures": 0} for c in cases}
        result.by_pattern = stats  # filled in as the runs are read, so an error later loses nothing
        golden: List[Optional[torch.Tensor]] = [None] * n
        f32 = dict(device=dev.torch_device, dtype=torch.float32)
        res = torch.zeros(sync_every, **f32)     # checksum ratio of each pending run
        differs = torch.zeros(sync_every, **f32)  # 1 if a pending run's output changed
        pending: List[int] = []                  # case index of each pending run

        def read_pending() -> None:
            k = len(pending)
            if not k:
                return
            vals = torch.cat([res[:k], differs[:k]]).tolist()  # the one sync per batch
            for p, ratio, changed in zip(pending, vals[:k], vals[k:]):
                s = stats[cases[p].group]
                s["runs"] += 1
                s["max_ratio"] = max(s["max_ratio"], ratio)
                result.max_ratio = max(result.max_ratio, ratio)
                if not ratio <= limits[cases[p].group]:  # also true for NaN
                    result.checksum_failures += 1
                    s["checksum_failures"] += 1
                if changed:
                    result.repeat_mismatches += 1
            pending.clear()
            res.zero_()
            differs.zero_()
            beat()

        start = time.perf_counter()
        it = 0
        while True:
            p = it % n
            xd, wd, st = data[p]
            # second pass: every case already has its reference output
            fault = inject.get(p) if n <= it < 2 * n else None
            slot = len(pending)
            y = backend.checked_matmul_into(xd, wd, st, res, slot, fault)
            if golden[p] is None:
                golden[p] = y.clone()
            else:
                differs[slot] = _bits_differ(y, golden[p])
            pending.append(p)
            it += 1
            if len(pending) == sync_every:
                read_pending()
            if it >= 2 * n and time.time() >= deadline:
                break
        read_pending()
        backend.synchronize(dev.torch_device)
        result.seconds = time.perf_counter() - start
        result.iterations = it
        result.tflops = 2.0 * size ** 3 * it / max(result.seconds, 1e-9) / 1e12
        result.digests = [_digest(g) for g in golden]
    except Exception as e:  # report the error, keep checking the other devices
        _set_error(result, Problem(classify(e), describe(e)))


def _device_worker(send, recv, backend: str, device_type: Optional[str], index: int, size: int,
                   dtypes: List[str], patterns: List[str], limits: Dict[str, float],
                   inject: Dict[int, InjectedFault], sync_every: int, skip: Collection[str] = ()) -> None:
    """Run _run_device for one GPU in a worker process.

    Threads share one Python interpreter lock, and the host work of a run (mostly
    the Triton launch) is long enough that three GPU threads already wait on each
    other: an RTX A4000 that does about 30 TFLOP/s on its own did about 13 with two
    other GPUs in the same process. A process per GPU removes that wait.

    The worker makes the inputs itself from the same seeds, so every process gets
    the same bits without sending them through a pipe. It loads each case onto the
    GPU and launches it once (the kernels were compiled by the warm-up, so this
    only loads them), sends "ready", and starts when it receives the deadline. It
    sends back its DeviceResult, at once if the setup failed. In between it sends
    ("alive", checksum failures, repeat mismatches), so the parent notices a GPU that
    stops responding and still knows what was found if this process dies.
    """
    result = DeviceResult(index, "")
    last = [0.0, (0, 0)]

    def beat() -> None:
        found = (result.checksum_failures, result.repeat_mismatches)
        if found != last[1] or time.monotonic() - last[0] >= 1.0:
            last[:] = [time.monotonic(), found]
            send(("alive", *found))

    try:
        be = get_backend(backend, device_type)
        dev = next(d for d in be.devices() if d.index == index)
        result.name = dev.name
        cases = make_cases(size, dtypes, patterns, skip)
        if dev.torch_device.type == "cuda":
            torch.cuda.set_device(dev.torch_device)
        scratch = torch.zeros(1, device=dev.torch_device)
        for case in cases:
            wd = case.w.to(dev.torch_device)
            be.checked_matmul_into(case.x.to(dev.torch_device), wd, be.prepare(wd), scratch, 0)
            be.synchronize(dev.torch_device)
            beat()
    except Exception as e:
        _set_error(result, Problem(classify(e), describe(e)))
        send(result)
        return
    send("ready")
    _run_device(be, dev, cases, recv(), limits, inject, size, result, sync_every, beat)
    send(result)


def _worker_main() -> None:
    """Entry point of a worker process: arguments and the deadline come in on stdin
    and messages go out on stdout, pickled. Anything else written to stdout, by a
    library for example, is sent to stderr so it cannot end up in a message."""
    # Ctrl-C goes to the whole process group. The parent handles it and closes
    # our stdin, and _exit_when_parent_is_gone ends this process then.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    inp = sys.stdin.buffer
    finished = threading.Event()

    def send(msg) -> None:
        if isinstance(msg, DeviceResult):  # the last message
            finished.set()
        pickle.dump(msg, out)
        out.flush()

    def recv():
        deadline = pickle.load(inp)
        # The parent sends nothing more after the deadline, so stdin only reaches
        # EOF when the parent closes it or dies. If it is stopped or killed
        # (Ctrl-C, SIGTERM from a scheduler, SIGKILL), stop at once instead of
        # loading the GPU until the deadline, which can be an hour away.
        threading.Thread(target=_exit_when_parent_is_gone, args=(inp, finished), daemon=True).start()
        return deadline

    _device_worker(send, recv, *pickle.load(inp))
    out.flush()
    sys.stderr.flush()
    # Exit without interpreter shutdown, which would wait for the lock that the
    # watcher thread holds while it reads stdin.
    os._exit(0)


def _exit_when_parent_is_gone(inp, finished: threading.Event) -> None:
    inp.read()
    if not finished.is_set():
        print("sdcwatch worker: the parent process stopped, so this worker stops too", file=sys.stderr, flush=True)
    os._exit(0 if finished.is_set() else 3)


def _run_in_threads(be: Backend, work: List[tuple], cases: List[Case], deadline: float, limits: Dict[str, float],
                    inject_on: Optional[int], plan: Dict[int, InjectedFault], size: int, sync_every: int,
                    sensors: SensorLog) -> None:
    """Run each (device, result) in a thread and fill in the results."""
    limit = _stall_limit(size)
    waited = {d.index: 0.0 for d, _ in work}  # seconds since the last sign of life

    def run(d: DeviceInfo, r: DeviceResult) -> None:
        _run_device(be, d, cases, deadline, limits, plan if inject_on == d.index else {}, size, r, sync_every,
                    lambda: waited.__setitem__(d.index, 0.0))

    def one(d: DeviceInfo, r: DeviceResult) -> None:
        # a thread cannot be killed, so it fills in its own result, which is copied when it is done
        mine = DeviceResult(r.index, r.name)
        t = threading.Thread(target=run, args=(d, mine), daemon=True)
        t.start()
        while t.is_alive():
            start = time.monotonic()
            t.join(min(SENSOR_INTERVAL, limit / 10))
            waited[d.index] += time_step(start)
            if d.torch_device.type != "cpu" and t.is_alive() and waited[d.index] > limit:
                r.checksum_failures, r.repeat_mismatches = mine.checksum_failures, mine.repeat_mismatches
                _set_error(r, Problem(GPU, f"the GPU stopped responding: no answer for {limit:g} s"))
                stuck.append(t)
                return
        r.__dict__.update(mine.__dict__)

    threads = [threading.Thread(target=one, args=dr, daemon=True) for dr in work]
    for t in threads:
        t.start()
    sensors.sample()
    while True:  # sample the GPU sensors while the checks run; NVML stays out of the checked loop
        alive = [t for t in threads if t.is_alive()]
        if not alive:
            break
        alive[0].join(SENSOR_INTERVAL)
        sensors.sample()


def _run_in_processes(be: Backend, devs: List[DeviceInfo], results: List[DeviceResult], seconds: float,
                      size: int, dtypes: List[str], patterns: List[str], limits: Dict[str, float],
                      inject_on: Optional[int], plan: Dict[int, InjectedFault], sync_every: int,
                      sensors: SensorLog, skip: Collection[str] = ()) -> float:
    """Run each device in a worker process and fill in results. Returns the start time.

    The workers are started with subprocess and import only sdcwatch, from the
    same place as this process. multiprocessing would run the caller's main
    script again in each worker, which breaks scripts without a
    `if __name__ == "__main__"` guard and scripts read from stdin.
    """
    cmd = child_command("healthcheck", "_worker_main")
    by_index = {r.index: r for r in results}
    inbox: "queue.Queue" = queue.Queue()
    EOF = object()

    def read(i: int, stream) -> None:
        try:
            while True:
                inbox.put((i, pickle.load(stream)))
        except Exception:  # EOFError when the worker exits, or a broken message
            inbox.put((i, EOF))

    procs = {}
    try:
        for d in devs:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            procs[d.index] = p
            pickle.dump((be.name, d.torch_device.type, d.index, size, dtypes, patterns, limits,
                         plan if inject_on == d.index else {}, sync_every, list(skip)), p.stdin)
            p.stdin.flush()
            threading.Thread(target=read, args=(d.index, p.stdout), daemon=True).start()

        def exited(i: int) -> Problem:
            try:
                code = procs[i].wait(10)
            except subprocess.TimeoutExpired:
                code = None
            # SIGKILL and SIGTERM come from outside, for example when the machine is out of memory
            return Problem(KILLED if code in (-9, -15) else UNKNOWN, f"worker process exited with code {code}")

        watched = {d.index for d in devs if d.torch_device.type != "cpu"}
        limit = _stall_limit(size)
        waited = {i: 0.0 for i in procs}  # seconds since the last sign of life
        starting, running, died = set(procs), set(), set()  # died: after "ready", while others were starting

        def drop_stalled(waiting: set) -> None:
            for i in sorted(waiting & watched):
                if waited[i] > limit:
                    waiting.discard(i)
                    procs[i].kill()
                    _set_error(by_index[i], Problem(GPU, f"the GPU stopped responding: no answer for {limit:g} s"))

        def receive(waiting: set):
            """The next message (device, message) of a device in waiting, or None after a while without one."""
            drop_stalled(waiting)
            start = time.monotonic()
            try:
                i, msg = inbox.get(timeout=min(SENSOR_INTERVAL, limit))
            except queue.Empty:
                return None
            finally:
                step = time_step(start)
                for j in waiting:
                    waited[j] += step
            waited[i] = 0.0
            if i not in waiting:
                if msg is EOF and i in running:
                    died.add(i)
                return None
            if isinstance(msg, tuple):  # alive, and what it found so far
                by_index[i].checksum_failures, by_index[i].repeat_mismatches = msg[1:]
                return None
            waiting.discard(i)
            if msg is EOF:
                _set_error(by_index[i], exited(i))
            return i, msg

        while starting:  # each worker first sends "ready", or its result if the setup failed
            got = receive(starting)
            if got is None or got[1] is EOF:
                continue
            i, msg = got
            if msg == "ready":
                running.add(i)
            else:
                _set_error(by_index[i], Problem(msg.error_kind, msg.error))
        for i in died:
            running.discard(i)
            _set_error(by_index[i], exited(i))
        started = time.time()
        for i in running:
            waited[i] = 0.0
            with contextlib.suppress(OSError):  # it died after "ready": its EOF comes next
                pickle.dump(started + seconds, procs[i].stdin)
                procs[i].stdin.flush()
        sensors.sample()
        sampled = time.monotonic()
        while running:  # sample the GPU sensors while the workers run
            got = receive(running)
            if got is not None and got[1] is not EOF:
                by_index[got[0]].__dict__.update(got[1].__dict__)
            if time.monotonic() - sampled >= SENSOR_INTERVAL or got is not None:
                sensors.sample()
                sampled = time.monotonic()
    finally:
        for p in procs.values():
            try:
                p.stdin.close()
                p.wait(10)
            except Exception:
                p.kill()
    return started


class _Reference:
    """The right answer for x @ w.T, from the CPU in float64. Made once per case, used for every GPU.

    The limits are set from the warm-up, so the warm-up must not trust the GPU it is
    measuring. A fault that is already there at the start (a stuck bit, a bad unit)
    would otherwise raise the noise floor and with it its own limit, and pass. That
    is what Yiheng Gao found on an H100: a sign-bit flip that was wrong on every run
    and still passed.

    Up to FULL_VERIFY_SIZE every output is checked. The full reference takes 0.1 to
    0.3 s per case at size 2048. 0.3.1 to 0.3.5 checked only the 32 rows whose sums
    were furthest from the exact sums. In bf16 the rounding of 2048 outputs can move
    a row sum more than one wrong output does, so a bad row can look ordinary: Yiheng
    Gao found a sign flip whose row ranked about 274th, and it passed.

    Above FULL_VERIFY_SIZE a full reference adds up to a minute to a check of every
    dtype and pattern on a machine with few CPU cores. There the sums are taken over
    blocks of VERIFY_BLOCK columns, where rounding hides much less, and the VERIFY_ROWS
    rows with the worst block are checked in full. This can still miss a wrong output
    that is small next to the others in its block.
    """

    def __init__(self, x: torch.Tensor, w: torch.Tensor) -> None:
        self.x, self.w = x.detach().cpu().double(), w.detach().cpu().double()
        self.dtype = x.dtype
        self.full = self.block_sums = None
        if x.shape[0] <= FULL_VERIFY_SIZE:
            self.full = self._expected(self.x)
        else:
            self.block_sums = self.x @ torch.stack([b.sum(0) for b in self.w.split(VERIFY_BLOCK)]).t()

    def _expected(self, x: torch.Tensor) -> tuple:
        """(ref, tol) for these rows of x.

        The tolerance is a worst-case rounding bound, so a healthy GPU never fails it:
        output rounding (eps of the output dtype) plus fp32 accumulation over K terms
        (K x fp32 eps x sum |x||w|), with room for TF32 on fp32 inputs and a floor for
        subnormal outputs. A sign flip of any output that is not tiny is far outside it.
        """
        ref = x @ self.w.t()
        f32 = torch.finfo(torch.float32).eps
        # 2^-10: TF32, if a backend uses it
        acc_rel = max(x.shape[1] * f32, 2.0 ** -10 if self.dtype == torch.float32 else 0.0)
        out = torch.finfo(self.dtype)
        tol = (x.abs() @ self.w.abs().t()).mul_(acc_rel)
        tol.add_(ref.abs(), alpha=out.eps).add_(4 * out.tiny)
        return ref, tol

    def verify(self, y: torch.Tensor) -> Optional[str]:
        """None if the output y is right, else what is wrong with it."""
        yd = y.detach().cpu().double()
        if not torch.isfinite(yd).all():
            i, j = (~torch.isfinite(yd)).nonzero()[0].tolist()
            return f"warm-up output [{i}, {j}] is {yd[i, j].item():g}, which is not finite"
        rows = None
        if self.full is not None:
            ref, tol = self.full
        else:
            sums = torch.stack([b.sum(1) for b in yd.split(VERIFY_BLOCK, dim=1)], dim=1)
            rows = (sums - self.block_sums).abs().amax(1).topk(VERIFY_ROWS).indices
            ref, tol = self._expected(self.x[rows])
            yd = yd[rows]
        bad = (yd - ref).abs() > tol
        if not bad.any():
            return None
        r, j = bad.nonzero()[0].tolist()
        i = r if rows is None else int(rows[r])
        return (f"wrong result in the warm-up: output [{i}, {j}] is {yd[r, j].item():.6g}, "
                f"expected {ref[r, j].item():.6g} (CPU float64 reference)")


def _verify_output(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> Optional[str]:
    """Check one output against the CPU reference. None if it is right (see _Reference)."""
    return _Reference(x, w).verify(y)


def _warmup(backend: Backend, devs: List[DeviceInfo], cases: List[Case]) -> tuple:
    """Run every case once per device, one device at a time, before the timed run.

    Three jobs:
    1. The first call on each GPU compiles the Triton kernel. Doing that from
       several threads at once can race in Triton's compile cache, so it happens
       here, in order, on the main thread, and outside the time budget.
    2. It checks each output against a CPU reference (_Reference), so a GPU
       that is wrong from the start fails here instead of setting its own limit.
    3. It measures the clean checksum noise. The kernel config is fixed, so a
       healthy GPU gives the exact same ratio for a case on every run, and the
       noise measured here is the noise for the whole check.

    Every device runs a case before the next case starts, so only one reference is
    in memory at a time.

    Returns (errors, noise, wrong): devices that stopped with an error, for each
    device the worst clean ratio of each pattern group, and devices whose warm-up
    output was wrong, with the reason. Both are left out of noise.
    """
    errors: Dict[int, Problem] = {}
    noise: Dict[int, Dict[str, float]] = {d.index: {} for d in devs}
    wrong: Dict[int, List[str]] = {}
    for case in cases:
        reference: Optional[_Reference] = None
        for d in devs:
            if d.index in errors:
                continue
            # torch.cuda.device() puts the caller's current device back afterwards. Triton
            # launches on the current device, so leaving it on the last GPU broke later
            # kernel calls on cuda:0 from the same thread.
            on_device = torch.cuda.device(d.torch_device) if d.torch_device.type == "cuda" else contextlib.nullcontext()

            def run() -> tuple:
                with on_device:
                    xd, wd = case.x.to(d.torch_device), case.w.to(d.torch_device)
                    y, ratio = backend.checked_matmul(xd, wd, backend.prepare(wd))
                    backend.synchronize(d.torch_device)
                    return y.cpu(), ratio
            try:
                y, ratio = answer(run, d.torch_device, _stall_limit(case.x.shape[0]))
                worst = noise[d.index]
                prev = worst.get(case.group, 0.0)
                worst[case.group] = max(prev, ratio) if ratio == ratio else float("inf")
                if reference is None:
                    reference = _Reference(case.x, case.w)
                why = reference.verify(y)
                if why is not None:
                    wrong.setdefault(d.index, []).append(f"pattern {case.label}: {why}")
            except Exception as e:
                errors[d.index] = Problem(classify(e), describe(e))
    noise = {i: n for i, n in noise.items() if i not in errors and i not in wrong}
    return errors, noise, wrong


def _calibrate(noise: Dict[int, float]) -> float:
    """Checksum limit from the clean noise of all devices, for one pattern group.

    The noise comes only from devices whose warm-up output matched the CPU
    reference, so a fault present at the start cannot raise it. On top of that it
    uses the median device, so one GPU cannot loosen the limit for the others.

    Why 8x and not 64x: the check runs a fixed kernel config on fixed inputs, so a
    healthy GPU gives the exact same ratio for a case on every run (and the same
    as other GPUs of its model). Its timed runs repeat the warm-up ratio, so the
    margin only has to cover differences between devices, not run-to-run noise.
    On an H100, Yiheng Gao measured no false alarms at 8x on 512 clean Gaussian
    input pairs at bf16 2048, and detection went from 75% to 92% compared with 64x.
    scripts/sweep_margin.py measures the headroom on your own GPUs.

    The noise estimate in the kernel grows with matrix size much faster than the
    real rounding error does, so a fixed limit that is safe for small matrices
    misses real faults at size 2048. A limit tied to the measured noise works at
    any size.
    """
    finite = sorted(v for v in noise.values() if v == v and v != float("inf"))
    if not finite:
        return MAX_THRESHOLD
    median = finite[len(finite) // 2]
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, CALIBRATION_MARGIN * median))


def _cross_device_vote(results: List[DeviceResult], labels: Optional[List[str]] = None) -> None:
    by_model: Dict[str, List[DeviceResult]] = defaultdict(list)
    for r in results:
        if r.error is None and r.digests:
            by_model[r.name].append(r)
    for group in by_model.values():
        if len(group) < 2:
            continue
        for p in range(len(group[0].digests)):
            label = labels[p] if labels else p
            counts: Dict[str, int] = defaultdict(int)
            for r in group:
                counts[r.digests[p]] += 1
            if len(counts) == 1:
                continue
            top, n = max(counts.items(), key=lambda kv: kv[1])
            if n > len(group) // 2:
                for r in group:
                    if r.digests[p] != top:
                        r.vote_flagged = True
                        r.reasons.append(f"pattern {label}: output differs from the other {n} GPUs of this model")
            else:
                others = ", ".join(str(r.index) for r in group)
                for r in group:
                    r.vote_flagged = True
                    r.reasons.append(f"pattern {label}: GPUs {others} disagree and there is no majority")


_ERROR_NOTE = {
    MEMORY: "could not run: there was no free memory, or another program holds the GPU. This is not a GPU fault",
    SOFTWARE: "could not run: this is a software problem, not a GPU fault",
    KILLED: "the test could not finish: something outside stopped it",
    UNKNOWN: "the test could not finish, and the error does not show if the GPU or the software is the reason",
}


def _settle(results: List[DeviceResult]) -> None:
    """Set each device's status from what was found on it. Call after all reasons are in."""
    for r in results:
        found = bool(r.reasons)  # wrong results count, whatever error came after them
        if r.error is None:
            r.status = "fail" if found else "pass"
            continue
        kind = r.error_kind or UNKNOWN
        works = [p.index for p in results if p.name == r.name and p.error is None]
        note = _ERROR_NOTE.get(kind)
        if kind in (SOFTWARE, UNKNOWN) and works:
            kind = r.error_kind = GPU
            note = f"GPU {', '.join(map(str, works))} of the same model ran the same test without an error"
        r.reasons.insert(0, f"error: {r.error}")
        if note:
            r.reasons.insert(1, note)
        r.status = ("fail" if found or kind == GPU else
                    "not_run" if kind in (MEMORY, SOFTWARE) else "not_finished")


def run_check(seconds: float = 120.0, size: Optional[int] = None, dtype: Optional[str] = "bf16",
              backend: str = "auto", device_type: Optional[str] = None,
              devices: Optional[List[int]] = None, threshold: Optional[float] = None,
              inject_on: Optional[int] = None, patterns: Optional[List[str]] = None,
              sync_every: int = SYNC_EVERY, workers: str = "auto",
              limits: Optional[Dict[str, float]] = None,
              on_notice: Optional[Callable[[str], None]] = None, plan: Optional[Plan] = None) -> Report:
    """Run the health check on every visible device (or the listed ones).

    threshold: checksum limit in fp32 noise units, for every pattern. None
    (default) sets one limit per pattern group from the clean noise measured at
    the start (8x the median device, at most 8). Devices whose warm-up output is
    wrong (checked against a CPU reference) fail and are left out of the noise.
    patterns: names from PATTERNS (default: random only).
    sync_every: runs between reads of the results from the GPU. 1 waits for the
    GPU after every run, as 0.1.x did (for speed comparisons).
    dtype: one of DTYPES, a comma-separated list of them, or "all". Every dtype
    runs in the same timed loop, with its own limits. None: bf16 with the Triton
    backend, fp32 with the torch backend.
    limits: a checksum limit per group ("dtype/pattern"), for example the limits
    of an earlier Report, so several runs share the same limits. Not with threshold.
    workers: "process" runs each device in its own process, "thread" in a thread
    of this process. "auto" uses processes for two or more GPUs, where threads
    slow each other down, and threads otherwise.

    Patterns that the backend cannot check at this size are left out and listed in
    Report.skipped. If none is left, this raises RuntimeError.

    First the kernel runs once on a tiny input on every device (see preflight.py). If the
    Triton kernel does not compile, backend "auto" uses the torch backend and says so in
    Report.notice (on_notice(text) is called before the check starts), and backend
    "triton" raises RuntimeError. plan: the result of make_plan() for this size, if the
    caller already has it; then backend, device_type, devices and dtype are not used. A device that stops with an error is only "fail" if the
    GPU is the reason. Otherwise its status is "not_run" or "not_finished".
    """
    parse_dtypes(dtype, backend)  # a wrong name is an error before anything runs
    if sync_every < 1:
        raise ValueError("sync_every must be 1 or more")
    if limits is not None and threshold is not None:
        raise ValueError("give threshold or limits, not both")
    if workers not in ("auto", "process", "thread"):
        raise ValueError(f"unknown workers {workers!r} (use auto, process or thread)")
    if plan is None:
        plan = make_plan(backend, device_type, devices, dtype, size)
    plan = replace(plan, problems=dict(plan.problems))  # it is changed below
    be, devs, dtypes = plan.backend, plan.devices, plan.dtypes
    dtype = ",".join(dtypes)
    if plan.notice and on_notice is not None:
        on_notice(plan.notice)
    if size is None:
        size = 2048 if devs[0].torch_device.type == "cuda" else 256
    if be.name == "triton" and devs[0].torch_device.type == "cpu":
        size = min(size, 128)  # Triton interpreter: correctness only
    patterns = list(patterns or DEFAULT_PATTERNS)
    try:
        skipped = skipped_groups(be, plan.usable, size, dtypes, patterns, plan.unsupported)
    except RuntimeError as e:
        if not any(p.kind == GPU for p in plan.problems.values()):
            raise
        skipped = {}  # nothing to test on the others, but the GPU with a fault is still reported
        for d in plan.usable:
            plan.problems[d.index] = Problem(SOFTWARE, str(e))
    cases = make_cases(size, dtypes, patterns, skipped)
    groups = list(dict.fromkeys(c.group for c in cases))
    results = [DeviceResult(d.index, d.name) for d in devs]
    warm_errors, noise, warm_wrong = _warmup(be, plan.usable, cases)
    warm_errors = {**plan.problems, **warm_errors}
    group_noise = {}
    for g in groups:
        vals = sorted(noise[i][g] for i in noise)
        group_noise[g] = vals[len(vals) // 2] if vals else None
    if limits is not None:
        missing = [g for g in groups if g not in limits]
        if missing:
            raise ValueError(f"limits has no entry for {', '.join(missing)}")
        limits = {g: float(limits[g]) for g in groups}
        source = "fixed"
    elif threshold is None:
        limits = {g: _calibrate({i: noise[i][g] for i in noise}) for g in groups}
        source = "calibrated"
    else:
        limits = {g: threshold for g in groups}
        source = "fixed"
    known = [v for v in group_noise.values() if v is not None]
    clean_noise = max(known) if known else None
    faults = _inject_plan(cases, be)
    for r in results:
        if r.index in warm_errors:
            _set_error(r, warm_errors[r.index])
    ok_devs = [d for d in devs if d.index not in warm_errors]
    if workers == "auto":
        workers = "process" if len(ok_devs) > 1 and ok_devs[0].torch_device.type == "cuda" else "thread"
    sensors = SensorLog.open(ok_devs)
    try:
        if workers == "process":
            started = _run_in_processes(be, ok_devs, results, seconds, size, dtypes, patterns,
                                        limits, inject_on, faults, sync_every, sensors, skipped)
        else:
            started = time.time()
            deadline = started + seconds
            _run_in_threads(be, [(d, r) for d, r in zip(devs, results) if d.index not in warm_errors], cases,
                            deadline, limits, inject_on, faults, size, sync_every, sensors)
        for r in results:
            r.sensors = sensors.summary(r.index)
    finally:
        sensors.close()

    for r in results:
        if r.error and not r.by_pattern and r.checksum_failures:  # from the messages of a worker that died
            r.reasons.append(f"checksum mismatch on {r.checksum_failures} runs before the error")
        for g, s in r.by_pattern.items():
            if s["checksum_failures"]:
                r.reasons.append(f"checksum mismatch on {s['checksum_failures']} of {s['runs']} {g} runs "
                                 f"(worst {s['max_ratio']:.3g}x noise, limit {limits[g]:.3g}x)")
        if r.repeat_mismatches:
            r.reasons.append(f"same inputs gave different outputs on {r.repeat_mismatches} runs")
        r.reasons.extend(warm_wrong.get(r.index, []))  # wrong before the timed run started
    _cross_device_vote(results, [c.label for c in cases])
    _settle(results)

    host = {"python": platform.python_version(), "torch": torch.__version__,
            "os": platform.system(), "machine": platform.machine()}
    try:
        import triton
        host["triton"] = triton.__version__
    except Exception:
        pass
    if getattr(torch.version, "hip", None):
        host["rocm"] = str(torch.version.hip)
    elif torch.cuda.is_available():
        host["cuda"] = str(torch.version.cuda)
    return Report(__version__, be.name, dtype, size, seconds, max(limits.values()), started, host, results,
                  inject_on, clean_noise, source, patterns, [c.label for c in cases], limits, group_noise,
                  sensors.note, devs[0].torch_device.type, skipped, plan.notice)


def device_label(device_type: str, index: int) -> str:
    return {"cpu": "CPU", "mps": "Apple GPU (MPS)"}.get(device_type, f"GPU {index}")


def verdict(device_type: str, total: int, failed: int, untested: int = 0) -> str:
    """The last word on a check. It names what was tested, so a CPU run cannot read as a GPU pass."""
    def what(n: int) -> str:
        if device_type in ("cpu", "mps"):
            return device_label(device_type, 0)
        if total == 1:
            return "1 GPU"
        return f"All {total} GPUs" if n == total and not failed else f"{n} of {total} GPUs"

    parts = []
    if failed:
        parts.append(f"{what(failed)} FAILED.")
    if untested:
        parts.append(f"{what(untested)} could not be tested." + ("" if failed else " This is not a pass."))
    if not parts:
        parts.append(f"{what(total)} passed.")
    return " ".join(parts) + (" No GPU was tested." if device_type == "cpu" else "")


STATUS_TEXT = {"not_run": "COULD NOT RUN", "not_finished": "COULD NOT FINISH"}


def status_text(status: str) -> str:
    return STATUS_TEXT.get(status, status.upper())


def format_report(rep: Report) -> str:
    extra = "" if rep.patterns == list(DEFAULT_PATTERNS) else f", patterns {','.join(rep.patterns)}"
    lines = [f"sdcwatch {rep.sdcwatch_version} health check: backend {rep.backend}, {rep.dtype}, "
             f"{rep.size}x{rep.size} matmuls{extra}, {rep.seconds_budget:g} s budget", ""]
    if rep.notice:
        lines += [f"NOTE: {rep.notice}", ""]
    lines.append(f"{'Dev':<4} {'Model':<28} {'Runs':>7} {'TFLOP/s':>8} {'Worst ratio':>12}  Result")
    for d in rep.devices:
        lines.append(f"{d.index:<4} {d.name[:28]:<28} {d.iterations:>7} {d.tflops:>8.2f} "
                     f"{d.max_ratio:>12.3g}  {status_text(d.status)}")
        sensor_line = format_sensors(d.sensors)
        if sensor_line:
            lines.append(f"     {sensor_line}")
        for reason in d.reasons:
            lines.append(f"     - {reason}")
    calibrated = rep.threshold_source == "calibrated"
    if len(rep.limits) <= 1:
        how = (f"set to {CALIBRATION_MARGIN:g}x the clean noise measured at the start ({rep.clean_noise:.3g})"
               if calibrated and rep.clean_noise is not None else
               "the loosest one, because no device finished the warm-up" if calibrated else "set by --threshold")
        lines += ["", "Worst ratio is the largest checksum error seen, in units of fp32 rounding noise. "
                  f"The limit is {rep.threshold:.3g}, {how}."]
    else:
        lines += ["", "Worst ratio is the largest checksum error seen, in units of fp32 rounding noise. "
                  "Each pattern has its own limit, " +
                  (f"set to {CALIBRATION_MARGIN:g}x its clean noise measured at the start (at most "
                   f"{MAX_THRESHOLD:g})." if calibrated else "set by --threshold."), ""]
        lines.append(f"     {'Pattern':<18} {'Clean noise':>12} {'Limit':>10} {'Worst seen':>11}")
        for g, lim in rep.limits.items():
            seen = [d.by_pattern[g]["max_ratio"] for d in rep.devices if g in d.by_pattern]
            nz = rep.noise.get(g)
            lines.append(f"     {g:<18} {(f'{nz:.3g}' if nz is not None else '-'):>12} {lim:>10.3g} "
                         f"{(f'{max(seen):.3g}' if seen else '-'):>11}")
    if rep.skipped:
        lines += ["", _format_skipped(rep.skipped)]
    if rep.sensors_note:
        lines.append(f"Sensors: {rep.sensors_note}.")
    if rep.injected_on is not None:
        lines.append(f"Self-test: one bit was flipped on purpose on device {rep.injected_on}, "
                     "once in each pattern." if len(rep.limits) > 1 else
                     f"Self-test: one bit was flipped on purpose on device {rep.injected_on}.")
    lines.append("")
    failed = sum(d.status == "fail" for d in rep.devices)
    untested = sum(d.status in STATUS_TEXT for d in rep.devices)
    lines.append(verdict(rep.device_type, len(rep.devices), failed, untested)
                 + (" See the reasons above." if failed or untested else ""))
    return "\n".join(lines)
