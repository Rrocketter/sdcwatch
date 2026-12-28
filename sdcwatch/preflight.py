"""Before the check: can the kernel run here at all? And what does an error mean?

A kernel that does not compile, an operation that this PyTorch does not have, or a GPU
without free memory says nothing about the hardware. Up to 0.3.5 each of them was reported
as a failed GPU. So make_plan() runs the checked matmul once on a tiny input, on every GPU
and in every dtype, before the check starts, and classify() sorts errors into kinds:

    gpu       a fault of the GPU: it is reported as FAILED
    software  the kernel does not compile, or PyTorch cannot do the operation
    memory    no free memory, or another program holds the GPU
    killed    something outside stopped the process
    unknown   anything else: the test could not finish, and that is never a pass

If GPUs of one model behave differently, software is not the reason, because they all run
the same code. An error that only some of them give is a fault of those GPUs.
"""
from __future__ import annotations

import faulthandler
import os
import pickle
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from .backends import DTYPES, Backend, DeviceInfo, TorchBackend, get_backend

GPU, SOFTWARE, MEMORY, KILLED, UNKNOWN = "gpu", "software", "memory", "killed", "unknown"
STALL_SECONDS = 300.0  # a GPU that gives no answer for this long has stopped responding

# Texts of cuGetErrorString, in lower case. HIP uses mostly the same ones.
_MEMORY_TEXT = ("out of memory", "alloc_failed", "allocate memory", "busy or unavailable")
_GPU_TEXT = ("uncorrectable ecc", "uncorrectable nvlink", "or a hardware error", "illegal memory access",
             "launch timed out", "hardware stack error", "illegal instruction", "misaligned address",
             "operation not supported on global/shared address space", "invalid program counter",
             "unspecified launch failure", "gpu is lost")
_SOFTWARE_TEXT = ("passmanager::run failed", "ptxas", "ptx jit", "provided ptx", "not implemented for",
                  "not supported", "does not support", "unsupported", "no kernel image is available",
                  "kernel image is invalid", "named symbol not found", "too many resources requested for launch",
                  "not compiled with")
_RUNTIME = re.compile(r"cuda error|hip error|triton error \[|cublas error")
_IN_COMPILER = re.compile(r'triton[/\\]compiler[/\\]compiler\.py", line \d+,? in compile\b')


class NoAnswer(RuntimeError):
    """The GPU did not finish its work in time."""


@dataclass
class Problem:
    kind: str
    text: str


def describe(e: BaseException, limit: int = 1500) -> str:
    text = f"{type(e).__name__}: {e}"
    return text if len(text) <= limit else text[:limit] + " ..."


def _last_line(text: str) -> str:
    """The line of an error that says what is wrong. Triton puts the source code before it."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (lines[-1] if lines else text)[:300]


def _raised_while_compiling(e: BaseException) -> bool:
    if type(e).__module__.startswith("triton.compiler"):
        return True
    tb = e.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        if code.co_name == "compile" and code.co_filename.replace("\\", "/").endswith("triton/compiler/compiler.py"):
            return True
        tb = tb.tb_next
    return False


def classify(e: BaseException, ran: bool = True) -> str:
    """The kind of an error. ran: the kernel has already run on this GPU.

    Then a CUDA error is a fault of the GPU. Before that, only the errors that a wrong
    setup cannot cause are, and any other one is unknown."""
    text = describe(e, 100_000).lower()
    runtime = _RUNTIME.search(text) is not None
    compiling = _raised_while_compiling(e) and not runtime
    if isinstance(e, NoAnswer):
        return GPU
    if isinstance(e, MemoryError) or (not compiling and any(t in text for t in _MEMORY_TEXT)):
        return MEMORY
    if not compiling and any(t in text for t in _GPU_TEXT):
        return GPU
    if (compiling or isinstance(e, (NotImplementedError, TypeError, AttributeError, NameError, ImportError))
            or any(t in text for t in _SOFTWARE_TEXT)):
        return SOFTWARE
    return GPU if runtime and ran else UNKNOWN


stuck: List[threading.Thread] = []  # threads that still wait for a GPU that gave no answer


def threads_are_stuck() -> bool:
    """True if a normal exit of this process could wait forever for a GPU."""
    return any(t.is_alive() for t in stuck)


def time_step(start: float) -> float:
    """Seconds since start for a loop that waits in short steps. A long step means that this
    process was suspended, and then the GPU had no chance to answer either."""
    return min(time.monotonic() - start, 10.0)


def answer(fn: Callable[[], object], device: torch.device, seconds: float) -> object:
    """fn(), or NoAnswer if the GPU does not finish it in time. On the CPU there is no limit."""
    if device.type == "cpu":
        return fn()
    out: list = []

    def run() -> None:
        try:
            out.append((fn(), None))
        except BaseException as e:
            out.append((None, e))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    waited = 0.0
    while t.is_alive() and waited < seconds:
        start = time.monotonic()
        t.join(min(1.0, seconds - waited))
        waited += time_step(start)
    if not out:
        stuck.append(t)
        raise NoAnswer(f"the GPU stopped responding: no answer for {seconds:g} s")
    value, error = out[0]
    if error is not None:
        raise error
    return value


# --- the tiny run ---

def probe(be: Backend, dev: DeviceInfo, dtypes: List[str], n: int) -> Dict[str, Optional[Problem]]:
    """One checked n x n matmul per dtype on one device: what went wrong, or None."""
    found: Dict[str, Optional[Problem]] = {}
    ran = False
    for dt in dtypes:
        try:
            if dev.torch_device.type == "cuda":
                torch.cuda.set_device(dev.torch_device)
            x = torch.ones(n, n, dtype=DTYPES[dt], device=dev.torch_device)
            be.checked_matmul(x, x, be.prepare(x))
            be.synchronize(dev.torch_device)
            found[dt], ran = None, True
        except Exception as e:
            found[dt] = Problem(classify(e, ran), describe(e))
            if found[dt].kind != SOFTWARE:  # the GPU cannot be used any further
                return {d: found.get(d) or found[dt] for d in dtypes}
    return found


def _probe_main() -> None:
    """Entry point of a probe process: arguments on stdin, the result on stdout, pickled."""
    faulthandler.enable()  # a crash leaves its stack on stderr, which shows if the compiler crashed
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    backend, device_type, index, dtypes, n, seconds = pickle.load(sys.stdin.buffer)
    faulthandler.dump_traceback_later(seconds, exit=True)  # the same for a run that hangs
    be = get_backend(backend, device_type)
    dev = next(d for d in be.devices() if d.index == index)
    pickle.dump(probe(be, dev, dtypes, n), out)
    out.flush()
    os._exit(0)


def child_command(module: str, function: str) -> List[str]:
    """Run one function of sdcwatch in a new Python process, from the same place as this one."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return [sys.executable, "-c", f"import sys; sys.path.insert(0, sys.argv[1]); "
            f"from sdcwatch.{module} import {function}; {function}()", root]


def _child_problem(code: Optional[int], stderr: str) -> Problem:
    """What a probe process that gave no result died of."""
    in_kernel = "in probe" in stderr
    if _IN_COMPILER.search(stderr):
        return Problem(SOFTWARE, f"the Triton compiler crashed or hung (exit code {code})")
    if code is None or "Timeout (" in stderr:
        if code is None or in_kernel:
            return Problem(GPU, "the GPU stopped responding in a tiny test run")
        return Problem(UNKNOWN, "the test process did not start in time")
    if code in (-9, -15):
        return Problem(KILLED, f"the test process was stopped from outside (signal {-code})")
    return Problem(UNKNOWN, f"the test process exited with code {code}: {_last_line(stderr)}")


def _probe_in_process(be: Backend, dev: DeviceInfo, dtypes: List[str], n: int,
                      seconds: float) -> Dict[str, Optional[Problem]]:
    args = pickle.dumps((be.name, dev.torch_device.type, dev.index, dtypes, n, seconds))
    p = subprocess.Popen(child_command("preflight", "_probe_main"), stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = p.communicate(args, timeout=seconds + 30)
        code: Optional[int] = p.returncode
    except subprocess.TimeoutExpired:  # it could not even end itself
        p.kill()  # and do not wait: a process that is stuck in the driver cannot be killed
        out, err, code = b"", b"", None
    try:
        return pickle.loads(out)
    except Exception:
        problem = _child_problem(code, err.decode(errors="replace"))
        return {dt: problem for dt in dtypes}


_probed: Dict[tuple, Dict[str, Optional[Problem]]] = {}


def _probe_all(be: Backend, devs: List[DeviceInfo], dtypes: List[str], n: int) -> Dict[int, Dict[str, Optional[Problem]]]:
    """probe() on every device, in a process per GPU: a crash or a hang there cannot take the check down.

    Results that do not change (it runs, or it does not compile) are kept, so the cycles of
    a burn-in do not repeat this."""
    def one(dev: DeviceInfo) -> Dict[str, Optional[Problem]]:
        if dev.torch_device.type != "cuda":
            return probe(be, dev, dtypes, n)
        key = (be.name, dev.index, tuple(dtypes), n)
        if key not in _probed:
            found = _probe_in_process(be, dev, dtypes, n, STALL_SECONDS)
            if any(p is not None and p.kind != SOFTWARE for p in found.values()):
                return found
            _probed[key] = found
        return _probed[key]

    if not devs:
        return {}
    with ThreadPoolExecutor(len(devs)) as pool:
        return dict(zip([d.index for d in devs], pool.map(one, devs)))


# --- what to do about it ---

@dataclass
class Plan:
    """What a check will run on, after the tiny test run."""
    backend: Backend
    devices: List[DeviceInfo]
    dtypes: List[str]
    notice: Optional[str] = None  # why the torch backend is used instead of the Triton kernel
    problems: Dict[int, Problem] = field(default_factory=dict)  # devices that cannot be tested
    unsupported: Dict[str, str] = field(default_factory=dict)   # dtypes that cannot be tested, and why

    @property
    def usable(self) -> List[DeviceInfo]:
        return [d for d in self.devices if d.index not in self.problems]


def _sort_out(devs: List[DeviceInfo], found: Dict[int, Dict[str, Optional[Problem]]]) -> tuple:
    """(problems per device, software problem per dtype). A software problem must hit every GPU of a model."""
    problems: Dict[int, Problem] = {}
    unsupported: Dict[str, str] = {}
    by_model: Dict[str, List[DeviceInfo]] = defaultdict(list)
    for d in devs:
        by_model[d.name].append(d)
    for group in by_model.values():
        for dt in found[group[0].index]:
            works = [d.index for d in group if found[d.index][dt] is None]
            for d in group:
                p = found[d.index][dt]
                if p is None or d.index in problems:
                    continue
                if works and p.kind in (SOFTWARE, UNKNOWN):
                    problems[d.index] = Problem(GPU, f"{p.text} ({dt} runs on GPU {', '.join(map(str, works))} "
                                                     "of the same model, so this GPU is the reason)")
                elif p.kind == SOFTWARE:
                    unsupported.setdefault(dt, p.text)
                else:
                    problems[d.index] = p
    return problems, unsupported


def versions() -> str:
    try:
        import triton
        return f"PyTorch {torch.__version__} and Triton {triton.__version__}"
    except Exception:
        return f"PyTorch {torch.__version__}"


def parse_dtypes(dtype: Optional[str], backend: str) -> List[str]:
    if dtype is None:
        return ["bf16" if backend == "triton" else "fp32"]
    dtypes = list(DTYPES) if dtype == "all" else [t.strip() for t in dtype.split(",") if t.strip()]
    if not dtypes or any(t not in DTYPES for t in dtypes):
        raise ValueError(f"unknown dtype {dtype!r} (use all, or {', '.join(DTYPES)})")
    return list(dict.fromkeys(dtypes))


def make_plan(backend: str = "auto", device_type: Optional[str] = None, devices: Optional[List[int]] = None,
              dtype: Optional[str] = None, size: Optional[int] = None) -> Plan:
    """Pick the backend and the devices, and run the kernel once on a tiny input on each of them.

    Raises RuntimeError if the backend was asked for by name and cannot run because of the
    software. With "auto", the torch backend takes over then, and Plan.notice says so.
    """
    be = get_backend(backend, device_type)
    dtypes = parse_dtypes(dtype, be.name)
    devs = [d for d in be.devices() if devices is None or d.index in devices]
    if not devs:
        raise RuntimeError(f"no devices found for backend {be.name!r}")
    # Triton compiles another kernel for sizes that 16 does not divide
    n = 64 if size is None or size % 16 == 0 else 65
    problems, unsupported = _sort_out(devs, _probe_all(be, devs, dtypes, n))
    if be.name != "triton" or not unsupported:
        return Plan(be, devs, dtypes, None, problems, unsupported)

    dt, why = next(iter(unsupported.items()))
    what = f"The Triton kernel does not work in {dt} with {versions()}"
    if backend == "triton":
        text = f"{what}. This is a software problem, not a GPU fault. Error: {_last_line(why)}"
        if not any(p.kind == GPU for p in problems.values()):
            raise RuntimeError(f"{text}\nNothing was tested. Use --backend torch, or a PyTorch version "
                               "that the README lists as tested.")
        for d in devs:  # a GPU with a fault of its own is still reported
            problems.setdefault(d.index, Problem(SOFTWARE, text))
        return Plan(be, devs, dtypes, None, problems, {})
    be = TorchBackend(device_type or devs[0].torch_device.type)
    dtypes = parse_dtypes(dtype, be.name)
    more, unsupported = _sort_out(devs, _probe_all(be, devs, dtypes, n))
    notice = (f"{what}, so this check uses the torch backend. This is a software problem, not a GPU fault. "
              f"Error: {_last_line(why)}")
    if dtype is None and devs[0].torch_device.type == "cuda":
        notice += "\nIts default is fp32, which does not use the tensor cores. Add --dtype bf16 to test those."
    faults = {i: p for i, p in more.items() if p.kind == GPU}  # a fault in either run counts
    return Plan(be, devs, dtypes, notice, {**more, **problems, **faults}, unsupported)
