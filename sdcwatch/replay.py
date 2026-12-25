"""Rerun captured matmul inputs on every GPU: `sdcwatch replay DIR`.

Each capture (see capture.py) runs many times on every GPU, through plain
torch.nn.functional.linear and through the sdcwatch kernel. Three checks:

1. Reference. The first output of each GPU and path is compared, every element,
   with a float64 matmul on the CPU. Outside the rounding bound means wrong.
2. Repeats. Every later run must give the same bits as the first.
3. Vote. GPUs of the same model must agree bit for bit within one path.

The output saved by the job goes through the reference check too, and is compared
bit for bit where the same bits are expected. A fault that was there at capture
and does not come back is its own result, with its own exit code. It is not a pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch

from . import __version__
from . import triton_abft as ta
from .backends import DeviceInfo, TorchBackend
from .backends.triton_gpu import check_config
from .capture import FORMAT, gpu_identity, require_safetensors, software, split_sum_flag
from .healthcheck import SYNC_EVERY, DeviceResult, _bits_differ, _cross_device_vote, _digest, device_label

FAIL = "FAIL"
WRONG_AT_CAPTURE = "WRONG AT CAPTURE, NOT REPRODUCED"
WEIGHTS_CHANGED = "WEIGHTS CHANGED"
INCONCLUSIVE = "INCONCLUSIVE"
COULD_NOT_RUN = "COULD NOT RUN"
PASS = "PASS"
_NOT_PROVEN = (WRONG_AT_CAPTURE, WEIGHTS_CHANGED, INCONCLUSIVE)


# ---------------------------------------------------------------- captures on disk
@dataclass
class Loaded:
    name: str
    meta: dict
    x: torch.Tensor
    w: torch.Tensor
    b: Optional[torch.Tensor]
    y: torch.Tensor


def _find(path: str) -> List[Path]:
    root = Path(path)
    found = {f.parent for name in ("meta.json", "tensors.safetensors") for f in root.rglob(name)}
    return sorted(d for d in found if not any(part.startswith(".") for part in d.relative_to(root).parts))


def _read(path: Path, sha: str) -> Dict[str, torch.Tensor]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{path.name} does not match its SHA-256")
    return require_safetensors().load(raw)


def _load(d: Path) -> Loaded:
    meta = json.loads((d / "meta.json").read_text())
    if meta["format"] != FORMAT:
        raise ValueError(f"format {meta['format']} is not supported by sdcwatch {__version__}")
    if not re.fullmatch(r"[0-9a-f]{64}\.safetensors", meta["weights"]):  # never leave the capture folder
        raise ValueError("bad weights name")
    t = _read(d / "tensors.safetensors", meta["sha256"])
    w = _read(d.parent / "weights" / meta["weights"], meta["weights"][:64])["w"]
    c = Loaded(d.name, meta, t["x"], w, t.get("b"), t["y"])
    if c.x.shape[-1] != w.shape[1] or c.y.shape != (*c.x.shape[:-1], w.shape[0]) or not c.x.dtype == w.dtype == c.y.dtype:
        raise ValueError("the shapes or dtypes do not fit together")
    for key in ("path", "tf32", "split_sums", "trigger", "gpu", "software", "kernel_config", "weights_ok", "layer", "step"):
        meta[key]
    return c


def _try_load(d: Path) -> Tuple[Optional[Loaded], Optional[str]]:
    try:
        return _load(d), None
    except Exception as e:  # any damage: a missing file, bad JSON, a wrong hash
        return None, f"{d.name}: {type(e).__name__}: {e}"


def load_captures(path: str) -> Tuple[List[Loaded], List[str]]:
    """(captures, descriptions of the damaged ones), from path and its subfolders."""
    got = [_try_load(d) for d in _find(path)]
    return [c for c, _ in got if c is not None], [e for _, e in got if e is not None]


def _read_skipped(path: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for f in Path(path).rglob("skipped.json"):
        try:
            for k, n in json.loads(f.read_text()).items():
                out[k] = out.get(k, 0) + int(n)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return out


# ---------------------------------------------------------------- the CPU reference
@dataclass
class Reference:
    y: torch.Tensor            # float64
    tol: torch.Tensor
    split_tol: torch.Tensor    # the bound if partial sums may be added in the output dtype
    may_overflow: torch.Tensor  # inf or NaN is a correct answer here
    excess_median: float
    excess_worst: float


def reference(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], dtype: torch.dtype, tf32: bool) -> Reference:
    """The exact answer, and how far a healthy GPU can be from it.

    The tolerance is a worst-case bound (output rounding plus K fp32 roundings of
    sum |x||w|), so anything outside it is wrong. It is loose when x and w cancel,
    which is why replay also compares bits.

    excess is how much larger sum |x||w| is than for Gaussian inputs with outputs of
    the same size, per row. The monitor's limits scale with sum |x||w|, so a
    layer with a high excess is one where the mismatch trigger sees less.
    """
    xd, wd = x.reshape(-1, x.shape[-1]).double(), w.double()
    ref = xd @ wd.t()
    absprod = xd.abs() @ wd.abs().t()
    k = xd.shape[1]
    ratio = absprod.mean(1) / (math.sqrt(2 / math.pi * k) * math.sqrt(2 / math.pi) * ref.square().mean(1).sqrt())
    ratio = ratio[torch.isfinite(ratio)]
    if b is not None:
        ref = ref + b.double()
        absprod = absprod + b.double().abs()
    out, f32 = torch.finfo(dtype), torch.finfo(torch.float32)
    rel = max((k + 1) * f32.eps, 2.0 ** -9 if tf32 and dtype == torch.float32 else 0.0)
    tol = out.eps * ref.abs() + rel * absprod + 4 * out.tiny
    over = ~torch.isfinite(ref) | (ref.abs() + tol >= out.max) | (absprod >= f32.max)
    return Reference(ref, tol, tol + 2 * out.eps * absprod, over, float(ratio.median()) if len(ratio) else 0.0,
                     float(ratio.max()) if len(ratio) else 0.0)


def wrong_outputs(y: torch.Tensor, ref: Reference, split_sums: bool = False) -> Optional[str]:
    """None if y is right, else a description of its worst element."""
    tol = ref.split_tol if split_sums else ref.tol
    yd = y.detach().cpu().reshape(ref.y.shape).double()
    err = (yd - ref.y).abs()
    ok = (err <= tol) | (ref.may_overflow & ~torch.isfinite(yd))
    if bool(ok.all()):
        return None
    n = int((~ok).sum())
    score = torch.where(ok, torch.zeros_like(err), (err / tol).nan_to_num(nan=math.inf, posinf=math.inf))
    i, j = divmod(int(score.argmax()), y.shape[-1])
    return (f"{n} wrong output{'s' if n > 1 else ''}; [{i}, {j}] is {yd[i, j].item():.6g}, "
            f"expected {ref.y[i, j].item():.6g} (CPU float64 reference)")


# ---------------------------------------------------------------- the two paths
@torch.no_grad()
def _run_torch(c: Loaded, t: dict) -> torch.Tensor:
    return torch.nn.functional.linear(t["x"], t["w"], t["b"])


@torch.no_grad()
def _run_kernel(c: Loaded, t: dict) -> torch.Tensor:
    if "c" not in t:
        t["c"], t["cabs"] = ta.column_sums(t["w"], tf32=c.meta["tf32"])
        zero = torch.zeros(1, device=t["w"].device)
        t["bsum"] = zero if t["b"] is None else t["b"].float().sum().reshape(1)
        t["babs"] = zero if t["b"] is None else t["b"].float().abs().sum().reshape(1)
        t["res"] = torch.zeros(1, device=t["w"].device)
        # the config the job ran with, so that the same circuits do the same work
        cfg = c.meta["kernel_config"]
        t["config"] = ta.KernelConfig(**cfg) if cfg else check_config()
    y = ta.abft_linear(t["x"].reshape(-1, t["x"].shape[-1]), t["w"], t["b"], t["c"], t["cabs"], tf32=c.meta["tf32"],
                       config=t["config"], res=t["res"], bsum=t["bsum"], babs=t["babs"])[0]
    return y.view(*t["x"].shape[:-1], t["w"].shape[0])


PATHS: Dict[str, Callable[[Loaded, dict], torch.Tensor]] = {"torch": _run_torch, "kernel": _run_kernel}


# ---------------------------------------------------------------- results
@dataclass
class PathRun:
    """One capture on one device through one path."""
    index: int
    device: str
    path: str
    runs: int = 0
    changed: int = 0
    digest: str = ""
    reasons: List[str] = field(default_factory=list)
    doubts: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class CaptureResult:
    name: str
    layer: str
    step: int
    trigger: str
    gpu: dict
    status: str
    details: List[str]
    runs: List[PathRun]
    excess_median: float
    excess_worst: float


@dataclass
class ReplayReport:
    sdcwatch_version: str
    started_at: float
    seconds_budget: float
    device_type: str
    devices: Dict[int, str]
    captures: List[CaptureResult]
    damaged: List[str]  # captures that could not be read or replayed, with the reason
    skipped: Dict[str, int]
    software: Dict[str, Optional[str]]

    @property
    def lost_mismatches(self) -> int:
        return sum(n for k, n in self.skipped.items() if k.startswith("mismatch"))

    @property
    def exit_code(self) -> int:
        code = exit_code([c.status for c in self.captures], len(self.damaged))
        return 3 if self.lost_mismatches and code != 1 else code

    def to_dict(self) -> dict:
        return {**asdict(self), "exit_code": self.exit_code}


def exit_code(statuses: List[str], damaged: int) -> int:
    """0 pass, 1 a GPU failed, 2 something could not run, 3 not a pass and not proven."""
    if FAIL in statuses:
        return 1
    if any(s in _NOT_PROVEN for s in statuses):
        return 3
    return 2 if damaged or not statuses or COULD_NOT_RUN in statuses else 0


def decide(failed: List[str], errors: List[str], saved_wrong: Optional[str], weights_ok: Optional[bool],
           flagged: bool, notes: List[str]) -> str:
    """The result of one capture. PASS only when nothing at all speaks against it."""
    if failed:
        return FAIL
    if saved_wrong:
        return WRONG_AT_CAPTURE
    if weights_ok is False:
        return WEIGHTS_CHANGED
    if flagged or notes:
        return INCONCLUSIVE
    return COULD_NOT_RUN if errors else PASS


def compare_saved_bits(meta: dict, saved: str, replayed: Set[Tuple[str, str]],
                       sw: dict) -> Tuple[Optional[str], Optional[str]]:
    """Compare the saved output with replays of the same path: (wrong, note), at most one set.

    replayed holds (GPU model, digest). Different bits only prove a fault where the
    same bits are certain: the sdcwatch kernel on the same GPU model with the same
    software. cuBLAS can pick another kernel when a job uses several CUDA streams,
    so there a difference is a note. A CPU promises nothing, so it is left to the
    reference check.
    """
    gpu = meta["gpu"]
    if gpu["type"] != "cuda":
        return None, None
    same_model = {digest for name, digest in replayed if name == gpu["name"]}
    if saved in same_model:
        return None, None
    if not same_model:
        return None, f"no {gpu['name']} ran it, so the saved output could only be checked against the reference"
    if meta["software"] != sw:
        return None, "the saved output has other bits than the replay, but the software versions differ too"
    if meta["path"] == "kernel":
        return "the saved output has other bits than every replay of the same kernel", None
    return None, "the saved output has other bits than the replay (within rounding)"


# ---------------------------------------------------------------- running
def _devices(device_type: Optional[str], indices: Optional[List[int]]) -> List[DeviceInfo]:
    return [d for d in TorchBackend(device_type).devices() if indices is None or d.index in indices]


def _repeat(c: Loaded, run: PathRun, dev: DeviceInfo, t: dict, golden: torch.Tensor, deadline: float) -> None:
    """Rerun until the deadline and count the runs whose bits differ from the first."""
    try:
        if dev.torch_device.type == "cuda":
            torch.cuda.set_device(dev.torch_device)
        fn = PATHS[run.path]
        differs = torch.zeros(SYNC_EVERY, device=dev.torch_device)
        n = 0
        while n == 0 or time.monotonic() < deadline:
            # small batches at first, so one slow capture cannot run far past the deadline
            k = min(SYNC_EVERY, max(1, n))
            for i in range(k):
                differs[i] = _bits_differ(fn(c, t), golden)
            run.changed += int(differs[:k].sum())  # the one sync per batch
            n += k
            run.runs += k
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"


def _judge(y: torch.Tensor, ref: Reference, split_sums: bool) -> Tuple[Optional[str], Optional[str]]:
    """(wrong, doubt), at most one set.

    PyTorch lets cuBLAS split a bf16 or fp16 matmul and add the parts in that dtype.
    When x and w cancel, a healthy GPU can then leave the fp32 bound. An output
    between the two bounds is neither proof of a fault nor a pass.
    """
    why = wrong_outputs(y, ref)
    if why and split_sums and not wrong_outputs(y, ref, split_sums=True):
        return None, f"{why}, but sums split by cuBLAS could explain it"
    return why, None


def _run_path(c: Loaded, path: str, devs: List[DeviceInfo], ref: Reference, seconds: float) -> List[PathRun]:
    """One capture through one path: first run on each device in turn, then all devices repeat at once."""
    runs, ready = [], []
    for d in devs:
        run = PathRun(d.index, d.name, path)
        runs.append(run)
        try:
            if d.torch_device.type == "cuda":
                torch.cuda.set_device(d.torch_device)  # Triton launches on the current device
            t = {"index": d.index, **{k: None if v is None else v.to(d.torch_device)
                                      for k, v in (("x", c.x), ("w", c.w), ("b", c.b))}}
            golden = PATHS[path](c, t).clone()  # compiles the kernel, one device at a time
            run.runs = 1
            run.digest = _digest(golden)
            why, doubt = _judge(golden, ref, path == "torch" and c.meta["split_sums"])
            run.reasons += [why] if why else []
            run.doubts += [doubt] if doubt else []
            ready.append((run, d, t, golden))
        except Exception as e:
            run.error = f"{type(e).__name__}: {e}"
    deadline = time.monotonic() + seconds
    threads = [threading.Thread(target=_repeat, args=(c, run, d, t, golden, deadline)) for run, d, t, golden in ready]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    votes = [DeviceResult(r.index, r.device, digests=[r.digest]) for r in runs if r.digest]
    _cross_device_vote(votes)
    for v in votes:
        run = next(r for r in runs if r.index == v.index)
        run.reasons += [reason.split(": ", 1)[1] for reason in v.reasons]
        if run.changed:
            run.reasons.append(f"{run.changed} of {run.runs} runs gave other bits than the first run")
    return runs


def _replay_one(c: Loaded, devs: List[DeviceInfo], paths: List[str], seconds: float) -> CaptureResult:
    meta = c.meta
    ref = reference(c.x, c.w, c.b, c.y.dtype, meta["tf32"])
    runs: List[PathRun] = []
    # the job's matmul flags, so that the torch path picks the same kernel
    matmul, split = torch.backends.cuda.matmul, split_sum_flag(c.y.dtype)
    flags = {"allow_tf32": meta["tf32"], **({split: meta["split_sums"]} if split else {})}
    before, home = {k: getattr(matmul, k) for k in flags}, None
    if devs[0].torch_device.type == "cuda":
        home = torch.cuda.current_device()
    try:
        for k, v in flags.items():
            setattr(matmul, k, v)
        for path in paths:
            runs += _run_path(c, path, devs, ref, seconds)
    finally:
        for k, v in before.items():
            setattr(matmul, k, v)
        if home is not None:
            torch.cuda.set_device(home)

    where = devs[0].torch_device.type
    failed = [f"{device_label(where, r.index)}, {r.path}: {why}" for r in runs for why in r.reasons]
    errors = [f"{device_label(where, r.index)}, {r.path}: {r.error}" for r in runs if r.error]
    notes = [f"{device_label(where, r.index)}, {r.path}: {d}" for r in runs for d in r.doubts]
    saved_wrong, doubt = _judge(c.y, ref, meta["path"] == "torch" and meta["split_sums"])
    notes += [f"saved output: {doubt}"] if doubt else []
    if not all(bool(torch.isfinite(t).all()) for t in (c.x, c.w, c.b) if t is not None):
        notes.append("the saved inputs or weights hold NaN or inf, so the outputs they reach were not tested. If the "
                     "job diverged, look at the captures before this step")
    if not saved_wrong:
        same_path = {(r.device, r.digest) for r in runs if r.path == meta["path"] and r.digest}
        saved_wrong, note = compare_saved_bits(meta, _digest(c.y), same_path, software())
        notes += [note] if note else []
    ran = {r.index for r in runs if r.digest and not r.error}
    tested = [gpu_identity(d.torch_device) for d in devs if d.index in ran]
    origin = meta["gpu"]
    if not any(g["type"] == origin["type"] and g["uuid"] == origin["uuid"] for g in tested):
        notes.append("the GPU it was captured on was not tested")
    elif origin["type"] == "cuda" and origin["uuid"] is None:
        notes.append("this PyTorch does not report GPU UUIDs, so replay cannot tell whether the GPU it was "
                     "captured on was tested")
    flagged = meta["trigger"] == "mismatch"
    status = decide(failed, errors, saved_wrong, meta["weights_ok"], flagged, notes)
    details = failed + errors
    if saved_wrong:
        details.append(f"saved output: {saved_wrong}")
    if meta["weights_ok"] is False:
        details.append("the saved weights do not match the monitor's checksum: memory corruption, "
                       "or a missed refresh() after an optimizer step")
    if flagged and status == INCONCLUSIVE:
        details.append("the monitor flagged this step, but the saved output is not proven wrong")
    return CaptureResult(c.name, meta["layer"], meta["step"], meta["trigger"], origin, status, details + notes, runs,
                         ref.excess_median, ref.excess_worst)


def run_replay(path: str, seconds: float = 120.0, device_type: Optional[str] = None,
               devices: Optional[List[int]] = None) -> ReplayReport:
    """Replay every capture under path on every device (or the listed ones).

    seconds is the time for the repeated runs, shared equally by the captures and
    paths. All GPUs run at the same time. Loading and the CPU reference come on top.
    """
    require_safetensors()
    found = _find(path)
    if not found:
        raise RuntimeError(f"no captures in {path}")
    devs = _devices(device_type, devices)
    if not devs:
        raise RuntimeError("no devices found to replay on")
    paths = ["torch"] + (["kernel"] if ta.available(devs[0].torch_device) else [])
    started = time.time()
    results, damaged = [], []
    for d in found:  # one at a time, so the captures need not fit in memory together
        c, why = _try_load(d)
        if c is None:
            damaged.append(why)
            continue
        try:
            results.append(_replay_one(c, devs, paths, seconds / (len(found) * len(paths))))
        except Exception as e:  # for example not enough memory for the CPU reference
            damaged.append(f"{d.name}: {type(e).__name__}: {e}")
    return ReplayReport(__version__, started, seconds, devs[0].torch_device.type, {d.index: d.name for d in devs},
                        results, damaged, _read_skipped(path), software())


# ---------------------------------------------------------------- the report
def _count(n: int) -> str:
    return f"{n} capture{'' if n == 1 else 's'}"


def _last_line(rep: ReplayReport) -> str:
    by = {s: [c for c in rep.captures if c.status == s] for s in (FAIL, *_NOT_PROVEN, COULD_NOT_RUN)}
    cpu = " No GPU was tested." if rep.device_type == "cpu" else ""
    if by[FAIL]:
        bad = sorted({r.index for c in by[FAIL] for r in c.runs if r.reasons})
        who = ", ".join(device_label(rep.device_type, i) for i in bad)
        return f"{who} FAILED on {len(by[FAIL])} of {_count(len(rep.captures))}. See the reasons above.{cpu}"
    if by[WRONG_AT_CAPTURE]:
        n = len(by[WRONG_AT_CAPTURE])
        uuids = sorted({c.gpu["uuid"] for c in by[WRONG_AT_CAPTURE] if c.gpu.get("uuid")})
        local = {gpu_identity(torch.device("cuda", i))["uuid"]: f"GPU {i}" for i in rep.devices} \
            if rep.device_type == "cuda" else {}
        who = ", ".join(local.get(u, f"GPU {u}") for u in uuids) or "the device it ran on"
        return (f"{_count(n)} {'was' if n == 1 else 'were'} wrong when saved and did not reproduce. This is not a pass. "
                f"Keep {who} out of service and replay for longer under load.{cpu}")
    if by[WEIGHTS_CHANGED]:
        return (f"The weights in {_count(len(by[WEIGHTS_CHANGED]))} do not match the monitor's checksum. "
                f"This is not a pass.{cpu}")
    if by[INCONCLUSIVE]:
        return f"{_count(len(by[INCONCLUSIVE]))} gave no clear answer. This is not a pass.{cpu}"
    if rep.lost_mismatches:
        return (f"The monitor flagged {rep.lost_mismatches} calls that could not be saved, so they were not replayed. "
                f"This is not a pass.{cpu}")
    broken = len(rep.damaged) + len(by[COULD_NOT_RUN])
    if broken:
        return f"{_count(broken)} could not be replayed. This is not a pass.{cpu}"
    n = len(rep.devices)
    where = {"cpu": "the CPU", "mps": "the Apple GPU (MPS)"}.get(rep.device_type, "1 GPU" if n == 1 else f"all {n} GPUs")
    return f"{_count(len(rep.captures))} passed on {where}.{cpu}"


def format_replay(rep: ReplayReport) -> str:
    lines = [f"sdcwatch {rep.sdcwatch_version} replay: {_count(len(rep.captures))}, {rep.seconds_budget:g} s budget", ""]
    for c in rep.captures:
        lines.append(f"{c.layer}, step {c.step} ({c.trigger}): {c.status}")
        for path in dict.fromkeys(r.path for r in c.runs):
            runs = [r.runs for r in c.runs if r.path == path]
            span = f"{min(runs)}" if min(runs) == max(runs) else f"{min(runs)} to {max(runs)}"
            lines.append(f"     {path}: {span} runs per device")
        lines += [f"     - {d}" for d in c.details]
    lines += [f"Could not replay {d}" for d in rep.damaged]
    if rep.captures:
        fewest = min(r.runs for c in rep.captures for r in c.runs)
        if fewest:
            lines += ["", f"The least tested capture ran {fewest} times on a device. No failure in {fewest} runs means a "
                      f"failure rate below about {min(1.0, 3 / fewest):.2g} (95% confidence)."]
        lines.append(f"Cancellation: sum |x||w| is up to {max(c.excess_worst for c in rep.captures):.3g}x that of Gaussian "
                     "inputs. The higher it is, the less the monitor's mismatch trigger can see.")
    lines += [f"Not captured, {n}x: {why}" for why, n in rep.skipped.items()]
    lines += ["", _last_line(rep)]
    return "\n".join(lines)
