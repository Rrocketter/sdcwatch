"""Save the real inputs of chosen nn.Linear layers, to rerun them with `sdcwatch replay`.

Some faulty GPUs are only wrong on certain data, which synthetic inputs can miss.
Capture keeps the matmul inputs a job really used, with the output it got:

    monitor = ABFTMonitor(model, log, fused=True)     # optional, calibrated first
    with Capture(model, ["blocks.3.mlp.fc1"], "captures", every=1000, monitor=monitor) as cap:
        for batch in data:
            loss = model(batch).mean()
            loss.backward()
            cap.step()          # before optimizer.step(), which changes the weights
            optimizer.step()

Captures hold model weights and activations. They stay on this machine: nothing
here opens a network connection, and the files are readable by their owner only.

Layout: one folder per capture with tensors.safetensors and meta.json, and a
weights/ folder where each version of a weight is stored once, named by its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from . import __version__
from . import triton_abft as ta

_log = logging.getLogger(__name__)

FORMAT = 1
MAX_LAYERS = 4
MAX_HELD = 4           # calls kept per layer and step while waiting for the monitor's result
MIN_FREE = 0.10        # share of the disk that always stays free,
MIN_FREE_MAX = 10 ** 11  # but never more than this many bytes: a tenth of a large array is terabytes
_OVERHEAD = 2048       # safetensors header and meta.json, for the size estimate
_INT = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16}


def require_safetensors():
    try:
        import safetensors.torch
    except ImportError:
        raise RuntimeError('capture and replay need the safetensors package: pip install "sdcwatch[replay]"') from None
    return safetensors.torch


def software() -> Dict[str, Optional[str]]:
    """The versions that decide which bits a matmul gives."""
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "rocm": getattr(torch.version, "hip", None),
            "triton": ta.triton.__version__ if ta.HAVE_TRITON else None}


def gpu_identity(device: torch.device) -> Dict[str, Optional[str]]:
    if device.type != "cuda":
        return {"type": device.type, "name": device.type, "uuid": None}
    props = torch.cuda.get_device_properties(device)
    uuid = getattr(props, "uuid", None)  # older PyTorch versions do not have it
    return {"type": "cuda", "name": props.name, "uuid": None if uuid is None else str(uuid)}


def _disk(path) -> tuple:
    """(total, free) bytes of the disk that holds path."""
    d = shutil.disk_usage(path)
    return d.total, d.free


def _digest(t: torch.Tensor) -> torch.Tensor:
    """Sum of the raw bit patterns, on t's device. Any single flipped bit changes it. Does not wait."""
    return t.view(_INT[t.dtype]).sum(dtype=torch.int64)


def _to_host(t: torch.Tensor) -> torch.Tensor:
    """Copy to the CPU and make sure the copy has the same bits."""
    t = t.contiguous()
    h = t.cpu()
    if int(_digest(t)) != int(_digest(h)):
        raise RuntimeError("the copy to the host changed the data")
    return h


def _write(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _lock(root: Path):
    """Hold the folder for this process. The lock goes away with the process, however it ends."""
    try:
        import fcntl
    except ImportError:  # Windows
        return None
    fd = os.open(root / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise ValueError(f"{root} is in use by another capture. Give each process (rank) its own folder; "
                         "sdcwatch replay reads subfolders") from None
    except OSError:  # a file system without locks
        pass
    return fd


@dataclass
class _Call:
    """One forward call of a layer, kept on the device until step()."""
    x: torch.Tensor
    y: torch.Tensor
    w_digest: torch.Tensor
    b_digest: Optional[torch.Tensor]
    checksum: Optional[torch.Tensor]  # the monitor's stored column sums of the weights
    tf32: bool
    split_sums: bool  # cuBLAS may add partial sums in bf16 or fp16


def split_sum_flag(dtype: torch.dtype) -> Optional[str]:
    """The torch.backends.cuda.matmul flag that allows split sums in this dtype."""
    return {torch.bfloat16: "allow_bf16_reduced_precision_reduction",
            torch.float16: "allow_fp16_reduced_precision_reduction"}.get(dtype)


class Capture:
    """Save inputs, weights and output of the named nn.Linear layers.

    every: save the first call of each layer on every N-th step.
    monitor: a calibrated ABFTMonitor on the same model. Every step whose forward
    check flags one of the layers is saved. The monitor only knows about a mismatch
    after flush(), so the inputs and outputs of the layers are copied and kept on
    the GPU until step(). Mismatches in the backward check are not captured.

    Call step() once per step, after the forward (and backward) pass and before the
    optimizer. It flushes the monitor. At most max_captures captures and max_bytes
    bytes are kept, and a tenth of the disk (at most 100 GB) stays free. When there is no room, a
    mismatch replaces the oldest scheduled capture, never the other way around.
    What was not saved is counted in .skipped, by reason.

    An error while capturing never reaches the job: it is counted in .skipped too.
    """

    def __init__(self, model: nn.Module, layers: Sequence[str], path, every: Optional[int] = None, monitor=None,
                 max_captures: int = 20, max_bytes: int = 5 * 2 ** 30) -> None:
        self._st = require_safetensors()
        if every is None and monitor is None:
            raise ValueError("give every=N, monitor=..., or both")
        if every is not None and every < 1:
            raise ValueError("every must be 1 or more")
        if not 1 <= len(set(layers)) <= MAX_LAYERS:
            raise ValueError(f"name 1 to {MAX_LAYERS} layers")
        mods = dict(model.named_modules())
        for name in layers:
            m = mods.get(name)
            if not isinstance(m, nn.Linear):
                raise ValueError(f"{name!r} is not an nn.Linear of this model")
            if m.weight.dtype not in _INT:
                raise ValueError(f"{name} is {m.weight.dtype}; capture supports bf16, fp16 and fp32")
            if monitor is None and "forward" in m.__dict__:
                raise ValueError(f"{name} runs through a fused ABFTMonitor: pass it as monitor=")
            if monitor is not None and name not in monitor.layer_tau:
                raise ValueError(f"the monitor has no calibrated limit for {name}: run start_calibration(), clean "
                                 "batches and finish_calibration() first. The default limit is far too loose for this")
        self.layers = {n: mods[n] for n in dict.fromkeys(layers)}
        self.every, self.monitor = every, monitor
        self.max_captures, self.max_bytes = max_captures, max_bytes
        self.root = Path(path)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = _lock(self.root)
        for old in [*self.root.glob(".tmp-*"), *self.root.glob("weights/.tmp-*")]:  # left by a killed job
            shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
        try:
            self.skipped: Dict[str, int] = json.loads((self.root / "skipped.json").read_text())
        except (OSError, ValueError):
            self.skipped = {}
        self._step = 0
        self._held: Dict[str, List[_Call]] = {}
        self._lost: Dict[str, str] = {}  # layer -> why a call of this step was not kept
        self._flagged_now: set = set()  # layers flagged since the last step()
        if monitor is not None:
            monitor.log.listeners.append(self._on_event)
        self._handles = [m.register_forward_hook(
            lambda mod, args, kwargs, out, name=n: self._hook(name, mod, args, kwargs, out), with_kwargs=True)
            for n, m in self.layers.items()]

    def __enter__(self) -> "Capture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        if self.monitor is not None and self._on_event in self.monitor.log.listeners:
            self.monitor.log.listeners.remove(self._on_event)
        if self._held and not self._step:
            _log.warning("sdcwatch capture: step() was never called, so nothing was captured")
        self._held.clear()
        self._save_skipped()
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    # ---------------------------------------------------------------- in the forward pass
    def _scheduled(self, step: int) -> bool:
        return self.every is not None and step % self.every == 0

    @torch.no_grad()
    def _hook(self, name: str, m: nn.Linear, args, kwargs, out) -> None:
        if self.monitor is None and not self._scheduled(self._step + 1):
            return
        held = self._held.setdefault(name, [])
        if len(held) >= MAX_HELD:
            self._lost[name] = f"more than {MAX_HELD} calls in one step"
            return
        try:
            x = args[0] if args else kwargs["input"]
            if out.dtype not in _INT:
                raise TypeError(f"output dtype {out.dtype} is not supported")
            st = self.monitor.state[name] if self.monitor is not None else None
            fused = self.monitor is not None and self.monitor.fused
            held.append(_Call(
                # copies: later in-place operations may overwrite both
                x.detach().clone(), out.detach().clone(), _digest(m.weight.detach()),
                None if m.bias is None else _digest(m.bias.detach()),
                None if st is None else (st["c"].clone() if fused else st[0]),  # refresh() overwrites c
                bool(self.monitor.tf32 if fused else torch.backends.cuda.matmul.allow_tf32),
                not fused and out.is_cuda and split_sum_flag(out.dtype) is not None
                and bool(getattr(torch.backends.cuda.matmul, split_sum_flag(out.dtype)))))
        except Exception as e:
            self._lost[name] = f"{type(e).__name__}: {e}"

    # ---------------------------------------------------------------- between steps
    def step(self) -> None:
        """Save what this step's triggers ask for, and drop the rest."""
        self._step += 1
        held, self._held = self._held, {}
        lost, self._lost = self._lost, {}
        try:
            if self.monitor is not None:
                self.monitor.flush()  # calls _on_event for each mismatch
        except Exception as e:
            self._skip("mismatch", f"the monitor could not be read: {type(e).__name__}: {e}")
        flagged, self._flagged_now = self._flagged_now, set()
        for name in self.layers:
            trigger = "mismatch" if name in flagged else "every" if self._scheduled(self._step) else None
            if trigger is None:
                continue
            calls = held.get(name, [])
            if trigger == "every":
                calls = calls[:1]
            if name in lost and (trigger == "mismatch" or not calls):
                self._skip(trigger, lost[name])
            elif trigger == "mismatch" and not calls:
                self._skip(trigger, "the layer's inputs were not kept")
            for i, call in enumerate(calls):
                try:
                    why = self._save(name, call, i, trigger)
                except Exception as e:
                    why = f"{type(e).__name__}: {e}"
                if why:
                    self._skip(trigger, why)

    def _on_event(self, e) -> None:
        if e.detector in (self.monitor.name, self.monitor.name + "_store"):
            self._flagged_now.add(e.module_name)

    def _skip(self, trigger: str, why: str) -> None:
        key = f"{trigger}: {why}"
        new = key not in self.skipped
        self.skipped[key] = self.skipped.get(key, 0) + 1
        if new:  # logged, not warned: a warning can be turned into an exception
            _log.warning("sdcwatch capture: a call was not saved. %s", key)
        if new or trigger == "mismatch":  # the rest is written by close()
            self._save_skipped()

    def _save_skipped(self) -> None:
        if self.skipped:
            try:
                _write(self.root / ".skipped.tmp", json.dumps(self.skipped, indent=2).encode())
                os.replace(self.root / ".skipped.tmp", self.root / "skipped.json")
            except Exception:  # most likely the full disk that is being reported
                pass

    @torch.no_grad()
    def _save(self, name: str, call: _Call, index: int, trigger: str) -> Optional[str]:
        """Write one capture. Returns why not, or None."""
        m = self.layers[name]
        w0, b0 = m.weight.detach(), None if m.bias is None else m.bias.detach()
        if int(_digest(w0)) != int(call.w_digest) or (b0 is not None and int(_digest(b0)) != int(call.b_digest)):
            return "the weights changed after the forward pass (call step() before the optimizer)"
        dt = call.y.dtype  # what the matmul ran in: under autocast, not the dtype of the weights
        fused = self.monitor is not None and self.monitor.fused
        config = None
        if fused:
            config = ta.used_config(call.x.numel() // m.in_features, m.out_features, m.in_features, dt,
                                    self.monitor.check_store, call.tf32, call.y.device)
            if config is None:
                return "the kernel config of this call is unknown"
        w = _to_host(w0)
        tensors = {"x": _to_host(call.x.to(dt)), "y": _to_host(call.y)}
        if b0 is not None:
            tensors["b"] = _to_host(b0.to(dt))
        weights_ok = None
        if call.checksum is not None:
            tensors["c"] = call.checksum.detach().cpu().contiguous()
            weights_ok = _matches_checksum(w, tensors["c"], fused and call.tf32)
        weights = self._st.save({"w": w.to(dt).contiguous()})
        sha = hashlib.sha256(weights).hexdigest()
        body = self._st.save(tensors)
        wfile = self.root / "weights" / f"{sha}.safetensors"
        why = self._make_room(len(body) + _OVERHEAD, wfile, len(weights), trigger)
        if why:
            return why
        meta = {
            "format": FORMAT, "sdcwatch": __version__, "layer": name, "step": self._step, "call": index,
            "trigger": trigger, "time": time.time(), "path": "kernel" if fused else "torch",
            "dtype": str(dt).replace("torch.", ""), "tf32": call.tf32, "split_sums": call.split_sums,
            "kernel_config": None if config is None else asdict(config),
            "software": software(), "gpu": gpu_identity(call.y.device), "weights_ok": weights_ok,
            "weights": wfile.name, "sha256": hashlib.sha256(body).hexdigest(),
        }
        # Everything is written under a temporary name and renamed at the end, so a
        # job that is killed here leaves nothing that replay would read.
        tag = secrets.token_hex(4)
        tmp = self.root / f".tmp-{tag}"
        try:
            if not wfile.exists():
                wfile.parent.mkdir(mode=0o700, exist_ok=True)
                wtmp = wfile.with_name(f".tmp-{tag}")
                try:
                    _write(wtmp, weights)
                    os.replace(wtmp, wfile)
                finally:
                    wtmp.unlink(missing_ok=True)
            tmp.mkdir(mode=0o700)
            _write(tmp / "tensors.safetensors", body)
            _write(tmp / "meta.json", json.dumps(meta, indent=2).encode())
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)[:80]
            os.rename(tmp, self.root / f"{self._step:09d}-{index}-{safe}-{tag}")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            self._drop_unused_weights()
            raise
        return None

    # ---------------------------------------------------------------- limits
    def _existing(self) -> Dict[Path, dict]:
        out = {}
        for f in sorted(self.root.glob("[!.]*/meta.json")):
            try:
                out[f.parent] = json.loads(f.read_text())
            except (OSError, ValueError):
                out[f.parent] = {}  # damaged: it still counts, and is never replaced
        return out

    def _make_room(self, body: int, wfile: Path, weights: int, trigger: str) -> Optional[str]:
        """Check the limits, replacing scheduled captures for a mismatch. Returns why there is no room."""
        caps = self._existing()
        total, free = _disk(self.root)
        used = _size(self.root)
        victims = sorted((p for p, m in caps.items() if m.get("trigger") == "every"),
                         key=lambda p: caps[p].get("time", 0)) if trigger == "mismatch" else []
        drop: List[Path] = []
        while True:
            left = {p: m for p, m in caps.items() if p not in drop}
            kept_w = {m.get("weights") for m in left.values()}
            gone_w = {caps[p]["weights"] for p in drop} - kept_w
            freed = sum(_size(p) for p in drop) + sum(
                f.stat().st_size for f in (wfile.parent / n for n in gone_w) if f.name != wfile.name and f.exists())
            need = body + (0 if wfile.exists() else weights) - freed
            if len(left) >= self.max_captures:
                why = f"{self.max_captures} captures are the limit"
            elif used + need > self.max_bytes:
                why = f"{self.max_bytes} bytes are the limit"
            elif free - need < min(MIN_FREE * total, MIN_FREE_MAX):
                why = f"less than {MIN_FREE:.0%} of the disk (at most {MIN_FREE_MAX // 10 ** 9} GB) would stay free"
            else:
                break
            if not victims:
                return why  # nothing was removed
            drop.append(victims.pop(0))
        for p in drop:
            shutil.rmtree(p)
        if drop:
            self._drop_unused_weights(keep=wfile.name)
        return None

    def _drop_unused_weights(self, keep: str = "") -> None:
        used = {m.get("weights") for m in self._existing().values()} | {keep}
        for f in (self.root / "weights").glob("*.safetensors"):
            if f.name not in used:
                f.unlink(missing_ok=True)


def _matches_checksum(w: torch.Tensor, c: torch.Tensor, tf32: bool) -> bool:
    """Do these weights still have the column sums the monitor stored?

    c is an fp32 sum over N rows made on the GPU, so it is off by a few units of
    fp32 rounding. The margin is well above that, and at 4096 rows still about a
    quarter of an average weight, so one flipped sign of such a weight shows.

    A c that is NaN or inf says that the weights already were when it was stored
    (the job diverged), or that the fp32 sum overflowed. Only weights that could not
    have given it are wrong.
    """
    if tf32 and w.dtype == torch.float32 and not ta.is_rocm():
        w = ta.round_tf32_torch(w)
    wd = w.double()
    f32, absum = torch.finfo(torch.float32), wd.abs().sum(0)
    tol = 8 * math.sqrt(w.shape[0]) * f32.eps * absum + 1e-30
    close = torch.isfinite(absum) & ((c.double() - wd.sum(0)).abs() <= tol)
    return bool(torch.where(torch.isfinite(c), close, ~(absum < 0.99 * f32.max)).all())
