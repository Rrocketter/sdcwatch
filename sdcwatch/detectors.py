"""Detectors for silent data corruption in PyTorch models.

- ABFTMonitor: algorithm-based fault tolerance for nn.Linear. Uses checksum
  vectors of the weights stored at attach time, so it catches both corrupted
  results (transient compute faults) and corrupted stored weights.
  fused=True runs every Linear through a Triton kernel that checks the fp32
  accumulator before rounding (see triton_abft.py).
- WeightFingerprint: cheap exact checksum of all parameters, to compare across
  time (inference) or across data-parallel replicas (training).
- CanaryCheck: run a fixed known-answer input and compare with the recorded output.
- ActivationStats: running statistics of per-layer output norms; flags outliers.
"""
from __future__ import annotations

import hashlib
import math
import types
import warnings
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn


@dataclass
class Event:
    detector: str
    module_name: str
    detail: str


class EventLog:
    def __init__(self) -> None:
        self.events: List[Event] = []

    def add(self, e: Event) -> None:
        self.events.append(e)

    def clear(self) -> None:
        self.events.clear()

    def detectors(self) -> set:
        return {e.detector for e in self.events}


class CalibrationError(RuntimeError):
    """A layer gave a wrong result during calibration, so no limit was set from it."""


REFERENCE_ROWS = 32  # calibration: rows checked element by element on the CPU
# Largest clean ratio that calibration accepts, in the units of each limit. A ratio above it with a
# correct output means that the checksum side is wrong. The largest clean ratios we could make on
# purpose were 10.8 (standard, K = 4096) and 8.6 (tight). Standard ratios grow with sqrt(K).
SAFE_RATIO = 16.0
# Calibration checks a layer again only when its clean ratio is this much above the last checked one. So a
# fault that starts during calibration can widen its limit by at most this factor without being seen.
RECHECK = 1.25
TIGHT_CALIBRATION_MARGIN = 1.5  # chosen on development seeds, see NOTES-better-limits.md


@torch.no_grad()
def _reference_error(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], y: torch.Tensor,
                     c: Optional[torch.Tensor] = None, tf32: bool = False) -> Optional[str]:
    """Compare y = x W^T + b with a product on the CPU: fp32 first, and float64 for every output that is
    not clearly right. None if it is right.

    A limit that is learned on the GPU must not be learned from a fault. Yiheng Gao found that problem
    in the health check: a fault that was there from the start raised its own limit. The rows whose
    sums are furthest from x . c are checked element by element, plus evenly spaced ones, because a
    stuck output column can leave every row equally wrong. c, the stored column sums of w, is checked too.
    """
    x, y, w = x.detach(), y.detach(), w.detach()
    m, k = x.shape
    n = w.shape[0]
    f32 = torch.finfo(torch.float32).eps
    if m > REFERENCE_ROWS:
        half = REFERENCE_ROWS // 2
        cs = w.sum(0, dtype=torch.float32)
        bsum = b.detach().sum(dtype=torch.float32) if b is not None else 0.0
        far = (y.sum(1, dtype=torch.float32) - x.float() @ cs - bsum).abs().nan_to_num(nan=float("inf"))
        rows = torch.cat([far.topk(half).indices, torch.linspace(0, m - 1, half, device=x.device).long()])
        x, y = x[rows], y[rows]
    else:
        rows = torch.arange(m)
    x, y, wc = x.cpu(), y.cpu(), w.cpu()
    bf = b.detach().cpu().float() if b is not None else torch.zeros(1)
    # First an fp32 product on the CPU, with half of the tolerance. Its own rounding error is far below
    # the other half. Only what does not pass needs float64.
    flat = not wc.t().is_contiguous()  # the backward checks pass transposed tensors, which are slow to convert
    wf = (wc if flat else wc.t()).float()

    def product(xf, wf):
        return (wf @ xf.t()).t() if flat else xf @ wf

    ref, cd = product(x.float(), wf), wf.sum(0 if flat else 1) if c is not None else None
    if c is not None:
        got = c.detach().cpu().double()
        rel = 2 ** -10 if tf32 else 16 * f32 * math.sqrt(n)
        j = (~((got - cd).abs() <= rel / 2 * cd.abs())).nonzero()[:, 0]  # |cd| is at most sum |w|
        if len(j):
            wj = wc[:, j].double()
            exact, total = wj.sum(0), wj.abs().sum(0)
            bad = ~((got[j] - exact).abs() <= rel * total + 1e-37) & torch.isfinite(exact) & (total < 1e38)
            if bad.any():
                i = int(bad.nonzero()[0])
                return f"the stored checksum of input {int(j[i])} is {float(got[j[i]]):.6g}, expected {float(exact[i]):.6g}"
    # output rounding (some backends round again after adding the bias), plus the largest rounding error of
    # K accumulated products
    out = torch.finfo(y.dtype)
    if x.dtype == torch.bfloat16:
        acc = 2 * (2e-7 + 1.4e-5 * (k / 2048) ** 1.3)
    elif x.dtype == torch.float16:
        acc = 2 * (2e-7 + 1.27e-8 * k)
    else:
        acc = 2.0 ** -10 if tf32 else 0.0
    if y.dtype != w.dtype:  # autocast also rounds the inputs and the weights
        acc += 2 * out.eps
    acc += 16 * f32 * math.sqrt(k)

    def wrong(r, e, size):  # r: x W^T + b, e: how far y is from it, size: |x| |W|^T + |b|
        return ~(e <= out.eps * (r.abs() + b_abs) + acc * size + 4 * out.tiny)

    b_abs, r = bf.abs(), ref + bf
    i, j = wrong(r, (y.float() - r).abs(), ref.abs() / 2).nonzero(as_tuple=True)  # size is at least |ref|
    if len(i) > 64:  # usual in fp32: take the real size, also from fp32
        size = product(x.float().abs(), wf.abs())
        i, j = wrong(r, (y.float() - r).abs(), size / 2).nonzero(as_tuple=True)
    if not len(i):
        return None
    if len(i) * 8 < ref.numel():
        parts = [(x[p].double(), wc[q].double()) for p, q in zip(i.split(1024), j.split(1024))]
        ref = torch.cat([(u * v).sum(1) for u, v in parts])
        size = torch.cat([(u.abs() * v.abs()).sum(1) for u, v in parts])
    else:
        xd, wd = x.double(), wc.double()
        ref, size = (xd @ wd.t())[i, j], (xd.abs() @ wd.abs().t())[i, j]
    if b is not None:
        ref, size, b_abs = ref + bf[j].double(), size + b_abs[j].double(), b_abs[j].double()
    got = y[i, j].double()
    known = torch.isfinite(ref) & (size < 1e38) & (ref.abs() < 0.99 * out.max)  # elsewhere y may overflow
    bad = known & wrong(ref, (got - ref).abs(), size)
    if not bad.any():
        return None
    at = int(bad.nonzero()[0])
    return (f"output [{int(rows[i[at]])}, {int(j[at])}] is {float(got[at]):.6g}, expected {float(ref[at]):.6g} "
            "(float64 reference on the CPU)")


class _FusedLinearFn(torch.autograd.Function):
    """Forward through the checked Triton kernel. Backward with plain matmuls, or,
    when backward is a callable (ABFTMonitor(check_backward=True)), through it:
    it runs both gradient matmuls through the checked kernel too."""

    @staticmethod
    def forward(ctx, x2, w, b, holder, kwargs, backward=None):
        from .triton_abft import abft_linear
        y, part, exp, bound, outpart = abft_linear(x2, w, b, **kwargs)
        holder["stats"] = (part, exp, bound, outpart)
        ctx.save_for_backward(x2, w)
        ctx.has_bias = b is not None
        ctx.checked_backward = backward
        return y

    @staticmethod
    def backward(ctx, gy):
        x2, w = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if ctx.checked_backward is not None and gy.dtype == w.dtype:
            gx, gw = ctx.checked_backward(gy, x2, w, need_x, need_w)
        else:
            gx = gy @ w if need_x else None
            gw = gy.t() @ x2 if need_w else None
        gb = gy.sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return gx, gw, gb, None, None, None


class ABFTMonitor:
    """Checksum check on every nn.Linear output.

    For y = x W^T + b, the row sum of y must equal x . c + sum(b), where c is the
    column sum of W (c_j = sum_i W_ij). c is stored once at attach time, so a
    flipped weight bit changes y but not c, and is caught.

    Unfused (default): a forward hook recomputes the row sum of the stored output.
    The tolerance scales with the floating point error of the sums, including the
    rounding of outputs to the output dtype, which dominates in bf16.

    fused=True: every Linear runs through a Triton matmul that compares the row
    sum of the fp32 accumulator, before rounding, with x . c. The clean error is
    fp32 noise only, in every precision. check_store=True also re-reads the stored
    output and compares its row sum with the one the kernel wrote, to catch faults
    on the store path or in memory after the store (logged as name + "_store").

    limit="tight" (fused only, off by default) uses a tighter limit for the forward
    check of bf16 and fp16 layers with up to 4096 inputs. It catches more small
    faults. fp16 layers with only tiny weights keep the standard limit, because the
    tight one fails there. It was tested on one GPU model, and it can give false alarms when both
    the inputs and the weights of each output have an average far from zero. All
    other checks keep the standard limit. limit_report() shows what each layer uses.
    """

    def __init__(self, model: nn.Module, log: EventLog, tau: float = 64.0, name: str = "abft",
                 deferred: Optional[bool] = None, fused: bool = False, check_store: bool = False,
                 tf32: Optional[bool] = None, check_backward: bool = False,
                 limit: str = "standard") -> None:
        """deferred: keep results on the device and only read them in flush(), so the
        check never forces a GPU sync mid-forward. Defaults to True on CUDA.

        check_backward (fused only): also run the two gradient matmuls of every
        Linear, dL/dx = dL/dy W and dL/dW = dL/dy^T x, through the checked kernel.
        Mismatches are logged as name + "_bwd". The bias gradient (a sum) is not
        checked."""
        if limit not in ("standard", "tight"):
            raise ValueError(f'limit must be "standard" or "tight", got {limit!r}')
        if limit == "tight" and not fused:
            raise ValueError('limit="tight" needs fused=True')
        self.log = log
        self.limit = limit
        self._tight = {}  # layer -> coefficients, for the layers that use the tight limit
        self._checked = {}  # calibration: key -> largest ratio whose output was checked on the CPU
        self._wrong = {}  # calibration: key -> what was wrong
        if deferred is None:
            deferred = any(p.is_cuda for p in model.parameters())
        self.deferred = deferred
        self._pending = []
        self.name = name
        self.tau = tau  # used for layers that were not calibrated
        self.layer_tau = {}
        self.calibrating = False
        self._max_ratio = {}
        self.handles = []
        self.state = {}
        self.fused = fused
        self.check_store = check_store
        self.check_backward = check_backward
        if check_backward and not fused:
            raise ValueError("check_backward needs fused=True")
        self.kernel_check = True  # set False to time the bare Triton matmul
        self.tf32 = torch.backends.cuda.matmul.allow_tf32 if tf32 is None else tf32
        self._mods = {}
        self._slots = {}  # fused: key -> index in self._res
        self._res = None  # fused: worst ratio per check since the last flush, on the device
        if fused:
            from . import triton_abft
            dev = next(model.parameters()).device
            if not triton_abft.available(dev):
                raise RuntimeError(f"fused ABFT needs Triton on CUDA (or TRITON_INTERPRET=1 on CPU); got {dev}")
            if limit == "tight" and dev.type == "cuda":
                gpu = torch.cuda.get_device_name(dev)
                if gpu not in triton_abft.TIGHT_GPUS:
                    warnings.warn(f"sdcwatch: the tight limit was only tested on {', '.join(triton_abft.TIGHT_GPUS)}, "
                                  f"not on {gpu}. It may give false alarms here. "
                                  "Run scripts/check_new_gpu.py to test this GPU.", stacklevel=2)
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear):
                self._attach(name, m)

    # ---------------------------------------------------------------- attach
    @torch.no_grad()
    def _attach(self, name: str, m: nn.Linear) -> None:
        if self.fused:
            if "forward" in m.__dict__:
                raise RuntimeError(f"{name} already has a patched forward (two fused monitors?)")
            self._mods[name] = m
            for key in (name, name + "#store") + ((name + "#bwd_x", name + "#bwd_w") if self.check_backward else ()):
                self._slots[key] = len(self._slots)
            self.state[name], flag = self._fused_state(name, m)
            self._settle(name, m, self.state[name], flag is not None and bool(flag))
            m.forward = types.MethodType(lambda mod, x, name=name: self._fused_forward(name, mod, x), m)
            if self.check_store:
                # The store check must see the output after every other forward hook
                # (a fault injector, for example), so it runs in a hook. The default
                # in-kernel check needs no hook: a module with hooks takes PyTorch's
                # slower call path, which costs host time on every layer.
                self.handles.append(m.register_forward_hook(
                    lambda mod, inp, out, name=name: self._check_fused(name, mod, out, inp[0])))
            return
        w = m.weight.detach()
        acc = torch.float64 if w.device.type == "cpu" else torch.float32
        c = w.to(acc).sum(0)
        c_abs = w.to(acc).abs().sum(0)
        b = m.bias.detach().to(acc) if m.bias is not None else None
        self.state[name] = (c, c_abs, b, acc, torch.finfo(w.dtype).eps)
        self.handles.append(m.register_forward_hook(
            lambda mod, inp, out, name=name: self._check(name, inp[0], out, mod)))

    @torch.no_grad()
    def _fused_state(self, name: str, m: nn.Linear) -> tuple:
        """(state, flag). flag is None, or the flag of tight_sums() for _settle()."""
        from .triton_abft import column_sums, tight_coefficients, tight_sums
        w, flag = m.weight.detach(), None
        if self.limit == "tight" and tight_coefficients(w.dtype, m.in_features) is not None:
            c = w.sum(0, dtype=torch.float32).contiguous() if w.device.type != "cpu" else column_sums(w)[0]
            cabs, flag = tight_sums(w, c)
        else:
            c, cabs = column_sums(w, tf32=self.tf32)
        if m.bias is not None:
            bf = m.bias.detach().float()
            bsum, babs = bf.sum().reshape(1), bf.abs().sum().reshape(1)
        else:
            bsum = babs = torch.zeros(1, device=m.weight.device)
        st = {"c": c, "cabs": cabs, "bsum": bsum, "babs": babs}
        if self.check_backward:
            # dL/dx = dL/dy W is abft_linear(dL/dy, W^T): its checksum vector is the
            # column sums of W^T, i.e. the row sums of W, stored like c
            st["c_bwd"], st["cabs_bwd"] = column_sums(m.weight.detach().t(), tf32=self.tf32)
            st["zero"] = torch.zeros(1, device=m.weight.device)
        return st, flag

    @torch.no_grad()
    def _settle(self, name: str, m: nn.Linear, st: dict, flag: Optional[bool]) -> None:
        """Pick the layer's limit, now that the flag of tight_sums() is known, and correct st for it."""
        from .triton_abft import column_sums, tight_norms
        w = m.weight.detach()
        tight = self._tight_for(m, flag)
        if flag:
            st["cabs"] = tight_norms(w) if tight else column_sums(w)[1]
        if tight is not None:
            self._tight[name] = tight
        else:
            self._tight.pop(name, None)

    def _tight_for(self, m: nn.Linear, flag: Optional[bool]) -> Optional[tuple]:
        """The coefficients of the tight limit for this layer, or None if it uses the standard limit."""
        from .triton_abft import tight_coefficients
        if self.limit != "tight" or (flag and m.weight.dtype == torch.float16):
            return None
        return tight_coefficients(m.weight.dtype, m.in_features)

    # ------------------------------------------------------------ calibration
    def start_calibration(self) -> None:
        """Run clean batches after this to measure normal rounding error per layer."""
        self.flush()  # do not mix pending checks into the calibration
        self.calibrating = True
        self._max_ratio.clear()
        self._checked.clear()
        self._wrong.clear()

    def finish_calibration(self, margin: float = 8.0, floor: float = 1e-3) -> dict:
        """Set each layer's threshold to margin x the worst clean error seen.

        The analytic bound is very loose in practice (clean errors sit near
        0.001x of it), so calibration makes the check far more sensitive.

        Layers with the tight limit already have a limit, and calibration can only make it
        wider: max(1, 1.5 x the worst clean error). margin and floor do not apply to them.

        A fault that was there during calibration must not set its own limit, so some outputs
        of every layer were compared with a float64 product on the CPU. If one was wrong, this
        raises CalibrationError and sets no limits. A result that came from a CUDA graph replay
        cannot be compared. Its layer gets a limit too, with a warning.
        """
        self.flush()
        self.calibrating = False
        if self._wrong:
            self.layer_tau = {}
            raise CalibrationError("no limits were set, because calibration found a problem in " + "; ".join(
                f"{k}: {why}" for k, why in self._wrong.items()))
        replayed = [k for k, v in self._max_ratio.items() if v > RECHECK * self._checked.get(k, -1.0)]
        if replayed:
            warnings.warn("sdcwatch: calibration did not verify " + ", ".join(replayed) + ". Their largest clean "
                          "error came from a CUDA graph replay, which cannot be compared with the CPU reference. If the "
                          "GPU was already faulty, the fault set its own limit there. To verify these layers, calibrate "
                          "without the graph.", stacklevel=2)
        self.layer_tau = {k: max(1.0, v * TIGHT_CALIBRATION_MARGIN) if k in self._tight else max(v * margin, floor)
                          for k, v in self._max_ratio.items()}
        return dict(self.layer_tau)

    def _tolerance(self, key: str) -> float:
        return self.layer_tau.get(key, 1.0 if key in self._tight else self.tau)

    def limits(self) -> dict:
        """{check: {"limit": "tight" or "standard", "calibrated": bool, "threshold": float}}.

        A tight threshold of 1 is the tight limit itself. A standard one is in fp32 noise units.
        """
        return {k: {"limit": "tight" if k in self._tight else "standard", "calibrated": k in self.layer_tau,
                    "threshold": self._tolerance(k)} for k in (self._slots if self.fused else self.state)}

    def limit_report(self) -> str:
        """Which limit every layer uses, as a table to print."""
        rows = [("check", "limit", "calibrated", "threshold")]
        rows += [(k, v["limit"], "yes" if v["calibrated"] else "no", f"{v['threshold']:.3g}") for k, v in self.limits().items()]
        width = [max(len(r[i]) for r in rows) for i in range(4)]
        return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip() for r in rows)

    def _check_calibration(self, key: str, ratio: Optional[float], x: torch.Tensor, w: torch.Tensor,
                           b: Optional[torch.Tensor], y: torch.Tensor, c: Optional[torch.Tensor] = None) -> None:
        """Check one clean output on the CPU, the first time and when it raises the layer's ratio by RECHECK.

        ratio: the largest ratio so far, or None to read it from the results on the device.
        """
        if ratio is None:
            if x.is_cuda and torch.cuda.is_current_stream_capturing():
                return  # finish_calibration() warns about it
            ratio = float(self._res[self._slots[key]])
        finite = math.isfinite(ratio)
        safe = SAFE_RATIO * (1.0 if key in self._tight else max(1.0, math.sqrt(x.shape[1] / 2048)))
        if key in self._wrong or ratio <= min(safe, RECHECK * self._checked.get(key, -1.0)):
            return
        why = _reference_error(x, w, b, y, c, self.tf32 and x.dtype == torch.float32)
        if why is None and finite and ratio > safe and y.dtype == w.dtype:
            why = f"its checksum error is {ratio:.3g}, above the largest safe value of {safe:.3g}, but its output is right"
        if why is None:
            if finite:
                self._checked[key] = ratio
            return
        self._wrong[key] = why
        self.log.add(Event(self._detector(key), key.split("#")[0], f"wrong during calibration: {why}"))

    def _detector(self, key: str) -> str:
        return self.name + {"store": "_store", "bwd_x": "_bwd", "bwd_w": "_bwd"}.get(key.partition("#")[2], "")

    @torch.no_grad()
    def refresh(self, model: nn.Module) -> None:
        """Recompute checksums after a legitimate weight update (optimizer step)."""
        if self.fused:
            self._refresh_fused([(name, m) for name, m in model.named_modules() if name in self.state])
            return
        for name, m in model.named_modules():
            if name not in self.state:
                continue
            w = m.weight.detach()
            c, c_abs, b, acc, eps = self.state[name]
            bb = m.bias.detach().to(acc) if m.bias is not None else None
            self.state[name] = (w.to(acc).sum(0), w.to(acc).abs().sum(0), bb, acc, eps)

    def _refresh_fused(self, layers: list) -> None:
        new = [self._fused_state(name, m) for name, m in layers]
        flags = [f for _, f in new if f is not None]
        # one sync for all layers, and none without the tight limit
        known = iter(torch.stack([f.to(flags[0].device) for f in flags]).tolist() if flags else [])
        for (name, m), (st, flag) in zip(layers, new):
            old, flag = self.state[name], next(known) if flag is not None else None
            changed = (name in self._tight) != (self._tight_for(m, flag) is not None)
            if changed:
                self.flush()  # the results so far belong to the old limit
            self._settle(name, m, st, flag)
            if changed:
                for d in (self.layer_tau, self._max_ratio, self._checked):
                    d.pop(name, None)
                old.pop("kw", None)
                warnings.warn(f"sdcwatch: the weights of {name} changed so much that it now uses the "
                              f"{'tight' if name in self._tight else 'standard'} limit, without calibration. Calibrate "
                              "again, and capture its CUDA graph again if it has one.", stacklevel=3)
            if all(old[k].shape == v.shape and old[k].device == v.device for k, v in st.items()):
                for k, v in st.items():  # in place: a captured CUDA graph keeps these addresses
                    old[k].copy_(v)
            else:
                self.state[name] = st

    # ------------------------------------------------------------ unfused path
    @torch.no_grad()
    def _check(self, name: str, x: torch.Tensor, y: torch.Tensor, m: nn.Linear) -> None:
        c, c_abs, b, acc, eps = self.state[name]
        x_in = x
        x = x.to(acc)
        expected = x @ c
        bound = x.abs() @ c_abs
        if b is not None:
            expected = expected + b.sum()
            bound = bound + b.abs().sum()
        yy = y.to(acc)
        got = yy.sum(-1)
        n = y.shape[-1] + x.shape[-1]
        # Expected clean error has two parts: rounding the outputs to the output
        # dtype (grows with the size of the outputs, dominant in bf16/fp16), and
        # accumulation error (grows with sum |x||W|, dominant in fp32).
        scale = eps * yy.norm(dim=-1).nan_to_num(posinf=0.0) + torch.finfo(torch.float32).eps * math.sqrt(n) * bound + 1e-30
        diff = (got - expected).abs()
        finite = torch.isfinite(got)
        if self.calibrating:
            r = torch.where(finite, diff / scale, torch.zeros_like(diff)).max()
            self._check_calibration(name, float(r.float()) if bool(finite.all()) else math.inf,
                                    x_in.reshape(-1, x_in.shape[-1]).to(m.weight.dtype), m.weight, m.bias,
                                    y.reshape(-1, y.shape[-1]), c)
        else:
            tol = self._tolerance(name) * scale
            r = torch.where(finite, diff / tol, torch.full_like(diff, float("inf"))).max()
        self._queue(name, self.name, r)

    # -------------------------------------------------------------- fused path
    def _kernel_kwargs(self, name: str, device: torch.device) -> dict:
        """abft_linear keyword arguments for one layer, built once and reused.

        Rebuilt when kernel_check changes or after remove(). Building the dict on
        every call was a measurable part of the host time per layer.
        """
        st = self.state[name]
        chk = self.kernel_check
        store = chk and self.check_store and bool(self.handles)
        token = (chk, store, self.tf32)
        cached = st.get("kw")
        if cached is not None and cached[0] == token and (not chk or store or cached[1].get("res") is self._res):
            return cached[1]
        kw = dict(c=st["c"] if chk else None, cabs=st["cabs"] if chk else None, check=chk,
                  store_sum=store, tf32=self.tf32)
        if chk and name in self._tight:
            kw["tight"] = self._tight[name]
        if chk and not store:
            # the matmul kernel compares the checksums itself and writes into self._res
            if self._res is None:
                self._res = torch.zeros(len(self._slots), device=device, dtype=torch.float32)
            kw.update(res=self._res, slot=self._slots[name], bsum=st["bsum"], babs=st["babs"])
        st["kw"] = (token, kw)
        return kw

    def _ensure_res(self, device: torch.device) -> torch.Tensor:
        if self._res is None:
            self._res = torch.zeros(len(self._slots), device=device, dtype=torch.float32)
        return self._res

    @torch.no_grad()
    def _checked_backward(self, name: str, gy: torch.Tensor, x2: torch.Tensor, w: torch.Tensor,
                          need_x: bool, need_w: bool) -> tuple:
        """Both gradient matmuls of one Linear, through the checked kernel.

        dL/dx = gy W     = abft_linear(gy, W^T),   checksum vector: row sums of W
        dL/dW = gy^T x   = abft_linear(gy^T, x^T), checksum vector: row sums of x
        Each folds its worst ratio into its own slot, like the forward check.
        """
        from .triton_abft import AccFault, abft_linear, column_sums
        st = self.state[name]
        res = self._ensure_res(gy.device)
        gy = gy.contiguous()
        w = w.detach()
        m = self._mods[name]
        f = m.__dict__.get("_sdc_bwd_fault")
        gx = gw = None
        if need_x:
            fault = None
            if f is not None and not f.fired and f.kind == "grad_input":
                fault = AccFault(f.flat_index // w.shape[1], f.flat_index % w.shape[1], f.bit, f.kfrac)
                f.fired = True
            gx = abft_linear(gy, w.t(), None, st["c_bwd"], st["cabs_bwd"], fault=fault, tf32=self.tf32,
                             res=res, slot=self._slots[name + "#bwd_x"], bsum=st["zero"], babs=st["zero"])[0]
            if self.calibrating:
                self._check_calibration(name + "#bwd_x", None, gy, w.t(), None, gx, st["c_bwd"])
        if need_w:
            fault = None
            if f is not None and not f.fired and f.kind == "grad_weight":
                fault = AccFault(f.flat_index // w.shape[1], f.flat_index % w.shape[1], f.bit, f.kfrac)
                f.fired = True
            cx, cxabs = column_sums(x2.detach().t(), tf32=self.tf32)
            gw = abft_linear(gy.t(), x2.detach().t(), None, cx, cxabs, fault=fault, tf32=self.tf32,
                             res=res, slot=self._slots[name + "#bwd_w"], bsum=st["zero"], babs=st["zero"])[0]
            if self.calibrating:
                self._check_calibration(name + "#bwd_w", None, gy.t(), x2.detach().t(), None, gw, cx)
        if not self.deferred:
            self.flush()
        return gx, gw

    def _fused_forward(self, name: str, m: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        from .triton_abft import AccFault, abft_linear
        N = m.out_features
        x2 = x.reshape(-1, m.in_features)
        kw = self._kernel_kwargs(name, x.device)
        f = m.__dict__.get("_sdc_acc_fault")
        if f is not None and not f.fired:
            kw = dict(kw, fault=AccFault(f.flat_index // N, f.flat_index % N, f.bit, f.kfrac))
            f.fired = True
        inkernel = "res" in kw
        holder = {}
        w, b = m.weight, m.bias
        if torch.is_grad_enabled() and (x2.requires_grad or w.requires_grad):
            bwd = None
            if self.check_backward:
                bwd = lambda gy, xx, ww, nx, nw, name=name: self._checked_backward(name, gy, xx, ww, nx, nw)
            y = _FusedLinearFn.apply(x2, w, b, holder, kw, bwd)
        else:
            y, *stats = abft_linear(x2, w.detach(), None if b is None else b.detach(), **kw)
            holder["stats"] = tuple(stats)
        if inkernel:  # already compared inside the matmul kernel
            if self.calibrating:
                self._check_calibration(name, None, x2, w, b, y, self.state[name]["c"])
            if not self.deferred:
                self.flush()
        elif kw["store_sum"]:
            m.__dict__["_sdc_stats"] = holder["stats"]  # checked by the forward hook
        return y.view(*x.shape[:-1], N)

    @torch.no_grad()
    def _check_fused(self, name: str, m: nn.Linear, out: torch.Tensor, x: torch.Tensor) -> None:
        stats = m.__dict__.pop("_sdc_stats", None)
        if stats is None:
            return
        # store check on: one small finalize launch folds this layer's checks into
        # self._res (raw ratios in fp32 noise units). Thresholds apply in flush().
        from .triton_abft import finalize
        part, exp, bound, outpart = stats
        if part is None:
            return
        if self._res is None:
            self._res = torch.zeros(len(self._slots), device=part.device, dtype=torch.float32)
        st = self.state[name]
        y2d = out.detach().reshape(-1, m.out_features) if outpart is not None else None
        finalize(part, exp, bound, st["bsum"], st["babs"], m.in_features, m.out_features, y2d, outpart,
                 self._res, self._slots[name], self._slots[name + "#store"], self._tight.get(name))
        if self.calibrating:
            for key in (name, name + "#store"):
                self._check_calibration(key, None, x.reshape(-1, m.in_features), m.weight, m.bias,
                                        out.reshape(-1, m.out_features), st["c"])
        if not self.deferred:
            self.flush()

    # ------------------------------------------------------------------ common
    def _queue(self, key: str, det: str, r: torch.Tensor) -> None:
        if self.calibrating:
            r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))
        self._pending.append(("cal" if self.calibrating else "chk", key, det, r))
        if not self.deferred:
            self.flush()

    @torch.no_grad()
    def flush(self) -> None:
        """Read all pending results with one device sync and log any mismatches.

        The fused results are always read, even if no layer ran in Python since the
        last flush: replaying a CUDA graph writes them without running any Python.
        """
        if self._res is not None:  # None: no fused check has run yet
            vals = self._res.tolist()  # the one sync
            self._res.zero_()
            for key, i in self._slots.items():
                v = vals[i]
                if v == 0.0:
                    continue  # layer did not run, or an exact match
                if self.calibrating:
                    if math.isfinite(v):
                        self._max_ratio[key] = max(self._max_ratio.get(key, 0.0), v)
                    continue
                tol = self._tolerance(key)
                if not v <= tol:  # also true for NaN
                    self.log.add(Event(self._detector(key), key.split("#")[0], f"checksum mismatch, {v / tol:.1f}x tolerance"
                                       + (" (tight limit)" if key in self._tight else "")))
        if not self._pending:
            return
        vals = torch.stack([r.float() for *_, r in self._pending]).tolist()
        for (mode, key, det, _), v in zip(self._pending, vals):
            if mode == "cal":
                self._max_ratio[key] = max(self._max_ratio.get(key, 0.0), v)
            elif not v <= 1.0:  # also true for NaN
                self.log.add(Event(det, key.split("#")[0], f"checksum mismatch, {v:.1f}x tolerance"))
        self._pending.clear()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        for m in self._mods.values():
            m.__dict__.pop("forward", None)
            m.__dict__.pop("_sdc_stats", None)
        self._mods = {}
        self._slots = {}
        self._res = None


class WeightFingerprint:
    """Exact hash of all parameter bytes. Any flipped weight bit changes it."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.reference = self.compute()

    @torch.no_grad()
    def compute(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        for name, p in self.model.named_parameters():
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def check(self, log: EventLog) -> bool:
        ok = self.compute() == self.reference
        if not ok:
            log.add(Event("fingerprint", "*", "parameter bytes changed"))
        return ok

    def refresh(self) -> None:
        self.reference = self.compute()


class CanaryCheck:
    """Known-answer test: a fixed input must reproduce the recorded output."""

    def __init__(self, model: nn.Module, canary_input, rtol: float = 0.0, atol: float = 0.0) -> None:
        self.model = model
        self.inp = canary_input
        self.rtol, self.atol = rtol, atol
        with torch.no_grad():
            self.golden = model(canary_input).detach().clone()

    def check(self, log: EventLog) -> bool:
        with torch.no_grad():
            out = self.model(self.inp)
        ok = bool(torch.isfinite(out).all()) and torch.allclose(out, self.golden, rtol=self.rtol, atol=self.atol)
        if not ok:
            log.add(Event("canary", "*", "known-answer output changed"))
        return ok


class ActivationStats:
    """Flags layer outputs whose max-abs value is far outside its running range.

    Learns per-layer mean and std of log(max|y|) during a warm-up on clean data,
    then flags values more than z standard deviations away, or non-finite values.
    """

    def __init__(self, model: nn.Module, log: EventLog, z: float = 8.0, deferred: Optional[bool] = None) -> None:
        self.log, self.z = log, z
        if deferred is None:
            deferred = any(p.is_cuda for p in model.parameters())
        self.deferred = deferred
        self._pending = []
        self.stats = {}
        self.learning = True
        self.handles = []
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(
                    lambda mod, inp, out, name=name: self._obs(name, out)))

    @torch.no_grad()
    def _obs(self, name: str, y: torch.Tensor) -> None:
        if not self.learning:
            # log of max|y|; NaN if any value is non-finite (amax propagates NaN, inf stays inf)
            v = torch.log(y.detach().abs().amax().float() + 1e-30)
            self._pending.append((name, v))
            if not self.deferred:
                self.flush()
            return
        if not bool(torch.isfinite(y).all()):
            return
        v = math.log(y.abs().max().item() + 1e-30)
        n, mean, m2 = self.stats.get(name, (0, 0.0, 0.0))
        n += 1
        d = v - mean
        mean += d / n
        m2 += d * (v - mean)
        self.stats[name] = (n, mean, m2)

    @torch.no_grad()
    def flush(self) -> None:
        if not self._pending:
            return
        vals = torch.stack([v for _, v in self._pending]).tolist()
        for (name, _), v in zip(self._pending, vals):
            if not math.isfinite(v):
                self.log.add(Event("actstats", name, "non-finite output"))
                continue
            n, mean, m2 = self.stats.get(name, (0, 0.0, 0.0))
            std = math.sqrt(m2 / max(n - 1, 1)) + 0.05
            if abs(v - mean) / std > self.z:
                self.log.add(Event("actstats", name, f"max|y| outlier ({(v - mean) / std:+.1f} sd)"))
        self._pending.clear()

    def freeze(self) -> None:
        self.learning = False

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
