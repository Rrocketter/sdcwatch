"""AttentionCheck: a sampled check of torch.nn.functional.scaled_dot_product_attention.

Fused attention kernels (flash, memory-efficient) never store the score matrix,
so there is nothing to put a checksum on without writing our own attention
kernel. Instead, on every call this check recomputes one (batch, head) slice of
the output in fp32, with plain matmuls and softmax, and compares it with what
the fast kernel returned. The slice moves on with every call, so every head of a
call site is covered after batch x heads calls.

The coverage is sampled: one call checks 1 / (batch x heads) of the output. A
GPU that gets attention wrong now and then is caught over many steps, not on
the step it happens. The cost is about 1 / (batch x heads) of the attention
math, in fp32, plus a few small launches.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .detectors import Event, EventLog


class AttentionCheck:
    """Patch F.scaled_dot_product_attention so each call also checks one slice.

    Use as a context manager, or call remove() when done. Results stay on the
    device until flush(), like ABFTMonitor with deferred=True.

    The ratio of a slice is max |fast - reference| / (eps x max |reference| of
    the row), with eps the machine epsilon of the output dtype: a clean kernel
    scores a few units. Calls are grouped into sites by shape, dtype and
    causality; start_calibration() / finish_calibration() set each site's limit
    to margin x its worst clean ratio, as in ABFTMonitor. Uncalibrated sites use
    tau.

    Calls with dropout_p > 0 are not checked: dropout makes the output random.
    """

    def __init__(self, log: EventLog, tau: float = 64.0, name: str = "attn",
                 deferred: Optional[bool] = None, every: int = 1) -> None:
        """every: check one call in every this many per site (1: every call)."""
        if every < 1:
            raise ValueError("every must be 1 or more")
        self.every = every
        self._causal: Dict[tuple, torch.Tensor] = {}
        self.log = log
        self.tau = tau
        self.name = name
        self.deferred = deferred  # None: deferred on CUDA, immediate on CPU (decided per call)
        self.site_tau: Dict[str, float] = {}
        self.calibrating = False
        self.checked = 0
        self.skipped = 0
        self._max_ratio: Dict[str, float] = {}
        self._calls: Dict[str, int] = {}
        self._pending: List[Tuple[str, str, torch.Tensor]] = []
        self._orig = F.scaled_dot_product_attention
        self._active = True

        def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            out = self._orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                             scale=scale, **kw)
            if self._active:
                self._check(query, key, value, attn_mask, dropout_p, is_causal, scale, kw.get("enable_gqa", False),
                            out)
            return out

        sdpa._sdcwatch_check = self
        self._wrapper = sdpa
        F.scaled_dot_product_attention = sdpa

    # ----------------------------------------------------------------- check
    @torch.no_grad()
    def _check(self, q, k, v, mask, dropout_p, is_causal, scale, gqa, out) -> None:
        if dropout_p > 0 or q.dim() < 3 or q.shape[:-2] != out.shape[:-2]:
            self.skipped += 1
            return
        L, E = q.shape[-2:]
        S = k.shape[-2]
        lead = q.shape[:-2]
        n = math.prod(lead)
        site = f"{tuple(q.shape)}/{tuple(k.shape)}/{q.dtype}/{'causal' if is_causal else 'full'}"
        i = self._calls.get(site, 0)
        self._calls[site] = i + 1
        if i % self.every:
            return
        # this call's slice: indexing (not reshape, which copies a strided tensor whole)
        at = []
        rest = (i // self.every) % n
        for size in reversed(lead):
            rest, j = divmod(rest, size)
            at.append(j)
        at = tuple(reversed(at))
        qi = q[at]
        if k.shape[:-2] == lead:
            ki, vi = k[at], v[at]
        elif gqa and q.dim() == 4 and k.dim() == 4 and k.shape[0] == q.shape[0]:
            b, h = at
            kh = h // (q.shape[1] // k.shape[1])
            ki, vi = k[b, kh], v[b, kh]
        else:  # broadcasting key/value shapes: not worth the bookkeeping
            self.skipped += 1
            return
        ref = qi.float() @ ki.float().transpose(0, 1) * (scale if scale is not None else 1.0 / math.sqrt(E))
        if is_causal:  # PyTorch's causal mask is aligned to the top left: tril(0)
            hide = self._causal.get((L, S, q.device))
            if hide is None:
                hide = self._causal[(L, S, q.device)] = torch.ones(L, S, dtype=torch.bool, device=q.device).triu(1)
            ref = ref.masked_fill(hide, float("-inf"))
        if mask is not None:
            mi = mask.expand(*lead, L, S)[at]
            ref = ref.masked_fill(mi.logical_not(), float("-inf")) if mi.dtype == torch.bool else ref + mi.float()
        ref = torch.softmax(ref, dim=-1) @ vi.float()
        got = out[at].float()
        eps = torch.finfo(out.dtype).eps
        scale_row = eps * ref.abs().amax(dim=-1, keepdim=True) + 1e-30
        # rows that are all masked give NaN in both; count them as matching
        r = torch.where(torch.isnan(ref) & torch.isnan(got), torch.zeros_like(ref), (got - ref).abs() / scale_row)
        r = torch.nan_to_num(r, nan=float("inf")).amax()
        self.checked += 1
        self._pending.append(("cal" if self.calibrating else "chk", site, r))
        deferred = self.deferred if self.deferred is not None else out.is_cuda
        if not deferred:
            self.flush()

    # ----------------------------------------------------------- calibration
    def start_calibration(self) -> None:
        self.flush()
        self.calibrating = True
        self._max_ratio.clear()

    def finish_calibration(self, margin: float = 8.0, floor: float = 1.0) -> dict:
        self.flush()
        self.calibrating = False
        self.site_tau = {k: max(v * margin, floor) for k, v in self._max_ratio.items()}
        return dict(self.site_tau)

    # ---------------------------------------------------------------- common
    def flush(self) -> None:
        """Read all pending results with one device sync and log any mismatches."""
        if not self._pending:
            return
        rs = [r for *_, r in self._pending]
        if len({r.device for r in rs}) == 1:
            vals = torch.stack(rs).float().tolist()  # the one sync
        else:  # a model split across devices
            vals = [r.item() for r in rs]
        for (mode, site, _), v in zip(self._pending, vals):
            if mode == "cal":
                if math.isfinite(v):
                    self._max_ratio[site] = max(self._max_ratio.get(site, 0.0), v)
                continue
            tol = self.site_tau.get(site, self.tau)
            if not v <= tol:  # also true for NaN
                self.log.add(Event(self.name, site, f"attention output mismatch, {v / tol:.1f}x tolerance"))
        self._pending.clear()

    def remove(self) -> None:
        """Stop checking and restore F.scaled_dot_product_attention.

        If something patched it after us, our wrapper stays in its chain but only
        passes calls through, and the next AttentionCheck.remove() unwraps it.
        """
        self.flush()
        self._active = False
        if F.scaled_dot_product_attention is self._wrapper:
            fn = self._orig
            while getattr(fn, "_sdcwatch_check", None) is not None and not fn._sdcwatch_check._active:
                fn = fn._sdcwatch_check._orig  # also drop wrappers of checks removed out of order
            F.scaled_dot_product_attention = fn

    def __enter__(self) -> "AttentionCheck":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()
