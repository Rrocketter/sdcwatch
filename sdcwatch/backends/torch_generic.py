"""Generic backend: plain PyTorch matmul, checksum computed after the fact.

Works on any device PyTorch supports. The check compares the row sums of the
stored output with x . c, so its noise floor is the output dtype's rounding.
Use fp32 here: in bf16 this check misses most small faults (see the README).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from ..inject import flip_bit
from .base import Backend, DeviceInfo, InjectedFault


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, device_type: Optional[str] = None) -> None:
        self.device_type = device_type

    def devices(self) -> List[DeviceInfo]:
        dt = self.device_type
        if dt is None:
            dt = "cuda" if torch.cuda.is_available() else "cpu"
        if dt == "cuda":
            return [DeviceInfo(i, torch.cuda.get_device_name(i), torch.device("cuda", i))
                    for i in range(torch.cuda.device_count())]
        if dt == "mps" and torch.backends.mps.is_available():
            return [DeviceInfo(0, "Apple MPS", torch.device("mps"))]
        if dt == "cpu":
            return [DeviceInfo(0, "CPU", torch.device("cpu"))]
        return []

    @torch.no_grad()
    def prepare(self, w: torch.Tensor) -> object:
        acc = torch.float64 if w.device.type == "cpu" else torch.float32
        wf = w.to(acc)
        return wf.sum(0), wf.abs().sum(0), acc

    @torch.no_grad()
    def checked_matmul(self, x: torch.Tensor, w: torch.Tensor, state: object,
                       fault: Optional[InjectedFault] = None) -> Tuple[torch.Tensor, float]:
        y, r = self._checked(x, w, state, fault)
        return y, float(r.item())

    @torch.no_grad()
    def checked_matmul_into(self, x: torch.Tensor, w: torch.Tensor, state: object, res: torch.Tensor,
                            slot: int, fault: Optional[InjectedFault] = None) -> torch.Tensor:
        y, r = self._checked(x, w, state, fault)
        res[slot] = r  # stays on the device: no sync
        return y

    def _checked(self, x, w, state, fault):
        """(y, worst ratio as a 0-d tensor on the device)."""
        c, cabs, acc = state
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # the check assumes the dtype's own math
        try:
            y = x @ w.t()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        if fault is not None:
            flip_bit(y, fault.row * y.shape[1] + fault.col, fault.bit % (32 if y.dtype == torch.float32 else 16))
        xf, yf = x.to(acc), y.to(acc)
        got = yf.sum(1)
        exp = xf @ c
        bound = xf.abs() @ cabs
        n = x.shape[1] + w.shape[0]
        eps_out = torch.finfo(y.dtype).eps
        scale = (eps_out * yf.norm(dim=1).nan_to_num(posinf=0.0)
                 + torch.finfo(torch.float32).eps * math.sqrt(n) * bound + 1e-30)
        r = (got - exp).abs() / scale
        r = torch.where(torch.isfinite(got), r, torch.full_like(r, float("inf")))
        return y, r.max()
