"""Generic backend: plain PyTorch matmul, checksum computed after the fact.

Works on any device PyTorch supports. The check compares the row sums of the
output with x . c. On CUDA the product comes back in fp32, so the rounding to bf16
or fp16 is left out of the sums. On other devices the noise floor is that rounding.
Use fp32 there: in bf16 the check then misses most small faults (see the README).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from ..inject import flip_bit
from .base import Backend, DeviceInfo, InjectedFault


def _has_fp32_output(device: torch.device, dtype: torch.dtype) -> bool:
    """Can this PyTorch return a bf16 or fp16 product in fp32? Newer CUDA builds can."""
    t = torch.ones(1, 1, device=device, dtype=dtype)
    try:
        return torch.mm(t, t, out_dtype=torch.float32).dtype == torch.float32
    except (TypeError, RuntimeError):
        return False


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, device_type: Optional[str] = None) -> None:
        self.device_type = device_type
        self._fp32_output: Dict[tuple, bool] = {}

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

    def _product(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x @ w.T: on CUDA in fp32, also for bf16 and fp16 inputs, else in the dtype of x.

        For some shapes (on an RTX A4000 also 1024 x 1024 x 1024) cuBLAS adds up the
        K terms in two to four parts and rounds to bf16 or fp16 after each part. That is
        normal for cuBLAS, but the error is then larger than one rounding, and the
        CPU reference of the health check reported healthy GPUs as wrong, mostly in bf16.
        So on CUDA the product is asked for in fp32 and _checked rounds it once. The
        multiply is still a bf16 or fp16 one. An older PyTorch cannot do that. There the inputs
        go in as fp32 with TF32 allowed: TF32 holds every bf16 and fp16 value
        exactly, and it also runs on the tensor cores.
        """
        cuda = x.device.type == "cuda" and torch.version.hip is None
        prev = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False  # the check assumes the dtype's own math
            if not cuda or x.dtype not in (torch.bfloat16, torch.float16):
                return x @ w.t()
            key = (x.device, x.dtype)
            if key not in self._fp32_output:
                self._fp32_output[key] = _has_fp32_output(*key)
            if self._fp32_output[key]:
                return torch.mm(x, w.t(), out_dtype=torch.float32)
            torch.backends.cuda.matmul.allow_tf32 = True
            return x.float() @ w.float().t()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _checked(self, x, w, state, fault):
        """(y, worst ratio as a 0-d tensor on the device)."""
        c, cabs, acc = state
        p = self._product(x, w)
        y = p.to(x.dtype)
        if fault is not None:
            flip_bit(y, fault.row * y.shape[1] + fault.col, fault.bit % (32 if y.dtype == torch.float32 else 16))
        xf, yf = x.to(acc), y.to(acc)
        got = yf.sum(1)
        if p.dtype != y.dtype:
            # Leave the rounding out of the sum. It can go the same way in every output: 1027 is
            # 1024 in bf16, so the "ones" pattern failed at that size on healthy GPUs. The product
            # is rounded a second time here, so a change in the stored output y still counts.
            got = p.sum(1) + (yf - p.to(y.dtype).to(acc)).sum(1)
        exp = xf @ c
        bound = xf.abs() @ cabs
        n = x.shape[1] + w.shape[0]
        eps_out = torch.finfo(y.dtype).eps
        scale = (eps_out * yf.norm(dim=1).nan_to_num(posinf=0.0)
                 + torch.finfo(torch.float32).eps * math.sqrt(n) * bound + 1e-30)
        r = (got - exp).abs() / scale
        r = torch.where(torch.isfinite(got), r, torch.full_like(r, float("inf")))
        return y, r.max()
