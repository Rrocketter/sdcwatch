"""Generic backend: plain PyTorch matmul, checksum computed after the fact.

Works on any device PyTorch supports. The check compares the row sums of the
output with x . c. On CUDA with PyTorch 2.8 or newer the product comes back in fp32, so the rounding to bf16
or fp16 is left out of the sums. Elsewhere the noise floor is that rounding.
Use fp32 there: in bf16 the check then misses most small faults (see the README).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from ..inject import flip_bit
from .base import Backend, DeviceInfo, InjectedFault

HALF = {torch.bfloat16: "bf16", torch.float16: "fp16"}


def _has_fp32_output(device: torch.device, dtype: torch.dtype) -> bool:
    """Can this PyTorch return a bf16 or fp16 product in fp32? CUDA builds can from 2.8 on."""
    t = torch.ones(1, 1, device=device, dtype=dtype)
    try:
        return torch.mm(t, t, out_dtype=torch.float32).dtype == torch.float32
    except (TypeError, RuntimeError):
        return False


def _rounds_more_than_once(product, device: torch.device, dtype: torch.dtype, n: int) -> bool:
    """Does the GPU library round partial sums of an n x n x n product to bf16 or fp16?

    Each row of x holds 1 and two values of 0.3 eps, one next to the 1 and one at k = row.
    Rounded once, 1 + 0.6 eps is 1 + eps. If k = row is in another part than the 1, each
    0.3 eps is rounded away on its own and the output is 1. The 1 is placed at both ends,
    because the parts can be added in any order. An answer that parts of K cannot explain
    counts as no, so a faulty GPU still goes on to the check and fails there.
    """
    if n < 4:
        return False
    eps = torch.finfo(dtype).eps
    ones = torch.ones(n, n, device=device, dtype=dtype)
    found = False
    for one, near in ((0, 1), (n - 1, n - 2)):
        x = torch.eye(n, device=device) * (0.3 * eps)
        x[:, near] += 0.3 * eps
        x[:, one] = 1.0
        y = product(x.to(dtype), ones).float()
        y = torch.cat([y[:one], y[one + 1:]])
        lost = y == 1
        explained = (lost | (y == 1 + eps)).all() and (y == y[:, :1]).all()
        if not explained or (lost[1:, 0] != lost[:-1, 0]).sum() > 8:
            return False
        found |= bool(lost.any())
    return found


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, device_type: Optional[str] = None) -> None:
        self.device_type = device_type
        self._fp32_output: Dict[tuple, bool] = {}
        self._rounds_twice: Dict[tuple, bool] = {}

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
        """x @ w.T, in fp32 where PyTorch can return that, else in the dtype of x.

        For some shapes (on an RTX A4000 also 1024 x 1024 x 1024) cuBLAS adds up the
        K terms in two to four parts and rounds to bf16 or fp16 after each part. That
        is normal for cuBLAS, but the error is then larger than one rounding, and the
        CPU reference of the health check reported healthy GPUs as wrong, mostly in
        bf16. So on CUDA the product is asked for in fp32, and _checked rounds it once.
        The inputs stay bf16 or fp16 and the multiply runs on the same tensor cores.
        PyTorch can do that from 2.8 on. With an older one the product comes back in
        bf16 or fp16, and cannot_check names the sizes that do not work.
        """
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # the check assumes the dtype's own math
        try:
            if self._returns_fp32(x.device, x.dtype):
                return torch.mm(x, w.t(), out_dtype=torch.float32)
            return x @ w.t()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _returns_fp32(self, device: torch.device, dtype: torch.dtype) -> bool:
        if device.type != "cuda" or torch.version.hip is not None or dtype not in HALF:
            return False
        if (device, dtype) not in self._fp32_output:
            self._fp32_output[device, dtype] = _has_fp32_output(device, dtype)
        return self._fp32_output[device, dtype]

    @torch.no_grad()
    def cannot_check(self, device: torch.device, dtype: torch.dtype, size: int, pattern: str) -> Optional[str]:
        if dtype not in HALF or self._returns_fp32(device, dtype):
            return None
        name = HALF[dtype]
        # The tolerance of the CPU reference grows with the size. In fp16 the extra rounding fits
        # in it from size 1024 on (at most 0.7 of it on an RTX A4000), in bf16 it never does.
        if device.type == "cuda" and (dtype == torch.bfloat16 or size < 1024):
            key = (device, dtype, size)
            if key not in self._rounds_twice:
                self._rounds_twice[key] = _rounds_more_than_once(self._product, *key)
            if self._rounds_twice[key]:
                return (f"with PyTorch {torch.__version__} the GPU library rounds {name} products of size {size} more "
                        "than once, so a healthy GPU would look wrong. Use PyTorch 2.8 or newer, the Triton backend, "
                        "fp32, or another size such as 2048")
        if pattern == "ones" and torch.tensor(float(size)).to(dtype).item() != size:
            return (f"every output is {size}, which {name} cannot hold, and the same rounding in every output adds up "
                    "in the row sums, so a healthy device would look wrong")
        return None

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
