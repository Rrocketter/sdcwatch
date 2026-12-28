"""Backend interface: one place where hardware-specific code lives.

A backend runs a checked matmul on one device and reports how far the result's
checksum is from the expected value, in units of fp32 rounding noise. Everything
above this layer (the health check, the report, the cross-device vote) works the
same on any chip that has a backend.

Today there are two backends:
- triton: the fused Triton kernel (checksum on the fp32 accumulator, in-kernel
  fault injection). NVIDIA GPUs. Triton also targets AMD GPUs through ROCm builds
  of PyTorch, but that path is untested.
- torch: plain PyTorch matmul plus a checksum computed after the fact. Runs on
  any device PyTorch supports (CPU, CUDA, ROCm, MPS, XPU). Less sensitive, since
  it can only see the stored, rounded output.

A new chip (TPU, Trainium, Gaudi) needs one new subclass of Backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass
class DeviceInfo:
    index: int
    name: str
    torch_device: torch.device


@dataclass
class InjectedFault:
    """Flip one bit of one output element, to prove the check catches it."""
    row: int
    col: int
    bit: int


class Backend(ABC):
    name: str = "base"

    @abstractmethod
    def devices(self) -> List[DeviceInfo]:
        """Devices this backend can check on this machine."""

    def cannot_check(self, device: torch.device, dtype: torch.dtype, size: int, pattern: str) -> Optional[str]:
        """Why this backend cannot check this input pattern, or None if it can.

        For inputs where a healthy device would look wrong. The health check leaves them
        out and says so, instead of reporting the device as bad.
        """
        return None

    @abstractmethod
    def prepare(self, w: torch.Tensor) -> object:
        """Precompute what the check needs from the weights (column sums)."""

    @abstractmethod
    def checked_matmul(self, x: torch.Tensor, w: torch.Tensor, state: object,
                       fault: Optional[InjectedFault] = None) -> Tuple[torch.Tensor, float]:
        """Return (y = x @ w.T, worst checksum ratio in fp32 noise units).

        A clean run gives a ratio well below 1. A wrong result gives a large
        ratio, or inf when the sums are not finite.
        """

    def checked_matmul_into(self, x: torch.Tensor, w: torch.Tensor, state: object, res: torch.Tensor,
                            slot: int, fault: Optional[InjectedFault] = None) -> torch.Tensor:
        """Like checked_matmul, but write the ratio into res[slot] and return only y.

        res is a zeroed fp32 vector on the device. A backend that can leave the
        ratio on the device should override this and not wait for the device, so
        the health check can read the ratios of many runs with one sync. This
        default calls checked_matmul, which waits. A subclass that changes
        checked_matmul must change this method too.
        """
        y, ratio = self.checked_matmul(x, w, state, fault)
        res[slot] = ratio
        return y

    def synchronize(self, device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
