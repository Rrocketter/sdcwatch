"""Triton backend: the fused kernel that checks the fp32 accumulator.

The health check uses one fixed tile configuration on every GPU (no autotuning).
Two GPUs of the same model then run the exact same sequence of floating point
operations, so a healthy pair produces bit-identical outputs. That is what makes
the cross-GPU vote in healthcheck.py possible.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from .. import triton_abft as ta
from .base import Backend, DeviceInfo, InjectedFault

# Fits every NVIDIA GPU from Ampere on, in bf16, fp16 and fp32.
CHECK_CONFIG = ta.KernelConfig(64, 64, 32, 8, 4, 3)
# AMD (experimental): num_stages 2 for Triton's AMD pipeliner. Digests from AMD
# never match NVIDIA ones, which is fine: the vote only compares the same model.
ROCM_CHECK_CONFIG = ta.KernelConfig(64, 64, 32, 8, 4, 2)


def check_config() -> "ta.KernelConfig":
    if ta.INTERPRET:
        return ta.INTERPRET_CONFIG
    return ROCM_CHECK_CONFIG if ta.is_rocm() else CHECK_CONFIG


class TritonBackend(Backend):
    name = "triton"

    def devices(self) -> List[DeviceInfo]:
        if ta.INTERPRET:  # CPU development mode, very slow
            return [DeviceInfo(0, "CPU (Triton interpreter)", torch.device("cpu"))] if ta.HAVE_TRITON else []
        if not (ta.HAVE_TRITON and torch.cuda.is_available()):
            return []
        return [DeviceInfo(i, torch.cuda.get_device_name(i), torch.device("cuda", i))
                for i in range(torch.cuda.device_count())]

    @torch.no_grad()
    def prepare(self, w: torch.Tensor) -> object:
        c, cabs = ta.column_sums(w)
        res = torch.zeros(1, device=w.device, dtype=torch.float32)
        zero = torch.zeros(1, device=w.device, dtype=torch.float32)
        return c, cabs, res, zero

    @torch.no_grad()
    def checked_matmul(self, x: torch.Tensor, w: torch.Tensor, state: object,
                       fault: Optional[InjectedFault] = None) -> Tuple[torch.Tensor, float]:
        c, cabs, res, zero = state
        acc_fault = ta.AccFault(fault.row, fault.col, fault.bit, 1.0) if fault is not None else None
        cfg = check_config()
        res.zero_()
        y, *_ = ta.abft_linear(x, w, None, c, cabs, fault=acc_fault, config=cfg,
                               res=res, slot=0, bsum=zero, babs=zero)
        return y, float(res.item())

    @torch.no_grad()
    def checked_matmul_into(self, x: torch.Tensor, w: torch.Tensor, state: object, res: torch.Tensor,
                            slot: int, fault: Optional[InjectedFault] = None) -> torch.Tensor:
        c, cabs, _, zero = state
        acc_fault = ta.AccFault(fault.row, fault.col, fault.bit, 1.0) if fault is not None else None
        cfg = check_config()
        # the kernel folds its worst row ratio into res[slot] with atomic_max: no sync
        y, *_ = ta.abft_linear(x, w, None, c, cabs, fault=acc_fault, config=cfg,
                               res=res, slot=slot, bsum=zero, babs=zero)
        return y
