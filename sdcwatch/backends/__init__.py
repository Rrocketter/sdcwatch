"""Hardware backends. See base.py for the interface."""
from __future__ import annotations

from typing import Optional

import torch

from .base import DTYPES, Backend, DeviceInfo, InjectedFault
from .torch_generic import TorchBackend
from .triton_gpu import TritonBackend


def get_backend(name: str = "auto", device_type: Optional[str] = None) -> Backend:
    """auto: the Triton kernel on CUDA GPUs when Triton is installed, else plain PyTorch."""
    from .. import triton_abft as ta
    if name == "triton":
        return TritonBackend()
    if name == "torch":
        return TorchBackend(device_type)
    if name != "auto":
        raise ValueError(f"unknown backend {name!r} (use auto, triton or torch)")
    gpu_ok = torch.cuda.is_available() and ta.HAVE_TRITON and not ta.INTERPRET
    if device_type in (None, "cuda") and gpu_ok:
        return TritonBackend()
    return TorchBackend(device_type)


__all__ = ["DTYPES", "Backend", "DeviceInfo", "InjectedFault", "TorchBackend", "TritonBackend", "get_backend"]
