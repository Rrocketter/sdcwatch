"""Is there an accelerator to test, and if not, why not?

A check that quietly falls back to the CPU and passes says nothing about the GPUs,
but reads as if it did. That happened on a node with 8 AMD MI250X devices and a
CUDA build of PyTorch (issue #3). So the commands ask resolve_device() first, and
stop with the reason when PyTorch sees no accelerator.
"""
from __future__ import annotations

import os
import subprocess
from typing import Optional, Set

import torch

PCI_DEVICES = "/sys/bus/pci/devices"
_VENDORS = {"0x1002": "AMD", "0x10de": "NVIDIA"}
_GPU_CLASSES = ("0x03", "0x12")  # display controller, processing accelerator
_BUILD_FOR = {"AMD": "ROCm", "NVIDIA": "CUDA"}
_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
_INSTALL = "https://pytorch.org/get-started/locally/"


class NoAcceleratorError(RuntimeError):
    """PyTorch sees no accelerator, and the CPU was not asked for."""


def gpu_vendors() -> Set[str]:
    """Vendors ("AMD", "NVIDIA") of the GPUs in this machine, found without PyTorch. Never raises.

    Reads the PCI bus on Linux, which needs no driver. Where that shows nothing
    (Windows, WSL), asks nvidia-smi and rocm-smi.
    """
    found = set()
    try:
        names = os.listdir(PCI_DEVICES)
    except OSError:
        names = []
    for name in names:
        try:
            with open(os.path.join(PCI_DEVICES, name, "vendor")) as fh:
                vendor = _VENDORS.get(fh.read().strip().lower())
            with open(os.path.join(PCI_DEVICES, name, "class")) as fh:
                is_gpu = fh.read().strip().startswith(_GPU_CLASSES)
        except OSError:
            continue
        if vendor and is_gpu:
            found.add(vendor)
    if not found:
        for vendor, cmd, sign in (("NVIDIA", ["nvidia-smi", "-L"], "GPU 0"),
                                  ("AMD", ["rocm-smi", "--showproductname"], "GPU[")):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
            if sign in out:
                found.add(vendor)
    return found


def _torch_build() -> Optional[str]:
    if getattr(torch.version, "hip", None):
        return "ROCm"
    return "CUDA" if torch.version.cuda else None


def _why_no_gpu() -> str:
    """The most likely reason PyTorch sees no GPU. Recommends a build only on a clear mismatch."""
    build, vendors = _torch_build(), gpu_vendors()
    this = f"this PyTorch is a {build} build" if build else "this PyTorch is a CPU-only build"
    if len(vendors) == 1:
        vendor = min(vendors)
        need = _BUILD_FOR[vendor]
        if build != need:
            return (f"This machine has an {vendor} GPU, but {this}, which cannot use it.\n"
                    f"Install the {need} build of PyTorch: {_INSTALL} (choose {need}).")
        hidden = [f"{v}={os.environ[v]!r}" for v in _VISIBILITY if v in os.environ]
        return (f"This machine has an {vendor} GPU and {this}, which is the right one. Check that the {vendor} "
                "driver is loaded and that this user or container may use the GPU."
                + (f"\nThese variables can hide GPUs: {', '.join(hidden)}" if hidden else ""))
    if vendors:
        return f"This machine has {' and '.join(sorted(vendors))} GPUs, and {this}. Check the drivers and the build."
    return (f"No AMD or NVIDIA GPU was found on this machine, and {this}. An AMD GPU needs the ROCm build, "
            f"an NVIDIA GPU the CUDA build: {_INSTALL}")


def resolve_device(device: Optional[str], backend: str) -> Optional[str]:
    """The device type a command should test. Raises NoAcceleratorError when there is no accelerator.

    device is the --device flag. None (auto) stays None when a GPU is visible,
    so get_backend() picks the backend, and becomes "mps" on a Mac. The CPU is
    only tested when asked for.
    """
    if device == "cpu":
        return device
    if device != "mps" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return device
    if device != "cuda" and backend != "triton" and torch.backends.mps.is_available():
        return "mps"
    versions = (f"torch {torch.__version__}, torch.version.cuda = {torch.version.cuda}, "
                f"torch.version.hip = {getattr(torch.version, 'hip', None)}")
    if device == "mps":
        what = "MPS (Apple GPU)"
        why = "--device mps needs an Apple GPU, a PyTorch build with MPS, and a backend other than triton."
    else:
        what, why = "GPU", _why_no_gpu()
    raise NoAcceleratorError(f"PyTorch sees no {what}, so nothing was tested.\n{versions}\n{why}\n"
                             "To test the CPU instead, add --device cpu.")
