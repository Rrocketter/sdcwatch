"""GPU temperature, clock speeds and power draw during the check, read through NVML.

Optional. It needs NVIDIA GPUs and the nvidia-ml-py package
(`pip install "sdcwatch[nvml]"`). Anywhere else (no package, no NVIDIA driver,
ROCm, Apple MPS, CPU) the check runs exactly the same and the report says why no
readings were taken.

The main thread samples every device about once a second while the GPU threads
run, so NVML calls never sit in the checked loop. Readings go into the local
report and its JSON only. They are not part of the shared summary.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch

INTERVAL = 1.0  # seconds between samples
METRICS = ("temp_c", "sm_clock_mhz", "mem_clock_mhz", "power_w")
INSTALL_HINT = 'install nvidia-ml-py (pip install "sdcwatch[nvml]") to record them'


def _read(nvml, handle) -> Dict[str, float]:
    """One reading of every metric this GPU supports. A metric that fails is skipped."""
    out: Dict[str, float] = {}
    readers = {
        "temp_c": lambda: nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU),
        "sm_clock_mhz": lambda: nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
        "mem_clock_mhz": lambda: nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM),
        "power_w": lambda: nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,  # milliwatts
    }
    for name, fn in readers.items():
        try:
            out[name] = float(fn())
        except Exception:  # not supported on this GPU, or a transient NVML error
            pass
    return out


def _handle(nvml, cuda_index: int):
    """The NVML handle of a CUDA device, or None.

    NVML numbers GPUs on the whole machine and ignores CUDA_VISIBLE_DEVICES, so
    devices are matched by UUID, then by PCI bus ID. The CUDA index is only used
    when no GPUs are hidden, because only then do the two numberings agree.
    """
    props = torch.cuda.get_device_properties(cuda_index)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        for cand in (str(uuid), "GPU-" + str(uuid)):
            try:
                return nvml.nvmlDeviceGetHandleByUUID(cand)
            except Exception:
                pass
    bus = getattr(props, "pci_bus_id", None)
    if bus is not None:
        bus_id = f"{getattr(props, 'pci_domain_id', 0):08X}:{bus:02X}:{getattr(props, 'pci_device_id', 0):02X}.0"
        try:
            return nvml.nvmlDeviceGetHandleByPciBusId(bus_id)
        except Exception:
            pass
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        try:
            return nvml.nvmlDeviceGetHandleByIndex(cuda_index)
        except Exception:
            pass
    return None


class SensorLog:
    """Min and max of each metric per device, over the samples taken."""

    def __init__(self, nvml=None, handles: Optional[Dict[int, object]] = None, note: Optional[str] = None):
        self.nvml = nvml
        self.handles = handles or {}
        self.note = note  # why there are no readings, if there are none
        self._stats: Dict[int, Dict[str, List[float]]] = {}
        self._samples: Dict[int, int] = {}

    @classmethod
    def open(cls, devs) -> "SensorLog":
        """Start NVML for these devices. Never raises; without NVML, sample() does nothing."""
        if not devs or any(d.torch_device.type != "cuda" for d in devs):
            return cls(note="GPU sensor readings need NVIDIA GPUs")
        if getattr(torch.version, "hip", None):
            return cls(note="GPU sensor readings need NVIDIA GPUs (NVML), not ROCm")
        try:
            import pynvml as nvml
        except Exception:
            return cls(note="no GPU sensor readings: " + INSTALL_HINT)
        try:
            nvml.nvmlInit()
        except Exception as e:
            return cls(note=f"no GPU sensor readings: NVML did not start ({type(e).__name__})")
        handles = {}
        for d in devs:
            try:
                h = _handle(nvml, d.torch_device.index if d.torch_device.index is not None else d.index)
            except Exception:
                h = None
            if h is not None:
                handles[d.index] = h
        log = cls(nvml, handles)
        if not handles:
            log.note = "no GPU sensor readings: NVML could not match the GPUs"
        return log

    def sample(self) -> None:
        for idx, h in self.handles.items():
            vals = _read(self.nvml, h)
            if not vals:
                continue
            self._samples[idx] = self._samples.get(idx, 0) + 1
            st = self._stats.setdefault(idx, {})
            for k, v in vals.items():
                lo_hi = st.setdefault(k, [v, v])
                lo_hi[0], lo_hi[1] = min(lo_hi[0], v), max(lo_hi[1], v)

    def summary(self, index: int) -> Optional[Dict[str, object]]:
        """{"samples": n, "temp_c": {"min": .., "max": ..}, ...} or None if never read."""
        if index not in self._stats:
            return None
        out: Dict[str, object] = {"samples": self._samples[index]}
        for k in METRICS:
            if k in self._stats[index]:
                lo, hi = self._stats[index][k]
                out[k] = {"min": round(lo, 1), "max": round(hi, 1)}
        return out

    def close(self) -> None:
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass
            self.nvml = None


def format_sensors(s: Optional[Dict[str, object]]) -> Optional[str]:
    """One report line, for example: 'GPU 41-68 C, SM clock 1560-1785 MHz, power 71-139 W'."""
    if not s:
        return None
    parts = []
    for key, label, unit in (("temp_c", "GPU", "C"), ("sm_clock_mhz", "SM clock", "MHz"),
                             ("mem_clock_mhz", "memory clock", "MHz"), ("power_w", "power", "W")):
        if key in s:
            lo, hi = s[key]["min"], s[key]["max"]
            rng = f"{lo:g}" if lo == hi else f"{lo:g}-{hi:g}"
            parts.append(f"{label} {rng} {unit}")
    return ", ".join(parts) if parts else None
