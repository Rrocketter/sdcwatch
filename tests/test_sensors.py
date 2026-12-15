"""GPU sensor readings through NVML. Runs on CPU with a fake pynvml module."""
import json
import sys
import types

import torch

from sdcwatch import sensors, telemetry
from sdcwatch.backends import DeviceInfo
from sdcwatch.healthcheck import format_report, run_check
from sdcwatch.sensors import SensorLog, format_sensors


def _fake_nvml(fail_init=False):
    """A stand-in for pynvml: temperature rises on each read, power is not supported."""
    m = types.ModuleType("pynvml")
    m.NVML_TEMPERATURE_GPU, m.NVML_CLOCK_SM, m.NVML_CLOCK_MEM = 0, 1, 2
    m.reads, m.shutdown = 0, False

    def init():
        if fail_init:
            raise RuntimeError("driver not loaded")
    m.nvmlInit = init

    def temp(h, kind):
        m.reads += 1
        return 40 + m.reads
    m.nvmlDeviceGetTemperature = temp
    m.nvmlDeviceGetClockInfo = lambda h, kind: {1: 1785, 2: 7001}[kind]

    def power(h):
        raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
    m.nvmlDeviceGetPowerUsage = power

    def shutdown():
        m.shutdown = True
    m.nvmlShutdown = shutdown
    return m


def test_cpu_run_has_no_readings_and_says_why():
    rep = run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu")
    assert rep.ok and rep.devices[0].sensors is None
    assert "NVIDIA" in rep.sensors_note
    assert "Sensors: GPU sensor readings need NVIDIA GPUs." in format_report(rep)
    json.dumps(rep.to_dict())


def test_missing_or_broken_nvml_degrades_cleanly(monkeypatch):
    gpu = [DeviceInfo(0, "GPU", torch.device("cuda", 0))]  # never touched: NVML stops first
    monkeypatch.setitem(sys.modules, "pynvml", None)  # import fails
    log = SensorLog.open(gpu)
    assert "nvidia-ml-py" in log.note and log.handles == {}
    log.sample()
    assert log.summary(0) is None
    monkeypatch.setitem(sys.modules, "pynvml", _fake_nvml(fail_init=True))
    assert "NVML did not start" in SensorLog.open(gpu).note


def test_readings_keep_min_and_max_and_skip_unsupported_metrics(monkeypatch):
    fake = _fake_nvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(sensors, "_handle", lambda nvml, idx: f"h{idx}")
    log = SensorLog.open([DeviceInfo(3, "GPU", torch.device("cuda", 3))])
    assert log.note is None and log.handles == {3: "h3"}
    for _ in range(3):
        log.sample()
    s = log.summary(3)
    assert s == {"samples": 3, "temp_c": {"min": 41.0, "max": 43.0},
                 "sm_clock_mhz": {"min": 1785.0, "max": 1785.0}, "mem_clock_mhz": {"min": 7001.0, "max": 7001.0}}
    assert format_sensors(s) == "GPU 41-43 C, SM clock 1785 MHz, memory clock 7001 MHz"
    log.close()
    assert fake.shutdown


def test_readings_reach_the_report_but_not_the_shared_summary(monkeypatch, tmp_path):
    fake = _fake_nvml()
    monkeypatch.setattr("sdcwatch.healthcheck.SensorLog.open", classmethod(lambda cls, devs: cls(fake, {0: "h"})))
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    rep = run_check(seconds=0.2, size=32, dtype="fp32", backend="torch", device_type="cpu")
    s = rep.devices[0].sensors
    assert s["samples"] >= 2 and s["temp_c"]["max"] > s["temp_c"]["min"]
    assert rep.sensors_note is None and "GPU 41-" in format_report(rep)
    assert fake.shutdown
    payload = json.dumps(telemetry.build_payload(rep))
    assert "temp_c" not in payload and "sensors" not in payload and "clock" not in payload


def test_handle_matches_by_uuid_then_pci_and_never_trusts_index_with_hidden_gpus(monkeypatch):
    nv = types.ModuleType("pynvml")
    nv.nvmlDeviceGetHandleByUUID = lambda u: {"GPU-abc": "by-uuid"}[u]
    nv.nvmlDeviceGetHandleByPciBusId = lambda b: {"00000000:41:00.0": "by-pci"}[b]
    nv.nvmlDeviceGetHandleByIndex = lambda i: f"by-index-{i}"
    props = {0: types.SimpleNamespace(uuid="abc"),
             1: types.SimpleNamespace(uuid="zzz", pci_bus_id=0x41, pci_domain_id=0, pci_device_id=0),
             2: types.SimpleNamespace()}
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props[i])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert sensors._handle(nv, 0) == "by-uuid"
    assert sensors._handle(nv, 1) == "by-pci"
    assert sensors._handle(nv, 2) == "by-index-2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")  # CUDA index 2 is not NVML index 2 any more
    assert sensors._handle(nv, 2) is None
