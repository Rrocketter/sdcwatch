"""A machine whose GPUs PyTorch cannot see must not pass (issue #3).

torch and the hardware detection are mocked, so these run the same on a laptop,
in CI and on a GPU machine.
"""
import subprocess

import pytest
import torch

from sdcwatch import burnin, hardware, healthcheck
from sdcwatch.cli import main
from sdcwatch.healthcheck import DeviceResult, Report, format_report, run_check

QUICK = ["--backend", "torch", "--seconds", "0.1", "--size", "32"]
COMMANDS = {"check": ["check", "--seconds", "0.1", "--size", "32"],
            "selftest": ["selftest", "--seconds", "0.1", "--size", "32"],
            "burnin": ["burnin", "--hours", "0.0001", "--cycle-minutes", "0.001", "--sizes", "32"]}


@pytest.fixture
def machine(monkeypatch):
    """Pretend to be a machine: a torch build, the GPUs torch sees, and the hardware that is there."""
    def set_up(version="2.16.0+cu132", cuda="13.2", hip=None, gpus=0, mps=False, hardware_vendors=()):
        monkeypatch.setattr(torch, "__version__", version)
        monkeypatch.setattr(torch.version, "cuda", cuda, raising=False)
        monkeypatch.setattr(torch.version, "hip", hip, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: gpus > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        monkeypatch.setattr(hardware, "gpu_vendors", lambda: set(hardware_vendors))
        for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            monkeypatch.delenv(var, raising=False)
    return set_up


@pytest.fixture
def nothing_may_run(monkeypatch):
    def fail(*a, **kw):
        raise AssertionError("a check ran")
    monkeypatch.setattr(healthcheck, "run_check", fail)
    monkeypatch.setattr(burnin, "run_check", fail)


# --- exit code 2, and nothing is tested ---

@pytest.mark.parametrize("extra", [[], ["--device", "cuda"], ["--backend", "torch"], ["--backend", "triton"]])
@pytest.mark.parametrize("cmd", list(COMMANDS))
def test_no_visible_gpu_exits_2_and_tests_nothing(machine, nothing_may_run, capsys, tmp_path, cmd, extra):
    machine(hardware_vendors={"AMD"})  # the MI250X node of issue #3
    report = tmp_path / "report.json"
    assert main(COMMANDS[cmd] + extra + ["--json", str(report)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and "nothing was tested" in err
    assert not report.exists()


def test_burnin_does_not_create_its_log_when_nothing_is_tested(machine, nothing_may_run, tmp_path):
    machine()
    log = tmp_path / "burnin.jsonl"
    assert main(COMMANDS["burnin"] + ["--jsonl", str(log)]) == 2
    assert not log.exists()


@pytest.mark.parametrize("cmd", list(COMMANDS))
def test_device_cpu_still_tests_the_cpu(machine, capsys, cmd):
    machine(hardware_vendors={"AMD"})
    assert main(COMMANDS[cmd] + ["--backend", "torch", "--device", "cpu"]) == 0
    assert "No GPU was tested." in capsys.readouterr().out.strip().splitlines()[-1]


def test_a_visible_gpu_is_not_blocked(machine):
    machine(gpus=4, hardware_vendors={"NVIDIA"})
    assert hardware.resolve_device(None, "auto") is None  # auto picks the backend as before
    assert hardware.resolve_device("cuda", "triton") == "cuda"
    machine(version="2.16.0+rocm10.2", cuda=None, hip="10.2", gpus=8, hardware_vendors={"AMD"})
    assert hardware.resolve_device(None, "auto") is None


def test_mps_is_used_when_it_is_the_only_accelerator(machine):
    machine(version="2.16.0", cuda=None, mps=True)
    assert hardware.resolve_device(None, "auto") == "mps"
    assert hardware.resolve_device("mps", "torch") == "mps"
    with pytest.raises(hardware.NoAcceleratorError):
        hardware.resolve_device("cuda", "auto")
    with pytest.raises(hardware.NoAcceleratorError):
        hardware.resolve_device(None, "triton")  # the kernel does not run on MPS


def test_device_mps_without_mps_exits_2(machine, nothing_may_run, capsys):
    machine(version="2.16.0", cuda=None)
    assert main(["check", "--device", "mps"]) == 2
    assert "MPS" in capsys.readouterr().err


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_check_runs_on_a_real_apple_gpu(capsys):
    assert main(["check"] + QUICK + ["--device", "mps"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "Apple GPU (MPS) passed."


# --- the message ---

def message(device=None):
    with pytest.raises(hardware.NoAcceleratorError) as e:
        hardware.resolve_device(device, "auto")
    return str(e.value)


def test_message_names_the_torch_build_and_the_way_to_test_the_cpu(machine):
    machine(hardware_vendors={"AMD"})
    text = message()
    assert "torch 2.16.0+cu132" in text
    assert "torch.version.cuda = 13.2" in text and "torch.version.hip = None" in text
    assert "--device cpu" in text


@pytest.mark.parametrize("build, vendors, install", [
    (dict(), {"AMD"}, "Install the ROCm build"),
    (dict(version="2.16.0+rocm10.2", cuda=None, hip="10.2"), {"NVIDIA"}, "Install the CUDA build"),
    (dict(version="2.16.0+cpu", cuda=None), {"AMD"}, "Install the ROCm build"),
    (dict(version="2.16.0+cpu", cuda=None), {"NVIDIA"}, "Install the CUDA build"),
])
def test_wrong_build_names_the_hardware_and_the_build_to_install(machine, build, vendors, install):
    machine(hardware_vendors=vendors, **build)
    text = message()
    assert install in text and f"{min(vendors)} GPU" in text
    other = "CUDA" if "ROCm" in install else "ROCm"
    assert f"Install the {other} build" not in text


@pytest.mark.parametrize("vendors", [set(), {"NVIDIA"}, {"AMD", "NVIDIA"}])
def test_no_build_is_recommended_without_a_clear_mismatch(machine, vendors):
    machine(hardware_vendors=vendors)
    assert "Install the" not in message()


def test_matching_build_points_at_the_driver_and_the_variables_that_hide_gpus(machine, monkeypatch):
    machine(hardware_vendors={"NVIDIA"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    text = message()
    assert "driver" in text and "CUDA_VISIBLE_DEVICES=''" in text


# --- hardware detection ---

def pci(root, *devices):
    for i, (vendor, cls) in enumerate(devices):
        d = root / f"0000:{i:02x}:00.0"
        d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n")
        (d / "class").write_text(cls + "\n")
    return str(root)


@pytest.mark.parametrize("devices, expected", [
    ([("0x1002", "0x038000")], {"AMD"}),                             # Instinct: display controller, other
    ([("0x1002", "0x120000")], {"AMD"}),                             # processing accelerator
    ([("0x10de", "0x030200")], {"NVIDIA"}),                          # 3D controller
    ([("0x1002", "0x030000"), ("0x10de", "0x030200")], {"AMD", "NVIDIA"}),
    ([("0x1002", "0x040300"), ("0x10de", "0x068000")], set()),       # audio function, NVSwitch: not GPUs
    ([("0x1a03", "0x030000")], set()),                               # server management display chip
])
def test_gpu_vendors_from_pci(tmp_path, monkeypatch, devices, expected):
    monkeypatch.setattr(hardware, "PCI_DEVICES", pci(tmp_path / "pci", *devices))
    monkeypatch.setenv("PATH", str(tmp_path))  # no vendor tools
    assert hardware.gpu_vendors() == expected


@pytest.mark.parametrize("answers, expected", [
    ({"nvidia-smi": "No devices were found", "rocm-smi": "GPU[0]\t\t: Card Series: \t\tAMD Instinct MI250X"}, {"AMD"}),
    ({"nvidia-smi": "GPU 0: NVIDIA A100 (UUID: GPU-1)", "rocm-smi": ""}, {"NVIDIA"}),
    ({"nvidia-smi": "GPU 0: NVIDIA A100 (UUID: GPU-1)"}, {"NVIDIA"}),  # rocm-smi is not installed
    ({}, set()),
])
def test_gpu_vendors_asks_the_vendor_tools_when_pci_shows_nothing(tmp_path, monkeypatch, answers, expected):
    # The tools are mocked, not written to tmp_path and run: /tmp can be mounted noexec.
    def run(cmd, **kw):
        if cmd[0] not in answers:
            raise FileNotFoundError(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=answers[cmd[0]], stderr="")
    monkeypatch.setattr(hardware, "PCI_DEVICES", str(tmp_path / "missing"))
    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware.gpu_vendors() == expected


# --- the final line names what was tested ---

def report(device_type, statuses):
    devs = [DeviceResult(i, "X", status=s, reasons=[] if s == "pass" else ["bad"]) for i, s in enumerate(statuses)]
    return Report("0", "torch", "fp32", 32, 1.0, 1.0, 0.0, {}, devs, device_type=device_type)


@pytest.mark.parametrize("device_type, statuses, line", [
    ("cuda", ["pass"] * 4, "All 4 GPUs passed."),
    ("cuda", ["pass"], "1 GPU passed."),
    ("cpu", ["pass"], "CPU passed. No GPU was tested."),
    ("mps", ["pass"], "Apple GPU (MPS) passed."),
    ("cuda", ["pass", "fail", "pass", "pass"], "1 of 4 GPUs FAILED. See the reasons above."),
    ("cuda", ["fail"], "1 GPU FAILED. See the reasons above."),
    ("cpu", ["fail"], "CPU FAILED. No GPU was tested. See the reasons above."),
])
def test_final_line_names_what_was_tested(device_type, statuses, line):
    assert format_report(report(device_type, statuses)).splitlines()[-1] == line


def test_run_check_records_the_device_type():
    rep = run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu")
    assert rep.device_type == "cpu" and rep.to_dict()["device_type"] == "cpu"


def burnin_summary(device_type, statuses):
    rep = report(device_type, statuses)
    s = burnin.BurninSummary(cycles=1)
    rec = burnin._cycle_record(0, rep, 1.0)
    burnin._update(s, rec)
    if not rep.ok:
        s.failed_cycles = [0]
        s.first_failure = {"cycle": 0, "size": 32, "seconds_since_start": 1.0,
                           "devices": {d.index: d.reasons for d in rep.devices if d.status != "pass"}}
    return burnin.format_cycle(rec, rep), burnin.format_summary(s)


@pytest.mark.parametrize("device_type, statuses, line", [
    ("cuda", ["pass"] * 3, "PASSED: every cycle passed. All 3 GPUs passed."),
    ("cpu", ["pass"], "PASSED: every cycle passed. CPU passed. No GPU was tested."),
    ("cuda", ["pass", "fail"], "FAILED: 1 of 2 GPUs FAILED. See the cycle report above."),
])
def test_burnin_summary_names_what_was_tested(device_type, statuses, line):
    assert burnin_summary(device_type, statuses)[1].splitlines()[-1] == line


@pytest.mark.parametrize("statuses", [["pass"], ["fail"]])
def test_burnin_never_calls_a_cpu_a_gpu(statuses):
    for text in burnin_summary("cpu", statuses):
        assert "GPU 0" not in text and "on GPU" not in text
