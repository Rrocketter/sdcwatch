"""ROCm (experimental): what changes when PyTorch is a ROCm build. CPU tests with torch.version.hip patched."""
import pytest
import torch

from sdcwatch import triton_abft as ta
from sdcwatch.backends import triton_gpu
from sdcwatch.healthcheck import run_check


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    assert ta.is_rocm()


def test_not_rocm_by_default():
    assert ta.is_rocm() == bool(getattr(torch.version, "hip", None))


def test_health_check_uses_the_amd_tile_config(rocm, monkeypatch):
    monkeypatch.setattr(ta, "INTERPRET", False)
    cfg = triton_gpu.check_config()
    assert cfg == triton_gpu.ROCM_CHECK_CONFIG and cfg.num_stages == 2
    assert all(c.num_stages == 2 for c in ta.ROCM_GPU_CONFIGS + ta.ROCM_FP32_GPU_CONFIGS)


def test_check_config_on_nvidia_and_in_the_interpreter(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(ta, "INTERPRET", False)
    assert triton_gpu.check_config() == triton_gpu.CHECK_CONFIG
    monkeypatch.setattr(ta, "INTERPRET", True)
    assert triton_gpu.check_config() == ta.INTERPRET_CONFIG


@pytest.mark.parametrize("hip", [None, "6.4.0"])
def test_fp32_never_uses_tf32_on_rocm(hip, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    seen = []
    monkeypatch.setattr(ta, "_launch", lambda *a: seen.append((a[9], a[10])) or (None,) * 5)
    x, w = torch.randn(4, 8), torch.randn(6, 8)
    c, cabs = ta.column_sums(w, tf32=True)
    ta.abft_linear(x, w, None, c, cabs, tf32=True, config=ta.INTERPRET_CONFIG)
    ta.abft_linear(x.bfloat16(), w.bfloat16(), None, c, cabs, config=ta.INTERPRET_CONFIG)
    if hip:
        assert seen == [("ieee", False), ("ieee", False)]
        plain = ta.column_sums(w)
        assert torch.equal(c, plain[0]) and torch.equal(cabs, plain[1])  # no TF32 rounding of w either
    else:
        assert seen == [("tf32", True), ("tf32", False)]


def test_report_names_the_rocm_version(rocm):
    rep = run_check(seconds=0.1, size=32, backend="torch", device_type="cpu", dtype="fp32")
    assert rep.host["rocm"] == "6.4.0" and "cuda" not in rep.host
