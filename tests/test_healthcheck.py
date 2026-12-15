"""Health check and backend tests. Run on CPU in a few seconds (torch backend).

The Triton backend tests run on a GPU, or on CPU with TRITON_INTERPRET=1.
"""
import json

import pytest
import torch

from sdcwatch import telemetry
from sdcwatch import triton_abft as ta
from sdcwatch.backends import InjectedFault, TorchBackend, TritonBackend, get_backend
from sdcwatch.cli import main
from sdcwatch.healthcheck import DeviceResult, _cross_device_vote, format_report, run_check


def test_torch_backend_clean_ratio_is_small_and_fault_is_large():
    be = TorchBackend("cpu")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 96, generator=g)
    w = torch.randn(80, 96, generator=g) / 10
    st = be.prepare(w)
    y, r = be.checked_matmul(x, w, st)
    assert torch.allclose(y, x @ w.t())
    assert r < 1.0
    _, r2 = be.checked_matmul(x, w, st, InjectedFault(3, 7, 28))
    assert r2 > 100


def test_clean_check_passes_on_cpu():
    rep = run_check(seconds=0.5, size=64, dtype="fp32", backend="torch", device_type="cpu")
    assert rep.ok
    d = rep.devices[0]
    assert d.iterations >= 8 and d.checksum_failures == 0 and d.repeat_mismatches == 0
    assert len(d.digests) == 4
    assert "PASS" in format_report(rep)


def test_injected_fault_is_caught_on_cpu():
    rep = run_check(seconds=0.5, size=64, dtype="fp32", backend="torch", device_type="cpu", inject_on=0)
    d = rep.devices[0]
    assert not rep.ok and d.status == "fail"
    assert d.checksum_failures == 1 and d.repeat_mismatches == 1


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_low_precision_clean_on_torch_backend(dtype):
    rep = run_check(seconds=0.3, size=64, dtype=dtype, backend="torch", device_type="cpu")
    assert rep.ok, format_report(rep)


def _res(i, name, digests):
    r = DeviceResult(i, name)
    r.digests = digests
    return r


def test_cross_device_vote_names_the_odd_gpu():
    rs = [_res(0, "H100", ["a", "b"]), _res(1, "H100", ["a", "b"]), _res(2, "H100", ["a", "X"]),
          _res(3, "A100", ["z", "z"])]
    _cross_device_vote(rs)
    assert [bool(r.reasons) for r in rs] == [False, False, True, False]
    assert "pattern 1" in rs[2].reasons[0]


def test_cross_device_vote_two_disagree_flags_both():
    rs = [_res(0, "A4000", ["a"]), _res(1, "A4000", ["b"])]
    _cross_device_vote(rs)
    assert all("no majority" in r.reasons[0] for r in rs)


def test_get_backend_on_cpu_machine():
    assert get_backend("torch", "cpu").name == "torch"
    if not torch.cuda.is_available():
        assert get_backend("auto").name == "torch"


@pytest.mark.skipif(not (ta.HAVE_TRITON and (ta.INTERPRET or torch.cuda.is_available())),
                    reason="needs Triton on CUDA or TRITON_INTERPRET=1")
def test_triton_backend_clean_and_injected():
    be = TritonBackend()
    dev = be.devices()[0].torch_device
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 64, generator=g).to(dev, torch.bfloat16)
    w = (torch.randn(64, 64, generator=g) / 8).to(dev, torch.bfloat16)
    st = be.prepare(w)
    y1, r1 = be.checked_matmul(x, w, st)
    y2, r2 = be.checked_matmul(x, w, st)
    assert r1 < 1.0 and r2 < 1.0
    assert torch.equal(y1.view(torch.int16), y2.view(torch.int16))  # fixed config: bit-identical
    _, r3 = be.checked_matmul(x, w, st, InjectedFault(5, 9, 28))
    assert r3 > 10


def test_cli_check_and_selftest(tmp_path, capsys):
    out = tmp_path / "rep.json"
    assert main(["check", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64",
                 "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["ok"] is True and data["devices"][0]["status"] == "pass"
    assert main(["selftest", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64"]) == 0
    assert "Self-test PASSED" in capsys.readouterr().out


def test_telemetry_is_off_by_default_and_payload_is_anonymous(monkeypatch, tmp_path):
    monkeypatch.delenv("SDCWATCH_TELEMETRY", raising=False)
    monkeypatch.delenv("SDCWATCH_TELEMETRY_URL", raising=False)
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    assert telemetry.enabled() is False
    assert telemetry.enabled(flag=True) is True
    monkeypatch.setenv("SDCWATCH_TELEMETRY", "0")
    assert telemetry.enabled(flag=True) is False  # the env opt-out always wins
    rep = run_check(seconds=0.2, size=32, dtype="fp32", backend="torch", device_type="cpu")
    p = telemetry.build_payload(rep)
    assert set(p) == {"schema", "install_id", "sdcwatch_version", "backend", "dtype", "size",
                      "seconds_budget", "threshold", "threshold_source", "clean_noise", "self_test",
                      "software", "devices", "patterns", "limits"}
    assert p["install_id"] == telemetry.install_id()  # stable across calls
    text = json.dumps(p)
    import platform
    import socket
    assert socket.gethostname() not in text or socket.gethostname() in ("", "localhost")
    assert platform.node() not in text or platform.node() in ("", "localhost")
    msg = telemetry.share(rep)  # no URL set: prints instead of sending
    assert "no server is set" in msg


def test_warmup_reports_a_device_that_fails_and_keeps_the_others():
    from sdcwatch.backends import DeviceInfo
    from sdcwatch.healthcheck import _warmup, make_cases

    class Flaky(TorchBackend):
        def checked_matmul(self, x, w, state, fault=None):
            if getattr(self, "calls", 0) == 1:
                raise RuntimeError("compile failed")
            self.calls = getattr(self, "calls", 0) + 1
            return super().checked_matmul(x, w, state, fault)

    be = Flaky("cpu")
    cpu = torch.device("cpu")
    devs = [DeviceInfo(0, "CPU", cpu), DeviceInfo(1, "CPU", cpu)]
    errors, noise = _warmup(be, devs, make_cases(32, ["fp32"], ["random"])[:1])
    assert list(errors) == [1] and "compile failed" in errors[1]
    assert list(noise) == [0] and noise[0]["fp32/random"] < 1.0


def test_calibrated_limit_uses_the_median_device_and_stays_in_bounds():
    from sdcwatch.healthcheck import MAX_THRESHOLD, MIN_THRESHOLD, _calibrate
    assert _calibrate({0: 1e-3, 1: 2e-3, 2: 5.0}) == pytest.approx(64 * 2e-3)  # one bad GPU does not loosen it
    assert _calibrate({0: 0.0}) == MIN_THRESHOLD
    assert _calibrate({0: 1.0}) == MAX_THRESHOLD
    assert _calibrate({}) == MAX_THRESHOLD


def test_checksum_catches_the_flip_at_large_size():
    """At large sizes the noise estimate is loose, so a fixed limit of 8 missed this
    flip on real GPUs (2048 x 2048, worst ratio 1.4). The calibrated limit must catch it."""
    rep = run_check(seconds=0.2, size=1024, dtype="fp32", backend="torch", device_type="cpu", inject_on=0)
    d = rep.devices[0]
    assert rep.threshold_source == "calibrated" and rep.threshold < 8
    assert d.checksum_failures == 1, format_report(rep)
    clean = run_check(seconds=0.2, size=1024, dtype="fp32", backend="torch", device_type="cpu")
    assert clean.ok, format_report(clean)


def test_selftest_requires_the_checksum_to_catch_the_flip(capsys):
    assert main(["selftest", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64"]) == 0
    assert "caught by the checksum" in capsys.readouterr().out
    # with a limit too loose to ever fire, only the repeat test sees the flip: that must fail
    assert main(["selftest", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64",
                 "--threshold", "1e30"]) == 1
    assert "checksum missed" in capsys.readouterr().out


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 or more CUDA GPUs")
def test_check_leaves_the_current_cuda_device_alone():
    torch.cuda.set_device(0)
    run_check(seconds=0.2, size=64, dtype="fp32", backend="torch", device_type="cuda")
    assert torch.cuda.current_device() == 0
