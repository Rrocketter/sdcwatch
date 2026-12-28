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


def test_telemetry_payload_is_anonymous(monkeypatch, tmp_path):
    monkeypatch.delenv("SDCWATCH_TELEMETRY", raising=False)
    monkeypatch.delenv("SDCWATCH_TELEMETRY_URL", raising=False)
    monkeypatch.setenv("SDCWATCH_HOME", str(tmp_path))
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
    monkeypatch.setattr(telemetry, "DEFAULT_URL", None)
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
    errors, noise, wrong = _warmup(be, devs, make_cases(32, ["fp32"], ["random"])[:1])
    assert list(errors) == [1] and "compile failed" in errors[1] and not wrong
    assert list(noise) == [0] and noise[0]["fp32/random"] < 1.0


def test_calibrated_limit_uses_the_median_device_and_stays_in_bounds():
    from sdcwatch.healthcheck import MAX_THRESHOLD, MIN_THRESHOLD, _calibrate
    assert _calibrate({0: 1e-3, 1: 2e-3, 2: 5.0}) == pytest.approx(8 * 2e-3)  # one bad GPU does not loosen it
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


class _StuckBackend(TorchBackend):
    """A GPU that is wrong from the first call: the sign bit of one typical-size output
    of row 5 is flipped on every run, so the repeat test and a single-GPU vote cannot
    see it. This is the case Yiheng Gao reproduced on an H100."""

    @staticmethod
    def _stuck(x, w):
        from sdcwatch.backends import InjectedFault
        y = (x[5].double() @ w.double().t()).abs()
        col = int((y - y.median()).abs().argmin())
        return InjectedFault(5, col, 31 if x.dtype == torch.float32 else 15)

    def checked_matmul(self, x, w, state, fault=None):
        return super().checked_matmul(x, w, state, fault or self._stuck(x, w))

    def checked_matmul_into(self, x, w, state, res, slot, fault=None):
        y, r = self._checked(x, w, state, fault or self._stuck(x, w))
        res[slot] = r
        return y


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_a_fault_present_at_the_start_cannot_set_its_own_limit(monkeypatch, dtype):
    import sdcwatch.healthcheck as hc
    monkeypatch.setattr(hc, "get_backend", lambda name, device_type=None: _StuckBackend("cpu"))
    rep = run_check(seconds=0.2, size=512, dtype=dtype, backend="torch", device_type="cpu")
    d = rep.devices[0]
    assert d.status == "fail", format_report(rep)
    assert any("wrong result in the warm-up" in r and "[5, " in r for r in d.reasons), d.reasons
    assert rep.noise[f"{dtype}/random"] is None  # the wrong GPU did not set the noise


def test_warmup_reference_check_passes_every_clean_pattern():
    """The worst-case tolerance must never fail a healthy device, in any dtype or pattern."""
    from sdcwatch.backends import DeviceInfo
    from sdcwatch.healthcheck import PATTERNS, _warmup, make_cases
    cases = make_cases(256, ["bf16", "fp16", "fp32"], list(PATTERNS))
    errors, noise, wrong = _warmup(TorchBackend("cpu"), [DeviceInfo(0, "CPU", torch.device("cpu"))], cases)
    assert not errors and not wrong, wrong
    assert set(noise[0]) == {c.group for c in cases}


def test_reference_check_catches_a_sign_flip_and_names_the_output():
    from sdcwatch.healthcheck import _verify_output, pattern_inputs
    x, w = pattern_inputs("random", 512, "bf16")[0]
    y = (x.float() @ w.float().t()).to(torch.bfloat16)
    assert _verify_output(x, w, y) is None
    y[300, 17] = -y[300, 17]
    why = _verify_output(x, w, y)
    assert why is not None and "[300, 17]" in why


def _yiheng_case():
    """The fault Yiheng Gao found on an H100 that 0.3.5 still passed: bf16, size 2048,
    random case #3, the sign of output (1389, 2038) flipped (+0.992 becomes -0.992).
    The row ranks about 274th by row-sum error, so checking the 32 worst rows missed it."""
    from sdcwatch.healthcheck import make_cases
    case = make_cases(2048, ["bf16"], ["random"])[3]
    y = (case.x.double() @ case.w.double().t()).to(torch.bfloat16)
    assert y[1389, 2038].item() == 0.9921875
    return case, y


def test_reference_check_finds_a_flip_in_a_row_with_an_ordinary_row_sum():
    from sdcwatch.healthcheck import _verify_output
    case, y = _yiheng_case()
    assert _verify_output(case.x, case.w, y) is None
    y[1389, 2038] = -y[1389, 2038]
    why = _verify_output(case.x, case.w, y)
    assert why is not None and "[1389, 2038]" in why and "-0.992188" in why


def test_warmup_fails_a_gpu_with_a_flip_in_an_ordinary_row():
    """The same fault through the warm-up: the GPU is marked wrong and sets no noise,
    and the healthy GPU next to it is not affected."""
    from sdcwatch.backends import DeviceInfo
    from sdcwatch.healthcheck import _warmup
    case, y = _yiheng_case()
    flipped = y.clone()
    flipped[1389, 2038] = -flipped[1389, 2038]

    class Fixed(TorchBackend):
        outputs = iter([y, flipped])

        def checked_matmul(self, x, w, state, fault=None):
            return next(self.outputs), 0.001

    devs = [DeviceInfo(i, f"CPU {i}", torch.device("cpu")) for i in range(2)]
    errors, noise, wrong = _warmup(Fixed("cpu"), devs, [case])
    assert not errors and set(noise) == {0} and set(wrong) == {1}
    assert "bf16/random#3" in wrong[1][0] and "[1389, 2038]" in wrong[1][0]


@pytest.mark.skipif(not torch.cuda.is_available() or ta.INTERPRET or not ta.HAVE_TRITON, reason="needs a GPU")
def test_a_sign_flip_in_the_kernel_from_the_start_fails_the_check(monkeypatch):
    """The same fault in the real kernel, on every run, through the whole check."""
    import sdcwatch.healthcheck as hc
    x3 = hc.pattern_inputs("random", 2048, "bf16")[3][0]

    class Stuck(TritonBackend):
        def _fault(self, x):
            return InjectedFault(1389, 2038, 31) if torch.equal(x.cpu(), x3) else None

        def checked_matmul(self, x, w, state, fault=None):
            return super().checked_matmul(x, w, state, fault or self._fault(x))

        def checked_matmul_into(self, x, w, state, res, slot, fault=None):
            return super().checked_matmul_into(x, w, state, res, slot, fault or self._fault(x))

    monkeypatch.setattr(hc, "get_backend", lambda name, device_type=None: Stuck())
    rep = run_check(seconds=0.5, size=2048, dtype="bf16", devices=[0], workers="thread")
    d = rep.devices[0]
    assert d.status == "fail", format_report(rep)
    assert any("bf16/random#3" in r and "[1389, 2038]" in r for r in d.reasons), d.reasons


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_reference_check_above_the_full_size_ranks_rows_by_blocks(monkeypatch, dtype):
    """Above FULL_VERIFY_SIZE only 32 rows are checked. Ranked by 64-column blocks, they
    include a row with one wrong output of ordinary size, and a clean output passes."""
    import sdcwatch.healthcheck as hc
    monkeypatch.setattr(hc, "FULL_VERIFY_SIZE", 512)
    x, w = hc.pattern_inputs("random", 1000, dtype)[3]  # 1000: the last block is narrower
    ref = hc._Reference(x, w)
    assert ref.full is None
    y = (x.double() @ w.double().t()).to(x.dtype)
    assert ref.verify(y) is None
    for row, start in ((0, 0), (777, 300), (999, 960)):
        v = y[row, start:start + 40].double().abs()
        col = start + int((v - 8.0).abs().argmin())  # half of the typical size of 16
        bad = y.clone()
        bad[row, col] = -bad[row, col]
        why = ref.verify(bad)
        assert why is not None and f"[{row}, {col}]" in why


DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available() or ta.INTERPRET or torch.version.hip is not None,
                                reason="needs an NVIDIA GPU")


@needs_cuda
@pytest.mark.parametrize("fp32_output", [True, False], ids=["fp32-output", "older-pytorch"])
@pytest.mark.parametrize("size", [960, 1000, 1024, 1032, 1280, 2047])
def test_torch_backend_passes_a_healthy_gpu_where_cublas_rounds_twice(size, fp32_output):
    """At these sizes cuBLAS on an RTX A4000 adds up the K terms in two or three parts and rounds
    after each part. Up to 0.3.5 the torch backend reported healthy GPUs as wrong because of it."""
    from sdcwatch.healthcheck import PATTERNS, _bits_differ, _warmup, make_cases
    be = TorchBackend("cuda")
    dev = be.devices()[0]
    if not fp32_output:
        be._fp32_output = {(dev.torch_device, dt): False for dt in (torch.bfloat16, torch.float16)}
    cases = make_cases(size, ["bf16", "fp16"], list(PATTERNS))
    errors, _, wrong = _warmup(be, [dev], cases)
    assert not errors and not wrong, wrong
    x, w = cases[0].x.to(dev.torch_device), cases[0].w.to(dev.torch_device)
    st = be.prepare(w)
    y = be.checked_matmul(x, w, st)[0]
    assert y.dtype == x.dtype and not _bits_differ(y, be.checked_matmul(x, w, st)[0])


@needs_cuda
@pytest.mark.parametrize("fp32_output", [True, False], ids=["fp32-output", "older-pytorch"])
@pytest.mark.parametrize("dtype,size", [("bf16", 1027), ("bf16", 1443), ("fp16", 2051)])
def test_torch_backend_passes_when_every_output_rounds_the_same_way(dtype, size, fp32_output):
    """Every output of the ones pattern is the size, and these sizes are not bf16 or fp16 numbers.
    The rounding then adds up over a row, and up to 0.3.5 it went over the largest limit in bf16."""
    from sdcwatch.healthcheck import _calibrate, pattern_inputs
    be = TorchBackend("cuda")
    d = be.devices()[0].torch_device
    if not fp32_output:
        be._fp32_output = {(d, DTYPE[dtype]): False}
    x, w = (t.to(d) for t in pattern_inputs("ones", size, dtype)[0])
    st = be.prepare(w)
    y, clean = be.checked_matmul(x, w, st)
    assert y[0, 0].item() != size
    assert clean <= 1e-4
    # a flip of the lowest bit of one stored output is over the limit that this clean run sets
    assert be.checked_matmul(x, w, st, InjectedFault(3, 5, 0))[1] > _calibrate({0: clean})


@needs_cuda
def test_torch_backend_puts_the_tf32_setting_back():
    prev = torch.backends.cuda.matmul.allow_tf32
    be = TorchBackend("cuda")
    x = torch.ones(8, 8, device="cuda:0", dtype=torch.bfloat16)
    try:
        for setting in (True, False):
            for known in ({}, {(x.device, x.dtype): False}):
                torch.backends.cuda.matmul.allow_tf32 = setting
                be._fp32_output = known
                assert (be._product(x, x) == 8).all()
                assert torch.backends.cuda.matmul.allow_tf32 is setting
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def test_reference_check_still_rejects_a_product_that_was_rounded_twice():
    """The fix for the torch backend is in how it multiplies. The tolerance was not widened:
    a bf16 product made in two parts, each rounded, is still outside it."""
    from sdcwatch.healthcheck import _verify_output, pattern_inputs
    x, w = pattern_inputs("random", 1024, "bf16")[0]
    xf, wf = x.float(), w.float()
    assert _verify_output(x, w, (xf @ wf.t()).to(x.dtype)) is None
    first = (xf[:, :384] @ wf[:, :384].t()).to(x.dtype)
    twice = (first.float() + xf[:, 384:] @ wf[:, 384:].t()).to(x.dtype)
    assert _verify_output(x, w, twice) is not None


@pytest.mark.parametrize("error", [TypeError, RuntimeError])
def test_a_pytorch_without_fp32_output_is_recognized(monkeypatch, error):
    from sdcwatch.backends import torch_generic

    def mm(*args, **kwargs):
        raise error("no out_dtype")
    monkeypatch.setattr(torch, "mm", mm)
    assert torch_generic._has_fp32_output(torch.device("cpu"), torch.bfloat16) is False


def test_calibrated_limit_is_tighter_than_64x():
    from sdcwatch.healthcheck import CALIBRATION_MARGIN
    rep = run_check(seconds=0.2, size=256, dtype="bf16", backend="torch", device_type="cpu")
    g = "bf16/random"
    assert rep.ok, format_report(rep)
    assert rep.limits[g] == pytest.approx(min(8.0, CALIBRATION_MARGIN * rep.noise[g]))
    assert CALIBRATION_MARGIN == 8.0
