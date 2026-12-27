"""ABFTMonitor(limit="tight") and the CPU check of the calibration.

Runs on a GPU, or on CPU with TRITON_INTERPRET=1.
"""
import math
import os
import subprocess
import sys
import threading
import warnings

import pytest
import torch

from sdcwatch import ABFTMonitor, CalibrationError, EventLog, Fault, FaultInjector
from sdcwatch import triton_abft as ta

DEV = torch.device("cuda" if torch.cuda.is_available() and not ta.INTERPRET else "cpu")
pytestmark = [pytest.mark.skipif(not ta.available(DEV), reason="needs Triton on CUDA or TRITON_INTERPRET=1"),
              pytest.mark.filterwarnings("ignore:sdcwatch. the tight limit was only tested")]
gpu_only = pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA")
SMALL = ta.KernelConfig(32, 32, 32, 4, 1, 1) if ta.INTERPRET else None
DTYPES = [torch.bfloat16, torch.float16]


@pytest.fixture(autouse=True)
def one_kernel_config(monkeypatch):
    """Tuning compiles every configuration for every shape. test_triton.py covers it."""
    if not ta.INTERPRET:
        monkeypatch.setattr(ta, "_pick_config", lambda *a, **k: ta.KernelConfig(64, 64, 32, 8, 4, 3))


def _rand(m, k, seed=0, fn=torch.randn):
    return fn(m, k, generator=torch.Generator().manual_seed(seed))


def _ratio(x, w, b=None, **kw):
    """Worst tight ratio, compared inside the matmul kernel."""
    res = torch.zeros(1, device=DEV)
    bf = b.float() if b is not None else torch.zeros(1, device=DEV)
    y = ta.abft_linear(x, w, b, ta.column_sums(w)[0], ta.tight_norms(w), res=res, bsum=bf.sum().reshape(1),
                       babs=bf.abs().sum().reshape(1), tight=ta.tight_coefficients(x.dtype, x.shape[1]),
                       config=SMALL, **kw)[0]
    return res.item(), y


def _reference(x, w, b=None):
    """The formula of the notes in float64, from the kernel's own partial sums."""
    k, n = x.shape[1], w.shape[0]
    c = ta.column_sums(w)[0]
    _, part, exp, _, _ = ta.abft_linear(x, w, b, c, ta.tight_norms(w), config=SMALL,
                                        tight=ta.tight_coefficients(x.dtype, k))
    xd, wd = x.double(), w.double()
    r = k / 2048
    ca, cb = (2e-7 + 1.4e-5 * r ** 1.3, 6e-7 + 9.5e-6 * r ** 1.1) if x.dtype == torch.bfloat16 else (
        2e-7 + 1.27e-8 * k, 8e-7 + 6.6e-9 * k)
    e, bs, ba = exp.sum(1).double(), 0.0, 0.0
    if b is not None:
        bs, ba = b.double().sum(), b.double().abs().sum()
    lim = 1.5 * ca * e.abs() + 3 * cb * (xd ** 2 @ ((wd ** 2).sum(0) + 0.1 * wd.sum(0) ** 2)).sqrt()
    lim += 2.0 ** -23 * math.sqrt(k + n) * ba + 1e-30
    return ((part.sum(1).double() - (e + bs)).abs() / lim).max().item()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(70, 96, 130), (1, 33, 7), (128, 64, 300), (40, 8, 64)])
@pytest.mark.parametrize("bias", [True, False])
def test_all_three_places_use_the_formula_of_the_notes(dtype, shape, bias):
    m, k, n = shape
    x, w = _rand(m, k).to(DEV, dtype), _rand(n, k, 1).to(DEV, dtype)
    b = _rand(1, n, 2)[0].to(DEV, dtype) if bias else None
    bf = b.float() if bias else torch.zeros(1, device=DEV)
    tight = ta.tight_coefficients(dtype, k)
    for fault in (None, ta.AccFault(m // 2, n // 2, 26, 0.5)):
        c, norms = ta.column_sums(w)[0], ta.tight_norms(w)
        _, part, exp, bound, _ = ta.abft_linear(x, w, b, c, norms, fault=fault, tight=tight, config=SMALL)
        want = ta.acc_ratio(part, exp, bound, bf.sum(), bf.abs().sum(), k, n, tight).max().item()
        res = ta.finalize(part, exp, bound, bf.sum(), bf.abs().sum(), k, n, tight=tight)
        got = _ratio(x, w, b, fault=fault)[0]
        assert got == pytest.approx(want, rel=1e-3, abs=0.1)  # the sums are added up in another order
        assert res[0].item() == pytest.approx(want, rel=1e-3, abs=0.1)
        if fault is None:
            assert want == pytest.approx(_reference(x, w, b), rel=1e-3, abs=0.1) and want < 1
        else:
            assert want > 1


POSITIVE = {"|normal|": lambda m, k, s: _rand(m, k, s).abs(), "normal + 1": lambda m, k, s: _rand(m, k, s) + 1}
HARD = {"heavy tail": lambda m, k, s: _rand(m, k, s) / (sum(_rand(m, k, s + j) ** 2 for j in (50, 60, 70)) / 3).sqrt(),
        "constant rows": lambda m, k, s: _rand(m, 1, s).expand(m, k).clone()}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", [*POSITIVE, "heavy tail"])
def test_frozen_limit_is_clean_and_catches_a_fault(dtype, kind):
    make = {**POSITIVE, **HARD}[kind]
    k, n = (96, 130) if ta.INTERPRET else (1024, 512)
    for s in range(2 if ta.INTERPRET else 8):
        x, w = make(64, k, s).to(DEV, dtype), make(n, k, s + 100).to(DEV, dtype)
        r, y = _ratio(x, w)
        assert r <= 1
        row, col = divmod(int(y.float().abs().argmax()), n)
        assert _ratio(x, w, fault=ta.AccFault(row, col, 31, 1.0))[0] > 1  # a sign flip


@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_rows_and_zero_weights(dtype):
    x, w = _rand(40, 64).to(DEV, dtype), _rand(48, 64, 1).to(DEV, dtype)
    b = _rand(1, 48, 2)[0].to(DEV, dtype)
    x[3] = 0
    assert _ratio(x, w, b)[0] <= 1 and _ratio(x, w)[0] <= 1
    assert _ratio(torch.zeros_like(x), w)[0] == 0
    assert _ratio(torch.zeros_like(x), w, b)[0] <= 1
    assert _ratio(x, torch.zeros_like(w), b)[0] <= 1
    col = int(b.abs().argmax())
    # a wrong value in the zero row: bit 30 turns the accumulator's 0 into 2 before the bias is added
    assert _ratio(x, w, b, fault=ta.AccFault(3, col, 30, 1.0))[0] > 1


# Not covered here, because the formula fails: fp16 values below about 3e-6, where fp16 has only a few steps
# left. Clean ratios go over 1 there, so the monitor uses the standard limit for such weights (see below).
@pytest.mark.parametrize("dtype,size", [(torch.bfloat16, 1e30), (torch.bfloat16, 1e22), (torch.bfloat16, 1e-22),
                                        (torch.bfloat16, 1e-30), (torch.float16, 6e4), (torch.float16, 1e-2)])
@pytest.mark.parametrize("where", ["x", "w"])
def test_squares_of_large_and_tiny_values_do_not_hide_a_fault(dtype, size, where):
    if ta.INTERPRET and size < 1e-20:
        pytest.skip("the interpreter's bf16 emulation is not used for values this small")
    a = (_rand(40, 64, fn=torch.rand) * size).to(DEV, dtype)
    d = _rand(48, 64, 1).to(DEV, dtype)
    x, w = (a, d) if where == "x" else (d[:40], a.new_tensor(size) * _rand(48, 64, 3, torch.rand).to(DEV, dtype))
    clean, _ = _ratio(x, w)
    assert clean <= 1
    # the limit is the same as for values of normal size, so overflow did not open it
    normal, _ = _ratio((x.double() / size).to(dtype) if where == "x" else x, w if where == "x" else (w.double() / size).to(dtype))
    assert clean == pytest.approx(normal, abs=0.2)
    out = ta.abft_linear(x, w, None, ta.column_sums(w)[0], ta.tight_norms(w), tight=ta.tight_coefficients(dtype, 64), config=SMALL)
    row, col = 7, int((x[7].float() @ w.float().t()).abs().argmax())
    assert torch.isfinite(out[3]).all() and (out[3].sum(1) > 0).all()
    assert _ratio(x, w, fault=ta.AccFault(row, col, 31, 1.0))[0] > 1


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nan_and_inf_always_alarm(dtype, bad):
    x, w = _rand(40, 64).to(DEV, dtype), _rand(48, 64, 1).to(DEV, dtype)
    x[5, 6] = bad
    assert _ratio(x, w)[0] == float("inf")
    x[5, 6] = 1
    assert _ratio(x, w)[0] <= 1


def test_coefficients_and_scope():
    assert ta.tight_coefficients(torch.bfloat16, 2048) == pytest.approx((1.5 * 1.42e-5, 3 * 1.01e-5))
    assert ta.tight_coefficients(torch.float16, 4096) is not None
    assert ta.tight_coefficients(torch.float16, 4097) is None
    assert ta.tight_coefficients(torch.float32, 64) is None


# ------------------------------------------------------------------ monitor

def _net(dtype=torch.bfloat16, seed=0, k=64):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(k, 48), torch.nn.ReLU(), torch.nn.Linear(48, 32)).to(DEV, dtype)


def _x(dtype=torch.bfloat16, seed=0, k=64, m=40):
    return _rand(m, k, seed).to(DEV, dtype)


def _monitor(m, limit="tight", **kw):
    log = EventLog()
    return log, ABFTMonitor(m, log, fused=True, limit=limit, tf32=False, deferred=True, **kw)


def test_the_option_is_off_by_default_and_checked():
    assert ABFTMonitor(_net(), EventLog(), fused=True).limit == "standard"
    with pytest.raises(ValueError):
        ABFTMonitor(_net(), EventLog(), limit="tight")
    with pytest.raises(ValueError):
        ABFTMonitor(_net(), EventLog(), fused=True, limit="narrow")


def test_only_forward_checks_in_scope_use_it_and_the_report_says_so():
    log, mon = _monitor(_net(), check_backward=True, check_store=True)
    want = {k: ("standard" if "#" in k else "tight") for k in mon._slots}
    assert {k: v["limit"] for k, v in mon.limits().items()} == want and len(want) == 8
    assert mon.limits()["0"] == {"limit": "tight", "calibrated": False, "threshold": 1.0}
    assert mon.limits()["0#bwd_x"]["threshold"] == 64.0
    lines = mon.limit_report().splitlines()
    assert len(lines) == 9 and lines[1].split() == ["0", "tight", "no", "1"]
    for net in (_net(torch.float32), _net(k=4097)):
        first = _monitor(net)[1].limits()["0"]["limit"]
        assert first == "standard"
    assert _monitor(_net(k=4097))[1].limits()["2"]["limit"] == "tight"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("calibrate", [False, True])
@pytest.mark.parametrize("store", [False, True])
def test_monitor_is_clean_and_names_the_faulty_layer(dtype, calibrate, store):
    m = _net(dtype)
    log, mon = _monitor(m, check_store=store)
    with torch.no_grad():
        if calibrate:
            mon.start_calibration()
            for s in range(3):
                m(_x(dtype, s))
            assert mon.finish_calibration()["0"] == 1.0  # calibration only ever makes it wider
        for s in range(3, 8):
            m(_x(dtype, s))
        mon.flush()
        assert log.events == []
        f = Fault("accumulator", "2", flat_index=33, bit=30, kfrac=1.0)
        with FaultInjector(m, f):
            m(_x(dtype, 9))
    mon.flush()
    # in fp16 the wrong value is too large to store, so the store check reports the layer as well
    assert {e.module_name for e in log.events} == {"2"} and "(tight limit)" in log.events[0].detail


@pytest.mark.parametrize("dtype", DTYPES)
def test_calibration_widens_the_limit_for_constant_rows(dtype, monkeypatch):
    k, n = (64, 48) if ta.INTERPRET else (4096, 1024)
    m = torch.nn.Sequential(torch.nn.Linear(k, n, bias=False)).to(DEV, dtype)
    m[0].weight.data.copy_(HARD["constant rows"](n, k, 1))
    log, mon = _monitor(m)
    xs = [HARD["constant rows"](64, k, s).to(DEV, dtype) for s in range(10, 18)]
    with torch.no_grad():
        mon.start_calibration()
        for x in xs[:4]:
            m(x)
        worst = mon.flush() or mon._max_ratio["0"]
        tau = mon.finish_calibration()["0"]
        assert tau == max(1.0, 1.5 * worst)
        assert ta.INTERPRET or tau > 1
        for x in xs[4:]:
            m(x)
    mon.flush()
    assert log.events == []


def test_refresh_follows_a_weight_update_in_place():
    m = _net()
    log, mon = _monitor(m)
    vec = mon.state["0"]["cabs"]
    with torch.no_grad():
        m[0].weight.mul_(1.5).add_(0.25)
        m(_x())
        mon.flush()
        assert log.detectors() == {"abft"}  # stale checksums
        log.clear()
        mon.refresh(m)
        assert mon.state["0"]["cabs"] is vec and torch.equal(vec, ta.tight_norms(m[0].weight))
        m(_x())
    mon.flush()
    assert log.events == []


def test_norms_from_fp32_sums_match_float64_for_weights_of_any_size():
    """Columns of very large, very small, zero and normal weights in one matrix."""
    w = _rand(300, 64, 3).double()
    w[:, :20] *= torch.logspace(-37, 37, 20, dtype=torch.float64)
    w[:, 30], w[:150, 31] = 0, w[:150, 31] * 1e-30
    w = w.to(torch.bfloat16)
    want = (w.double().square().sum(0) + 0.1 * w.double().sum(0) ** 2).sqrt()
    got = ta.tight_norms(w.to(DEV)).double().cpu()
    assert ((got - want).abs() <= 1e-3 * want).all(), (got / want)
    assert ta.tight_sums(w.to(DEV), ta.column_sums(w.to(DEV))[0])[1] or ta.INTERPRET
    plain = _rand(300, 64, 3).to(DEV, torch.bfloat16)
    assert not ta.tight_sums(plain, ta.column_sums(plain)[0])[1]
    exact = (plain.double().square().sum(0) + 0.1 * plain.double().sum(0) ** 2).sqrt()
    assert ((ta.tight_norms(plain).double() - exact).abs() <= 1e-6 * exact).all()


def test_refresh_follows_weights_whose_squares_overflow():
    m = _net()
    log, mon = _monitor(m)
    with torch.no_grad():
        for size in (1e25, 1e-25, 1.0):
            m[2].weight.copy_(_rand(32, 48, 4) * size)
            mon.refresh(m)
            assert torch.equal(mon.state["2"]["cabs"], ta.tight_norms(m[2].weight))
            assert torch.isfinite(mon.state["2"]["cabs"]).all() and (mon.state["2"]["cabs"] > 0).all()
            m(_x())
            mon.flush()
            assert log.events == [] and mon.limits()["2"]["limit"] == "tight"


@pytest.mark.parametrize("size", [1e-7, 3e-7, 1e-6, 3e-6])
def test_tiny_fp16_weights_keep_the_standard_limit(size):
    m = _net(torch.float16)
    with torch.no_grad():
        m[0].weight.copy_(_rand(48, 64, 5, torch.rand) * size)
    log, mon = _monitor(m)
    assert mon.limits()["0"] == {"limit": "standard", "calibrated": False, "threshold": 64.0}
    assert mon.limits()["2"]["limit"] == "tight"
    with torch.no_grad():
        for s in range(20):
            m(_x(torch.float16, s))
        mon.flush()
        assert log.events == []
        mon.start_calibration()
        for s in range(3):
            m(_x(torch.float16, s))
        mon.finish_calibration()
        for s in range(3, 20):
            m(_x(torch.float16, s))
    mon.flush()
    assert log.events == []


def test_refresh_changes_the_limit_when_fp16_weights_become_tiny_or_normal():
    m = _net(torch.float16)
    log, mon = _monitor(m)
    x, normal = _x(torch.float16), m[0].weight.detach().clone()
    vec = mon.state["0"]["cabs"]
    with torch.no_grad():
        mon.start_calibration()
        m(x)
        mon.finish_calibration()
        m(x)
        for w, limit in ((normal * 1e-5, "standard"), (normal, "tight")):
            m[0].weight.copy_(w)
            with pytest.warns(UserWarning, match="0 changed so much.*" + limit):
                mon.refresh(m)
            assert mon.limits()["0"]["limit"] == limit and not mon.limits()["0"]["calibrated"]
            assert mon.state["0"]["cabs"] is vec  # a captured graph still points to it
            m(x)
            mon.flush()
            assert log.events == []
        f = Fault("accumulator", "0", flat_index=33, bit=30, kfrac=1.0)
        with FaultInjector(m, f):
            m(x)
    mon.flush()
    assert {e.module_name for e in log.events} >= {"0"}


def test_backward_checks_run_next_to_a_tight_forward_check():
    m = _net()
    log, mon = _monitor(m, check_backward=True)
    mon.start_calibration()
    for s in range(3):
        m(_x(seed=s).requires_grad_()).float().square().sum().backward()
    mon.finish_calibration()
    for s in range(3, 6):
        m(_x(seed=s).requires_grad_()).float().square().sum().backward()
    mon.flush()
    assert log.events == []
    f = Fault("grad_weight", "0", flat_index=37, bit=30, kfrac=1.0)
    with FaultInjector(m, f):
        m(_x(seed=7).requires_grad_()).float().square().sum().backward()
    mon.flush()
    assert [(e.detector, e.module_name) for e in log.events] == [("abft_bwd", "0")]


@gpu_only
def test_a_captured_graph_follows_refresh():
    m = torch.nn.Sequential(torch.nn.Linear(256, 256)).to(DEV, torch.bfloat16)
    x = _x(k=256, m=256)
    log, mon = _monitor(m)
    with torch.no_grad():
        m(x)
        mon.flush()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m(x)
        mon.flush()

        def events():
            log.clear()
            g.replay()
            mon.flush()
            return len(log.events)

        assert events() == 0
        m[0].weight[3, 5] += 100
        assert events() == 1
        m[0].weight[3, 5] -= 100
        m[0].weight.mul_(1.1).add_(0.1)
        mon.refresh(m)
        assert events() == 0
        m[0].weight[3, 5] += 100
        assert events() == 1


@gpu_only
def test_two_streams_at_once():
    pairs = [(_x(k=k, m=1024), _rand(n, k, 1).to(DEV, torch.bfloat16)) for k, n in ((1024, 2048), (2048, 1024))]
    args = [(x, w, ta.column_sums(w)[0], ta.tight_norms(w), ta.tight_coefficients(x.dtype, x.shape[1])) for x, w in pairs]
    res = [torch.zeros(1, device=DEV) for _ in args]
    for (x, w, c, v, t), r in zip(args, res):
        ta.abft_linear(x, w, None, c, v, res=r, tight=t)  # tunes the kernel

    def run(stream, a, r):
        x, w, c, v, t = a
        with torch.cuda.stream(stream):
            for _ in range(200):
                ta.abft_linear(x, w, None, c, v, res=r, tight=t)

    torch.cuda.synchronize()
    threads = [threading.Thread(target=run, args=(torch.cuda.Stream(), a, r)) for a, r in zip(args, res)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    assert all(0 < r.item() <= 1 for r in res)


@gpu_only
def test_an_untested_gpu_gives_a_warning(monkeypatch):
    monkeypatch.setattr(ta, "TIGHT_GPUS", ("Some other GPU",))
    with pytest.warns(UserWarning, match="only tested on Some other GPU"):
        _monitor(_net())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _monitor(_net(), limit="standard")
        monkeypatch.setattr(ta, "TIGHT_GPUS", (torch.cuda.get_device_name(DEV),))
        _monitor(_net())


# ------------------------------------------------- faults present during calibration

def _persistent(monkeypatch, kind, shape):
    """Every matmul of this shape [K, N] goes wrong in the same way."""
    real = ta.abft_linear

    def broken(x, w, b=None, *a, **kw):
        if (w.shape[1], w.shape[0]) != shape:
            return real(x, w, b, *a, **kw)
        if kind == "stuck column":  # output 5 no longer depends on x
            w = w.clone()
            w[5] = 0
            b = torch.zeros(w.shape[0], device=w.device, dtype=w.dtype) if b is None else b.clone()
            b[5] = 1.5
            return real(x, w, b, *a, **kw)
        y = real(x, w, b, check=False, config=SMALL)[0]
        row, col = divmod(int(y.float().abs().argmax()), w.shape[0])
        kw["fault"] = ta.AccFault(row, col, {"sign": 31, "high mantissa": 22}[kind], 1.0)
        return real(x, w, b, *a, **kw)

    monkeypatch.setattr(ta, "abft_linear", broken)


FAULTS = ["sign", "high mantissa", "stuck column"]


@pytest.mark.parametrize("limit,dtype", [("standard", torch.bfloat16), ("tight", torch.bfloat16), ("tight", torch.float16),
                                         ("standard", torch.float32)])
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("kind", FAULTS)
def test_a_fault_present_during_calibration_is_reported(monkeypatch, kind, limit, dtype, store):
    m = _net(dtype)
    log, mon = _monitor(m, limit, check_store=store)
    _persistent(monkeypatch, kind, (48, 32))
    mon.start_calibration()
    with torch.no_grad():
        for s in range(3):
            m(_x(dtype, s))
    with pytest.raises(CalibrationError, match="2: output"):
        mon.finish_calibration()
    assert mon.layer_tau == {}  # no wide limit was kept
    assert {e.module_name for e in log.events} == {"2"}
    log.clear()
    with torch.no_grad():  # the tight limit still works without calibration
        m(_x(dtype, 5))
    mon.flush()
    assert limit == "standard" or {e.module_name for e in log.events} == {"2"}


@pytest.mark.parametrize("which,shape", [("#bwd_x", (48, 64)), ("#bwd_w", (40, 64))])
@pytest.mark.parametrize("kind", FAULTS)
def test_a_backward_fault_present_during_calibration_is_reported(monkeypatch, kind, which, shape):
    m = _net()
    log, mon = _monitor(m, "standard", check_backward=True)
    _persistent(monkeypatch, kind, shape)
    mon.start_calibration()
    for s in range(2):
        m(_x(seed=s).requires_grad_()).float().square().sum().backward()
    with pytest.raises(CalibrationError, match="0" + which):
        mon.finish_calibration()
    assert {e.detector for e in log.events} == {"abft_bwd"}


@pytest.mark.parametrize("kind", FAULTS)
def test_the_unfused_calibration_is_checked_too(kind):
    m = _net()

    def broken(mod, inp, out):
        out = out.clone()
        i = int(out.float().abs().argmax())
        if kind == "stuck column":
            out[:, 5] = 1.5
        else:
            out.view(-1)[i] *= -1 if kind == "sign" else 1.4
        return out

    m[2].register_forward_hook(broken)
    log = EventLog()
    mon = ABFTMonitor(m, log)
    mon.start_calibration()
    with torch.no_grad():
        m(_x())
    with pytest.raises(CalibrationError, match="2: output"):
        mon.finish_calibration()
    assert mon.layer_tau == {} and {e.module_name for e in log.events} == {"2"}


def test_a_wrong_stored_checksum_is_reported():
    m = _net()
    log, mon = _monitor(m)
    mon.state["0"]["c"][7] += 3
    mon.start_calibration()
    with torch.no_grad():
        m(_x())
    with pytest.raises(CalibrationError, match="0: the stored checksum of input 7"):
        mon.finish_calibration()


@gpu_only
@pytest.mark.parametrize("limit", ["standard", "tight"])
def test_calibration_from_a_graph_replay_sets_limits_with_a_warning(limit):
    m = torch.nn.Sequential(torch.nn.Linear(256, 256)).to(DEV, torch.bfloat16)
    x, log = _x(k=256, m=256), EventLog()
    mon = ABFTMonitor(m, log, fused=True, limit=limit, tf32=False)
    with torch.no_grad():
        m(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m(x)
        mon.start_calibration()
        g.replay()
        with pytest.warns(UserWarning, match="did not verify 0. .*CUDA graph replay"):
            limits = mon.finish_calibration()
        assert set(limits) == {"0"} and mon.limits()["0"]["calibrated"]
        g.replay()
        mon.flush()
        assert log.events == []
        mon.start_calibration()  # without the graph the layer is verified, and there is no warning
        m(x)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert mon.finish_calibration() == limits


def test_a_layer_is_checked_again_only_when_its_ratio_rises_clearly(monkeypatch):
    log, mon = _monitor(_net())
    seen = []
    monkeypatch.setattr("sdcwatch.detectors._reference_error", lambda *a: seen.append(1))
    x = w = y = torch.zeros(2, 2)
    mon.start_calibration()
    for ratio, checks in ((0.10, 1), (0.05, 1), (0.12, 1), (0.13, 2), (0.15, 2), (0.17, 3), (float("inf"), 4)):
        mon._check_calibration("0", ratio, x, w, None, y)
        assert len(seen) == checks, ratio


def test_a_nan_input_does_not_stop_the_calibration():
    m = _net()
    log, mon = _monitor(m)
    x = _x()
    x[2, 3] = float("nan")
    mon.start_calibration()
    with torch.no_grad():
        m(x)
        mon.flush()
        m(_x(seed=1))
    assert set(mon.finish_calibration()) == {"0", "2"}


@gpu_only
def test_unfused_calibration_under_autocast_is_not_a_false_error():
    m = _net(torch.float32, k=512)
    mon = ABFTMonitor(m, EventLog())
    mon.start_calibration()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for s in range(4):
            m(_x(torch.float32, s, k=512))
    assert set(mon.finish_calibration()) == {"0", "2"}


# ------------------------------------------------- the option off gives 0.3.5

SCRIPT = """
import hashlib, sys, torch
from sdcwatch import ABFTMonitor, EventLog, Fault, FaultInjector, triton_abft as ta
print(ta.__file__, file=sys.stderr)
ta._pick_config = lambda *a, **k: ta.KernelConfig(64, 64, 32, 8, 4, 3)  # tuning may pick another one each time
dev, h = torch.device("cuda"), hashlib.sha256()
def add(t):
    h.update(t.detach().float().cpu().numpy().tobytes())
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    for store in (False, True):
        torch.manual_seed(1)
        m = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 300, bias=False)).to(dev, dtype)
        log = EventLog()
        mon = ABFTMonitor(m, log, fused=True, check_store=store, check_backward=True)
        def step(s):
            x = torch.randn(200, 512, generator=torch.Generator().manual_seed(s)).to(dev, dtype).requires_grad_()
            m.zero_grad()
            y = m(x)
            y.float().square().mean().backward()
            for t in (y, x.grad, *[p.grad for p in m.parameters()]):
                add(t)
        mon.start_calibration()
        for s in range(3):
            step(s)
        print(dtype, store, sorted((k, v.hex()) for k, v in mon.finish_calibration().items()))
        for s in range(3, 6):
            step(s)
            print([v.hex() for v in mon._res.tolist()])
            mon.flush()
        for kind, bit in (("accumulator", 29), ("accumulator", 20), ("grad_input", 28), ("grad_weight", 28)):
            with FaultInjector(m, Fault(kind, "0", 1234, bit, 0.5)):
                step(7)
            mon.flush()
        with torch.no_grad():
            m[0].weight.mul_(1.01)
        mon.refresh(m)
        step(8)
        mon.flush()
        print([(e.detector, e.module_name, e.detail) for e in log.events])
print(h.hexdigest())
"""


@gpu_only
def test_with_the_option_off_results_are_bit_identical_to_0_3_5(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = subprocess.run(["git", "-C", root, "archive", "v0.3.5", "sdcwatch"], capture_output=True)
    if old.returncode:
        pytest.skip("needs a git clone with the tag v0.3.5")
    before, empty = tmp_path / "old", tmp_path / "empty"  # python -c imports from its own folder first
    before.mkdir()
    empty.mkdir()
    subprocess.run(["tar", "-x", "-C", str(before)], input=old.stdout, check=True)
    out = {}
    for where in (str(before), root):
        env = dict(os.environ, PYTHONPATH=where)
        r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, cwd=str(empty))
        assert r.returncode == 0, r.stderr[-2000:]
        assert os.path.join(where, "sdcwatch", "triton_abft.py") in r.stderr  # it ran the version we meant
        out[where] = r.stdout
    a, b = out.values()
    assert a.count("checksum mismatch") >= 12 and len(a) > 5000
    assert a == b
