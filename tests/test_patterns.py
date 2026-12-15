"""Input patterns for the health check, and their per-pattern checksum limits.

Torch backend tests run on CPU in a few seconds. The Triton tests run on a GPU,
or on CPU with TRITON_INTERPRET=1.
"""
import json

import pytest
import torch

from sdcwatch import triton_abft as ta
from sdcwatch.cli import main
from sdcwatch.healthcheck import (DTYPES, MAX_THRESHOLD, PATTERNS, DeviceResult, _cross_device_vote,
                                  format_report, make_cases, pattern_inputs, run_check)

HAVE_TRITON_DEVICE = ta.HAVE_TRITON and (ta.INTERPRET or torch.cuda.is_available())


def _patterns_0_1_1(size, dtype):
    """The input generator of sdcwatch 0.1.1, copied unchanged."""
    out = []
    for p in range(4):
        g = torch.Generator().manual_seed(1234 + p)
        scale = 16.0 if p == 3 else 1.0
        x = (torch.randn(size, size, generator=g) * scale).to(dtype)
        w = (torch.randn(size, size, generator=g) / size ** 0.5).to(dtype)
        out.append((x, w))
    return out


def test_default_inputs_are_unchanged():
    """The default pattern must give the same bits as 0.1.1, so results stay comparable.

    Compared with a copy of the 0.1.1 code, not with stored hashes: CPU torch.randn
    gives different values on x86 and on arm. All GPUs of one check share a host,
    so the check itself is not affected.
    """
    for name, dt in DTYPES.items():
        iv = torch.int32 if dt == torch.float32 else torch.int16
        for size in (64, 257):
            new, old = pattern_inputs("random", size, name), _patterns_0_1_1(size, dt)
            assert len(new) == len(old) == 4
            for (x, w), (x0, w0) in zip(new, old):
                assert torch.equal(x.view(iv), x0.view(iv)) and torch.equal(w.view(iv), w0.view(iv)), name


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_patterns_have_the_promised_values(dtype):
    size, dt = 64, DTYPES[dtype]
    tiny = torch.finfo(dt).tiny
    for name in PATTERNS:
        pairs = pattern_inputs(name, size, dtype)
        assert len(pairs) == (4 if name == "random" else 1)
        for x, w in pairs:
            assert x.dtype == dt and w.dtype == dt and x.shape == w.shape == (size, size)
            assert torch.isfinite(x).all() and torch.isfinite(w).all()
            y = x.double() @ w.double().t()
            assert y.abs().max() < torch.finfo(dt).max / 4, name  # no overflow in the output dtype
    x, w = pattern_inputs("ones", size, dtype)[0]
    assert (x == 1).all() and (w == 1).all()
    x, w = pattern_inputs("alternating", size, dtype)[0]
    i = torch.arange(size)
    assert (torch.sign(x.float()) == 1 - 2 * ((i[:, None] + i[None, :]) % 2)).all()
    assert (torch.sign(w.float()) == (1 - 2 * (i % 2))[:, None]).all()
    rx = pattern_inputs("random", size, dtype)[0][0].float().abs().median()
    assert pattern_inputs("large", size, dtype)[0][0].float().abs().median() > 16 * rx
    assert pattern_inputs("small", size, dtype)[0][0].float().abs().median() < rx / 16
    x, w = pattern_inputs("denormal", size, dtype)[0]
    for t in (x, w):
        sub = ((t.float().abs() < tiny) & (t != 0)).float().mean().item()
        assert 0.3 < sub < 0.6, (dtype, sub)  # about half the entries are subnormal


def test_unknown_pattern_is_rejected(capsys):
    with pytest.raises(ValueError):
        pattern_inputs("stripes", 8, "fp32")
    with pytest.raises(SystemExit) as e:
        main(["check", "--patterns", "ones,stripes", "--device", "cpu"])
    assert e.value.code == 2 and "stripes" in capsys.readouterr().err


def test_cases_are_grouped_by_dtype_and_pattern():
    cases = make_cases(16, ["bf16"], ["random", "ones"])
    assert [c.label for c in cases] == ["bf16/random#0", "bf16/random#1", "bf16/random#2", "bf16/random#3",
                                        "bf16/ones#0"]
    assert {c.group for c in cases} == {"bf16/random", "bf16/ones"}


def _check_every_pattern(backend, dtype, size):
    clean = run_check(seconds=0.1, size=size, dtype=dtype, backend=backend, device_type="cpu",
                      patterns=list(PATTERNS))
    assert clean.ok, format_report(clean)
    assert set(clean.limits) == {f"{dtype}/{p}" for p in PATTERNS}
    d = clean.devices[0]
    for g, lim in clean.limits.items():
        assert 0 < lim <= MAX_THRESHOLD
        assert d.by_pattern[g]["max_ratio"] <= lim and d.by_pattern[g]["checksum_failures"] == 0
    hit = run_check(seconds=0.1, size=size, dtype=dtype, backend=backend, device_type="cpu",
                    patterns=list(PATTERNS), inject_on=0)
    d = hit.devices[0]
    for g, lim in hit.limits.items():
        s = d.by_pattern[g]
        assert s["checksum_failures"] == 1, (g, s, lim, format_report(hit))
    assert d.repeat_mismatches == len(PATTERNS)  # one injected run per pattern
    assert d.checksum_failures == len(PATTERNS)
    return clean, hit


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_every_pattern_is_clean_and_catches_the_flip_torch_backend(dtype):
    _check_every_pattern("torch", dtype, 64)


@pytest.mark.skipif(not HAVE_TRITON_DEVICE, reason="needs Triton on CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_every_pattern_is_clean_and_catches_the_flip_triton_backend(dtype):
    clean, hit = _check_every_pattern("triton", dtype, 128)
    assert clean.backend == "triton"
    # the accumulator check is far below its limit on clean runs, and far above it on the flip
    for g, lim in hit.limits.items():
        assert hit.devices[0].by_pattern[g]["max_ratio"] > 10 * lim, g


def test_a_noisy_pattern_does_not_loosen_the_limit_of_another(monkeypatch):
    from sdcwatch.backends import TorchBackend

    class NoisyOnes(TorchBackend):  # pretend the ones pattern has a large clean noise
        def checked_matmul(self, x, w, state, fault=None):
            y, r = super().checked_matmul(x, w, state, fault)
            return y, (r + 1.0 if bool((x == 1).all()) else r)

    alone = run_check(seconds=0.1, size=64, dtype="fp32", backend="torch", device_type="cpu")
    monkeypatch.setattr("sdcwatch.healthcheck.get_backend", lambda *a, **k: NoisyOnes("cpu"))
    rep = run_check(seconds=0.1, size=64, dtype="fp32", backend="torch", device_type="cpu",
                    patterns=["random", "ones"])
    assert rep.ok
    assert rep.limits["fp32/ones"] == MAX_THRESHOLD
    assert rep.limits["fp32/random"] == alone.limits["fp32/random"] == alone.threshold < 1
    assert rep.threshold == MAX_THRESHOLD  # the report keeps the loosest limit as "threshold"


def test_selftest_with_all_patterns(capsys):
    args = ["selftest", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64",
            "--patterns", "all"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert f"in all {len(PATTERNS)} patterns" in out and "Clean noise" in out
    assert main(args + ["--threshold", "1e30"]) == 1
    assert "checksum missed the flipped bit in fp32/random, fp32/ones" in capsys.readouterr().out


def test_vote_sets_an_explicit_flag_and_names_the_case():
    rs = [DeviceResult(i, "H100") for i in range(3)]
    for r, dg in zip(rs, (["a", "b"], ["a", "b"], ["a", "X"])):
        r.digests = dg
    _cross_device_vote(rs, ["bf16/random#0", "bf16/ones#0"])
    assert [r.vote_flagged for r in rs] == [False, False, True]
    assert rs[2].reasons == ["pattern bf16/ones#0: output differs from the other 2 GPUs of this model"]


def test_dtype_all_checks_every_dtype_in_one_run():
    rep = run_check(seconds=0.1, size=64, dtype="all", backend="torch", device_type="cpu")
    assert rep.ok, format_report(rep)
    assert rep.dtype == "bf16,fp16,fp32"
    assert list(rep.limits) == ["bf16/random", "fp16/random", "fp32/random"]
    assert len(rep.devices[0].digests) == len(rep.cases) == 12 and rep.cases[4] == "fp16/random#0"
    hit = run_check(seconds=0.1, size=64, dtype="all", backend="torch", device_type="cpu", inject_on=0)
    assert all(s["checksum_failures"] == 1 for s in hit.devices[0].by_pattern.values()), format_report(hit)
    with pytest.raises(ValueError):
        run_check(seconds=0.1, size=64, dtype="fp8", backend="torch", device_type="cpu")
    assert run_check(seconds=0.1, size=64, dtype="fp32,bf16", backend="torch", device_type="cpu").dtype == "fp32,bf16"


def test_cli_selftest_every_dtype_and_pattern(tmp_path, capsys):
    out = tmp_path / "rep.json"
    assert main(["selftest", "--backend", "torch", "--device", "cpu", "--seconds", "0.3", "--size", "64",
                 "--dtype", "all", "--patterns", "all", "--json", str(out)]) == 0
    assert f"in all {3 * len(PATTERNS)} patterns" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert data["dtype"] == "bf16,fp16,fp32" and len(data["limits"]) == 3 * len(PATTERNS)


@pytest.mark.skipif(not HAVE_TRITON_DEVICE, reason="needs Triton on CUDA or TRITON_INTERPRET=1")
def test_dtype_all_triton_backend():
    rep = run_check(seconds=0.1, size=64, dtype="all", backend="triton", device_type="cpu",
                    patterns=["random", "denormal"], inject_on=0)
    d = rep.devices[0]
    assert set(d.by_pattern) == {f"{t}/{p}" for t in DTYPES for p in ("random", "denormal")}
    assert all(s["checksum_failures"] == 1 for s in d.by_pattern.values()), format_report(rep)
    assert d.repeat_mismatches == 6 and d.status == "fail"
