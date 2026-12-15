"""sdcwatch burnin and run_check(limits=...). CPU, torch backend, short cycles."""
import json

import pytest

from sdcwatch import burnin as bi
from sdcwatch.cli import main
from sdcwatch.healthcheck import run_check

KW = dict(backend="torch", device_type="cpu", dtype="fp32", patterns=["random", "ones"])


def test_run_check_uses_given_limits_per_group():
    first = run_check(seconds=0.1, size=32, **KW)
    assert first.threshold_source == "calibrated"
    again = run_check(seconds=0.1, size=32, limits=first.limits, **KW)
    assert again.ok and again.limits == first.limits and again.threshold_source == "fixed"
    with pytest.raises(ValueError):
        run_check(seconds=0.1, size=32, limits={"fp32/random": 1.0}, **KW)  # no limit for fp32/ones
    with pytest.raises(ValueError):
        run_check(seconds=0.1, size=32, limits=first.limits, threshold=1.0, **KW)


def test_cycles_rotate_sizes_keep_limits_and_write_one_line_each(tmp_path):
    path = tmp_path / "burnin.jsonl"
    seen = []
    s = bi.run_burnin(hours=1e-3, cycle_seconds=0.1, sizes=(32, 48), jsonl=str(path),
                      on_cycle=lambda rec, rep: seen.append(rec), **KW)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert s.ok and not s.interrupted and s.cycles == len(lines) == len(seen) >= 3
    assert [r["size"] for r in lines[:3]] == [32, 48, 32]
    assert lines[0]["limit_source"] == "calibrated" and lines[2]["limit_source"] == "fixed"
    assert lines[2]["limits"] == lines[0]["limits"]
    d = lines[0]["devices"][0]
    assert set(d) >= {"index", "status", "runs", "tflops", "max_ratio_by_group", "reasons", "sensors"}
    assert s.devices[0]["runs"] == sum(r["devices"][0]["runs"] for r in lines)
    assert "PASSED" in bi.format_summary(s)


@pytest.mark.parametrize("keep_going", [False, True])
def test_stops_at_the_first_failing_cycle_unless_told_to_keep_going(keep_going):
    s = bi.run_burnin(hours=1e-3, cycle_seconds=0.1, sizes=(32,), inject_on=0, inject_cycle=1,
                      keep_going=keep_going, **KW)
    assert not s.ok and s.failed_cycles == [1]
    assert s.first_failure["cycle"] == 1 and 0 in s.first_failure["devices"]
    assert s.cycles == 2 if not keep_going else s.cycles > 2
    assert "FAILED" in bi.format_summary(s)


def test_ctrl_c_ends_with_a_summary(monkeypatch):
    real = bi.run_check
    calls = []

    def interrupted_third_cycle(**kw):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(**kw)

    monkeypatch.setattr(bi, "run_check", interrupted_third_cycle)
    s = bi.run_burnin(hours=1, cycle_seconds=0.1, sizes=(32,), **KW)
    assert s.interrupted and s.cycles == 2 and s.ok
    assert "Ctrl-C" in bi.format_summary(s)


def test_cli_burnin(tmp_path, capsys):
    out = tmp_path / "summary.json"
    rc = main(["burnin", "--hours", "0.0003", "--cycle-minutes", "0.002", "--sizes", "32", "--backend", "torch",
               "--device", "cpu", "--dtype", "fp32", "--patterns", "random", "--json", str(out)])
    text = capsys.readouterr().out
    assert rc == 0 and "cycle   0" in text and "PASSED" in text
    assert json.loads(out.read_text())["ok"] is True


def test_bad_arguments():
    with pytest.raises(ValueError):
        bi.run_burnin(hours=0, **KW)
    with pytest.raises(ValueError):
        bi.run_burnin(hours=1, sizes=(), **KW)


def test_sigterm_ends_with_a_summary_and_restores_the_handler(monkeypatch):
    import os
    import signal
    real = bi.run_check
    calls = []

    def terminated_during_third_cycle(**kw):
        calls.append(1)
        if len(calls) == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(**kw)

    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(bi, "run_check", terminated_during_third_cycle)
    s = bi.run_burnin(hours=1, cycle_seconds=0.1, sizes=(32,), **KW)
    assert s.interrupted and s.cycles == 2 and s.ok
    assert signal.getsignal(signal.SIGTERM) is before
