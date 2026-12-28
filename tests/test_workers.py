"""Each GPU can run in its own worker process instead of a thread.

The workers make their own inputs and send back a DeviceResult. These tests run
the process path on CPU and check that it reaches the same verdict as threads.
The Triton test also runs on a GPU or with TRITON_INTERPRET=1.
"""
import os
import re
import subprocess
import sys

import pytest
import torch

from sdcwatch import triton_abft as ta
from sdcwatch.healthcheck import PATTERNS, format_report, run_check


def _verdict(rep):
    d = rep.devices[0]
    return (rep.ok, rep.limits, d.name, d.digests, d.checksum_failures, d.repeat_mismatches, d.max_ratio,
            {g: (s["checksum_failures"], s["max_ratio"]) for g, s in d.by_pattern.items()},
            [re.sub(r" of \d+ ", " of N ", r) for r in d.reasons], d.error)


@pytest.mark.parametrize("inject", [None, 0])
def test_process_workers_give_the_same_verdict_as_threads(inject):
    kw = dict(seconds=0.3, size=48, dtype="all", backend="torch", device_type="cpu", patterns=list(PATTERNS),
              inject_on=inject)
    threads = run_check(workers="thread", **kw)
    procs = run_check(workers="process", **kw)
    assert _verdict(procs) == _verdict(threads), format_report(procs)
    assert procs.ok == (inject is None)
    d = procs.devices[0]
    assert d.iterations >= 2 * len(procs.cases) and d.tflops > 0
    assert sum(s["runs"] for s in d.by_pattern.values()) == d.iterations
    if inject is not None:
        assert all(s["checksum_failures"] for s in d.by_pattern.values())


def test_process_workers_work_from_a_script_on_stdin_without_a_main_guard():
    # multiprocessing would run the caller's main script again in each worker,
    # which fails for `python -` and for scripts without a __main__ guard
    script = ("from sdcwatch.healthcheck import run_check\n"
              "rep = run_check(seconds=0.1, size=32, dtype='fp32', backend='torch', device_type='cpu', "
              "workers='process')\n"
              "print('OK', rep.ok, rep.devices[0].iterations > 0, rep.devices[0].error)\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-"], input=script, capture_output=True, text=True, env=env,
                         timeout=300)
    assert out.stdout.strip().endswith("OK True True None"), out.stdout + out.stderr


def test_auto_uses_threads_on_cpu_and_rejects_unknown_modes():
    rep = run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu", workers="auto")
    assert rep.ok
    with pytest.raises(ValueError):
        run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu", workers="fork")


def test_worker_setup_error_is_reported(monkeypatch):
    # a limit the worker cannot use stands in for any failure before the timed loop
    from sdcwatch import healthcheck as hc
    real = hc._run_in_processes

    def bad_size(be, devs, results, seconds, size, *rest):
        return real(be, devs, results, seconds, -1, *rest)

    monkeypatch.setattr(hc, "_run_in_processes", bad_size)
    rep = run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu", workers="process")
    d = rep.devices[0]
    assert not rep.ok and d.error and d.iterations == 0
    assert any(r.startswith("error: ") for r in d.reasons)


@pytest.mark.skipif(not (ta.HAVE_TRITON and (ta.INTERPRET or torch.cuda.is_available())),
                    reason="needs Triton on CUDA or TRITON_INTERPRET=1")
def test_triton_process_workers_catch_the_flip():
    dev = "cpu" if ta.INTERPRET else "cuda"
    kw = dict(seconds=0.2, size=64, dtype="bf16", backend="triton", device_type=dev, devices=[0])
    rep = run_check(workers="process", inject_on=0, **kw)
    d = rep.devices[0]
    assert not d.error, d.error
    assert d.checksum_failures >= 1 and d.repeat_mismatches >= 1
    clean = run_check(workers="process", **kw)
    assert clean.ok, format_report(clean)
    assert clean.devices[0].digests == run_check(workers="thread", **kw).devices[0].digests


def test_a_worker_stops_when_its_parent_is_gone():
    # A killed parent closes the worker's stdin. The worker must stop at once,
    # not keep the device busy until its deadline (here 10 minutes away).
    import pickle
    import time
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
           "from sdcwatch.healthcheck import _worker_main; _worker_main()", root]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        pickle.dump(("torch", "cpu", 0, 32, ["fp32"], ["random"], {"fp32/random": 1.0}, {}, 4), p.stdin)
        p.stdin.flush()
        while (msg := pickle.load(p.stdout)) != "ready":
            assert msg == ("alive", 0, 0)
        pickle.dump(time.time() + 600, p.stdin)
        p.stdin.flush()
        time.sleep(1)
        assert p.poll() is None  # running
        p.stdin.close()  # what the kernel does when the parent dies
        assert p.wait(timeout=60) == 3
        assert b"parent process stopped" in p.stderr.read()
    finally:
        if p.poll() is None:
            p.kill()
