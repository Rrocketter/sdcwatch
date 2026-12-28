"""A software error is not a GPU fault, and a GPU fault must not hide behind a software error.

Fake backends raise the errors on the CPU, so these run anywhere. The last tests use
real errors and need a GPU.
"""
import json
import os
import signal
import sys
import textwrap
import threading
import time

import pytest
import torch

from sdcwatch import burnin, preflight
from sdcwatch import healthcheck as hc
from sdcwatch import triton_abft as ta
from sdcwatch.backends import DeviceInfo, TorchBackend, TritonBackend
from sdcwatch.cli import main
from sdcwatch.preflight import GPU, KILLED, MEMORY, SOFTWARE, UNKNOWN, NoAnswer, Problem, classify

COMPILE = RuntimeError("PassManager::run failed")
ILLEGAL = RuntimeError("Triton Error [CUDA]: an illegal memory access was encountered")
OOM = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 32.00 MiB.")
HALF = RuntimeError("\"addmm_impl_cpu_\" not implemented for 'Half'")  # PyTorch 2.1 on a CPU
STRANGE = RuntimeError("something nobody has seen before")
SIZE = ["--seconds", "0.1", "--size", "32", "--device", "cpu"]


# --- which kind an error is ---

@pytest.mark.parametrize("error, before, after", [
    (COMPILE, SOFTWARE, SOFTWARE),
    (TypeError("dot() got an unexpected keyword argument 'input_precision'"), SOFTWARE, SOFTWARE),
    (RuntimeError("CUDA error: no kernel image is available for execution on the device"), SOFTWARE, SOFTWARE),
    (HALF, SOFTWARE, SOFTWARE),
    (ILLEGAL, GPU, GPU),
    (RuntimeError("CUDA error: an illegal memory access was encountered"), GPU, GPU),
    (RuntimeError("CUDA error: uncorrectable ECC error encountered"), GPU, GPU),
    (RuntimeError("CUDA error: unspecified launch failure"), GPU, GPU),
    (RuntimeError("CUDA error: operation not supported on global/shared address space"), GPU, GPU),
    (RuntimeError("CUDA error: unknown error"), UNKNOWN, GPU),  # before the first run it can be the setup
    (NoAnswer("no answer"), GPU, GPU),
    (OOM, MEMORY, MEMORY),
    (RuntimeError("Triton Error [CUDA]: out of memory"), MEMORY, MEMORY),
    (RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"), MEMORY, MEMORY),
    (RuntimeError("CUDA error: CUDA-capable device(s) is/are busy or unavailable"), MEMORY, MEMORY),
    (MemoryError(), MEMORY, MEMORY),
    (STRANGE, UNKNOWN, UNKNOWN),
])
def test_classify(error, before, after):
    assert classify(error, ran=False) == before
    assert classify(error, ran=True) == after


def test_any_error_from_inside_the_triton_compiler_is_software(tmp_path):
    path = tmp_path / "triton" / "compiler" / "compiler.py"
    path.parent.mkdir(parents=True)
    path.write_text("def compile():\n    raise RuntimeError('misaligned address in a new pass')\n")
    space = {}
    exec(compile(path.read_text(), str(path), "exec"), space)
    with pytest.raises(RuntimeError) as e:
        space["compile"]()
    assert classify(e.value, ran=True) == SOFTWARE


# --- a machine with fake GPUs ---

class Fake(TorchBackend):
    """CPU devices that look like GPUs of one or more models."""

    def __init__(self, name, models):
        super().__init__("cpu")
        self.name, self.models = name, models

    def devices(self):
        return [DeviceInfo(i, m, torch.device("cpu")) for i, m in enumerate(self.models)]


@pytest.fixture
def machine(monkeypatch):
    """machine(gpus, probe=..., run=...): the errors per GPU index in the tiny run with the Triton
    kernel, and in the timed run. An error can also be a dict {dtype: error}."""
    def set_up(gpus=1, probe=None, run=None, backend="triton", models=None):
        models = models or ["A4000"] * gpus
        real_probe, real_run = preflight.probe, hc._run_device

        def fake_probe(be, dev, dtypes, n):
            found = real_probe(be, dev, dtypes, n)
            e = (probe or {}).get(dev.index)
            if be.name != backend or e is None:
                return found
            each = e if isinstance(e, dict) else {dt: e for dt in dtypes}
            return {dt: Problem(classify(each[dt], ran=False), str(each[dt])) if dt in each else found[dt]
                    for dt in dtypes}

        def fake_run(be, dev, cases, deadline, limits, inject, size, result, *rest):
            real_run(be, dev, cases, deadline, limits, inject, size, result, *rest)
            e = (run or {}).get(dev.index)
            if e is not None:
                result.digests = []
                hc._set_error(result, Problem(classify(e), str(e)))

        def get(name="auto", device_type=None):
            return Fake("torch" if name == "torch" else backend, models)

        class Torch(Fake):
            def __init__(self, device_type=None):
                super().__init__("torch", models)

        real_verdict = hc.verdict if hc.verdict.__name__ == "verdict" else hc.verdict.real

        def as_gpu(device_type, *counts):  # the last line should talk about GPUs
            return real_verdict("cuda", *counts)
        as_gpu.real = real_verdict
        monkeypatch.setattr(hc, "verdict", as_gpu)
        monkeypatch.setattr(burnin, "verdict", as_gpu)
        monkeypatch.setattr(preflight, "get_backend", get)
        monkeypatch.setattr("sdcwatch.backends.get_backend", get)
        monkeypatch.setattr(preflight, "TorchBackend", Torch)
        monkeypatch.setattr(preflight, "probe", fake_probe)
        monkeypatch.setattr(hc, "_run_device", fake_run)
    return set_up


def check(capsys, tmp_path, *extra):
    """Run `sdcwatch check` and return (exit code, stdout, stderr, status of each device)."""
    path = tmp_path / "report.json"
    code = main(["check", *SIZE, "--json", str(path), *extra])
    out, err = capsys.readouterr()
    rep = json.loads(path.read_text()) if path.exists() else None
    return code, out, err, rep and [d["status"] for d in rep["devices"]], rep


# --- the kernel does not compile ---

def test_auto_falls_back_to_torch_and_says_so_at_the_top_and_in_the_report(machine, capsys, tmp_path):
    machine(4, probe=dict.fromkeys(range(4), COMPILE))
    code, out, err, status, rep = check(capsys, tmp_path)
    assert code == 0 and status == ["pass"] * 4
    assert err.startswith("NOTE: The Triton kernel does not work") and "uses the torch backend" in err
    assert out.splitlines()[2].startswith("NOTE: The Triton kernel does not work")
    assert f"PyTorch {torch.__version__}" in out and "PassManager::run failed" in out
    assert rep["backend"] == "torch" and rep["dtype"] == "fp32" and "not a GPU fault" in rep["notice"]


def test_triton_by_name_stops_with_2_and_names_the_versions(machine, capsys, tmp_path):
    machine(2, probe=dict.fromkeys(range(2), COMPILE))
    code, out, err, status, _ = check(capsys, tmp_path, "--backend", "triton")
    assert code == 2 and status is None and out == ""
    assert f"PyTorch {torch.__version__}" in err and "software problem, not a GPU fault" in err
    if ta.HAVE_TRITON:
        import triton
        assert f"Triton {triton.__version__}" in err


def test_a_kernel_that_fails_in_one_dtype_also_falls_back(machine, capsys, tmp_path):
    machine(1, probe={0: {"fp16": COMPILE}})
    code, _, _, status, rep = check(capsys, tmp_path, "--dtype", "all")
    assert code == 0 and rep["backend"] == "torch" and rep["dtype"] == "bf16,fp16,fp32"


# --- an operation that PyTorch does not support ---

def test_an_unsupported_dtype_is_not_a_failure(machine, capsys, tmp_path):
    machine(1, probe={0: {"fp16": HALF}}, backend="torch")
    code, out, err, status, _ = check(capsys, tmp_path, "--backend", "torch", "--dtype", "fp16")
    assert code == 2 and status is None and "FAILED" not in out + err
    assert "cannot multiply fp16" in err and "not implemented for 'Half'" in err


def test_the_other_dtypes_are_still_tested(machine, capsys, tmp_path):
    machine(1, probe={0: {"fp16": HALF}}, backend="torch")
    code, out, _, status, rep = check(capsys, tmp_path, "--backend", "torch", "--dtype", "all")
    assert code == 0 and status == ["pass"]
    assert list(rep["skipped"]) == ["fp16/random"] and "Not tested: fp16/random" in out


# --- real faults ---

@pytest.mark.parametrize("text", ["CUDA error: an illegal memory access was encountered",
                                  "CUDA error: uncorrectable ECC error encountered",
                                  "CUDA error: unknown error",
                                  "Triton Error [CUDA]: unspecified launch failure"])
def test_a_cuda_error_while_the_gpu_runs_is_a_failure(machine, capsys, tmp_path, text):
    machine(1, run={0: RuntimeError(text)})
    code, out, _, status, _ = check(capsys, tmp_path)
    assert code == 1 and status == ["fail"] and "1 GPU FAILED." in out and text in out


def test_a_fault_in_the_tiny_run_is_a_failure(machine, capsys, tmp_path):
    machine(1, probe={0: ILLEGAL})
    code, out, _, status, rep = check(capsys, tmp_path)
    assert code == 1 and status == ["fail"] and rep["notice"] is None and "illegal memory access" in out


def test_an_error_that_cannot_be_sorted_is_neither_a_pass_nor_a_failure(machine, capsys, tmp_path):
    for where in ("probe", "run"):
        machine(1, **{where: {0: STRANGE}})
        code, out, _, status, rep = check(capsys, tmp_path)
        assert code == 2 and status == ["not_finished"] and rep["ok"] is False
        assert "COULD NOT FINISH" in out and "nobody has seen before" in out
        assert "passed" not in out and "FAILED" not in out and rep["notice"] is None


# --- out of memory ---

@pytest.mark.parametrize("where", ["probe", "run"])
def test_out_of_memory_could_not_run(machine, capsys, tmp_path, where):
    machine(2, **{where: {1: OOM}})
    code, out, _, status, _ = check(capsys, tmp_path)
    assert code == 2 and status == ["pass", "not_run"]
    assert "COULD NOT RUN" in out and "not a GPU fault" in out and "FAILED" not in out
    assert out.strip().splitlines()[-2].startswith("1 of 2 GPUs could not be tested. This is not a pass.")


@pytest.mark.parametrize("error", [OOM, STRANGE])
def test_an_error_does_not_hide_a_wrong_result(error):
    r = hc.DeviceResult(0, "A4000", error=str(error), error_kind=classify(error), reasons=["checksum mismatch"])
    hc._settle([r])
    assert r.status == "fail"


# --- several GPUs ---

@pytest.mark.parametrize("where", ["probe", "run"])
@pytest.mark.parametrize("error", [COMPILE, STRANGE, ILLEGAL])
def test_an_error_on_one_gpu_of_a_model_is_a_failure_of_that_gpu(machine, capsys, tmp_path, where, error):
    machine(4, **{where: {2: error}})
    code, out, _, status, rep = check(capsys, tmp_path)
    assert code == 1 and status == ["pass", "pass", "fail", "pass"], out
    assert rep["backend"] == "triton" and rep["notice"] is None  # no fallback to hide behind
    assert "1 of 4 GPUs FAILED." in out


@pytest.mark.parametrize("backend, others", [("auto", "pass"), ("triton", "not_run")])
def test_a_fault_is_reported_when_the_kernel_does_not_compile_for_the_others(machine, capsys, tmp_path, backend, others):
    machine(3, probe={0: COMPILE, 1: ILLEGAL, 2: COMPILE})
    code, out, _, status, _ = check(capsys, tmp_path, "--backend", backend)
    assert code == 1 and status == [others, "fail", others], out


def test_a_model_that_cannot_compile_the_kernel_is_software(machine, capsys, tmp_path):
    machine(models=["A4000", "A4000", "K80"], probe={2: COMPILE})
    code, _, _, status, rep = check(capsys, tmp_path)
    assert code == 0 and status == ["pass"] * 3 and rep["backend"] == "torch"


# --- a GPU that stops responding, and processes that die ---

def test_the_warm_up_does_not_wait_forever(monkeypatch):
    block = threading.Event()
    monkeypatch.setattr(preflight, "stuck", [])
    with pytest.raises(NoAnswer, match="stopped responding"):
        preflight.answer(block.wait, torch.device("cuda"), 0.1)
    assert preflight.threads_are_stuck()
    block.set()
    assert preflight.answer(lambda: 5, torch.device("cuda"), 5) == 5


class NoSensors:
    def sample(self):
        pass


def settle(results):
    hc._settle(results)
    return [r.status for r in results]


def test_a_gpu_that_stops_responding_in_a_thread_fails(monkeypatch):
    block = threading.Event()
    monkeypatch.setattr(hc, "STALL_SECONDS", 0.3)
    monkeypatch.setattr(hc, "stuck", [])

    def run(be, dev, cases, deadline, limits, inject, size, result, sync_every, beat):
        for _ in range(4):  # longer than the limit in total, but with signs of life
            time.sleep(0.15)
            beat()
        if dev.index == 1:
            block.wait()
        result.iterations = 7
    monkeypatch.setattr(hc, "_run_device", run)
    devs = [DeviceInfo(i, "A4000", torch.device("cuda", i)) for i in range(2)]
    results = [hc.DeviceResult(i, "A4000") for i in range(2)]
    hc._run_in_threads(None, list(zip(devs, results)), [], 0.0, {}, None, {}, 32, 32, NoSensors())
    block.set()
    assert results[0].iterations == 7 and "stopped responding" in results[1].error
    assert settle(results) == ["pass", "fail"]


def run_workers(monkeypatch, *bodies):
    """_run_in_processes with stub workers that have these bodies."""
    stub = textwrap.dedent("""
        import sys, os, time, signal, pickle
        sys.path.insert(0, sys.argv[1])
        from sdcwatch.healthcheck import DeviceResult
        out = sys.stdout.buffer
        def send(m): pickle.dump(m, out); out.flush()
        args = pickle.load(sys.stdin.buffer); index = args[2]
        def ready(): send("ready"); return pickle.load(sys.stdin.buffer)
        def good(): ready(); send(DeviceResult(index, "A4000", iterations=5))
    """) + "[" + ", ".join(f"lambda: ({b})" for b in bodies) + "][index]()\n"
    root = os.path.dirname(os.path.dirname(os.path.abspath(hc.__file__)))
    monkeypatch.setattr(hc, "child_command", lambda *a: [sys.executable, "-c", stub, root])
    devs = [DeviceInfo(i, "A4000", torch.device("cuda", i)) for i in range(len(bodies))]
    results = [hc.DeviceResult(i, "A4000") for i in range(len(bodies))]
    hc._run_in_processes(TorchBackend("cpu"), devs, results, 0.1, 32, ["fp32"], ["random"], {}, None, {}, 32,
                         NoSensors())
    return results


@pytest.mark.parametrize("body", ["time.sleep(600)", "ready(), time.sleep(600)"])
def test_a_gpu_that_stops_responding_in_a_worker_fails(monkeypatch, body):
    monkeypatch.setattr(hc, "STALL_SECONDS", 15.0)  # a worker needs a few seconds to import torch
    start = time.monotonic()
    results = run_workers(monkeypatch, "good()", body)
    assert time.monotonic() - start < 90
    assert "stopped responding" in results[1].error and results[0].iterations == 5
    assert settle(results) == ["pass", "fail"]


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs POSIX signals")
def test_a_worker_that_was_killed_from_outside_is_not_a_gpu_fault(monkeypatch):
    results = run_workers(monkeypatch, "good()", "ready(), os.kill(os.getpid(), signal.SIGKILL)")
    assert results[1].error_kind == KILLED and settle(results) == ["pass", "not_finished"]


def test_a_worker_that_crashes_fails_only_if_another_gpu_of_the_model_works(monkeypatch):
    results = run_workers(monkeypatch, "good()", "ready(), os._exit(7)")
    assert "exited with code 7" in results[1].error and settle(results) == ["pass", "fail"]
    results = run_workers(monkeypatch, "ready(), os._exit(7)")
    assert settle(results) == ["not_finished"]


def test_what_a_worker_found_before_it_died_still_counts(monkeypatch):
    results = run_workers(monkeypatch, "ready(), send(('alive', 3, 0)), os.kill(os.getpid(), 9)")
    assert results[0].checksum_failures == 3


@pytest.mark.parametrize("body, kind", [
    ("import triton.compiler.compiler as c; c.compile(os.abort)", SOFTWARE),        # the compiler crashes
    ("import triton.compiler.compiler as c; c.compile(lambda: time.sleep(60))", SOFTWARE),  # or hangs
    ("probe(lambda: time.sleep(60))", GPU),                                         # the GPU does not answer
    ("time.sleep(60)", UNKNOWN),                                                    # nothing was started on it yet
    ("os.abort()", UNKNOWN),
    ("os.kill(os.getpid(), 9)", KILLED),
])
def test_a_crash_or_a_hang_in_the_tiny_run(monkeypatch, tmp_path, body, kind):
    path = tmp_path / "triton" / "compiler"
    path.mkdir(parents=True)
    for d in (path.parent, path):
        (d / "__init__.py").write_text("")
    (path / "compiler.py").write_text("def compile(f):\n    f()\n")
    stub = ("import sys, os, time, faulthandler\nsys.path.insert(0, sys.argv[1])\nfaulthandler.enable()\n"
            "faulthandler.dump_traceback_later(2, exit=True)\ndef probe(f): f()\n" + body)
    monkeypatch.setattr(preflight, "child_command", lambda *a: [sys.executable, "-c", stub, str(tmp_path)])
    dev = DeviceInfo(0, "A4000", torch.device("cuda", 0))
    found = preflight._probe_in_process(TorchBackend("cpu"), dev, ["bf16"], 64, 2.0)
    assert found["bf16"].kind == kind, found


# --- burn-in and self-test ---

BURNIN = ["burnin", "--hours", "0.0001", "--cycle-minutes", "0.001", "--sizes", "32", "--device", "cpu",
          "--patterns", "random"]


@pytest.mark.parametrize("error, code, last", [(OOM, 2, "NOT FINISHED: 1 GPU could not be tested."),
                                               (STRANGE, 2, "NOT FINISHED: 1 GPU could not be tested."),
                                               (ILLEGAL, 1, "FAILED: 1 GPU FAILED.")])
def test_burnin_exit_codes(machine, capsys, error, code, last):
    machine(1, run={0: error})
    assert main(BURNIN) == code
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith(last)


def test_burnin_keeps_the_backend_it_started_with(machine, capsys):
    machine(1, probe={0: COMPILE})
    backends = []
    s = burnin.run_burnin(0.0002, 0.05, [32], "fp32", ["random"], device_type="cpu",
                          on_cycle=lambda rec, rep: backends.append((rec["backend"], rep.notice is not None)))
    assert s.ok and s.notice and len(backends) > 1 and set(backends) == {("torch", True)}
    assert main(BURNIN) == 0
    out, err = capsys.readouterr()
    assert err.count("NOTE: ") == 1 and "NOTE: The Triton kernel" in out.strip().splitlines()[-2]
    assert main(BURNIN + ["--backend", "triton"]) == 2


@pytest.mark.parametrize("error, code", [(OOM, 2), (STRANGE, 2), (ILLEGAL, 1)])
def test_selftest_does_not_pass_or_blame_the_checksum_after_an_error(machine, capsys, error, code):
    machine(1, run={0: error})
    assert main(["selftest", *SIZE]) == code
    out = capsys.readouterr().out
    assert "Self-test not finished" in out and "Self-test PASSED" not in out


def test_selftest_works_after_the_fallback(machine, capsys):
    machine(1, probe={0: COMPILE})
    assert main(["selftest", *SIZE]) == 0
    assert "Self-test PASSED" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--keep-going"]])
def test_burnin_does_not_forget_a_fault_from_the_tiny_run(machine, capsys, extra):
    machine(3, probe={0: COMPILE, 1: ILLEGAL, 2: COMPILE})
    assert main(BURNIN + extra) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("FAILED: 1 of 3 GPUs FAILED.")


@pytest.mark.parametrize("run, code", [({1: ILLEGAL}, 1), ({}, 2)])
def test_an_error_in_a_later_cycle_keeps_what_was_found(machine, monkeypatch, capsys, run, code):
    machine(2, run=run)
    real, calls = burnin.run_check, []

    def later(**kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("no devices found")
        return real(**kw)
    monkeypatch.setattr(burnin, "run_check", later)
    assert main(BURNIN[:2] + ["0.01"] + BURNIN[3:] + ["--keep-going"]) == code
    out = capsys.readouterr().out
    assert "Stopped by an error: cycle 1" in out and "PASSED" not in out


def test_burnin_tries_a_gpu_without_memory_again_and_reports_a_late_fallback(machine, monkeypatch):
    machine(1, probe={0: OOM})
    s = burnin.run_burnin(0.0001, 0.05, [32], "fp32", ["random"], device_type="cpu")
    assert s.untested_cycles == [0] and s.notice is None
    machine(1)
    plans = [{0: OOM}, {0: OOM}] + [{0: COMPILE}] * 1000  # the start, cycle 0, and later cycles
    inner = preflight.probe

    def probe(be, dev, dtypes, n):
        if be.name != "triton":
            return inner(be, dev, dtypes, n)
        e = plans.pop(0)[0]
        return {dt: Problem(classify(e, ran=False), str(e)) for dt in dtypes}
    monkeypatch.setattr(preflight, "probe", probe)
    reps = []
    s = burnin.run_burnin(0.0002, 0.05, [32], "fp32", ["random"], device_type="cpu", keep_going=True,
                          on_cycle=lambda rec, rep: reps.append(rep))
    assert [r.devices[0].status for r in reps[:2]] == ["not_run", "pass"]
    assert reps[1].backend == "torch" and reps[1].notice and s.notice


def test_selftest_reports_another_gpu_with_wrong_results(machine, monkeypatch, capsys):
    machine(3, run={2: OOM})
    real = hc._cross_device_vote

    def vote(results, labels=None):
        results[1].reasons.append("same inputs gave different outputs on 1 runs")
    monkeypatch.setattr(hc, "_cross_device_vote", vote)
    assert real is not vote and main(["selftest", *SIZE]) == 1


@pytest.mark.parametrize("first", [OOM, STRANGE])
def test_a_fault_in_the_torch_run_is_not_replaced_by_the_first_error(machine, monkeypatch, capsys, tmp_path, first):
    machine(models=["K80", "A4000"], probe={0: COMPILE, 1: first})
    inner = preflight.probe

    def probe(be, dev, dtypes, n):
        if be.name == "torch" and dev.index == 1:
            return {dt: Problem(GPU, str(ILLEGAL)) for dt in dtypes}
        return inner(be, dev, dtypes, n)
    monkeypatch.setattr(preflight, "probe", probe)
    code, out, _, status, _ = check(capsys, tmp_path)
    assert code == 1 and status == ["pass", "fail"] and "illegal memory access" in out


def test_a_worker_that_dies_while_another_one_starts_is_not_a_stopped_gpu(monkeypatch):
    monkeypatch.setattr(hc, "STALL_SECONDS", 20.0)
    results = run_workers(monkeypatch, "send('ready'), os.kill(os.getpid(), 9)", "time.sleep(8), good()")
    assert results[0].error_kind == KILLED and settle(results) == ["not_finished", "pass"]


def test_time_while_the_process_is_suspended_does_not_count(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(preflight.time, "monotonic", lambda: now[0])
    start = now[0]
    now[0] += 3600
    assert preflight.time_step(start) == 10


def test_a_bug_in_the_check_does_not_exit_with_1(monkeypatch, capsys):
    def broken(*a, **k):
        raise KeyError("a bug")
    monkeypatch.setattr(hc, "run_check", broken)
    assert main(["check", *SIZE, "--backend", "torch"]) == 2
    assert "could not run" in capsys.readouterr().err


# --- the kernel itself ---

needs_triton = pytest.mark.skipif(not (ta.HAVE_TRITON and (ta.INTERPRET or torch.cuda.is_available())),
                                  reason="needs Triton on CUDA or TRITON_INTERPRET=1")
needs_gpu = pytest.mark.skipif(not (ta.HAVE_TRITON and torch.cuda.is_available()) or ta.INTERPRET,
                               reason="needs Triton on a GPU")


@needs_triton
def test_sums_that_are_not_finite_give_inf_in_the_finalize_kernel():
    # the kernel tests only the ratio, because Triton 3.4 to 3.8 cannot compile more
    dev = "cpu" if ta.INTERPRET else "cuda"
    inf, nan = float("inf"), float("nan")
    for got in (1.0, inf, -inf, nan):
        for exp in (1.0, inf, -inf, nan):
            for bound in (1.0, inf, nan):
                part, e, b = (torch.full((4, 2), 0.5, device=dev) for _ in range(3))
                part[2, 1], e[2, 1], b[2, 1] = got, exp, bound
                r = ta.finalize(part, e, b, 0.0, 0.0, 64, 64)[0].item()
                fine = got == exp == 1.0 and bound != nan and bound == bound
                assert (r == 0.0) if fine else (r == inf), (got, exp, bound, r)


@needs_triton
@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_inputs_that_are_not_finite_give_inf_in_the_main_kernel(bad):
    be = TritonBackend()
    dev = be.devices()[0].torch_device
    x, w = torch.ones(64, 64, device=dev), torch.ones(64, 64, device=dev)
    assert be.checked_matmul(x, w, be.prepare(w))[1] < 1
    x[3, 5] = bad
    assert be.checked_matmul(x, w, be.prepare(w))[1] == float("inf")


@needs_gpu
def test_real_errors_are_sorted_right():
    import triton
    import triton.language as tl

    @triton.jit
    def bad_kernel(p):
        tl.store(p, tl.load(p, no_such_argument=1))

    with pytest.raises(Exception) as e:
        bad_kernel[(1,)](torch.zeros(1, device="cuda"))
    assert classify(e.value) == SOFTWARE
    with pytest.raises(RuntimeError) as e:
        torch.empty(1 << 46, device="cuda")
    assert classify(e.value) == MEMORY


@needs_gpu
def test_the_probe_process_runs_the_real_kernel():
    be = TritonBackend()
    found = preflight._probe_in_process(be, be.devices()[0], ["bf16", "fp16", "fp32"], 64, 200)
    assert found == {"bf16": None, "fp16": None, "fp32": None}
