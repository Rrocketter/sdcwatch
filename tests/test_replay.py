"""Capture real matmul inputs from a job and replay them. Runs on CPU; the kernel tests need Triton."""
import json
import os
import stat
import threading

import pytest
import torch
import torch.nn as nn

pytest.importorskip("safetensors")

from sdcwatch import ABFTMonitor, Event, EventLog, FaultInjector, Fault, telemetry
from sdcwatch import capture as cap_mod
from sdcwatch import replay as rp
from sdcwatch import triton_abft as ta
from sdcwatch.capture import Capture
from sdcwatch.cli import main
from sdcwatch.healthcheck import run_check
from sdcwatch.inject import flip_bit

K, N, M = 48, 32, 16
REAL_DISK = cap_mod._disk
interpreter = pytest.mark.skipif(not (ta.HAVE_TRITON and ta.INTERPRET), reason="needs TRITON_INTERPRET=1")


def model(dtype=torch.float32, bias=True, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(K, N, bias=bias), nn.ReLU(inplace=True), nn.Linear(N, 8)).to(dtype)


def batch(seed=1, dtype=torch.float32, shape=(M, K)):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def calibrated(net, **kw):
    mon = ABFTMonitor(net, EventLog(), **kw)
    dtype = next(net.parameters()).dtype
    mon.start_calibration()
    for s in range(20):
        net(batch(100 + s, dtype))
    mon.finish_calibration()
    return mon


def metas(d):
    return [json.loads(p.read_text()) for p in sorted(d.glob("*/meta.json"))]


def replay(d, **kw):
    return rp.run_replay(str(d), seconds=0.2, device_type="cpu", **kw)


def wrong_once(net, bit=30):
    """The first Linear returns one wrong output on the next call only."""
    return FaultInjector(net, Fault("activation", "0", 5 * N + 7, bit))


@pytest.fixture(autouse=True)
def roomy_disk(monkeypatch):
    """The real disk of the test machine may be nearly full, and then capture rightly saves nothing."""
    monkeypatch.setattr(cap_mod, "_disk", lambda path: (10 ** 12, 9 * 10 ** 11))


# --- capture ---

def test_the_real_disk_reading_is_plausible(tmp_path):
    total, free = REAL_DISK(tmp_path)
    assert 0 <= free <= total and total > 0


def test_the_first_skip_of_each_kind_is_logged(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(cap_mod, "_disk", lambda path: (100, 1))
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        for s in range(3):
            net(batch(s))
            cap.step()
    assert len(caplog.records) == 1 and "10% of the disk" in caplog.text

def test_every_n_steps_saves_the_exact_inputs_and_output(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path, every=2) as cap:
        for s in range(5):
            x = batch(s)
            net(x)
            cap.step()
    got = metas(tmp_path)
    assert [m["step"] for m in got] == [2, 4] and {m["trigger"] for m in got} == {"every"}
    c = rp.load_captures(str(tmp_path))[0][0]
    assert torch.equal(c.x, batch(1)) and torch.equal(c.w, net[0].weight) and torch.equal(c.b, net[0].bias)
    # the inplace ReLU overwrote the layer's output after the matmul: the capture must hold the original
    assert torch.equal(c.y, torch.nn.functional.linear(batch(1), net[0].weight, net[0].bias)) and (c.y < 0).any()


def test_a_mismatch_is_captured_and_clean_steps_are_not(tmp_path):
    net = model()
    mon = calibrated(net)
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        net(batch(1))
        cap.step()
        with wrong_once(net):
            net(batch(2))
        cap.step()
        net(batch(3))
        cap.step()
    got = metas(tmp_path)
    assert [(m["step"], m["trigger"]) for m in got] == [(2, "mismatch")]
    assert torch.equal(rp.load_captures(str(tmp_path))[0][0].x, batch(2))


def test_mismatch_trigger_needs_a_calibrated_monitor(tmp_path):
    net = model()
    with pytest.raises(ValueError, match="calibrat"):
        Capture(net, ["0"], tmp_path, monitor=ABFTMonitor(net, EventLog()))


@pytest.mark.parametrize("layers, kw", [(["nope"], dict(every=1)), (["1"], dict(every=1)), (["0"], {}), ([], dict(every=1)),
                                        (["0"], dict(every=0))])
def test_bad_arguments(tmp_path, layers, kw):
    with pytest.raises(ValueError):
        Capture(model(), layers, tmp_path, **kw)


def test_unchanged_weights_are_stored_once_and_files_are_private(tmp_path):
    net = model()
    d = tmp_path / "caps"
    with Capture(net, ["0"], d, every=1) as cap:
        for s in range(3):
            net(batch(s))
            cap.step()
    assert len(metas(d)) == 3 and len(list(d.glob("weights/*"))) == 1
    for p in [d, *d.rglob("*")]:
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0, p
    assert not [p for p in d.rglob("*") if p.suffix in (".pt", ".pkl", ".bin")]


def test_an_input_overwritten_after_the_layer_is_saved_as_the_layer_saw_it(tmp_path):
    net = model()
    x = batch()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(x)
        x.zero_()  # as an in-place residual or a reused input buffer would
        cap.step()
    assert torch.equal(rp.load_captures(str(tmp_path))[0][0].x, batch())


@pytest.mark.parametrize("bias", [True, False])
def test_a_step_called_after_the_optimizer_is_skipped_not_saved_with_the_wrong_weights(tmp_path, bias):
    net = model(bias=bias)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch()).sum().backward()
        opt.step()
        cap.step()
    assert metas(tmp_path) == [] and sum(cap.skipped.values()) == 1


def test_count_cap_keeps_mismatches_over_scheduled_captures(tmp_path):
    net = model()
    mon = calibrated(net)
    with Capture(net, ["0"], tmp_path, every=1, monitor=mon, max_captures=2) as cap:
        for s in range(6):
            if s in (3, 4, 5):
                with wrong_once(net):
                    net(batch(s))
            else:
                net(batch(s))
            cap.step()
    got = metas(tmp_path)
    assert [m["trigger"] for m in got] == ["mismatch"] * 2 and [m["step"] for m in got] == [4, 5]
    assert sum(cap.skipped.values()) == 2  # step 3 (every) and step 6 (mismatch)
    assert replay(tmp_path).skipped == cap.skipped


def test_byte_cap_and_free_space(tmp_path, monkeypatch):
    net = model()
    one = (M * K + M * N + K * N + N) * 4
    with Capture(net, ["0"], tmp_path / "a", every=1, max_bytes=one + 4096) as cap:
        for s in range(3):
            net(batch(s))
            cap.step()
    assert len(metas(tmp_path / "a")) == 1 and sum(cap.skipped.values()) == 2
    used = sum(p.stat().st_size for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert used <= one + 4096 + 2048  # tensors are capped; the small JSON files are not counted to the byte
    monkeypatch.setattr(cap_mod, "_disk", lambda path: (1000 * one, 100 * one))
    with Capture(net, ["0"], tmp_path / "b", every=1) as cap:  # exactly 10% free: nothing may be written
        net(batch())
        cap.step()
    assert metas(tmp_path / "b") == [] and sum(cap.skipped.values()) == 1


def test_a_huge_disk_that_is_nearly_full_still_has_room(tmp_path, monkeypatch):
    """2.6 TB free of 28 TB is under a tenth, and more than enough."""
    net = model()
    monkeypatch.setattr(cap_mod, "_disk", lambda path: (28 * 10 ** 12, 26 * 10 ** 11))
    with Capture(net, ["0"], tmp_path / "a", every=1) as cap:
        net(batch())
        cap.step()
    assert len(metas(tmp_path / "a")) == 1 and not cap.skipped
    monkeypatch.setattr(cap_mod, "_disk", lambda path: (28 * 10 ** 12, 10 ** 11))
    with Capture(net, ["0"], tmp_path / "b", every=1) as cap:  # exactly the 100 GB that stay free
        net(batch())
        cap.step()
    assert not metas(tmp_path / "b") and cap.skipped


def test_a_full_disk_does_not_stop_the_job_and_leaves_nothing_replay_accepts(tmp_path, monkeypatch):
    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(cap_mod.os, "rename", full)
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    assert sum(cap.skipped.values()) == 1
    assert rp.load_captures(str(tmp_path)) == ([], [])


def test_autocast_saves_the_values_the_matmul_saw(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap, torch.autocast("cpu", dtype=torch.bfloat16):
        net(batch())
        cap.step()
    c = rp.load_captures(str(tmp_path))[0][0]
    assert c.x.dtype == c.w.dtype == c.y.dtype == torch.bfloat16
    assert replay(tmp_path).captures[0].status == rp.PASS


def test_autocast_with_a_monitor_does_not_read_as_changed_weights(tmp_path):
    """The saved weights are bf16, the monitor's checksum comes from the fp32 parameter."""
    net = model()
    mon = ABFTMonitor(net, EventLog())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mon.start_calibration()
        for s in range(20):
            net(batch(100 + s))
        mon.finish_calibration()
        with Capture(net, ["0"], tmp_path, every=1, monitor=mon) as cap:
            net(batch())
            cap.step()
    assert metas(tmp_path)[0]["weights_ok"] is True
    assert replay(tmp_path).captures[0].status == rp.PASS


@pytest.mark.parametrize("where", ["_write", "_digest"])
def test_no_capture_error_reaches_the_job(tmp_path, monkeypatch, where):
    """_write runs in step(), _digest first runs inside the forward pass."""
    def broken(*a, **k):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(cap_mod, where, broken)
    net = model()
    x = batch()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        out = net(x)
        cap.step()
    assert torch.equal(out, net(x)) and metas(tmp_path) == []
    assert sum(cap.skipped.values()) == 1 and "out of memory" in next(iter(cap.skipped))


def test_a_mismatch_that_was_not_saved_is_not_a_pass(tmp_path, monkeypatch):
    net = model()
    mon = calibrated(net)
    with Capture(net, ["0"], tmp_path, every=1, monitor=mon) as cap:
        net(batch(1))
        cap.step()
        monkeypatch.setattr(cap_mod, "_disk", lambda path: (100, 0))
        with wrong_once(net):
            net(batch(2))
        cap.step()
    rep = replay(tmp_path)
    assert [c.status for c in rep.captures] == [rp.PASS] and rep.exit_code == 3
    assert "not a pass" in rp.format_replay(rep).splitlines()[-1]


def test_forgetting_step_is_logged_and_never_raises(tmp_path, caplog):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1):
        net(batch())
    assert "step()" in caplog.text


@pytest.mark.parametrize("earlier", [0, 1])
def test_a_mismatch_survives_a_job_that_clears_its_log(tmp_path, earlier):
    net = model()
    mon = calibrated(net)
    for _ in range(earlier):
        mon.log.add(Event("abft", "0", "from before"))
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        with wrong_once(net):
            net(batch(1))
        mon.flush()
        assert mon.log.events
        mon.log.clear()  # the job handled it
        cap.step()
        net(batch(2))
        cap.step()
    assert [(m["step"], m["trigger"]) for m in metas(tmp_path)] == [(1, "mismatch")]
    mon.log.add(Event("abft", "0", "after close"))  # the closed capture no longer listens
    assert not cap._flagged_now


def test_a_monitor_that_cannot_be_read_does_not_stop_the_job(tmp_path, monkeypatch):
    net = model()
    mon = calibrated(net)
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        net(batch())
        monkeypatch.setattr(mon, "flush", lambda: 1 / 0)
        cap.step()
    assert sum(cap.skipped.values()) == 1 and next(iter(cap.skipped)).startswith("mismatch")


def test_leftovers_of_a_killed_job_are_removed(tmp_path):
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / ".tmp-ab").write_bytes(b"x")
    (tmp_path / ".tmp-cd").mkdir()
    Capture(model(), ["0"], tmp_path, every=1).close()
    assert not list(tmp_path.rglob(".tmp-*"))


def test_a_folder_is_used_by_one_capture_at_a_time_and_replay_reads_subfolders(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path / "rank0", every=1) as cap:
        net(batch())
        cap.step()
        with pytest.raises(ValueError, match="in use"):
            Capture(net, ["0"], tmp_path / "rank0", every=1)
    with Capture(net, ["0"], tmp_path / "rank1", every=1) as cap:
        net(batch())
        cap.step()
    assert len(replay(tmp_path).captures) == 2


# --- replay ---

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias, shape", [(True, (M, K)), (False, (M, K)), (True, (2, M, K))])
def test_a_clean_capture_passes(tmp_path, dtype, bias, shape):
    net = model(dtype, bias)
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        for s in range(3):
            net(batch(s, dtype, shape))
            cap.step()
    rep = replay(tmp_path)
    assert [c.status for c in rep.captures] == [rp.PASS] * 3, rp.format_replay(rep)
    assert rep.exit_code == 0
    assert all(r.runs >= 2 for c in rep.captures for r in c.runs)


@pytest.mark.parametrize("bit", [30, 31, 21])
def test_wrong_at_capture_but_not_reproduced_is_not_a_pass(tmp_path, bit):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:  # no monitor: replay finds it on its own
        with wrong_once(net, bit):
            net(batch())
        cap.step()
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.WRONG_AT_CAPTURE and rep.exit_code == 3
    last = rp.format_replay(rep).splitlines()[-1]
    assert "not a pass" in last and "passed" not in last


def test_corrupt_weights_are_told_apart_from_a_wrong_matmul(tmp_path):
    net = model()
    mon = calibrated(net)
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        flip_bit(net[0].weight.data, 3 * K + 4, 30)
        net(batch())
        cap.step()
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.WEIGHTS_CHANGED and rep.exit_code == 3


def test_a_flag_with_a_right_output_is_inconclusive(tmp_path):
    net = model()
    mon = calibrated(net)
    mon.layer_tau["0"] = 1e-12  # stands in for a fault in the checksum itself
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        net(batch())
        cap.step()
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.INCONCLUSIVE and rep.exit_code == 3


def picky(x, y):
    """A faulty unit that is only wrong for one input value."""
    hit = (x.reshape(-1, x.shape[-1]) == 7.5).any(dim=1).nonzero()
    if len(hit):
        flip_bit(y, int(hit[0]) * y.shape[-1], 30 if y.dtype == torch.float32 else 14)
    return y


@pytest.fixture
def picky_gpu(monkeypatch):
    """Every torch matmul on this 'GPU' goes through picky(), in the health check and in replay."""
    from sdcwatch.backends import TorchBackend
    real_checked, real_path = TorchBackend._checked, rp.PATHS["torch"]

    def checked(self, x, w, state, fault):
        y, r = real_checked(self, x, w, state, fault)
        return picky(x, y), r
    monkeypatch.setattr(TorchBackend, "_checked", checked)
    monkeypatch.setitem(rp.PATHS, "torch", lambda c, t: picky(t["x"], real_path(c, t)))


def test_a_gpu_that_fails_only_on_certain_inputs_passes_check_and_fails_replay(tmp_path, picky_gpu, capsys):
    assert run_check(seconds=0.2, size=64, dtype="fp32", backend="torch", device_type="cpu", patterns=list(
        ("random", "ones", "alternating", "large", "small", "denormal"))).ok
    net = model()
    net[0].register_forward_hook(lambda m, i, o: picky(i[0], o))
    x = batch()
    x[3, 5] = 7.5
    with Capture(net, ["0"], tmp_path / "c", every=1) as cap:
        net(x)
        cap.step()
    assert main(["replay", str(tmp_path / "c"), "--device", "cpu", "--seconds", "0.2"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "CPU" in out.splitlines()[-1] and "No GPU was tested" in out.splitlines()[-1]


def test_an_answer_that_changes_between_runs_fails(tmp_path, monkeypatch):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    real, calls = rp.PATHS["torch"], []

    def flaky(c, t):
        y = real(c, t)
        calls.append(1)
        if len(calls) == 5:
            flip_bit(y, 3, 0)  # the lowest bit: far inside every tolerance
        return y
    monkeypatch.setitem(rp.PATHS, "torch", flaky)
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.FAIL and rep.exit_code == 1
    assert sum(r.changed for r in rep.captures[0].runs) == 1


def test_a_damaged_capture_cannot_run_and_does_not_pass(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        for s in range(2):
            net(batch(s))
            cap.step()
    f = sorted(tmp_path.glob("*/tensors.safetensors"))[0]
    raw = bytearray(f.read_bytes())
    raw[-9] ^= 1
    f.write_bytes(raw)
    rep = replay(tmp_path)
    assert len(rep.damaged) == 1 and [c.status for c in rep.captures] == [rp.PASS]
    assert rep.exit_code == 2 and "passed" not in rp.format_replay(rep).splitlines()[-1]


def test_a_capture_cannot_point_outside_its_folder(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path / "c", every=1) as cap:
        net(batch())
        cap.step()
    f = next((tmp_path / "c").glob("*/meta.json"))
    meta = json.loads(f.read_text())
    os.rename(next((tmp_path / "c" / "weights").iterdir()), tmp_path / "w.safetensors")
    meta["weights"] = "../../w.safetensors"
    f.write_text(json.dumps(meta))
    good, damaged = rp.load_captures(str(tmp_path / "c"))
    assert good == [] and len(damaged) == 1


def test_no_captures_exits_2(tmp_path, capsys):
    assert main(["replay", str(tmp_path), "--device", "cpu"]) == 2
    assert main(["replay", str(tmp_path / "missing"), "--device", "cpu"]) == 2
    assert "no captures" in capsys.readouterr().err


def test_cli_pass_writes_json_and_shares_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SDCWATCH_TELEMETRY", "1")
    monkeypatch.setattr(telemetry, "post", lambda *a, **k: pytest.fail("replay shared something"))
    net = model()
    with Capture(net, ["0"], tmp_path / "c", every=1) as cap:
        net(batch())
        cap.step()
    out = tmp_path / "r.json"
    assert main(["replay", str(tmp_path / "c"), "--device", "cpu", "--seconds", "0.2", "--json", str(out)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("1 capture passed on the CPU. No GPU was tested.")
    data = json.loads(out.read_text())
    assert data["exit_code"] == 0 and data["captures"][0]["excess_worst"] > 0


def test_only_a_gpu_that_failed_exits_1(tmp_path, monkeypatch, capsys):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    run = ["replay", str(tmp_path), "--device", "cpu", "--seconds", "0.1"]
    assert main([*run, "--gpus", "zero"]) == 2
    assert main([*run, "--json", str(tmp_path / "no" / "r.json")]) == 2
    monkeypatch.setattr(rp, "reference", lambda *a: (_ for _ in ()).throw(MemoryError("too big")))
    assert main(run) == 2
    assert "too big" in capsys.readouterr().out


def test_a_report_that_cannot_be_written_does_not_hide_a_failure(tmp_path, monkeypatch):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    monkeypatch.setitem(rp.PATHS, "torch", lambda c, t: t["x"] @ t["w"].t() * 2)
    assert main(["replay", str(tmp_path), "--device", "cpu", "--seconds", "0.1", "--json", str(tmp_path / "no" / "r")]) == 1


def test_split_sums_in_bf16_are_a_doubt_not_a_failure(tmp_path, monkeypatch):
    """With reduced-precision reduction, cuBLAS may add partial sums in bf16. On inputs that
    cancel, that is outside the fp32 bound on a healthy GPU."""
    net = nn.Sequential(nn.Linear(K, N, bias=False)).to(torch.bfloat16)
    with torch.no_grad():
        net[0].weight[:, K // 2:] = -net[0].weight[:, :K // 2]
    x = batch(1, torch.bfloat16)
    x[:, K // 2:] = x[:, :K // 2]
    x[:, 0] *= 1.25
    split = lambda x, w: x[:, :K // 2] @ w[:, :K // 2].t() + x[:, K // 2:] @ w[:, K // 2:].t()  # noqa: E731
    net[0].register_forward_hook(lambda m, i, o: split(i[0], m.weight))
    monkeypatch.setitem(rp.PATHS, "torch", lambda c, t: split(t["x"], t["w"]))
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(x)
        cap.step()
    assert replay(tmp_path).captures[0].status == rp.FAIL  # no split sums on a CPU, so this is proof
    f = next(tmp_path.glob("*/meta.json"))
    f.write_text(json.dumps({**json.loads(f.read_text()), "split_sums": True}))
    assert replay(tmp_path).captures[0].status == rp.INCONCLUSIVE


# --- verdict rules, without hardware ---

def outcome(**kw):
    base = dict(failed=[], errors=[], saved_wrong=None, weights_ok=True, flagged=False, notes=[])
    return rp.decide(**{**base, **kw})


@pytest.mark.parametrize("kw, status", [
    ({}, rp.PASS),
    (dict(failed=["GPU 1: x"], saved_wrong="x", weights_ok=False, errors=["e"]), rp.FAIL),
    (dict(saved_wrong="x", errors=["e"]), rp.WRONG_AT_CAPTURE),
    (dict(weights_ok=False, flagged=True), rp.WEIGHTS_CHANGED),
    (dict(flagged=True), rp.INCONCLUSIVE),
    (dict(notes=["the original GPU was not tested"]), rp.INCONCLUSIVE),
    (dict(errors=["GPU 0: out of memory"]), rp.COULD_NOT_RUN),
])
def test_verdict_order(kw, status):
    assert outcome(**kw) == status


@pytest.mark.parametrize("statuses, damaged, code", [
    ([rp.PASS], 0, 0), ([rp.PASS, rp.FAIL, rp.INCONCLUSIVE], 1, 1), ([rp.PASS, rp.INCONCLUSIVE], 1, 3),
    ([rp.PASS, rp.WEIGHTS_CHANGED], 0, 3), ([rp.PASS, rp.COULD_NOT_RUN], 0, 2), ([rp.PASS], 1, 2), ([], 0, 2),
])
def test_exit_codes(statuses, damaged, code):
    assert rp.exit_code(statuses, damaged) == code


GPU = dict(type="cuda", name="NVIDIA B200", uuid="u0")
SW = dict(torch="2", cuda="13", rocm=None, triton="3")


@pytest.mark.parametrize("path, gpu, sw, same_bits, expect", [
    ("kernel", GPU, SW, True, (None, None)),
    ("kernel", GPU, SW, False, ("wrong", None)),            # fixed kernel, same versions: the bits must match
    ("torch", GPU, SW, False, (None, "note")),               # cuBLAS may differ with several streams
    ("kernel", GPU, dict(SW, torch="3"), False, (None, "note")),
    ("kernel", dict(GPU, name="NVIDIA A100"), SW, False, (None, "note")),
    ("torch", dict(GPU, type="cpu"), SW, False, (None, None)),  # no bit promise on a CPU: the reference decides
])
def test_saved_bits_are_only_trusted_where_they_must_match(path, gpu, sw, same_bits, expect):
    meta = dict(path=path, gpu=GPU if gpu["type"] == "cuda" else gpu, software=SW)
    wrong, note = rp.compare_saved_bits(meta, "aa", {(gpu["name"], "aa" if same_bits else "bb")}, sw)
    assert (bool(wrong), bool(note)) == (expect[0] is not None, expect[1] is not None)


def test_reference_sees_an_error_the_row_sum_cannot(tmp_path):
    """Large inputs that cancel hide a zeroed output from a |x||w| limit. The reference must still judge it."""
    x = torch.ones(1, 1024)
    w = torch.ones(4, 1024)
    w[:, 1::2] = -1
    w[2, 0] = 1.5
    ref = rp.reference(x, w, None, torch.float32, False)
    y = x @ w.t()
    assert rp.wrong_outputs(y, ref) is None
    y[0, 2] = 0.0
    assert "[0, 2]" in rp.wrong_outputs(y, ref)


def test_the_vote_names_the_gpu_that_differs_by_one_bit(tmp_path, monkeypatch):
    from sdcwatch.backends import DeviceInfo
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    monkeypatch.setattr(rp, "_devices", lambda *a: [DeviceInfo(i, "CPU", torch.device("cpu")) for i in range(3)])
    # These three "GPUs" are one CPU. Triton's interpreter is not thread-safe, and a race on
    # the kernel's tile counter would switch off the checksum for every later test.
    lock, kernel = threading.Lock(), rp.PATHS["kernel"]

    def one_at_a_time(c, t):
        with lock:
            return kernel(c, t)
    monkeypatch.setitem(rp.PATHS, "kernel", one_at_a_time)
    real = rp.PATHS["torch"]

    def odd(c, t):
        y = real(c, t)
        if t["index"] == 1:
            flip_bit(y, 3, 0)  # always, and far inside the tolerance: only the vote can see it
        return y
    monkeypatch.setitem(rp.PATHS, "torch", odd)
    rep = replay(tmp_path)
    assert rep.exit_code == 1 and [r.index for r in rep.captures[0].runs if r.reasons] == [1]


@pytest.mark.parametrize("gpu", [dict(type="cuda", name="NVIDIA B200", uuid="u0"),
                                 dict(type="cpu", name="cpu", uuid="another one of the same model")])
def test_a_gpu_capture_replayed_without_that_gpu_does_not_pass(tmp_path, gpu):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        net(batch())
        cap.step()
    f = next(tmp_path.glob("*/meta.json"))
    f.write_text(json.dumps({**json.loads(f.read_text()), "gpu": gpu}))
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.INCONCLUSIVE and rep.exit_code == 3


def test_reference_allows_overflow_only_where_the_true_value_overflows():
    x, w = torch.full((1, 4), 200.0).half(), torch.full((2, 4), 200.0).half()
    w[1] = 1.0
    ref = rp.reference(x, w, None, torch.float16, False)
    y = torch.tensor([[float("inf"), 800.0]]).half()
    assert rp.wrong_outputs(y, ref) is None
    y[0, 1] = float("nan")
    assert "[0, 1]" in rp.wrong_outputs(y, ref)


# --- the sdcwatch kernel ---

@interpreter
def test_a_fused_model_needs_its_monitor(tmp_path):
    net = model()
    ABFTMonitor(net, EventLog(), fused=True)
    with pytest.raises(ValueError, match="monitor"):
        Capture(net, ["0"], tmp_path, every=1)


@interpreter
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_job_replays_both_paths_with_the_recorded_config(tmp_path, dtype):
    net = model(dtype)
    mon = calibrated(net, fused=True)
    with Capture(net, ["0"], tmp_path, every=1, monitor=mon) as cap:
        net(batch(1, dtype))
        cap.step()
        with FaultInjector(net, Fault("accumulator", "0", 5 * N + 7, 30)):
            net(batch(2, dtype))
        cap.step()
    got = metas(tmp_path)
    assert [m["trigger"] for m in got] == ["every", "mismatch"]
    assert all(m["path"] == "kernel" and m["kernel_config"]["block_m"] == ta.INTERPRET_CONFIG.block_m for m in got)
    rep = replay(tmp_path)
    assert [c.status for c in rep.captures] == [rp.PASS, rp.WRONG_AT_CAPTURE], rp.format_replay(rep)
    assert all({r.path for r in c.runs} == {"torch", "kernel"} for c in rep.captures)


@interpreter
def test_refresh_before_step_does_not_hide_corrupt_weights(tmp_path):
    """refresh() updates the monitor's checksums in place, so a capture needs its own copy of the old ones."""
    net = model()
    mon = calibrated(net, fused=True)
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        flip_bit(net[0].weight.data, 3 * K + 4, 30)
        net(batch())
        mon.refresh(net)
        cap.step()
    rep = replay(tmp_path)
    assert rep.captures[0].status == rp.WEIGHTS_CHANGED and rep.exit_code == 3, rp.format_replay(rep)


@pytest.mark.skipif(not ta.HAVE_TRITON, reason="needs triton")
def test_used_config_finds_what_the_tuner_chose_and_never_tunes(monkeypatch):
    import triton.testing
    monkeypatch.setattr(ta, "INTERPRET", False)
    monkeypatch.setattr(ta, "_tuned", {})
    monkeypatch.setattr(ta, "_launch", lambda *a, **k: None)
    times = iter([5.0, 1.0] + [9.0] * 20)  # the second candidate wins
    monkeypatch.setattr(triton.testing, "do_bench", lambda fn, **k: next(times))
    x, w = torch.zeros(6, 4), torch.zeros(5, 4)
    look = dict(M=6, N=5, K=4, dtype=torch.float32, store_sum=False, tf32=True, device=x.device)
    assert ta.used_config(**look) is None
    ta.abft_linear(x, w, None, w.sum(0), w.sum(0), tf32=True)
    assert ta.used_config(**look) == ta.FP32_GPU_CONFIGS[1]
    assert ta.used_config(**{**look, "tf32": False}) is None and ta.used_config(**{**look, "M": 7}) is None


# --- a job that has diverged ---

def test_nan_weights_are_not_blamed_on_memory(tmp_path):
    """After refresh() the monitor's checksum is NaN too: the job diverged, the memory is fine."""
    net = model()
    mon = calibrated(net)
    with torch.no_grad():
        net[0].weight.fill_(float("nan"))
    mon.refresh(net)
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        net(batch())
        cap.step()
    assert [m["weights_ok"] for m in metas(tmp_path)] == [True]
    rep = replay(tmp_path)
    assert [c.status for c in rep.captures] == [rp.INCONCLUSIVE] and rep.exit_code == 3
    assert "NaN or inf" in " ".join(rep.captures[0].details)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_weight_that_turned_nan_or_inf_in_memory_is_still_reported(tmp_path, value):
    net = model()
    mon = calibrated(net)
    with torch.no_grad():
        net[0].weight[3, 5] = value  # no refresh(): the monitor's checksum is still finite
    with Capture(net, ["0"], tmp_path, monitor=mon) as cap:
        net(batch())
        cap.step()
    assert [m["weights_ok"] for m in metas(tmp_path)] == [False]
    assert [c.status for c in replay(tmp_path).captures] == [rp.WEIGHTS_CHANGED]


def test_a_checksum_that_overflowed_fp32_proves_nothing():
    w = torch.full((8, 2), 1e38)
    assert cap_mod._matches_checksum(w, w.double().sum(0).float(), False)  # inf in fp32, finite in float64


def test_nan_inputs_test_nothing_so_they_do_not_pass(tmp_path):
    net = model()
    with Capture(net, ["0"], tmp_path, every=1) as cap:
        x = batch()
        x[2, 3] = float("nan")
        net(x)
        cap.step()
    rep = replay(tmp_path)
    assert [c.status for c in rep.captures] == [rp.INCONCLUSIVE]
    assert "NaN or inf" in rep.captures[0].details[0]
