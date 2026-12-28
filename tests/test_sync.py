"""The check loop reads results from the GPU once per batch, not after every run.

These tests show that batching changes nothing a run is checked for. Run on CPU;
the Triton test also runs on a GPU or with TRITON_INTERPRET=1.
"""
import re

import pytest
import torch

from sdcwatch import triton_abft as ta
from sdcwatch.backends import InjectedFault, TorchBackend, TritonBackend
from sdcwatch.healthcheck import PATTERNS, SYNC_EVERY, format_report, run_check


def _verdict(rep):
    d = rep.devices[0]
    return (rep.ok, rep.limits, d.digests, d.checksum_failures, d.repeat_mismatches, d.max_ratio,
            {g: (s["checksum_failures"], s["max_ratio"]) for g, s in d.by_pattern.items()},
            [re.sub(r" of \d+ ", " of N ", r) for r in d.reasons])  # run counts depend on time


@pytest.mark.parametrize("inject", [None, 0])
def test_batched_reads_give_the_same_verdict_as_waiting_after_every_run(inject):
    kw = dict(seconds=0.2, size=48, dtype="all", backend="torch", device_type="cpu", patterns=list(PATTERNS),
              inject_on=inject)
    every = run_check(sync_every=1, **kw)
    batched = run_check(**kw)
    odd = run_check(sync_every=5, **kw)  # batches that do not line up with the cases
    assert _verdict(every) == _verdict(batched) == _verdict(odd), format_report(batched)
    assert every.ok == (inject is None)
    for rep in (every, batched, odd):
        assert sum(s["runs"] for s in rep.devices[0].by_pattern.values()) == rep.devices[0].iterations


def test_timed_loop_does_not_wait_after_each_run(monkeypatch):
    calls = {"sync": 0, "into": []}

    class Spy(TorchBackend):
        def checked_matmul(self, x, w, state, fault=None):  # waits for the device: warm-up only
            calls["sync"] += 1
            return super().checked_matmul(x, w, state, fault)

        def checked_matmul_into(self, x, w, state, res, slot, fault=None):
            calls["into"].append(slot)
            return super().checked_matmul_into(x, w, state, res, slot, fault)

    monkeypatch.setattr("sdcwatch.preflight.get_backend", lambda *a, **k: Spy("cpu"))
    rep = run_check(seconds=0.3, size=32, dtype="fp32", backend="torch", device_type="cpu")
    assert calls["sync"] == 1 + len(rep.cases)  # the tiny test run and one warm-up run per case, none in the timed loop
    assert len(calls["into"]) == rep.devices[0].iterations > SYNC_EVERY
    assert calls["into"][:SYNC_EVERY + 2] == list(range(SYNC_EVERY)) + [0, 1]  # slots refill after each read
    with pytest.raises(ValueError):
        run_check(seconds=0.1, size=32, dtype="fp32", backend="torch", device_type="cpu", sync_every=0)


@pytest.mark.skipif(not (ta.HAVE_TRITON and (ta.INTERPRET or torch.cuda.is_available())),
                    reason="needs Triton on CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_triton_deferred_ratio_matches_the_waiting_one(dtype):
    be = TritonBackend()
    dev = be.devices()[0].torch_device
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 64, generator=g).to(dev, dtype)
    w = (torch.randn(64, 64, generator=g) / 8).to(dev, dtype)
    st = be.prepare(w)
    res = torch.zeros(4, device=dev)
    iv = torch.int32 if dtype == torch.float32 else torch.int16
    for slot, fault in ((1, None), (3, InjectedFault(5, 9, 28))):
        y1, r1 = be.checked_matmul(x, w, st, fault)
        y2 = be.checked_matmul_into(x, w, st, res, slot, fault)
        assert torch.equal(y1.view(iv), y2.view(iv))
        assert res[slot].item() == r1
    assert res[0].item() == 0 and res[2].item() == 0
    assert res[1].item() < 1.0 < 10 < res[3].item()


@pytest.mark.skipif(not ta.HAVE_TRITON or ta.INTERPRET, reason="needs Triton, compiled (not the interpreter)")
def test_result_slot_does_not_make_triton_compile_new_kernels():
    # Triton compiles separate kernels for an int argument equal to 1 or divisible by 16
    # unless told not to; slots 0 to 31 would then compile inside the timed loop.
    assert "slot" in ta._abft_linear_kernel.do_not_specialize
