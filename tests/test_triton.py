"""Tests for the fused Triton ABFT kernel.

Run on CPU with:  TRITON_INTERPRET=1 python -m pytest -q tests/test_triton.py
Run on a GPU with: python -m pytest -q tests/test_triton.py
"""
import random
import threading

import pytest
import torch
import torch.nn.functional as F

from sdcwatch import ABFTMonitor, EventLog, Fault, FaultInjector, output_sizes, random_fault
from sdcwatch import triton_abft as ta
from sdcwatch.models import TinyGPT

DEV = torch.device("cuda" if torch.cuda.is_available() and not ta.INTERPRET else "cpu")
pytestmark = pytest.mark.skipif(not ta.available(DEV), reason="needs Triton on CUDA or TRITON_INTERPRET=1")
SMALL = ta.KernelConfig(32, 32, 32, 4, 1, 1) if ta.INTERPRET else None  # several tiles per dim


def _rand(M, K, N, dtype, bias=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K, generator=g).to(DEV, dtype)
    w = (torch.randn(N, K, generator=g) / K ** 0.5).to(DEV, dtype)
    b = torch.randn(N, generator=g).to(DEV, dtype) if bias else None
    return x, w, b


def _ratio(x, w, b, out, tf32=False):
    y, part, exp, bound, _ = out
    bf = b.float() if b is not None else torch.zeros(1, device=x.device)
    return ta.acc_ratio(part, exp, bound, bf.sum(), bf.abs().sum(), x.shape[1], w.shape[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(70, 96, 130), (1, 33, 7), (128, 64, 64)])
@pytest.mark.parametrize("bias", [True, False])
def test_matches_reference_and_clean_checksum_is_tight(dtype, shape, bias):
    M, K, N = shape
    x, w, b = _rand(M, K, N, dtype, bias)
    c, cabs = ta.column_sums(w)
    out = ta.abft_linear(x, w, b, c, cabs, store_sum=True, config=SMALL)
    y = out[0]
    ref = x.float() @ w.float().t() + (b.float() if b is not None else 0)
    assert y.dtype == dtype and y.shape == (M, N)
    tol = {torch.float32: 1e-4, torch.bfloat16: 2e-2, torch.float16: 2e-3}[dtype]
    assert (y.float() - ref).abs().max().item() <= tol * (1 + ref.abs().max().item())
    # the accumulator checksum is at fp32 noise level, far below 1, in every dtype
    assert _ratio(x, w, b, out).max().item() < 0.5
    assert ta.store_ratio(y, out[4]).max().item() < 0.5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_finalize_kernel_matches_torch_reference(dtype, bias):
    M, K, N = 70, 96, 300  # N spans several finalize column chunks in the interpreter
    x, w, b = _rand(M, K, N, dtype, bias)
    c, cabs = ta.column_sums(w)
    bf = b.float() if b is not None else torch.zeros(1, device=DEV)
    for fault in (None, ta.AccFault(9, 250, 26, 0.5)):
        y, part, exp, bound, outpart = ta.abft_linear(x, w, b, c, cabs, store_sum=True, fault=fault, config=SMALL)
        if fault is None:
            y.view(-1)[3 * N + 7] *= 4  # a fault after the store
        ref_acc = _ratio(x, w, b, (y, part, exp, bound, outpart)).max().item()
        ref_st = ta.store_ratio(y, outpart).max().item()
        res = torch.zeros(4, device=DEV)
        ta.finalize(part, exp, bound, bf.sum(), bf.abs().sum(), K, N, y, outpart, res, 1, 3)
        got_acc, got_st = res[1].item(), res[3].item()
        assert res[0].item() == 0 and res[2].item() == 0  # other slots untouched
        assert got_acc == pytest.approx(ref_acc, rel=1e-3, abs=0.05)  # below 1 = fp32 summation-order noise
        assert got_st == pytest.approx(ref_st, rel=1e-3, abs=0.05)  # below 1 = fp32 summation-order noise
        assert (fault is not None) == (got_acc > 10)
        assert (fault is None) == (got_st > 10)
    # atomic_max keeps the worst value across calls; non-finite sums become inf
    part2 = part.clone()
    part2[0, 0] = float("nan")
    ta.finalize(part2, exp, bound, bf.sum(), bf.abs().sum(), K, N, res=res, slot_acc=1)
    assert res[1].item() == float("inf")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inkernel_finalize_matches_reference_and_resets_counters(dtype):
    # several shapes back to back share one workspace; counters must return to zero
    for (M, K, N), fault in [((70, 96, 130), None), ((70, 96, 130), ta.AccFault(41, 100, 27, 0.3)),
                             ((33, 64, 300), None), ((128, 160, 64), ta.AccFault(127, 63, 30, 1.0)),
                             ((1, 33, 7), None)]:
        for bias in (True, False):
            x, w, b = _rand(M, K, N, dtype, bias)
            c, cabs = ta.column_sums(w)
            bf = b.float() if b is not None else torch.zeros(1, device=DEV)
            bsum, babs = bf.sum().reshape(1), bf.abs().sum().reshape(1)
            ref_out = ta.abft_linear(x, w, b, c, cabs, fault=fault, config=SMALL)
            ref = _ratio(x, w, b, ref_out).max().item()
            res = torch.zeros(3, device=DEV)
            y, part, *_ = ta.abft_linear(x, w, b, c, cabs, fault=fault, config=SMALL,
                                         res=res, slot=2, bsum=bsum, babs=babs)
            assert part is None
            iv = torch.int32 if dtype == torch.float32 else torch.int16
            assert torch.equal(y.view(iv), ref_out[0].view(iv))  # bit-identical, NaN included
            assert res[0].item() == 0 and res[1].item() == 0
            assert res[2].item() == pytest.approx(ref, rel=1e-3, abs=0.05)
            assert (res[2].item() > 10) == (fault is not None)
            _, cnt = ta._workspace[x.device]
            assert int(cnt.abs().sum().item()) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_monitor_inkernel_path(dtype):
    m, x = _model(dtype)
    log = EventLog()
    mon = ABFTMonitor(m, log, fused=True, check_store=False, name="fused", deferred=True)
    mon.start_calibration()
    with torch.no_grad():
        for s in range(10):
            m(torch.randint(0, 200, (2, 16), device=DEV, generator=torch.Generator(DEV).manual_seed(s)))
    taus = mon.finish_calibration()
    assert set(taus) == {n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    with torch.no_grad():
        m(x)
    mon.flush()
    assert log.events == []
    f = Fault("accumulator", "blocks.1.fc2", flat_index=50, bit=28, kfrac=0.5)
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    mon.flush()
    assert f.fired and log.detectors() == {"fused"}
    assert [e.module_name for e in log.events] == ["blocks.1.fc2"]
    log.clear()
    with torch.no_grad():  # the next clean pass is clean again
        m(x)
    mon.flush()
    assert log.events == []


def test_check_off_gives_same_output():
    x, w, b = _rand(50, 64, 40, torch.bfloat16)
    c, cabs = ta.column_sums(w)
    y1 = ta.abft_linear(x, w, b, c, cabs, config=SMALL)[0]
    y2 = ta.abft_linear(x, w, b, check=False, config=SMALL)[0]
    assert torch.equal(y1, y2)


def test_strided_input():
    x, w, b = _rand(40, 64, 48, torch.float32)
    xt = x.t().contiguous().t()  # same values, column-major strides
    c, cabs = ta.column_sums(w)
    y1 = ta.abft_linear(x, w, b, c, cabs, config=SMALL)[0]
    y2 = ta.abft_linear(xt, w, b, c, cabs, config=SMALL)[0]
    assert torch.allclose(y1, y2, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_injected_high_bit_flip_detected_and_localized(dtype):
    x, w, b = _rand(70, 96, 130, dtype)
    c, cabs = ta.column_sums(w)
    clean = ta.abft_linear(x, w, b, c, cabs, config=SMALL)
    for bit in (31, 30, 29, 27, 24, 22):
        out = ta.abft_linear(x, w, b, c, cabs, config=SMALL, fault=ta.AccFault(5, 40, bit, 1.0))
        r = _ratio(x, w, b, out)
        assert r[5].item() > 10, (bit, r[5].item())
        others = torch.cat([r[:5], r[6:]])
        assert others.max().item() < 0.5
        changed = (out[0].float() != clean[0].float()).nonzero().tolist()
        assert changed == [[5, 40]]  # the flip touched exactly one output element


def test_sign_bit_31_and_mid_k_flip():
    x, w, b = _rand(64, 128, 64, torch.float32)
    c, cabs = ta.column_sums(w)
    clean = ta.abft_linear(x, w, b, c, cabs, config=SMALL)[0]
    out = ta.abft_linear(x, w, None, c, cabs, config=SMALL, fault=ta.AccFault(3, 9, 31, 1.0))
    # with no bias, a sign flip after the last K step negates the element exactly
    nob = ta.abft_linear(x, w, None, c, cabs, config=SMALL)[0]
    assert out[0][3, 9].item() == -nob[3, 9].item()
    mid = ta.abft_linear(x, w, b, c, cabs, config=SMALL, fault=ta.AccFault(3, 9, 30, 0.4))
    assert not torch.isfinite(mid[0][3, 9]) or (mid[0][3, 9] - clean[3, 9]).abs().item() > 1


def test_tf32_rounding_keeps_checksum_exact():
    x, w, b = _rand(64, 96, 80, torch.float32)
    c, cabs = ta.column_sums(w, tf32=True)
    out = ta.abft_linear(x, w, b, c, cabs, tf32=True, config=SMALL)
    assert _ratio(x, w, b, out).max().item() < 0.5
    ref = ta.round_tf32_torch(x) @ ta.round_tf32_torch(w).t() + b
    assert torch.allclose(out[0], ref, atol=1e-4)


def test_round_tf32_torch():
    v = torch.tensor([1.0, 1.0 + 2 ** -11, 1.0 + 2 ** -10 + 2 ** -11, -3.0000002])
    r = ta.round_tf32_torch(v)
    assert r[0].item() == 1.0
    assert r[1].item() == 1.0 + 2 ** -10  # tie rounds away from zero
    assert r[2].item() == 1.0 + 2 ** -9
    assert r[3].item() == -3.0


def _model(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    m = TinyGPT(vocab=200, d=64, layers=2, heads=2, ctx=16).to(DEV, dtype).eval()
    return m, torch.randint(0, 200, (2, 16), device=DEV)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_monitor_same_output_no_false_alarms_catches_faults(dtype):
    m, x = _model(dtype)
    with torch.no_grad():
        ref = m(x).float()
    log = EventLog()
    mon = ABFTMonitor(m, log, fused=True, check_store=True, name="fused", deferred=True)
    mon.start_calibration()
    with torch.no_grad():
        for s in range(10):
            m(torch.randint(0, 200, (2, 16), device=DEV, generator=torch.Generator(DEV).manual_seed(s)))
    mon.finish_calibration()
    with torch.no_grad():
        out = m(x).float()
    mon.flush()
    assert log.events == []
    tol = 1e-4 if dtype == torch.float32 else 0.1
    assert (out - ref).abs().max().item() < tol * (1 + ref.abs().max().item())
    # accumulator fault: caught by the accumulator check, not by the store check
    f = Fault("accumulator", "blocks.0.fc1", flat_index=77, bit=27, kfrac=0.0)
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    mon.flush()
    assert f.fired and log.detectors() == {"fused"}
    assert log.events[0].module_name == "blocks.0.fc1"
    log.clear()
    # fault after the store (old injector): caught by the store check only
    f = Fault("activation", "blocks.1.proj", flat_index=5, bit=13 if dtype == torch.bfloat16 else 29)
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    mon.flush()
    assert log.detectors() == {"fused_store"}
    log.clear()
    # monitor removal restores the normal nn.Linear forward
    mon.remove()
    assert "forward" not in m.blocks[0].fc1.__dict__
    with torch.no_grad():
        assert (m(x).float() - ref).abs().max().item() < 1e-6 + (0 if dtype == torch.float32 else 1e-9)


def test_fused_training_gradients_match():
    torch.manual_seed(0)
    m1 = TinyGPT(vocab=50, d=32, layers=1, heads=2, ctx=8).to(DEV)
    m2 = TinyGPT(vocab=50, d=32, layers=1, heads=2, ctx=8).to(DEV)
    m2.load_state_dict(m1.state_dict())
    ABFTMonitor(m2, EventLog(), fused=True, tf32=False)
    x = torch.randint(0, 50, (2, 8), device=DEV)
    y = torch.randint(0, 50, (2, 8), device=DEV)
    for m in (m1, m2):
        F.cross_entropy(m(x).reshape(-1, 50), y.reshape(-1)).backward()
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), n


def test_random_accumulator_faults_fire():
    m, x = _model()
    ABFTMonitor(m, EventLog(), fused=True)
    sizes = output_sizes(m, x)
    rng = random.Random(0)
    for _ in range(10):
        f = random_fault(m, "accumulator", rng, sizes)
        assert 0 <= f.bit < 32 and 0 <= f.kfrac < 1
        with FaultInjector(m, f), torch.no_grad():
            m(x)
        assert f.fired


def test_accumulator_fault_needs_fused_monitor():
    m, x = _model()
    with pytest.raises(RuntimeError):
        with FaultInjector(m, Fault("accumulator", "head", 0, 30)):
            pass


def test_flush_with_checks_off_does_not_fail():
    # no result buffer exists when every layer ran with the kernel check off
    m = torch.nn.Linear(32, 16).to(DEV)
    log = EventLog()
    mon = ABFTMonitor(m, log, fused=True, deferred=True)
    mon.kernel_check = False
    with torch.no_grad():
        m(torch.randn(4, 32, device=DEV))
    mon.flush()
    assert log.events == []


@pytest.mark.skipif(ta.INTERPRET or not torch.cuda.is_available(), reason="the direct launch is GPU only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_direct_launch_gives_the_same_bits_as_triton_dispatch(dtype, monkeypatch):
    # odd offsets make pointers that are not 16-byte aligned: they must not reuse a
    # kernel compiled for aligned pointers
    for M, K, N, off in [(257, 96, 130, 1), (128, 64, 64, 0), (64, 128, 48, 3)]:
        g = torch.Generator().manual_seed(M)
        x = torch.randn(M * K + off, generator=g).to(DEV, dtype)[off:].view(M, K)
        w = (torch.randn(N, K, generator=g) / K ** 0.5).to(DEV, dtype)
        b = torch.randn(N, generator=g).to(DEV, dtype)
        c, cabs = ta.column_sums(w)
        bf = b.float()
        for kw in (dict(), dict(fault=ta.AccFault(M // 3, N // 5, 28, 0.5)),
                   dict(slot=2, bsum=bf.sum().reshape(1), babs=bf.abs().sum().reshape(1))):
            outs = []
            for fast in (False, True, True):  # the second fast call uses the cached kernel
                monkeypatch.setattr(ta, "FAST_LAUNCH", fast)
                res = torch.zeros(4, device=DEV)
                extra = dict(res=res) if "slot" in kw else {}
                out = ta.abft_linear(x, w, b, c, cabs, **kw, **extra)
                outs.append([t for t in out if t is not None] + [res])
            for other in outs[1:]:
                assert all(torch.equal(p, q) for p, q in zip(outs[0], other)), (M, K, N, off, list(kw))
    keys = list(ta._compiled)
    assert len({k[5] for k in keys}) > 1  # aligned and unaligned pointers have separate entries


def test_inkernel_monitor_adds_no_hooks_and_reuses_its_kernel_arguments():
    m = torch.nn.Sequential(torch.nn.Linear(32, 16), torch.nn.Linear(16, 8)).to(DEV)
    mon = ABFTMonitor(m, EventLog(), fused=True, deferred=True)
    assert mon.handles == [] and not m[0]._forward_hooks
    x = torch.randn(4, 32, device=DEV)
    with torch.no_grad():
        m(x)
    kw = mon.state["0"]["kw"][1]
    with torch.no_grad():
        m(x)
    assert mon.state["0"]["kw"][1] is kw
    mon.kernel_check = False  # rebuilt when the settings change
    with torch.no_grad():
        m(x)
    assert mon.state["0"]["kw"][1] is not kw and not mon.state["0"]["kw"][1]["check"]
    store = ABFTMonitor(torch.nn.Linear(8, 8).to(DEV), EventLog(), fused=True, check_store=True)
    assert len(store.handles) == 1


@pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA streams")
def test_two_streams_on_one_gpu_do_not_share_the_tile_counters():
    """Two layers at once on two streams: no false alarm, and the check still works afterwards."""
    layers = []
    for K, N in ((1024, 2048), (2048, 1024)):
        x, w, _ = _rand(1024, K, N, torch.bfloat16)
        c, cabs = ta.column_sums(w)
        res = torch.zeros(1, device=DEV)
        ta.abft_linear(x, w, None, c, cabs, res=res)  # tunes the kernel
        layers.append((x, w, c, cabs, 8 * res.item()))

    def run(stream, layer, res):
        x, w, c, cabs, _ = layer
        with torch.cuda.stream(stream):
            for _ in range(200):
                ta.abft_linear(x, w, None, c, cabs, res=res)

    streams = [torch.cuda.Stream() for _ in layers]
    for _ in range(10):
        results = [torch.zeros(1, device=DEV) for _ in layers]
        torch.cuda.synchronize()
        threads = [threading.Thread(target=run, args=a) for a in zip(streams, layers, results)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        torch.cuda.synchronize()
        for res, layer in zip(results, layers):
            assert 0 < res.item() <= layer[4]
    assert not any(cnt.any() for _, cnt in ta._workspace.values())
    x, w, c, cabs, limit = layers[0]
    for row in range(0, 1024, 64):
        for stream in (*streams, torch.cuda.default_stream()):
            res = torch.zeros(1, device=DEV)
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                ta.abft_linear(x, w, None, c, cabs, res=res, fault=ta.AccFault(row, 4, 29))
            torch.cuda.synchronize()
            assert res.item() > limit


@pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA graphs")
@pytest.mark.parametrize("side_stream", [False, True])
def test_a_captured_graph_leaves_the_shared_workspace_alone(side_stream, monkeypatch):
    """Memory allocated while a graph is captured belongs to the graph, not to later eager calls.

    make_graphed_callables warms up on a stream of its own.
    """
    monkeypatch.setattr(ta, "_workspace", {})
    x, w, _ = _rand(256, 128, 64, torch.bfloat16)
    c, cabs = ta.column_sums(w)
    res = torch.zeros(1, device=DEV)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream() if side_stream else torch.cuda.default_stream()):
        ta.abft_linear(x, w, None, c, cabs, res=res)
    torch.cuda.synchronize()
    want, before = res.item(), {k: v[0].data_ptr() for k, v in ta._workspace.items()}
    res.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ta.abft_linear(x, w, None, c, cabs, res=res)
    assert {k: v[0].data_ptr() for k, v in ta._workspace.items()} == before
    for _ in range(3):
        res.zero_()
        graph.replay()
        assert res.item() == want


@pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA graphs")
def test_a_graph_replay_after_a_larger_layer_writes_only_its_own_memory(monkeypatch):
    """The graph keeps its buffer's address: if that is freed, a replay writes over whatever is there next."""
    monkeypatch.setattr(ta, "_workspace", {})
    x, w, _ = _rand(1024, 1024, 2048, torch.bfloat16)
    c, cabs = ta.column_sums(w)
    res = torch.zeros(1, device=DEV)
    ta.abft_linear(x, w, None, c, cabs, res=res)
    want, old = res.item(), [(t.data_ptr(), t.numel()) for t in next(iter(ta._workspace.values()))]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ta.abft_linear(x, w, None, c, cabs, res=res)
    x2, w2, _ = _rand(4096, 1024, 4096, torch.bfloat16)
    ta.abft_linear(x2, w2, None, *ta.column_sums(w2), res=torch.zeros(1, device=DEV))
    assert ta._workspace[x.device][0].data_ptr() != old[0][0]  # it did grow
    user = [torch.full((n,), 7, device=DEV, dtype=torch.int32) for _, n in old for _ in range(4)]
    torch.cuda.synchronize()
    res.zero_()
    graph.replay()
    assert res.item() == want
    assert all((u == 7).all() for u in user)


@pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA graphs")
def test_a_graph_replay_can_overlap_with_other_checked_layers():
    """One graph replays on its own stream while the default stream runs another layer."""
    layers = []
    for K, N in ((1024, 2048), (2048, 1024)):
        x, w, _ = _rand(1024, K, N, torch.bfloat16)
        c, cabs = ta.column_sums(w)
        res = torch.zeros(1, device=DEV)
        ta.abft_linear(x, w, None, c, cabs, res=res)
        layers.append((x, w, c, cabs, 8 * res.item()))

    def run(layer, res, **kw):
        x, w, c, cabs, _ = layer
        for _ in range(20):
            ta.abft_linear(x, w, None, c, cabs, res=res, **kw)

    res_graph, res_bad = torch.zeros(1, device=DEV), torch.zeros(1, device=DEV)
    graph, bad = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(layers[0], res_graph)
    run(layers[0], res_bad, fault=ta.AccFault(5, 4, 29))  # compile the kernel with a fault first
    with torch.cuda.graph(bad):
        run(layers[0], res_bad, fault=ta.AccFault(5, 4, 29))
    stream = torch.cuda.Stream()
    for _ in range(10):
        res_graph.zero_()
        res = torch.zeros(1, device=DEV)
        torch.cuda.synchronize()
        for _ in range(10):
            with torch.cuda.stream(stream):
                graph.replay()
            run(layers[1], res)
        torch.cuda.synchronize()
        assert 0 < res_graph.item() <= layers[0][4]
        assert 0 < res.item() <= layers[1][4]
    assert not any(cnt.any() for _, cnt in ta._workspace.values())
    res_bad.zero_()
    bad.replay()
    assert res_bad.item() > layers[0][4]  # the check in a graph still works


@pytest.mark.skipif(DEV.type != "cuda", reason="needs CUDA graphs")
def test_flush_reads_the_results_of_a_replayed_graph():
    """A replay runs no Python, so the monitor cannot know that there is something to read."""
    model = torch.nn.Sequential(torch.nn.Linear(256, 256)).to(DEV, torch.bfloat16)
    weight = model[0].weight.detach()
    good = weight.clone()
    x = torch.randn(256, 256, device=DEV, dtype=torch.bfloat16)
    log = EventLog()
    mon = ABFTMonitor(model, log, fused=True)

    def capture():
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            model(x)
        mon.flush()
        return graph

    def events(graph):
        before = len(log.events)
        graph.replay()
        mon.flush()
        return len(log.events) - before

    mon.start_calibration()
    with torch.no_grad():
        model(x)
    mon.finish_calibration()
    graph = capture()
    assert events(graph) == 0
    weight[3, 5] += 100  # a weight goes bad in memory
    assert events(graph) == 1
    assert events(graph) == 1  # and again on the next replay
    weight.copy_(good)
    assert events(graph) == 0
    weight.mul_(1.1)  # an optimizer step
    mon.refresh(model)
    assert events(graph) == 0  # the graph uses the new checksums
    weight[3, 5] += 100
    assert events(graph) == 1
    weight[3, 5] -= 100
    mon.refresh(model)
    assert events(capture()) == 0
