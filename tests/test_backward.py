"""ABFTMonitor(check_backward=True): the gradient matmuls of every Linear go
through the checked kernel. Runs on a GPU, or on CPU with TRITON_INTERPRET=1."""
import pytest
import torch
import torch.nn.functional as F

from sdcwatch import ABFTMonitor, EventLog, Fault, FaultInjector
from sdcwatch import triton_abft as ta
from sdcwatch.models import TinyGPT

DEV = torch.device("cuda" if torch.cuda.is_available() and not ta.INTERPRET else "cpu")
pytestmark = pytest.mark.skipif(not ta.available(DEV), reason="needs Triton on CUDA or TRITON_INTERPRET=1")


def _model(seed=0):
    torch.manual_seed(seed)
    return TinyGPT(vocab=50, d=32, layers=1, heads=2, ctx=8).to(DEV)


def _step(m, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 50, (2, 8), generator=g).to(DEV)
    y = torch.randint(0, 50, (2, 8), generator=g).to(DEV)
    m.zero_grad()
    F.cross_entropy(m(x).reshape(-1, 50), y.reshape(-1)).backward()


def test_checked_backward_gives_the_same_gradients():
    m1, m2 = _model(), _model()
    m2.load_state_dict(m1.state_dict())
    ABFTMonitor(m2, EventLog(), fused=True, tf32=False, check_backward=True)
    for m in (m1, m2):
        _step(m)
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), n


def _calibrated(log):
    m = _model()
    mon = ABFTMonitor(m, log, fused=True, tf32=False, check_backward=True, deferred=True)
    mon.start_calibration()
    for s in range(3):
        _step(m, s)
    tau = mon.finish_calibration()
    assert any(k.endswith("#bwd_x") for k in tau) and any(k.endswith("#bwd_w") for k in tau)
    return m, mon


def test_clean_backward_raises_no_events():
    log = EventLog()
    m, mon = _calibrated(log)
    for s in range(3, 6):
        _step(m, s)
    mon.flush()
    assert log.events == []


@pytest.mark.parametrize("kind", ["grad_input", "grad_weight"])
def test_flipped_bit_in_a_gradient_matmul_is_caught_and_localized(kind):
    log = EventLog()
    m, mon = _calibrated(log)
    # blocks.0.fc2: dL/dx is [16, 128], dL/dW is [32, 128]
    f = Fault(kind, "blocks.0.fc2", flat_index=37, bit=30, kfrac=0.5)
    with FaultInjector(m, f):
        _step(m, 9)
    mon.flush()
    assert f.fired
    assert [(e.detector, e.module_name) for e in log.events] == [("abft_bwd", "blocks.0.fc2")]


def test_gradient_faults_need_the_fused_monitor():
    with pytest.raises(ValueError):
        ABFTMonitor(_model(), EventLog(), check_backward=True)
    m = _model()
    with pytest.raises(RuntimeError):
        with FaultInjector(m, Fault("grad_input", "blocks.0.fc2", 0, 30)):
            pass


def test_backward_off_by_default_adds_no_slots():
    m = _model()
    mon = ABFTMonitor(m, EventLog(), fused=True)
    assert not any("#bwd" in k for k in mon._slots)
