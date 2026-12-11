import random

import torch
import torch.nn as nn

from sdcwatch import (ABFTMonitor, ActivationStats, CanaryCheck, EventLog, Fault, FaultInjector,
                      WeightFingerprint, flip_bit, output_sizes, random_fault)
from sdcwatch.models import TinyGPT


def test_flip_bit_roundtrip_all_dtypes():
    for dtype, width in [(torch.float32, 32), (torch.float16, 16), (torch.bfloat16, 16)]:
        t = torch.randn(10).to(dtype)
        orig = t.clone()
        for bit in range(width):
            flip_bit(t, 3, bit)
            assert not torch.equal(t.view(-1)[3:4].view(torch.int16 if width == 16 else torch.int32),
                                   orig.view(-1)[3:4].view(torch.int16 if width == 16 else torch.int32))
            flip_bit(t, 3, bit)
            assert torch.equal(t, orig)


def test_sign_bit_flip_negates():
    t = torch.tensor([1.5, -2.0])
    flip_bit(t, 0, 31)
    assert t[0].item() == -1.5


def _model_and_input(seed=0):
    torch.manual_seed(seed)
    m = TinyGPT(vocab=200, d=64, layers=2, heads=2, ctx=16).eval()
    x = torch.randint(0, 200, (2, 16))
    return m, x


def test_abft_no_false_positives_on_clean_runs():
    m, _ = _model_and_input()
    log = EventLog()
    ABFTMonitor(m, log)
    with torch.no_grad():
        for s in range(20):
            torch.manual_seed(100 + s)
            m(torch.randint(0, 200, (2, 16)))
    assert log.events == []


def test_abft_catches_exponent_flip_in_activation():
    m, x = _model_and_input()
    log = EventLog()
    ABFTMonitor(m, log)
    f = Fault("activation", "blocks.0.fc1", flat_index=5, bit=30)  # top exponent bit
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    assert f.fired
    assert "abft" in log.detectors()


def test_abft_catches_weight_flip():
    m, x = _model_and_input()
    log = EventLog()
    ABFTMonitor(m, log)
    f = Fault("weight", "blocks.1.qkv", flat_index=7, bit=29)
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    assert "abft" in log.detectors()


def test_weight_fault_reverted_and_fingerprint():
    m, x = _model_and_input()
    fp = WeightFingerprint(m)
    log = EventLog()
    f = Fault("weight", "head", flat_index=11, bit=1)  # tiny mantissa flip
    with FaultInjector(m, f):
        assert not fp.check(log)
    assert fp.check(EventLog())


def test_canary_catches_weight_flip():
    m, x = _model_and_input()
    c = CanaryCheck(m, x)
    log = EventLog()
    with FaultInjector(m, Fault("weight", "blocks.0.fc2", flat_index=3, bit=27)):
        assert not c.check(log)
    assert c.check(EventLog())


def test_activation_stats_learn_then_flag_nonfinite():
    m, x = _model_and_input()
    log = EventLog()
    st = ActivationStats(m, log)
    with torch.no_grad():
        for s in range(10):
            torch.manual_seed(s)
            m(torch.randint(0, 200, (2, 16)))
    st.freeze()
    f = Fault("activation", "blocks.0.proj", flat_index=0, bit=30)
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    assert "actstats" in log.detectors()


def test_random_fault_valid():
    m, x = _model_and_input()
    sizes = output_sizes(m, x)
    rng = random.Random(0)
    for kind in ("weight", "activation"):
        for _ in range(20):
            f = random_fault(m, kind, rng, sizes)
            with FaultInjector(m, f), torch.no_grad():
                m(x)


def test_calibrated_abft_more_sensitive_and_no_false_positives():
    m, x = _model_and_input()
    log = EventLog()
    a = ABFTMonitor(m, log, name="cal")
    a.start_calibration()
    with torch.no_grad():
        for s in range(30):
            torch.manual_seed(s)
            m(torch.randint(0, 200, (2, 16)))
    taus = a.finish_calibration()
    assert all(t < 64 for t in taus.values())
    with torch.no_grad():
        for s in range(30):
            torch.manual_seed(1000 + s)
            m(torch.randint(0, 200, (2, 16)))
    assert log.events == []
    f = Fault("activation", "blocks.0.fc1", flat_index=5, bit=21)  # high mantissa bit
    with FaultInjector(m, f), torch.no_grad():
        m(x)
    assert "cal" in log.detectors()


def test_param_digest_detects_any_single_bit_flip():
    from sdcwatch.distributed import param_digest
    m, _ = _model_and_input()
    ref = param_digest(m)
    rng = random.Random(1)
    for _ in range(50):
        name, mod = rng.choice([(n, x) for n, x in m.named_modules() if isinstance(x, nn.Linear)])
        f = Fault("weight", name, flat_index=rng.randrange(mod.weight.numel()), bit=rng.randrange(32))
        with FaultInjector(m, f):
            assert not torch.equal(param_digest(m), ref)
        assert torch.equal(param_digest(m), ref)


def test_deferred_mode_matches_immediate():
    m, x = _model_and_input()
    log = EventLog()
    a = ABFTMonitor(m, log, deferred=True)
    s = ActivationStats(m, log, deferred=True)
    a.start_calibration()
    with torch.no_grad():
        for i in range(10):
            torch.manual_seed(i)
            m(torch.randint(0, 200, (2, 16)))
    a.finish_calibration()
    s.freeze()
    with torch.no_grad():
        m(x)
    a.flush(); s.flush()
    assert log.events == []
    with FaultInjector(m, Fault("activation", "blocks.0.fc1", flat_index=5, bit=30)), torch.no_grad():
        m(x)
    assert log.events == []  # nothing read yet
    a.flush(); s.flush()
    assert {"abft", "actstats"} <= log.detectors()
