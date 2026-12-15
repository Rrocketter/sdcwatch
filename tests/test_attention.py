"""AttentionCheck: sampled recompute of scaled_dot_product_attention. CPU, or a GPU if present."""
import pytest
import torch
import torch.nn.functional as F

from sdcwatch import AttentionCheck, EventLog, flip_bit
from sdcwatch.models import TinyGPT

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _qkv(b=2, h=4, L=16, S=16, e=8, hk=None, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, h, L, e, generator=g).to(DEV, dtype)
    k = torch.randn(b, hk or h, S, e, generator=g).to(DEV, dtype)
    v = torch.randn(b, hk or h, S, e, generator=g).to(DEV, dtype)
    return q, k, v


@pytest.mark.parametrize("kw", [dict(), dict(is_causal=True), dict(scale=0.3), dict(mask="bool"), dict(mask="float"),
                                dict(gqa=True), dict(L=8, S=16, is_causal=True)])
def test_clean_calls_score_a_few_units_of_rounding(kw):
    kw = dict(kw)
    L, S = kw.pop("L", 16), kw.pop("S", 16)
    gqa = kw.pop("gqa", False)
    q, k, v = _qkv(L=L, S=S, hk=2 if gqa else None)
    mask = kw.pop("mask", None)
    if mask == "bool":
        kw["attn_mask"] = torch.rand(L, S, generator=torch.Generator().manual_seed(1)).to(DEV) > 0.3
    elif mask == "float":
        kw["attn_mask"] = torch.randn(2, 1, L, S, generator=torch.Generator().manual_seed(1)).to(DEV)
    if gqa:
        kw["enable_gqa"] = True
    log = EventLog()
    with AttentionCheck(log, tau=64.0, deferred=True) as chk:
        for _ in range(8):  # every (batch, head) slice once
            F.scaled_dot_product_attention(q, k, v, **kw)
        ratios = [r.item() for *_, r in chk._pending]
    assert chk.checked == 8 and chk.skipped == 0
    assert max(ratios) < 16, ratios
    assert log.events == []


def _faulty_sdpa(orig, slice_index):
    """An attention kernel that gets one (batch, head) slice wrong: one flipped exponent bit."""
    def sdpa(q, k, v, *a, **kw):
        out = orig(q, k, v, *a, **kw).contiguous()  # a model's output can be a strided view
        b, h = divmod(slice_index, out.shape[1])
        flip_bit(out[b, h], 3, 27 if out.dtype == torch.float32 else 12)
        return out
    return sdpa


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_bad_slice_is_caught_when_the_sample_reaches_it(dtype, monkeypatch):
    monkeypatch.setattr(F, "scaled_dot_product_attention", _faulty_sdpa(F.scaled_dot_product_attention, 5))
    q, k, v = _qkv(dtype=dtype)
    log = EventLog()
    with AttentionCheck(log, deferred=True):
        for i in range(8):
            F.scaled_dot_product_attention(q, k, v)
            if i < 5:
                assert log.events == []
    assert len(log.events) == 1 and log.events[0].detector == "attn"


def test_calibration_sets_a_limit_per_site_and_catches_a_fault_in_a_model(monkeypatch):
    torch.manual_seed(0)
    m = TinyGPT(vocab=50, d=32, layers=2, heads=4, ctx=8).to(DEV).eval()
    x = torch.randint(0, 50, (2, 8), device=DEV)
    log = EventLog()
    chk = AttentionCheck(log, deferred=True)
    chk.start_calibration()
    with torch.no_grad():
        for _ in range(8):
            m(x)
    tau = chk.finish_calibration()
    assert len(tau) == 1 and chk.checked == 16  # both blocks share one site (same shapes)
    with torch.no_grad():
        for _ in range(8):
            m(x)
    chk.flush()
    assert log.events == []
    chk.remove()
    monkeypatch.setattr(F, "scaled_dot_product_attention", _faulty_sdpa(F.scaled_dot_product_attention, 2))
    chk = AttentionCheck(log, deferred=True)
    chk.site_tau = tau
    with torch.no_grad():
        for _ in range(8):
            m(x)
    chk.remove()
    assert log.events and all(e.detector == "attn" for e in log.events)


def test_remove_restores_the_function_even_after_an_exception():
    orig = F.scaled_dot_product_attention
    with pytest.raises(RuntimeError):
        with AttentionCheck(EventLog()):
            assert F.scaled_dot_product_attention is not orig
            raise RuntimeError("boom")
    assert F.scaled_dot_product_attention is orig
    a, b = AttentionCheck(EventLog()), AttentionCheck(EventLog())
    a.remove()  # out of order: b's wrapper stays, a stops checking and passes calls through
    q, k, v = _qkv()
    F.scaled_dot_product_attention(q, k, v)
    assert a.checked == 0 and b.checked == 1
    b.remove()
    assert F.scaled_dot_product_attention is orig  # a's inert wrapper is unwrapped too


def test_dropout_calls_are_skipped():
    q, k, v = _qkv()
    with AttentionCheck(EventLog()) as chk:
        F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
    assert chk.checked == 0 and chk.skipped == 1


def test_every_checks_one_call_in_k_and_still_covers_every_slice(monkeypatch):
    monkeypatch.setattr(F, "scaled_dot_product_attention", _faulty_sdpa(F.scaled_dot_product_attention, 7))
    q, k, v = _qkv()
    log = EventLog()
    with AttentionCheck(log, deferred=True, every=3) as chk:
        for _ in range(24):
            F.scaled_dot_product_attention(q, k, v)
    assert chk.checked == 8 and len(log.events) == 1
    with pytest.raises(ValueError):
        AttentionCheck(EventLog(), every=0)
