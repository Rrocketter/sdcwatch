"""Where and how the self-test flips a bit. Runs on CPU in a second, no Triton needed."""
import pytest
import torch

from sdcwatch.backends import TorchBackend, TritonBackend
from sdcwatch.healthcheck import DTYPES, PATTERNS, _inject_plan, make_cases


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_selftest_flip_shrinks_the_output_on_the_accumulator_checks(dtype):
    """A flip that makes an output huge would pass even a loose limit. The Triton
    backend (and the torch backend in fp32) must flip a bit that makes the output
    nearly vanish, the case the 0.1.0 limit missed on real GPUs."""
    cases = make_cases(256, [dtype], list(PATTERNS))
    backends = [TritonBackend()] + ([TorchBackend("cpu")] if dtype == "fp32" else [])
    for be in backends:
        plan = _inject_plan(cases, be)
        assert len(plan) == len(PATTERNS)
        for i, f in plan.items():
            c = cases[i]
            y = (c.x[f.row].double() @ c.w.double().t())[f.col].float().reshape(1)
            assert f.col == int((c.x[f.row].double() @ c.w.double().t()).abs().argmax())
            flipped = (y.view(torch.int32) ^ (1 << f.bit)).view(torch.float32)
            assert flipped.abs().item() < y.abs().item() * 2.0 ** -31, (be.name, c.label, f)


def test_torch_backend_16_bit_flip_makes_the_output_larger():
    for dtype in ("bf16", "fp16"):
        cases = make_cases(256, [dtype], list(PATTERNS))
        for i, f in _inject_plan(cases, TorchBackend("cpu")).items():
            c = cases[i]
            y = (c.x[f.row].double() @ c.w.double().t())[f.col].to(c.x.dtype).reshape(1)
            flipped = (y.view(torch.int16) ^ (1 << f.bit)).view(c.x.dtype)
            big = flipped.float().abs().item()
            assert not big < float("inf") or big > 4 * y.float().abs().item(), (c.label, f)  # inf, NaN or larger
