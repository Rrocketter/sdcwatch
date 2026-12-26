"""The V-ABFT threshold in benchmarks/compare_vabft.py must match the numbers in the paper."""
import importlib.util
import pathlib

import pytest
import torch

_p = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "compare_vabft.py"
_s = importlib.util.spec_from_file_location("compare_vabft", _p)
cv = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cv)


# arXiv:2602.08043, table 5: FP32, U(-1,1). The printed thresholds fit the GPU e_max of table 7
# (5.0e-9 sqrt(N) + 1.2e-7) within a few percent, not the constant CPU value of 4e-7.
@pytest.mark.parametrize("n,paper", [(128, 9.19e-5), (256, 2.09e-4), (512, 4.93e-4), (1024, 1.19e-3)])
def test_threshold_matches_table_5(n, paper):
    torch.manual_seed(0)
    e_max = 5.0e-9 * n ** 0.5 + 1.2e-7
    t = [e_max * float(cv.vabft_bound(torch.rand(n, n) * 2 - 1, torch.rand(n, n) * 2 - 1).mean()) for _ in range(5)]
    assert sum(t) / 5 == pytest.approx(paper, rel=0.05)


# table 6: BF16, U(0,1), GPU e_max 8e-3
@pytest.mark.parametrize("n,paper", [(128, 4.05e1), (512, 5.85e2), (1024, 2.27e3)])
def test_threshold_matches_table_6(n, paper):
    torch.manual_seed(0)
    t = 8e-3 * float(cv.vabft_bound(torch.rand(n, n), torch.rand(n, n)).mean())
    assert t == pytest.approx(paper, rel=0.05)


def test_fault_changes_only_the_hit_tile():
    x, w = cv.make_pair("U(-1,1)", 128, torch.bfloat16, 1, torch.device("cpu"))
    c = cv.Case(x, w, "torch")
    part, visible = c.fault(3, 70, 30, 1.0)
    assert visible
    assert (part != c.part[3]).nonzero().flatten().tolist() == [70 // 64]


# The triton path on a real GPU. The CPU interpreter does not show real tile shapes, fused math or races.
gpu = pytest.mark.skipif(not torch.cuda.is_available() or not cv.ta.available(torch.device("cuda")),
                         reason="needs Triton and a GPU")
gpu_cases = pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])


def _gpu_case(dtype, dist="N(1,1)", size=1024):
    x, w = cv.make_pair(dist, size, cv.DTYPES[dtype], 1, torch.device("cuda"))
    return x, w, cv.Case(x, w, "triton")


@gpu
@gpu_cases
def test_gpu_clean_runs_repeat_exactly(dtype):
    x, w, first = _gpu_case(dtype)
    want = first.diffs(first.part)
    for _ in range(5):
        again = cv.Case(x, w, "triton")
        assert torch.equal(again.y, first.y)
        for a, b in zip(again.diffs(again.part), want):
            assert torch.equal(a, b)


@gpu
@gpu_cases
@pytest.mark.parametrize("dist", list(cv.DISTS))
def test_gpu_ratio_matches_the_backend(dtype, dist):
    from sdcwatch.backends.base import InjectedFault
    from sdcwatch.backends.triton_gpu import TritonBackend
    x, w, c = _gpu_case(dtype, dist)
    backend = TritonBackend()
    state = backend.prepare(w)
    y, ratio = backend.checked_matmul(x, w, state)
    assert torch.equal(y, c.y)
    # A clean ratio is only rounding noise, and the script adds the tile sums in another order than
    # the kernel does. On an A4000 the two were within 13% of each other, in both directions.
    assert float(c.diffs(c.part)[0].max()) == pytest.approx(ratio, rel=0.25)
    # A large fault drowns the noise, so here any difference in the formula would show.
    row, bit = 5, 27
    col = int(c.y[row].float().abs().argmax())
    _, ratio = backend.checked_matmul(x, w, state, InjectedFault(row, col, bit))
    part, _ = c.fault(row, col, bit, 1.0)
    assert ratio > 100 and float(c.diffs(part, row)[0]) == pytest.approx(ratio, rel=1e-5)


@gpu
@gpu_cases
@pytest.mark.parametrize("row,col,bit,frac", [(3, 70, 30, 1.0), (1023, 1023, 22, 0.5), (500, 0, 31, 0.9)])
def test_gpu_fault_changes_only_the_hit_row_and_tile(dtype, row, col, bit, frac):
    x, w, c = _gpu_case(dtype)
    y, part, exp, bound, _ = cv.ta.abft_linear(x, w, None, c.c, c.cabs, config=cv.check_config(),
                                               fault=cv.ta.AccFault(row, col, bit, frac))
    assert (part != c.part).nonzero().tolist() == [[row, col // c.tile]]
    assert (y != c.y).nonzero().tolist() == [[row, col]]
    assert torch.equal(exp.sum(1), c.exp) and torch.equal(bound.sum(1), c.bound)
    hit, visible = c.fault(row, col, bit, frac)
    assert visible and torch.equal(hit, part[row])
