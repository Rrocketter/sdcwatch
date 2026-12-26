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
