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
    e_max = cv.paper_e_max(n)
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


def test_limit_terms_match_the_formula():
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(5, 40, generator=g) + 0.3, torch.randn(24, 40, generator=g) - 0.1
    drift, rand = cv.limit_terms(x, w)
    n = 24
    mb = [sum(w[:, k].tolist()) / n for k in range(40)]
    vb = [sum((v - mb[k]) ** 2 for v in w[:, k].tolist()) / n for k in range(40)]
    for i in range(5):
        r = x[i].tolist()
        ma = sum(r) / 40
        va = sum((v - ma) ** 2 for v in r) / 40
        want = 2.5 * (n * ma ** 2 * sum(vb) + n ** 2 * va * sum(m * m for m in mb)) ** 0.5 + 2.5 * (n * va * sum(vb)) ** 0.5
        assert float(drift[i]) == pytest.approx(n * abs(ma) * sum(map(abs, mb)), rel=1e-4)
        assert float(rand[i]) == pytest.approx(want, rel=1e-4)


def test_one_extreme_value_inflates_the_limit_less_than_v_abft():
    x, w = cv.make_pair("U(-1,1)", 512, torch.float32, 5, torch.device("cpu"))
    hot = x.clone()
    hot[0, 0] = 100.0
    new = float(sum(cv.limit_terms(hot, w))[0] / sum(cv.limit_terms(x, w))[0])
    old = float(cv.vabft_bound(hot, w)[0] / cv.vabft_bound(x, w)[0])
    assert new < old


def test_new_rules_refuse_the_final_seeds(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["compare_vabft.py", "--new-rules"])
    with pytest.raises(SystemExit):
        cv.main()
    assert "--final-test" in capsys.readouterr().err


def test_new_scores_flag_bad_values():
    coef = dict.fromkeys(cv.FORMS, (1.0, 1.0))
    e = torch.tensor([0.0, float("nan"), float("inf")])
    for size in (1.0, 0.0):  # 0 is a row of zeros: no limit, no difference, no alarm
        t = torch.full((3,), size)
        s = cv.new_scores(e, e[:, None], {f: (t, t) if "full" in f else (t[:, None], t[:, None]) for f in cv.FORMS}, coef)
        for f in cv.FORMS:
            assert s[f].flatten().tolist() == [0.0, float("inf"), float("inf")]


def test_full_row_rule_matches_the_notes():
    e, d, q = torch.tensor([2.0, float("nan"), 0.0]), torch.tensor([1e5, 1.0, 0.0]), torch.tensor([1e4, 1.0, 0.0])
    a, b = 2e-7 + 1.4e-5, 6e-7 + 9.5e-6  # bf16 at K = 2048
    s = cv.full_row_score(e, (d, q), torch.bfloat16, 2048).tolist()
    assert s[0] == pytest.approx(2.0 / (1.5 * a * 1e5 + 3 * b * 1e4), rel=1e-5)
    assert s[1:] == [float("inf"), 0.0]


@pytest.mark.parametrize("flags", [["--full-row"], ["--full-row", "--fresh-seeds", "2", "--dev-seeds"]])
def test_full_row_rule_needs_one_named_seed_set(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["compare_vabft.py", *flags])
    with pytest.raises(SystemExit):
        cv.main()


def test_form_c_terms_match_the_formula():
    x, w = cv.make_pair("heavy tail (t3)", 512, torch.float32, 6, torch.device("cpu"))
    t = cv.Case(x, w, "torch").terms()
    for f, blocks in (("C full", [slice(0, 512)]), ("C 256", [slice(0, 256), slice(256, 512)])):
        for j, sl in enumerate(blocks):
            d, q = (v.view(512, -1)[:, j] for v in t[f])
            xd, wd = x.double(), w[sl].double()
            assert torch.allclose(d.double(), (xd @ wd.sum(0)).abs(), rtol=1e-3, atol=1e-2)
            assert torch.allclose(q.double(), (xd ** 2 @ (wd ** 2).sum(0)).sqrt(), rtol=1e-4)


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
