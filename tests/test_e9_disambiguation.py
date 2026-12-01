"""
E9 (scripts/e9_disambiguation.py): relation scores, label-free ambiguity, cross-seed binning against regression to the
mean, the D statistic and the pre-registered readings (docs/superpowers/specs/2026-12-01-e9-disambiguation-design.md,
sections 5, 6, 9).
Run from Code/:  python tests/test_e9_disambiguation.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_summary as es  # noqa: E402
import e6_summary as e6  # noqa: E402
import e9_disambiguation as e9  # noqa: E402


def test_scores_rank_and_filter():
    torch.manual_seed(0)
    fused, R = torch.randn(6, 4), torch.randn(5, 4)
    h, t, r = np.array([0, 2]), np.array([1, 3]), np.array([2, 4])
    s = e9.relation_scores(fused, h, t, R, batch=1)
    brute = torch.stack([-(fused[hh] + R - fused[tt]).abs().sum(1) for hh, tt in zip(h, t)])
    assert torch.allclose(s, brute, atol=1e-5)
    rel_filter = {(0, 1): {2, 3}, (2, 3): {4}}
    m = e9.filter_scores(s, h, t, r, rel_filter)
    assert m[0, 3] == -np.inf and m[0, 2] == s[0, 2] and torch.isfinite(m[1]).all()
    ranks = e9.true_ranks(m, r)
    for i in range(2):
        keep = torch.isfinite(m[i])
        assert ranks[i] == 1 + int(((m[i] > m[i, r[i]]) & keep).sum())


def test_gap_is_label_free():
    s = torch.tensor([[0.0, -1.0, -0.2, -5.0], [3.0, 2.5, 1.0, 0.0]])
    m = s.clone()
    m[0, 2] = -np.inf                                    # another true relation of the pair, filtered
    g = e9.top_gap(m)
    assert np.allclose(g, [1.0, 0.5])
    # changing which relation is the label does not change the gap (the label is not used)
    assert np.allclose(e9.top_gap(m), g)


def test_terciles():
    g = np.array([5, 1, 3, 2, 4, 6, 0.5, 7, 8])
    lab = e9.terciles(g)
    assert lab.tolist() == [1, 0, 1, 0, 1, 2, 0, 2, 2]          # 0 = ambiguous (smallest gaps), 2 = confident


def test_rotations_never_measure_on_the_binning_seed():
    for b, others in e9.rotations((42, 43, 44)):
        assert b not in others and len(others) == 2
    assert [b for b, _ in e9.rotations((42, 43, 44))] == [42, 43, 44]


def test_d_uses_the_stratified_bootstrap():
    rng = np.random.default_rng(1)
    d = 0.001 * rng.standard_normal(3000)
    lab = np.repeat([0, 1, 2], 1000)
    st = e9.d_stat(d, lab, n_boot=300)
    keep = lab != 1
    assert (st["D"], st["lo"], st["hi"]) == e6.diff_bootstrap(d[keep], lab[keep] == 0, n_boot=300)
    assert st["lo"] < 0 < st["hi"]
    d2 = d + 0.02 * (lab == 0)
    st = e9.d_stat(d2, lab, n_boot=300)
    assert st["lo"] > 0


def test_cross_seed_binning_avoids_regression_to_the_mean():
    """Two identical models (A, B), three seeds of independent noise. Binning on B's own seed and measuring on that
    same seed makes A look better on the ambiguous bin; binning on one seed and measuring on the others does not."""
    rng = np.random.default_rng(2)
    n = 6000
    base = rng.random(n)
    rr = {m: {s: np.clip(base + 0.3 * rng.standard_normal(n), 0, 1) for s in (42, 43, 44)} for m in ("A", "B")}
    gap = {s: rr["B"][s] + 0.05 * rng.standard_normal(n) for s in (42, 43, 44)}   # B's confidence tracks B's own RR
    lab = e9.terciles(gap[42])
    same = e9.d_stat(rr["A"][42] - rr["B"][42], lab, n_boot=300)
    assert same["D"] > 0.05 and same["lo"] > 0                                     # the bias the design avoids
    cross = e9.d_stat(e9.cross_seed_delta(rr["A"], rr["B"], (43, 44)), lab, n_boot=300)
    assert cross["lo"] < 0 < cross["hi"]


def test_readings():
    vrd = es.VRD_SETS
    assert e9.read_e9({d: ("yes", "yes") for d in vrd})[0] == "disambiguates"
    assert e9.read_e9({d: ("equal", "yes") for d in vrd})[0] == "helps ambiguous, not more"
    assert e9.read_e9({d: ("unclear", "equal") for d in vrd})[0] == "no disambiguation"
    assert e9.read_e9({vrd[0]: ("yes", "yes"), vrd[1]: ("unclear", "unclear")})[0] == "inconsistent"
    assert e9.read_e9({vrd[0]: ("yes (negative)", "yes"), vrd[1]: ("yes", "yes")})[0] == "negative"
    assert e9.read_e9({vrd[0]: ("yes", "yes")})[0] == "incomplete"


def test_check_against_e3():
    assert e9.check_ranks(np.array([1, 2, 3]), np.array([1, 2, 3]), 0.6111, 0.6111)[0]
    assert e9.check_ranks(np.array([1, 2, 4]), np.array([1, 2, 3]), 0.60, 0.6111)[0] is False   # MRR off
    assert e9.check_ranks(np.array([1, 2, 5]), np.array([1, 2, 3]), 0.6111, 0.6111)[0] is False  # a rank off by 2


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E9 tests passed")
