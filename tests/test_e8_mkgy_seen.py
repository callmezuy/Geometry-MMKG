"""
E8a (scripts/e8_mkgy_seen.py): per-query seen / new cells on MKG-Y and the pre-registered test D
(docs/superpowers/specs/2026-12-01-e8-id-models-design.md, sections 5.1, 6.1, 9).
Run from Code/:  python tests/test_e8_mkgy_seen.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e6_summary as e6  # noqa: E402
import e8_mkgy_seen as e8  # noqa: E402


def test_query_cells():
    keys = np.array([[0, 0, 1], [0, 1, 9], [9, 0, 1], [8, 2, 9]])
    seen = np.zeros(10, bool)
    seen[[0, 1]] = True
    known_seen, answer_seen = e8.query_cells(keys, seen)
    # queries are [tail queries..., head queries...]; tail: known = h, answer = t; head: known = t, answer = h
    assert known_seen.tolist() == [True, True, False, False] + [True, False, True, False]
    assert answer_seen.tolist() == [True, False, True, False] + [True, True, False, False]
    rh, rt = np.array([1., 2., 3., 4.]), np.array([5., 6., 7., 8.])
    assert e8.query_rr(rh, rt).tolist() == (1 / np.array([5., 6., 7., 8., 1., 2., 3., 4.])).tolist()


def test_cell_names():
    ks = np.array([True, True, False, False])
    an = np.array([True, False, True, False])
    assert e8.cell_names(ks, an).tolist() == ["seen/seen", "seen/new", "new/seen", "new/new"]


def test_random_mrr():
    # 4 candidates after filtering: E[1/rank] = (1 + 1/2 + 1/3 + 1/4) / 4
    assert abs(e8.random_rr(np.array([4]))[0] - (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4) < 1e-12


def test_filtered_candidates():
    keys = np.array([[0, 0, 1], [0, 0, 2]])
    true = {(0, 0): {1, 2}}
    n = e8.filtered_candidates(keys, true, n_ent=5)
    # tail queries: answer 1 (other true 2 filtered) -> 4 candidates; head queries (?, 0, 1): heads {0} -> 5
    assert n.tolist() == [4, 4, 5, 5]


def test_d_uses_the_stratified_bootstrap():
    rng = np.random.default_rng(0)
    rr_m = rng.random(3000)
    rr_g = rr_m - 0.0 + 0.001 * rng.standard_normal(3000)
    sel = np.zeros(3000, bool)
    sel[:2000] = True
    st = e8.d_stat(rr_m, rr_g, sel, n_boot=300)
    assert (st["D"], st["lo"], st["hi"]) == e6.diff_bootstrap(rr_m - rr_g, sel, n_boot=300)
    assert st["lo"] < 0 < st["hi"] and st["verdict"] == "equal"
    rr_m2 = rr_m.copy()
    rr_m2[~sel] -= 0.2                                   # the ID model collapses on the new queries
    st = e8.d_stat(rr_m2, rr_g, sel, n_boot=300)
    assert st["D"] > 0.15 and st["lo"] > 0 and st["verdict"] == "yes"


def test_reading():
    assert e8.read_e8a({"run A": "yes", "run B": "yes"})[0] == "visual example"
    assert e8.read_e8a({"run A": "yes", "run B": "unclear"})[0] == "report as is"
    assert e8.read_e8a({"run A": "equal", "run B": "equal"})[0] == "report as is"


def test_rank_files_must_share_triples():
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.csv"), os.path.join(d, "b.csv")
        open(a, "w").write("h_id,r_id,t_id,rank_head,rank_tail\n0,0,1,1,2\n2,0,3,1.5,4\n")
        open(b, "w").write("h_id,r_id,t_id,rank_head,rank_tail\n2,0,3,1,1\n0,0,1,3,3\n")
        keys, rh, rt = e8.read_sorted(a)
        assert keys.tolist() == [[0, 0, 1], [2, 0, 3]] and rh.tolist() == [1.0, 1.5]
        e8.check_same([e8.read_sorted(a), e8.read_sorted(b)])
        open(b, "w").write("h_id,r_id,t_id,rank_head,rank_tail\n0,0,1,3,3\n")
        try:
            e8.check_same([e8.read_sorted(a), e8.read_sorted(b)])
            raise AssertionError("different triples must be refused")
        except ValueError as e:
            assert "triple" in str(e)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E8a tests passed")
