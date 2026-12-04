"""
Tuning rules of the baselines NativE / SNAG / MoMoK (scripts/baseline_tune.py).
Run from Code/:  python tests/test_baseline_tune.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import baseline_tune as bt  # noqa: E402


def _close(a, b):
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def _hist(start, step, values):
    return [[start + step * i, v] for i, v in enumerate(values)]


def _fall(first, last, n):
    """n values falling linearly from first to last (inclusive)."""
    return [first + (last - first) * i / (n - 1) for i in range(n)]


def test_grids_contain_author_point():
    for b, s in bt.SPECS.items():
        lr, a2 = s["author"]
        assert any(_close(lr, x) for x in s["lr_grid"]), b
        assert any(_close(a2, x) for x in s["axis2_grid"]), b
        assert all(any(_close(g, x) for x in s["lr_ladder"]) for g in s["lr_grid"]), b
        assert all(any(_close(g, x) for x in s["axis2_ladder"]) for g in s["axis2_grid"]), b
    assert bt.SPECS["native"]["axis2"] == "margin" and bt.SPECS["snag"]["axis2"] == "margin"
    assert bt.SPECS["momok"]["axis2"] == "mu"
    assert bt.SPECS["native"]["author"] == (1e-4, 4) and bt.SPECS["snag"]["author"] == (1e-4, 12)
    assert bt.SPECS["momok"]["author"] == (5e-4, 1e-4)
    assert [s["author_epochs"] for s in (bt.SPECS["native"], bt.SPECS["snag"], bt.SPECS["momok"])] == [1000, 8000, 2000]
    assert [bt.SPECS[b]["valid_every"] for b in ("native", "snag", "momok")] == [50, 100, 100]
    assert bt.SPECS["snag"]["early_stop"] == 10
    assert bt.BUDGET_LADDER == (500, 1000, 2000, 4000, 8000)
    assert bt.OFFICIAL_SEEDS["MKG-Y"] == () and bt.OFFICIAL_SEEDS["FB15k-237-IMG"] == (43, 44)
    assert bt.CELLS["native"]["Spatial-VRD-Trans"] == ("control", "dmean", "dstat")
    assert bt.CELLS["native"]["MKG-Y"] == ("control", "dmean")
    assert bt.CELLS["momok"]["Spatial-VRD-Trans"] == ("control", "dmean")
    assert bt.BUDGETS[("momok", "MKG-Y")] == 4000 and bt.BUDGETS[("native", "FB15k-237-IMG")] == 500
    assert all(b in bt.BUDGET_LADDER for b in bt.BUDGETS.values())
    assert all(d in bt.CELLS[b] for b, d in bt.BUDGETS)


def test_budget_known_values():
    native = [0.3313, 0.3369, 0.3400, 0.3393, 0.3396, 0.3379, 0.3385, 0.3378, 0.3388, 0.3400,
              0.3387, 0.3384, 0.3394, 0.3381, 0.3389, 0.3362, 0.3383, 0.3397, 0.3379, 0.3370]
    r = bt.budget_rule(_hist(50, 50, native), 1000, False)
    assert (r["E"], r["B"], r["converged"], r["lower_bound"]) == (150, 500, True, False), r

    fb = [0.078, 0.272, 0.339, 0.358, 0.3620, 0.3631, 0.362, 0.362, 0.360, 0.359] + _fall(0.358, 0.356, 10)
    r = bt.budget_rule(_hist(100, 100, fb), 2000, False)
    assert (r["E"], r["B"], r["converged"]) == (500, 1000, True), r

    mkg = [0.121, 0.286, 0.325, 0.338, 0.342, 0.345, 0.346, 0.347, 0.3482, 0.3492]
    run5 = _hist(1100, 100, mkg) + _hist(2100, 100, _fall(0.3492, 0.337, 21)[1:])
    assert run5[-1][0] == 4000
    r = bt.budget_rule(run5, 4000, False)
    assert (r["E"], r["B"], r["converged"]) == (1900, 4000, True), r

    run4 = _hist(1100, 100, mkg)
    r = bt.budget_rule(run4, 2000, False)
    assert r["converged"] is False and r["B"] is None and r["E"] == 1900, r
    r = bt.budget_rule(run4, 2000, False, allow_lower_bound=True)
    assert r["B"] == 2000 and r["lower_bound"] is True and r["converged"] is False, r

    # early stop counts as converged even with a late best epoch
    r = bt.budget_rule(_hist(100, 100, [0.1, 0.2, 0.3, 0.31, 0.32]), 500, True)
    assert r["converged"] is True and r["B"] == 1000, r  # E = 500 -> 1.5E = 750 -> 1000


def test_choose_tie_break():
    def rec(lr, a2, mrr, epochs=500):
        return {"lr": lr, "axis2": a2, "epochs": epochs, "best_valid_mrr": mrr, "best_epoch": 100,
                "stopped_early": False}
    c = bt.choose([rec(3e-4, 4, 0.3), rec(1e-4, 8, 0.3), rec(1e-4, 4, 0.3 + 1e-13), rec(1e-4, 4, 0.29)])
    assert c["lr"] == 1e-4 and c["axis2"] == 4 and c["best_valid_mrr"] > 0.3
    c = bt.choose([rec(3e-4, 4, 0.31), rec(1e-4, 8, 0.3), rec(1e-4, 4, 0.3)])
    assert c["lr"] == 3e-4
    c = bt.choose([rec(1e-4, 8, 0.3), rec(1e-4, 4, 0.3)])
    assert c["axis2"] == 4
    c = bt.choose([rec(3e-4, 4, 0.3), rec(1e-4, 8, 0.3)])
    assert c["lr"] == 1e-4
    assert bt.choose([]) is None


def test_edge_points():
    tested = [(lr, m) for lr in (3e-5, 1e-4, 3e-4) for m in (4, 8)]
    # chosen at the low lr edge -> one step lower
    pts = bt.edge_points("native", tested, (3e-5, 4))
    lo = [p for p in pts if p["axis"] == "lr"]
    assert len(lo) == 1 and _close(lo[0]["lr"], 1e-5) and lo[0]["axis2"] == 4 and lo[0]["edge"] == "low"
    # margin 4 is the low edge of {4, 8}: 2 is added
    mg = [p for p in pts if p["axis"] == "margin"]
    assert len(mg) == 1 and mg[0]["axis2"] == 2 and _close(mg[0]["lr"], 3e-5) and mg[0]["edge"] == "low"
    # interior on lr, high edge on margin
    pts = bt.edge_points("native", tested, (1e-4, 8))
    assert [(p["axis"], p["axis2"], p["edge"]) for p in pts] == [("margin", 16, "high")]
    # two steps beyond the base grid -> none (lr base low 3e-5, two lower: 3e-6)
    t = tested + [(1e-5, 4), (3e-6, 4)]
    assert [p for p in bt.edge_points("native", t, (3e-6, 4)) if p["axis"] == "lr"] == []
    # one step beyond is still allowed
    t = tested + [(1e-5, 4)]
    p = [p for p in bt.edge_points("native", t, (1e-5, 4)) if p["axis"] == "lr"]
    assert len(p) == 1 and _close(p[0]["lr"], 3e-6)
    # an already tested point is not proposed again
    t = tested + [(1e-5, 4)]
    assert [p for p in bt.edge_points("native", t, (3e-5, 4)) if p["axis"] == "lr"] == []
    # MoMoK lr ladder around 5e-4 (grid 1.5e-4, 5e-4, 1.5e-3): high edge -> 5e-3, mu low edge -> 1e-5
    tm = [(lr, mu) for lr in (1.5e-4, 5e-4, 1.5e-3) for mu in (1e-4, 1e-3)]
    pts = bt.edge_points("momok", tm, (1.5e-3, 1e-4))
    hi = [p for p in pts if p["axis"] == "lr"]
    assert len(hi) == 1 and _close(hi[0]["lr"], 5e-3) and hi[0]["edge"] == "high" and _close(hi[0]["axis2"], 1e-4)
    lo = [p for p in pts if p["axis"] == "mu"]
    assert len(lo) == 1 and _close(lo[0]["axis2"], 1e-5) and lo[0]["edge"] == "low"
    assert bt.edge_points("momok", tm, (5e-4, 1e-3))[0]["axis"] == "mu"
    assert [p["axis"] for p in bt.edge_points("momok", tm, (5e-4, 1e-3))] == ["mu"]
    # SNAG margin ladder
    ts = [(lr, m) for lr in (3e-5, 1e-4, 3e-4) for m in (12, 24)]
    pts = bt.edge_points("snag", ts, (1e-4, 24))
    assert len(pts) == 1 and pts[0]["axis"] == "margin" and pts[0]["axis2"] == 48


def test_convergence_rerun():
    def rec(be, epochs=500, stopped=False, lr=1e-4, a2=4):
        return {"lr": lr, "axis2": a2, "epochs": epochs, "best_valid_mrr": 0.3, "best_epoch": be,
                "stopped_early": stopped}
    c = rec(460)
    assert bt.convergence_rerun(c, [c], 500) == 1000
    c = rec(300)
    assert bt.convergence_rerun(c, [c], 500) is None
    c = rec(460)
    assert bt.convergence_rerun(c, [c, rec(900, 1000)], 500) is None
    assert bt.convergence_rerun(c, [c, rec(900, 1000, a2=8)], 500) == 1000
    c = rec(8000, 8000, stopped=True)
    assert bt.convergence_rerun(c, [c], 8000) is None
    assert bt.convergence_rerun(rec(450), [rec(450)], 500) is None
    assert bt.convergence_rerun(rec(451), [rec(451)], 500) == 1000


def _nrec(lr, a2, epochs, best_epoch, mrr, kind="tune", **kw):
    r = {"baseline": "native", "lr": lr, "axis2": a2, "epochs": epochs, "best_epoch": best_epoch,
         "best_valid_mrr": mrr, "stopped_early": False, "seed": 42, "kind": kind}
    r.update(kw)
    return r


def _grid500(best=(3e-4, 8), best_epoch=300, author_best_epoch=300):
    out = []
    for lr in (3e-5, 1e-4, 3e-4):
        for m in (4, 8):
            be = author_best_epoch if (lr, m) == (1e-4, 4) else best_epoch
            out.append(_nrec(lr, m, 500, be, 0.30 if (lr, m) == best else 0.20))
    return out


def test_final_pool_excludes_non_reusable_author_2b_run():
    """Reviewer's probe: NativE MKG-Y, B 500, author run of 1000 epochs with best epoch 700 (not reusable) and the
    highest valid MRR; grid best (3e-4, 8) at epoch 300 -> no convergence rerun, the author run is not in the pool."""
    author = _nrec(1e-4, 4, 1000, 700, 0.99, kind="author")
    recs = _grid500() + [author]
    top = bt.choose(bt.grid_records(recs, 500))
    assert (top["lr"], top["axis2"]) == (3e-4, 8)
    assert bt.convergence_rerun(top, recs, 500) is None
    pool = bt.final_pool("native", recs, 500)
    assert not any(r is author for r in pool) and len(pool) == 6
    chosen, ep = bt.final_choice("native", recs, 500)
    assert (chosen["lr"], chosen["axis2"], chosen["epochs"], ep) == (3e-4, 8, 500, 500)


def test_final_pool_author_2b_run_is_the_rerun_of_the_author_point():
    # the grid choice is the author point (tune run at B, best epoch 480 > 0.9 B): the author run of 2B epochs counts
    # as its convergence rerun, so no new converge run, and it is in the final pool (formal epochs 2B when chosen)
    author = _nrec(1e-4, 4, 1000, 700, 0.35, kind="author")
    recs = _grid500(best=(1e-4, 4), author_best_epoch=480) + [author]
    top = bt.choose(bt.grid_records(recs, 500))
    assert (top["lr"], top["axis2"], top["epochs"]) == (1e-4, 4, 500)
    assert bt.convergence_rerun(top, recs, 500) is None
    assert any(r is author for r in bt.final_pool("native", recs, 500))
    chosen, ep = bt.final_choice("native", recs, 500)
    assert chosen is author and ep == 1000
    # same author run, but the rule does not fire for the author point (best 300): not the rerun, not in the pool
    recs = _grid500(best=(1e-4, 4), author_best_epoch=300) + [author]
    assert not any(r is author for r in bt.final_pool("native", recs, 500))
    # a reusable author run of 2B (best 480 <= B) stands for the author point at B and, the rule firing, is its rerun
    reus = _nrec(1e-4, 4, 1000, 480, 0.35, kind="author", reused=True)
    recs = [r for r in _grid500() if (r["lr"], r["axis2"]) != (1e-4, 4)] + [reus]
    assert bt.convergence_rerun(bt.choose(bt.grid_records(recs, 500)), recs, 500) is None
    chosen, ep = bt.final_choice("native", recs, 500)
    assert chosen is reus and ep == 1000 and sum(r is reus for r in bt.final_pool("native", recs, 500)) == 1
    # reusable author run of 2B whose best epoch is early: the author point at B, formal epochs B
    reus = dict(reus, best_epoch=300)
    recs = [r for r in _grid500() if (r["lr"], r["axis2"]) != (1e-4, 4)] + [reus]
    chosen, ep = bt.final_choice("native", recs, 500)
    assert chosen is reus and ep == 500


def test_final_pool_seed42_only_and_empty():
    assert bt.final_pool("native", [], 500) == [] and bt.final_choice("native", [], 500) == (None, None)
    recs = _grid500() + [_nrec(3e-5, 4, 500, 300, 0.99, seed=43)]
    chosen, _ = bt.final_choice("native", recs, 500)
    assert chosen["seed"] == 42 and (chosen["lr"], chosen["axis2"]) == (3e-4, 8)


def test_reusable():
    r = {"baseline": "momok", "seed": 42, "lr": 5e-4, "axis2": 1e-4, "best_epoch": 600}
    assert bt.reusable(r, 1000) is True
    assert bt.reusable({**r, "best_epoch": 1001}, 1000) is False
    assert bt.reusable({**r, "seed": 43}, 1000) is False
    assert bt.reusable({**r, "lr": 1.5e-4}, 1000) is False
    assert bt.reusable({**r, "axis2": 1e-3}, 1000) is False
    assert bt.reusable({**r, "baseline": "native"}, 1000) is False


def test_config_tag():
    assert bt.config_tag("native", 1e-4, 4.0) == "lr0.0001-m4"
    assert bt.config_tag("snag", 3e-5, 12) == "lr3e-05-m12"
    assert bt.config_tag("momok", 5e-4, 1e-4, 1000, 1000) == "lr0.0005-mu0.0001"
    assert bt.config_tag("momok", 5e-4, 1e-4, 2000, 1000) == "lr0.0005-mu0.0001-ep2000"
    assert bt.config_tag("momok", 5e-4, 1e-4, 2000) == "lr0.0005-mu0.0001-ep2000"


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all baseline tuning tests passed")
