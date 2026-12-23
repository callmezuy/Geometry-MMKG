"""
Tune table and E5 summary of the baselines (scripts/baseline_tune_summary.py, scripts/e5_summary.py).
Run from Code/:  python tests/test_baseline_summaries.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import baseline_tune as bt  # noqa: E402
import baseline_tune_summary as bts  # noqa: E402
import e3_summary as e3  # noqa: E402
import e5_summary as e5  # noqa: E402

N_BOOT = 200


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_ranks(path, rh, rt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("h_id,r_id,t_id,rank_head,rank_tail\n")
        for i, (a, b) in enumerate(zip(rh, rt)):
            f.write(f"{i},{i % 7},{i + 1},{a},{b}\n")


def ranks(gain, n=60, seed=0):
    """(rank_head, rank_tail): control ranks around 10; gain > 1 divides them."""
    rng = np.random.default_rng(seed)
    base = rng.integers(5, 15, size=(2, n)).astype(float)
    return np.maximum(1.0, base / gain)


def rec(lr, a2, epochs, mrr, best_epoch, tag=None, **kw):
    r = {"baseline": "native", "dataset": "FB15k-237-IMG", "scenario": "control", "kind": "tune", "lr": lr,
         "axis2": a2, "seed": 42, "epochs": epochs, "best_epoch": best_epoch, "best_valid_mrr": mrr,
         "stopped_early": False, "config_tag": tag or bt.config_tag("native", lr, a2, epochs, 500)}
    r.update(kw)
    return r


def put_record(root, r):
    p = os.path.join(root, r["dataset"], r["scenario"], r["config_tag"], f"record_x_{r['config_tag']}_seed{r['seed']}.json")
    write_json(p, r)


# ---------------------------------------------------------------- tune summary
def test_tune_summary_choice_tie_and_edge():
    with tempfile.TemporaryDirectory() as root:
        # tie at 0.3: the smaller lr wins; lr 3e-4 is the top of the tested range but lower valid -> not chosen
        for lr, a2, mrr in [(3e-5, 4, 0.30), (1e-4, 4, 0.30), (3e-4, 4, 0.25), (3e-5, 8, 0.28), (1e-4, 8, 0.29),
                            (3e-4, 8, 0.2)]:
            put_record(root, rec(lr, a2, 500, mrr, 200))
        out = bts.summarize(root, "native", "FB15k-237-IMG", "control")
        assert out["budget"] == 500 and len(out["runs"]) == 6
        assert out["chosen"]["lr"] == 3e-5 and out["chosen"]["axis2"] == 4
        # chosen lr 3e-5 is the lowest tested: next ladder value 1e-5 is an edge point; margin 4 is the lowest too -> 2
        edges = {(round(e["lr"], 9), e["axis2"]) for e in out["edge"]}
        assert edges == {(1e-5, 4), (3e-5, 2)}, edges
        assert out["rerun"] is None
        assert "chosen" in out["markdown"] and "lr3e-05-m4" in out["markdown"]


def test_tune_summary_rerun_and_no_budget():
    with tempfile.TemporaryDirectory() as root:
        put_record(root, rec(1e-4, 4, 500, 0.4, 480))          # best epoch 480 > 0.9 * 500
        out = bts.summarize(root, "native", "FB15k-237-IMG", "control")
        assert out["rerun"] == 1000
        put_record(root, rec(1e-4, 4, 1000, 0.41, 700))         # the doubled run exists and wins
        out = bts.summarize(root, "native", "FB15k-237-IMG", "control")
        assert out["rerun"] is None and out["chosen"]["epochs"] == 1000
    saved = bt.BUDGETS.pop(("native", "MKG-Y"), None)          # pretend the budget of native / MKG-Y is unknown
    try:
        _no_budget_cell()
    finally:
        if saved is not None:
            bt.BUDGETS[("native", "MKG-Y")] = saved


def _no_budget_cell():
    with tempfile.TemporaryDirectory() as root:
        r = rec(1e-4, 4, 800, 0.4, 100, dataset="MKG-Y")
        put_record(root, r)
        out = bts.summarize(root, "native", "MKG-Y", "control")   # no budget for native / MKG-Y
        assert out["budget"] is None and out["chosen"] is None and out["edge"] == [] and len(out["runs"]) == 1
        assert "no epoch budget" in out["markdown"]
        out = bts.summarize(root, "native", "MKG-Y", "dmean")     # empty cell: no crash
        assert out["runs"] == []


def test_tune_summary_probe_author_2b_run_not_chosen():
    """NativE MKG-Y with B = 500: a non-reusable author run of 1000 epochs (best epoch 700) is listed but never
    chosen; the grid choice at epoch 300 has no convergence rerun."""
    key = ("native", "MKG-Y")
    bt.BUDGETS[key] = 500
    try:
        with tempfile.TemporaryDirectory() as root:
            for lr in (3e-5, 1e-4, 3e-4):
                for m in (4, 8):
                    put_record(root, rec(lr, m, 500, 0.30 if (lr, m) == (3e-4, 8) else 0.2, 300, dataset="MKG-Y"))
            put_record(root, rec(1e-4, 4, 1000, 0.99, 700, dataset="MKG-Y", kind="author"))
            out = bts.summarize(root, "native", "MKG-Y", "control")
            assert len(out["runs"]) == 7 and out["rerun"] is None
            assert (out["chosen"]["lr"], out["chosen"]["axis2"], out["chosen"]["epochs"]) == (3e-4, 8, 500)
    finally:
        del bt.BUDGETS[key]


# ---------------------------------------------------------------- reading rule
def test_read_c2_branches():
    assert e5.read_c2("equal", "equal") == "C2 extends"
    assert e5.read_c2("equal", "yes (negative)") == "C2 extends"
    assert e5.read_c2("yes (negative)", "yes (negative)") == "C2 extends"
    assert e5.read_c2("yes", "equal") == "narrow C2"
    assert e5.read_c2("equal", "yes") == "narrow C2"
    assert e5.read_c2("yes", "unclear") == "narrow C2"
    assert e5.read_c2("equal", "unclear") == "not refuted"
    assert e5.read_c2("unclear", "yes (negative)") == "not refuted"
    assert e5.read_c2("equal", "missing") == "incomplete"
    assert e5.read_dstat("yes") == "C3 extends to NativE"
    assert e5.read_dstat("yes (negative)") == "C3 stays GeometryMMKG only"
    assert e5.read_dstat("equal") == "not refuted" and e5.read_dstat("unclear") == "not refuted"


# ---------------------------------------------------------------- E5 summary
def put_cell(root, baseline, ds, sc, gain, seeds, reused=False, seed_offset=0):
    """cell.json plus one rank file per seed for lr 1e-4, axis2 4, epochs = budget 500."""
    tag = bt.config_tag(baseline, 1e-4, 4, 500, 500)
    e3dir = os.path.join(root, f"{baseline}-e3", ds, sc)
    write_json(os.path.join(e3dir, "cell.json"), {"baseline": baseline, "dataset": ds, "scenario": sc,
                                                    "config_tag": tag, "lr": 1e-4, "axis2": 4, "epochs": 500,
                                                    "budget": 500, "reused": reused, "tune_runs": [tag]})
    for s in seeds:
        rh, rt = ranks(gain, seed=s + seed_offset)
        if s == 42 and reused:
            rel = f"{baseline}-tune/{ds}/{sc}/{tag}/ranks_old_seed42.csv"
            write_json(os.path.join(root, f"{baseline}-tune", ds, sc, tag, f"record_x_seed42.json"),
                       {"seed": 42, "reused": True, "test_ranks": rel})
            write_ranks(os.path.join(root, rel), rh, rt)
        else:
            write_ranks(os.path.join(e3dir, f"ranks_{baseline}_{ds}_{sc}_{tag}_seed{s}.csv"), rh, rt)


def test_e5_seed42_uses_chosen_run_epochs():
    """A chosen author run of 8000 epochs with B 2000: the seed-42 test rank file carries the run's own epochs
    (tag -ep8000, as the runner's test spec), seeds 43 / 44 the official epochs (B)."""
    with tempfile.TemporaryDirectory() as root:
        e3dir = os.path.join(root, "snag-e3", "FB15k-237-IMG", "control")
        cell = {"baseline": "snag", "dataset": "FB15k-237-IMG", "scenario": "control",
                "config_tag": "lr0.0001-m12-ep8000", "lr": 1e-4, "axis2": 12, "epochs": 8000, "budget": 2000,
                "reused": False, "tune_runs": ["lr0.0001-m12-ep8000"]}
        write_json(os.path.join(e3dir, "cell.json"), cell)
        names = {42: "lr0.0001-m12-ep8000", 43: "lr0.0001-m12", 44: "lr0.0001-m12"}
        for sd, tag in names.items():
            rh, rt = ranks(1.0, seed=sd)
            write_ranks(os.path.join(e3dir, f"ranks_snag_FB15k-237-IMG_control_{tag}_seed{sd}.csv"), rh, rt)
        found, _, problems = e5.rank_paths(root, "snag", "FB15k-237-IMG", "control")
        assert problems == [] and sorted(found) == [42, 43, 44], problems
        assert found[42].endswith("lr0.0001-m12-ep8000_seed42.csv") and found[43].endswith("lr0.0001-m12_seed43.csv")
        # cell.json with formal_epochs 2B (the choice is the convergence rerun): seeds 43 / 44 at 4000
        write_json(os.path.join(e3dir, "cell.json"), dict(cell, config_tag="lr0.0001-m12-ep4000", epochs=4000,
                                                          formal_epochs=4000))
        for sd in (42, 43, 44):
            rh, rt = ranks(1.0, seed=sd)
            write_ranks(os.path.join(e3dir, f"ranks_snag_FB15k-237-IMG_control_lr0.0001-m12-ep4000_seed{sd}.csv"),
                        rh, rt)
        found, _, problems = e5.rank_paths(root, "snag", "FB15k-237-IMG", "control")
        assert problems == [] and all(found[sd].endswith(f"-ep4000_seed{sd}.csv") for sd in (42, 43, 44))


def test_e5_author_only_cell_keeps_epoch_suffix():
    """A baseline_tune.AUTHOR_ONLY cell (SNAG Spatial-VRD-Trans) has no tune budget: the runner always writes the epoch
    suffix, although cell.json says budget 8000 = epochs."""
    ds, tag = "Spatial-VRD-Trans", "lr0.0001-m12-ep8000"
    with tempfile.TemporaryDirectory() as root:
        for sc in ("control", "dmean"):
            e3dir = os.path.join(root, "snag-e3", ds, sc)
            write_json(os.path.join(e3dir, "cell.json"),
                       {"baseline": "snag", "dataset": ds, "scenario": sc, "config_tag": tag, "lr": 1e-4, "axis2": 12,
                        "epochs": 8000, "formal_epochs": 8000, "budget": 8000, "reused": False, "tune_runs": [tag],
                        "tuned": False})
            for sd in (42, 43, 44):
                rh, rt = ranks(1.0, seed=sd)
                write_ranks(os.path.join(e3dir, f"ranks_snag_{ds}_{sc}_{tag}_seed{sd}.csv"), rh, rt)
        found, _, problems = e5.rank_paths(root, "snag", ds, "control")
        assert problems == [] and sorted(found) == [42, 43, 44], problems
        out = e5.summarize(root, "snag", [ds], n_boot=N_BOOT)
        assert out["datasets"][ds]["dmean - control"]["verdict"] == "equal"


def test_e5_verdicts_equal_pair_stats():
    with tempfile.TemporaryDirectory() as root:
        seeds = (42, 43, 44)
        put_cell(root, "native", "FB15k-237-IMG", "control", 1.0, seeds)
        put_cell(root, "native", "FB15k-237-IMG", "dmean", 3.0, seeds, reused=True)   # seed 42 via test_ranks
        put_cell(root, "native", "MKG-Y", "control", 1.0, (42,))
        put_cell(root, "native", "MKG-Y", "dmean", 1.0, (42,))                          # identical ranks -> equal
        out = e5.summarize(root, "native", ["FB15k-237-IMG", "MKG-Y"], n_boot=N_BOOT)
        fb = out["datasets"]["FB15k-237-IMG"]["dmean - control"]
        ra = {s: ranks(3.0, seed=s) for s in seeds}
        rc = {s: ranks(1.0, seed=s) for s in seeds}
        rr = lambda r: (1 / r[0] + 1 / r[1]) / 2  # noqa: E731
        # rank files are sorted by (h, r, t) = row order here, so the RR vectors align as written
        ref = e3.pair_stats({s: rr(ra[s]) for s in seeds}, {s: rr(rc[s]) for s in seeds}, N_BOOT)
        assert fb["verdict"] == ref["verdict"] == "yes"
        assert abs(fb["mean"] - ref["mean"]) < 1e-12
        mk = out["datasets"]["MKG-Y"]["dmean - control"]
        assert mk["verdict"] == "equal" and list(mk["seeds"]) == [42]
        assert out["c2"]["reading"] == "narrow C2" and "narrow C2" in out["markdown"]


def test_e5_missing_files_never_crash():
    with tempfile.TemporaryDirectory() as root:
        put_cell(root, "native", "FB15k-237-IMG", "control", 1.0, (42, 43, 44))
        put_cell(root, "native", "FB15k-237-IMG", "dmean", 2.0, (42, 43))               # seed 44 missing
        out = e5.summarize(root, "native", ["FB15k-237-IMG", "MKG-Y", "Spatial-VRD-Trans"], n_boot=N_BOOT)
        assert out["datasets"]["FB15k-237-IMG"]["dmean - control"]["verdict"] == "missing"
        assert out["datasets"]["MKG-Y"]["dmean - control"]["verdict"] == "missing"
        assert out["datasets"]["Spatial-VRD-Trans"]["dstat - control"]["verdict"] == "missing"
        assert out["c2"]["reading"] == "incomplete" and out["dstat"]["reading"] == "incomplete"
        assert "missing" in out["markdown"]


def test_e5_dstat_native_only():
    with tempfile.TemporaryDirectory() as root:
        seeds = (42, 43, 44)
        for sc, g in (("control", 1.0), ("dmean", 1.0), ("dstat", 3.0)):
            put_cell(root, "native", "Spatial-VRD-Trans", sc, g, seeds)
        out = e5.summarize(root, "native", ["Spatial-VRD-Trans"], n_boot=N_BOOT)
        assert out["datasets"]["Spatial-VRD-Trans"]["dstat - control"]["verdict"] == "yes"
        assert out["dstat"]["reading"] == "C3 extends to NativE"
        assert out["datasets"]["Spatial-VRD-Trans"]["dmean - control"]["verdict"] == "equal"
        assert out["c2"] is None
        out = e5.summarize(root, "snag", ["Spatial-VRD-Trans"], n_boot=N_BOOT)    # no dstat cell for SNAG
        assert "dstat - control" not in out["datasets"]["Spatial-VRD-Trans"] and out["dstat"] is None


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all baseline summary tests passed")
