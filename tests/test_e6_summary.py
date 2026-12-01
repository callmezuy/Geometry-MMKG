"""
E6 summary (scripts/e6_summary.py): relation groups of the scene graphs, per-group pairs, the stratified bootstrap of
a difference between two parts, the box question and the front / back (DEPTH-ORDER) question
(docs/superpowers/specs/2026-11-28-e6-relation-groups-design.md, sections 5, 6 and 9).
Run from Code/:  python tests/test_e6_summary.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_summary as es  # noqa: E402
import e6_summary as e6  # noqa: E402

TINY = "Tiny-SG"
# relation id -> (name, category); BOX2D: left of, above; DEPTH-ORDER: behind, in front of
RELS = [("on", "GEOMETRIC"), ("left of", "GEOMETRIC"), ("above", "GEOMETRIC"), ("behind", "GEOMETRIC"),
        ("in front of", "GEOMETRIC"), ("has", "POSSESSIVE"), ("riding", "SEMANTIC"), ("for", "MISC")]
# triples per relation in the tiny test set (>= 500 for the groups that get a verdict)
PER_REL = [300, 300, 300, 300, 300, 400, 200, 20]


def _write_categories(data_root, rels=RELS):
    d = os.path.join(data_root, TINY)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "relation_category.tsv"), "w", encoding="utf-8") as f:
        f.write("relation\tid\tcategory\tcount\n")
        for i, (name, cat) in enumerate(rels):
            f.write(f"{name}\t{i}\t{cat}\t1\n")
    return data_root


def _keys():
    rows = []
    h = 0
    for r, n in enumerate(PER_REL):
        for _ in range(n):
            rows.append((h, r, h + 1))
            h += 2
    return np.array(rows)


def _write_cell(root, cell, seeds, gain=None, lower=False):
    """gain: {relation id: rank improvement}; ranks are drawn per seed, then lowered by the gain."""
    d = os.path.join(root, TINY, cell)
    os.makedirs(d, exist_ok=True)
    rec = {"dataset": TINY, "cell": cell, "variant": cell, "options_tag": "tag", "lower_bound": lower}
    json.dump(rec, open(os.path.join(d, "e3_cell.json"), "w"))
    keys = _keys()
    for s in seeds:
        rng = np.random.default_rng(s)
        rh = rng.integers(2, 60, len(keys))
        rt = rng.integers(2, 60, len(keys))
        rhi = np.maximum(1, rh - rng.integers(0, 3, len(keys)))
        rti = np.maximum(1, rt - rng.integers(0, 3, len(keys)))
        rrel = rng.integers(1, 9, len(keys))
        if gain:
            g = np.array([gain.get(int(r), 0) for r in keys[:, 1]])
            rh, rt = np.maximum(1, rh - g), np.maximum(1, rt - g)
            rhi, rti = np.minimum(rhi, rh), np.minimum(rti, rt)
        stem = f"geometry_{TINY}_{cell}_tag_seed{s}"
        pooled_img = np.concatenate([rhi, rti]).astype(float)
        gap = np.concatenate([rh, rt]) - pooled_img
        m = {"seed": s, "variant": cell, "best_epoch": 50, "epoch_budget": {"epochs": 100},
             "test": {"mrr": float(np.mean(1 / np.concatenate([rh, rt]))), "mr": 20.0, "hits@1": 0.1, "hits@3": 0.2,
                      "hits@10": 0.4,
                      "in_image": {"mrr": float(np.mean(1 / pooled_img)), "hits@1": 0.3,
                                   "image_first": float(np.mean(gap <= 0))},
                      "relation": {"mrr": float(np.mean(1 / rrel.astype(float))), "hits@1": 0.2}}}
        json.dump(m, open(os.path.join(d, f"metrics_{stem}.json"), "w"))
        order = np.random.default_rng(100 + s).permutation(len(keys))        # files need not be sorted
        with open(os.path.join(d, f"ranks_{stem}_test.csv"), "w") as f:
            f.write("h_id,r_id,t_id,rank_head,rank_tail\n")
            f.writelines(f"{keys[i, 0]},{keys[i, 1]},{keys[i, 2]},{rh[i]},{rt[i]}\n" for i in order)
        with open(os.path.join(d, f"ranks_{stem}_test_aux.csv"), "w") as f:
            f.write("h_id,r_id,t_id,rank_head_img,rank_tail_img,rank_rel\n")
            f.writelines(f"{keys[i, 0]},{keys[i, 1]},{keys[i, 2]},{rhi[i]},{rti[i]},{rrel[i]}\n" for i in order[::-1])


def _summarize(root, data_root, cells, kind="vrd", seeds=(42, 43, 44), n_boot=200):
    return e6.summarize(os.path.join(root, "e3"), data_root, [TINY], cells={TINY: cells}, seeds={TINY: seeds},
                        kinds={TINY: kind}, n_boot=n_boot)


# ---------------------------------------------------------------- 1. groups
def test_groups():
    with tempfile.TemporaryDirectory() as root:
        cats = e6.read_categories(_write_categories(root), TINY)
        assert cats[1] == ("left of", "GEOMETRIC") and cats[7] == ("for", "MISC")
        g = e6.relation_groups(_keys(), cats)
        n = {k: int(v.sum()) for k, v in g.items()}
        assert n["GEOMETRIC"] == 1500 and n["POSSESSIVE"] == 400 and n["SEMANTIC"] == 200 and n["MISC"] == 20
        assert n["BOX2D"] == 600 and n["DEPTH-ORDER"] == 600                 # names absent here are skipped
        assert n["REST"] == len(_keys()) - 600 and n["OUTSIDE-DEPTH-ORDER"] == len(_keys()) - 600
        assert not (g["BOX2D"] & g["REST"]).any() and not (g["DEPTH-ORDER"] & g["OUTSIDE-DEPTH-ORDER"]).any()


def test_subgroup_errors():
    with tempfile.TemporaryDirectory() as root:
        bad = [("on", "GEOMETRIC"), ("left of", "SEMANTIC"), ("behind", "GEOMETRIC")]
        cats = e6.read_categories(_write_categories(root, bad), TINY)
        try:
            e6.relation_groups(np.array([[0, 0, 1]]), cats)
            raise AssertionError("a sub-group relation outside GEOMETRIC must be refused")
        except ValueError as e:
            assert "left of" in str(e)
    with tempfile.TemporaryDirectory() as root:
        cats = e6.read_categories(_write_categories(root, [("on", "GEOMETRIC"), ("behind", "GEOMETRIC")]), TINY)
        try:
            e6.relation_groups(np.array([[0, 0, 1]]), cats)
            raise AssertionError("an empty BOX2D must be refused")
        except ValueError as e:
            assert "BOX2D" in str(e)
    with tempfile.TemporaryDirectory() as root:
        cats = e6.read_categories(_write_categories(root), TINY)
        try:
            e6.relation_groups(np.array([[0, 99, 1]]), cats)
            raise AssertionError("a test relation without a category must be refused")
        except ValueError as e:
            assert "99" in str(e)


# ---------------------------------------------------------------- 2-4. group pairs, contributions, bootstrap
def test_group_mrr_delta_and_contributions():
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "no_depth", (42, 43, 44))
        _write_cell(e3root, "depth_stats_only", (42, 43, 44), gain={3: 20, 4: 20})
        md, data = _summarize(root, data_root, ("no_depth", "depth_stats_only"))
        d = data[TINY]
        keys = _keys()
        cats = e6.read_categories(data_root, TINY)
        sel = e6.relation_groups(keys, cats)["DEPTH-ORDER"]
        cell = es.load_cell(os.path.join(e3root, TINY), "depth_stats_only")
        want = float(np.mean([cell["seeds"][s]["rr"][sel].mean() for s in (42, 43, 44)]))
        assert abs(d["groups"]["DEPTH-ORDER"]["mrr"]["depth_stats_only"] - want) < 1e-12
        base = es.load_cell(os.path.join(e3root, TINY), "no_depth")
        dd = np.mean([cell["seeds"][s]["rr"][sel].mean() - base["seeds"][s]["rr"][sel].mean() for s in (42, 43, 44)])
        st = d["groups"]["DEPTH-ORDER"]["pairs"]["depth_stats_only - no_depth"]
        assert abs(st["mean"] - dd) < 1e-12 and st["verdict"] == "yes"
        # contributions of the four categories add up to the full-test delta, and so do BOX2D + REST
        c = d["contributions"]["depth_stats_only - no_depth"]
        assert abs(c["categories_sum"] - c["total"]) < 1e-9 and abs(c["box2d_rest_sum"] - c["total"]) < 1e-9
        # MISC (20 triples) and small groups get no verdict
        assert d["groups"]["MISC"]["pairs"]["depth_stats_only - no_depth"]["verdict"] == "—"
        assert d["groups"]["SEMANTIC"]["pairs"]["depth_stats_only - no_depth"]["verdict"] == "—"   # 200 < 500
        assert "DEPTH-ORDER" in md


def test_diff_bootstrap():
    rng = np.random.default_rng(0)
    n = 3000
    sel = np.zeros(n, bool)
    sel[:1000] = True
    sym = rng.standard_normal(n) * 0.1                      # no difference between the two parts
    D, lo, hi = e6.diff_bootstrap(sym, sel, n_boot=400)
    assert lo < 0 < hi and abs(D - (sym[sel].mean() - sym[~sel].mean())) < 1e-12
    big = sym + 0.05 * sel                                   # the first part gains 0.05 more
    D, lo, hi = e6.diff_bootstrap(big, sel, n_boot=400)
    assert lo > 0
    assert e6.diff_bootstrap(big, sel, n_boot=200) == e6.diff_bootstrap(big, sel, n_boot=200)   # deterministic
    a = e6.diff_bootstrap(big, sel, n_boot=200, chunk=200)
    b = e6.diff_bootstrap(big, sel, n_boot=200, chunk=37)
    assert np.allclose(a, b, rtol=0, atol=1e-15), (a, b)    # independent of the chunk size


def test_diff_bootstrap_streams():
    """The first child of SeedSequence(BOOT_SEED).spawn(2) resamples the selected part, the second the rest."""
    rng = np.random.default_rng(1)
    d = rng.random(500)
    sel = np.zeros(500, bool)
    sel[::5] = True
    got = e6.diff_bootstrap(d, sel, n_boot=50)
    s1, s2 = np.random.SeedSequence(es.BOOT_SEED).spawn(2)
    r1, r2 = np.random.default_rng(s1), np.random.default_rng(s2)
    x, y = d[sel], d[~sel]
    boots = x[r1.integers(0, len(x), size=(50, len(x)))].mean(1) - y[r2.integers(0, len(y), size=(50, len(y)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    assert np.allclose(got, (x.mean() - y.mean(), lo, hi))


# ---------------------------------------------------------------- 5. readings
def test_box_question():
    vrd = es.VRD_SETS
    row = lambda q1, q2: e6.box_row(q1, q2)  # noqa: E731
    assert row("yes", "yes") == 1
    for q2 in ("equal", "unclear", "yes (negative)"):
        assert row("yes", q2) == 2
    assert row("equal", "yes") == 3 and row("yes (negative)", "unclear") == 3
    assert row("unclear", "yes") == 4
    st, _ = e6.read_box_question({d: ("yes", "yes") for d in vrd})
    assert st == "row 1"
    st, _ = e6.read_box_question({vrd[0]: ("yes", "yes"), vrd[1]: ("yes", "equal")})
    assert st == "inconsistent"
    assert e6.read_box_question({vrd[0]: ("yes", "yes")})[0] == "incomplete"


def test_depth_order_question():
    vrd = es.VRD_SETS
    assert e6.depth_order_row("yes", "yes") == 1
    for t4 in ("equal", "unclear", "yes (negative)"):
        assert e6.depth_order_row("yes", t4) == 2
    assert e6.depth_order_row("equal", "yes") == 3
    assert e6.depth_order_row("yes (negative)", "yes") == 4
    assert e6.depth_order_row("unclear", "yes") == 5
    st, text = e6.read_depth_order({d: ("yes", "yes", 0.010) for d in vrd})
    assert st == "row 1" and "finding the image" not in text
    st, text = e6.read_depth_order({d: ("yes", "equal", 0.002) for d in vrd})
    assert st == "row 2" and "finding the image" in text                     # in-image delta <= 0.003
    st, text = e6.read_depth_order({d: ("equal", "unclear", 0.0) for d in vrd})
    assert st == "row 3" and "finding the image" not in text                 # clause only when T3 is "yes"
    st, _ = e6.read_depth_order({vrd[0]: ("yes", "yes", 0.01), vrd[1]: ("equal", "yes", 0.0)})
    assert st == "inconsistent"
    assert e6.read_depth_order({vrd[0]: ("yes", "yes", 0.01)})[0] == "incomplete"


def test_depth_order_e11_rule():
    vrd = es.VRD_SETS
    st, text = e6.read_depth_order_e11({d: "equal" for d in vrd}, {d: "yes" for d in vrd})
    assert st == "only with DAV2" and "positive" in text
    assert e6.read_depth_order_e11({d: "yes" for d in vrd}, {d: "yes" for d in vrd})[0] == "with both"
    assert e6.read_depth_order_e11({d: "equal" for d in vrd}, {vrd[0]: "yes", vrd[1]: "unclear"})[0] == \
        "not with either"
    assert e6.read_depth_order_e11({}, {vrd[0]: "yes"})[0] == "incomplete"


def test_depth_order_without_box():
    sets = ("Spatial-VRD", "Spatial-VRD-Trans", "Spatial-VG")
    st, text = e6.read_depth_order_nobox({d: ("yes", "yes") for d in sets})
    assert st == "same on all sets" and "front / back" in text
    st, text = e6.read_depth_order_nobox({sets[0]: ("yes", "yes"), sets[1]: ("yes", "equal"), sets[2]: ("equal", "equal")})
    assert st == "per set" and all(s in text for s in sets)


# ---------------------------------------------------------------- 6. auxiliary metrics
def test_aux_per_group_matches_metrics():
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "box", (42, 43, 44))
        _write_cell(e3root, "box_grid9", (42, 43, 44), gain={3: 10})
        md, data = _summarize(root, data_root, ("box", "box_grid9"))
        aux = data[TINY]["groups"]["DEPTH-ORDER"]["aux"]
        assert set(aux["cells"]) == {"box", "box_grid9"} and "box_grid9 - box" in aux["pairs"]
        assert set(aux["cells"]["box"]) == {"in_image_mrr", "image_first", "relation_mrr"}


def test_aux_checks():
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "box", (42, 43, 44))
        d = os.path.join(e3root, TINY, "box")
        p = os.path.join(d, f"metrics_geometry_{TINY}_box_tag_seed43.json")
        m = json.load(open(p))
        m["test"]["in_image"]["mrr"] += 0.01
        json.dump(m, open(p, "w"))
        try:
            _summarize(root, data_root, ("box",))
            raise AssertionError("aux numbers that do not match the metrics must be refused")
        except ValueError as e:
            assert "in_image" in str(e) or "in-image" in str(e)
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "box", (42, 43, 44))
        p = os.path.join(e3root, TINY, "box", f"ranks_geometry_{TINY}_box_tag_seed44_test_aux.csv")
        lines = open(p).read().splitlines()
        open(p, "w").write("\n".join(lines[:-1]) + "\n")
        try:
            _summarize(root, data_root, ("box",))
            raise AssertionError("an aux file with other triples must be refused")
        except ValueError as e:
            assert "triple" in str(e)


# ---------------------------------------------------------------- 7. per relation
def test_per_relation_table():
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "no_depth", (42, 43, 44))
        _write_cell(e3root, "depth_stats_only", (42, 43, 44), gain={3: 5})
        md, data = _summarize(root, data_root, ("no_depth", "depth_stats_only"))
        rel = data[TINY]["relations"]
        assert set(rel) == {name for name, _ in RELS}                         # json: every relation
        assert rel["for"]["n"] == 20 and "depth_stats_only - no_depth" in rel["for"]["pairs"]
        table = md.split("### Per relation")[1]
        assert "| behind |" in table and "| for |" not in table               # markdown: >= 100 triples only


# ---------------------------------------------------------------- 8. the E3 summary is unchanged
def test_vg_one_seed_and_cli():
    with tempfile.TemporaryDirectory() as root:
        data_root = _write_categories(os.path.join(root, "data"))
        e3root = os.path.join(root, "e3")
        _write_cell(e3root, "no_depth", (42,))
        _write_cell(e3root, "depth_stats_only", (42,), gain={3: 20, 4: 20})
        md, data = _summarize(root, data_root, ("no_depth", "depth_stats_only"), kind="vg", seeds=(42,))
        st = data[TINY]["depth_order"]["T1"]
        assert st["verdict"] in ("yes", "unclear", "equal", "yes (negative)") and "1 seed" in md


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E6 summary tests passed")
