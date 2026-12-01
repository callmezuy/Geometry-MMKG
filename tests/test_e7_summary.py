"""
E7 summary (scripts/e7_summary.py): half-rule ranks for every row, the pairs and readings of the E7 design
(docs/superpowers/specs/2026-11-29-e7-modality-ablation-design.md 5.5, 6).
Run from Code/:  python tests/test_e7_summary.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_summary as es  # noqa: E402
import e7_summary as e7  # noqa: E402

DS = "FB15k-237-IMG"
N = 900


def _keys():
    i = np.arange(N)
    return np.stack([i % 97, i % 5, (i * 7 + 3) % 97 + 100], axis=1)


def _write(root, cell, seeds=(42, 43, 44), better=0, half=True, tiehalf=False, ties=False):
    d = os.path.join(root, DS, cell)
    os.makedirs(d, exist_ok=True)
    json.dump({"dataset": DS, "cell": cell, "variant": cell, "options_tag": "tag", "lower_bound": False},
              open(os.path.join(d, "e3_cell.json"), "w"))
    keys = _keys()
    for s in seeds:
        rng = np.random.default_rng(s)
        rh = rng.integers(1, 60, N).astype(float)
        rt = np.maximum(1, rng.integers(1, 60, N) - better).astype(float)
        stem = f"geometry_{DS}_{cell}_tag_seed{s}"
        test = {"mrr": 0.3, "mr": 10.0, "hits@1": 0.1, "hits@3": 0.2, "hits@10": 0.4}
        if half:
            test.update(tie_rule="half", tie_share=0.2 if ties else 0.0)
        json.dump({"seed": s, "variant": cell, "best_epoch": 10, "epoch_budget": {"epochs": 100}, "test": test},
                  open(os.path.join(d, f"metrics_{stem}.json"), "w"))
        th = np.where(np.arange(N) % 4 == 0, 3, 0) if ties else np.zeros(N, int)
        rows = "".join(f"{h},{r},{t},{a + x / 2:g},{b}\n" for (h, r, t), a, b, x in zip(keys, rh, rt, th))
        open(os.path.join(d, f"ranks_{stem}_test.csv"), "w").write("h_id,r_id,t_id,rank_head,rank_tail\n" + rows)
        if ties:
            open(os.path.join(d, f"ranks_{stem}_test_ties.csv"), "w").write(
                "h_id,r_id,t_id,tied_head,tied_tail\n" + "".join(f"{h},{r},{t},{x},0\n" for (h, r, t), x in zip(keys, th)))
        if tiehalf:
            open(os.path.join(d, f"ranks_{stem}_test_tiehalf.csv"), "w").write(
                "h_id,r_id,t_id,rank_head,rank_tail\n" + rows)
            json.dump({"tie_share": 0.0, "mrr_half": 0.3}, open(os.path.join(d, f"metrics_{stem}_tiehalf.json"), "w"))


def _all(root, strict_e3=True):
    # E3 cells (strict rule, rechecked) and the new E7 cells (half rule)
    _write(root, "fixed", better=10, half=not strict_e3, tiehalf=strict_e3)
    _write(root, "no_depth", better=10, half=not strict_e3, tiehalf=strict_e3)
    _write(root, "fixed_no_rgb", better=8)
    _write(root, "fixed_no_text", better=0, ties=True)
    _write(root, "text_only", better=0)


def test_pairs_and_names():
    assert e7.MAIN == {"FB15k-237-IMG": "fixed", "Spatial-VRD": "depth_stats_only"}
    assert e7.cells_of("Spatial-VRD") == {"main": "depth_stats_only", "no_depth": "no_depth",
                                          "no_rgb": "depth_stats_no_rgb", "no_text": "depth_stats_no_text",
                                          "text_only": "text_only"}
    roles = [(a, b) for a, b, _, _ in e7.PAIRS]
    for p in (("main", "no_text"), ("main", "no_rgb"), ("main", "no_depth"), ("no_depth", "no_text"),
              ("no_depth", "no_rgb"), ("no_rgb", "text_only"), ("main", "text_only")):
        assert p in roles, p


def test_e3_cells_need_the_recheck():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "fixed", half=False)                  # strict rule and no tiehalf file
        try:
            e7.load_half(os.path.join(root, DS), "fixed")
            raise AssertionError("an E3 cell without the half-rule recheck must be refused")
        except ValueError as e:
            assert "e7_tie_recheck" in str(e)


def test_strict_rank_recovered_from_tie_counts():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "fixed_no_text", ties=True)
        c = e7.load_half(os.path.join(root, DS), "fixed_no_text")
        s = c["seeds"][42]
        assert np.all(s["rr_strict"] >= s["rr"]) and np.any(s["rr_strict"] > s["rr"])


def test_summary_runs_and_reads():
    with tempfile.TemporaryDirectory() as root:
        _all(root)
        md, data = e7.summarize(root, [DS], n_boot=200)
        d = data[DS]
        assert set(d["pairs"]) >= {"main - no_text", "main - no_rgb", "main - no_depth", "no_depth - no_text"}
        assert d["pairs"]["main - no_text"]["verdict"] == "yes"
        assert d["cells"]["fixed_no_text"]["tie_note"] and not d["cells"]["fixed"]["tie_note"]
        assert "Readings" in md and "depth" in md


def test_comparison_reading():
    assert e7.read_comparison("yes", "text").startswith("depth contributes less than text")
    assert e7.read_comparison("yes (negative)", "RGB").startswith("depth contributes more than RGB")
    assert e7.read_comparison("equal", "RGB").startswith("comparable")
    assert "no order" in e7.read_comparison("unclear", "RGB")


def test_depth_without_rgb_reading():
    assert "already carried by RGB" in e7.read_without_rgb("yes", "equal")
    assert "not carried by RGB" in e7.read_without_rgb("yes", "yes")
    assert "adds nothing" in e7.read_without_rgb("equal", "equal")
    assert "as is" in e7.read_without_rgb("unclear", "equal")


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E7 summary tests passed")
