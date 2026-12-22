"""
E15 follow-up (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 14.4-14.6): evaluation without the query
entity itself among the candidates (no triple joins an entity to itself, so the known entity is never a true answer),
the box_mlp control cell, and the reading rules 14.5.
Run from Code/:  python tests/test_e15_noself.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
sys.path.insert(0, HERE)
import core.models.evaluation as ev  # noqa: E402
import e3_cells as e3  # noqa: E402
import e15_summary as e15  # noqa: E402
import noself_eval as ne  # noqa: E402
import test_e15_depth_pair as tp  # noqa: E402


def test_add_self_filter_adds_only_self_and_keeps_the_input():
    true = tp._true_triplets()
    before = {k: set(v) for k, v in true.items()}
    out = ev.add_self_filter(true, tp.TEST)
    assert true == before                                   # input untouched
    added = set()
    for k in set(out) | set(true):
        extra = out.get(k, set()) - true.get(k, set())
        assert true.get(k, set()) <= out[k]
        added |= {(k[0], k[1], e) for e in extra}
    want = {(h, r, h) for h, r, _ in tp.TEST.tolist()} | {(t, r, t) for _, r, t in tp.TEST.tolist()}
    want -= {(h, r, t) for (h, r), ts in true.items() for t in ts}
    assert added == want


def _score(m, E, geo, keep, h, r, t):
    """tp._score_brute, or plain TransE for a model without the pair term."""
    if m.pair_scorer is not None:
        return tp._score_brute(m, E, geo, keep, h, r, t)
    Rw = m.relation_embeddings.weight.double()
    return -(E.double()[h] + Rw[r] - E.double()[t]).abs().sum(-1)


def _brute_noself(m, f):
    """Brute-force ranks with the known entity removed: tail query (h, r) never counts h, head query (r, t) never
    counts t."""
    with torch.no_grad():
        E = m.forward_fusion(f.text, f.rgb, f.depth, f.mask, geo=f.geo)
    true = tp._true_triplets()
    ents = torch.arange(tp.N)
    out = {k: [] for k in ("rank_head", "rank_tail", "rank_head_img", "rank_tail_img", "rank_rel")}
    for h, r, t in tp.TEST.tolist():
        s_t = _score(m, E, f.geo, f.mask, torch.full((tp.N,), h), torch.full((tp.N,), r), ents)
        s_h = _score(m, E, f.geo, f.mask, ents, torch.full((tp.N,), r), torch.full((tp.N,), t))
        ok_t = torch.ones(tp.N, dtype=torch.bool)
        ok_t[list(true.get((h, r), set()) | {t, h})] = False
        ok_h = torch.ones(tp.N, dtype=torch.bool)
        ok_h[[e for e in range(tp.N) if t in true.get((e, r), set())] + [h, t]] = False
        same = tp.IMG == tp.IMG[h]
        out["rank_tail"].append(int(((s_t > s_t[t]) & ok_t).sum()) + 1)
        out["rank_head"].append(int(((s_h > s_h[h]) & ok_h).sum()) + 1)
        out["rank_tail_img"].append(int(((s_t > s_t[t]) & ok_t & same).sum()) + 1)
        out["rank_head_img"].append(int(((s_h > s_h[h]) & ok_h & same).sum()) + 1)
        rs = torch.arange(tp.R)
        s_r = _score(m, E, f.geo, f.mask, torch.full((tp.R,), h), rs, torch.full((tp.R,), t))
        ok_r = torch.tensor([t not in true.get((h, rr), set()) for rr in range(tp.R)])
        out["rank_rel"].append(int(((s_r > s_r[r]) & ok_r).sum()) + 1)
    return out


def _loader():
    return [{"h_id": tp.TEST[:4, 0], "r_id": tp.TEST[:4, 1], "t_id": tp.TEST[:4, 2]},
            {"h_id": tp.TEST[4:, 0], "r_id": tp.TEST[4:, 1], "t_id": tp.TEST[4:, 2]}]


def test_noself_ranks_match_brute_force():
    for variant in ("depth_stats_mlp", "depth_stats_only"):
        m = tp._variant_model(variant)
        tp._randomize(m)
        f = tp._feats()
        got = ev.evaluate_link_prediction(m, f.text, f.rgb, f.depth, _loader(),
                                          ev.add_self_filter(tp._true_triplets(), tp.TEST), tp.CPU,
                                          return_ranks=True, desc="t", all_mask=f.mask, all_geo=f.geo,
                                          entity_image=tp.IMG)["ranks"]
        want = _brute_noself(m, f)
        for k, v in want.items():
            assert np.array_equal(np.asarray(got[k], dtype=np.float64), np.asarray(v, dtype=np.float64)), \
                (variant, k, got[k], v)


def test_run_checks_the_e3_mrr_then_ranks_without_self():
    m = tp._variant_model("depth_stats_mlp")
    tp._randomize(m)
    f = tp._feats()
    normal = ev.evaluate_link_prediction(m, f.text, f.rgb, f.depth, _loader(), tp._true_triplets(), tp.CPU,
                                         desc="t", all_mask=f.mask, all_geo=f.geo, entity_image=tp.IMG)
    kw = dict(model=m, feats=f, triples=tp.TEST, all_true=tp._true_triplets(), device=tp.CPU,
              entity_image=tp.IMG, batch_size=4)
    try:
        ne.run(expected_mrr=normal["mrr"] + 2e-4, **kw)
        raise AssertionError("a test MRR that does not repeat E3 must stop the run")
    except ne.Mismatch:
        pass
    out = ne.run(expected_mrr=normal["mrr"] + 5e-5, **kw)
    assert abs(out["normal"]["mrr"] - normal["mrr"]) < 1e-12
    want = _brute_noself(m, f)
    assert np.array_equal(np.asarray(out["noself"]["ranks"]["rank_tail"], dtype=np.float64), want["rank_tail"])
    # removing a candidate never makes a rank worse
    assert out["noself"]["mrr"] >= out["normal"]["mrr"]


def test_checkpoint_round_trip():
    m = tp._variant_model("depth_stats_mlp")
    tp._randomize(m)
    kw = dict(tp.VARIANTS["depth_stats_mlp"])
    opts = tp.effective_options(kw, input_norm=True, depth_dropout=0.0, text_proj=True, depth_stats_dim=tp.K,
                                depth_stats=True)
    ck = {"state_dict": m.state_dict(), "variant": "depth_stats_mlp", "model_kwargs": kw, "options": opts,
          "args": {"dropout": 0.0}, "epoch": 20}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt.pt")
        torch.save(ck, p)
        m2 = ne.load_model(p, tp.R, tp.D, tp.CPU)
    for (a, x), (b, y) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert a == b and torch.equal(x, y)
    assert not m2.training


def test_box_mlp_cell():
    """14.3: box_mlp = depth_stats_mlp fed the E2 box table (key "box"), tuned in geometry-e15/<dataset>/box_mlp/."""
    assert e3.E15_CELLS == {"Spatial-VRD": ("depth_stats_mlp", "box_mlp"),
                            "Spatial-VRD-Trans": ("depth_stats_mlp", "box_mlp")}
    assert e3.cell_variant("box_mlp") == "depth_stats_mlp" and e3.is_e15("box_mlp")
    assert e3.E15_BOX_KEY == {"box_mlp": "box"}
    assert "box_mlp" not in e3.BOX_CELLS            # E2 tune folders and the linear box variant are untouched
    for ds in e3.E15_CELLS:
        assert e3.source_dir(ds, "box_mlp") == f"geometry-e15/{ds}/box_mlp"
        assert e3.CELLS[ds][-2:] == ("depth_stats_mlp", "box_mlp")


def test_noself_cells_and_folder():
    assert ne.CELLS == ("no_depth", "depth_stats_only", "box", "box_grid9", "depth_stats_mlp", "box_mlp")
    assert ne.out_dir("Spatial-VRD", "box") == "geometry-e15-noself/Spatial-VRD/box"


def _v(**kw):
    """Verdicts of the three pairs on one dataset; every metric 'equal' unless given (e.g. A_I='yes')."""
    out = {p: {m: "equal" for m in e15.METRICS} for p in e15.PAIRS}
    for k, val in kw.items():
        p, m = k.split("_")
        out[p][m] = val
    return out


def _rules(a, b=None):
    return dict((name, (status, text)) for name, status, text in e15.read_rules({
        "Spatial-VRD": a, "Spatial-VRD-Trans": a if b is None else b}))


def test_rule_in_image():
    assert _rules(_v(A_I="yes"))["in_image"][0] == "helps"
    assert _rules(_v(A_I="yes"), _v(A_I="equal"))["in_image"][0] == "no"
    assert _rules(_v())["in_image"][0] == "no"


def test_rule_same_image_shortcut():
    """Rule 2 as amended on 22/12/2026: read on X (the truth against the other-image candidates only)."""
    assert _rules(_v(A_X="yes"))["shortcut"][0] == "same-image shortcut"
    assert _rules(_v(A_X="yes", A_I="yes"))["shortcut"][0] == "same-image shortcut"
    assert _rules(_v(A_X="yes"), _v(A_X="unclear"))["shortcut"][0] == "no shortcut"
    assert _rules(_v(A_N="yes", A_I="yes"))["shortcut"][0] == "no shortcut"
    assert e15.METRICS == ("N", "I", "R", "X")


def test_rule_relation():
    assert _rules(_v())["relation"][0] == "no evidence"
    assert _rules(_v(A_R="yes", C_R="yes"))["relation"][0] == "more than the box"
    assert _rules(_v(A_R="yes", C_R="equal"))["relation"][0] == "as the box"
    assert _rules(_v(A_R="yes", C_R="yes (negative)"))["relation"][0] == "box carries more"
    assert _rules(_v(A_R="yes", C_R="yes"), _v(A_R="yes", C_R="equal"))["relation"][0] == "inconsistent"
    assert _rules(_v(A_R="yes"), _v(A_R="unclear"))["relation"][0] == "no evidence"


def test_rule_form_or_depth():
    assert _rules(_v(B_I="yes"))["form"][0] == "scorer"
    assert _rules(_v())["form"][0] == "not for the box"
    assert _rules(_v(B_I="yes"), _v())["form"][0] == "inconsistent"


def test_rule_main_model():
    assert _rules(_v(A_N="yes", A_I="yes"))["main_model"][0] == "consider"
    assert _rules(_v(A_N="yes"))["main_model"][0] == "unchanged"
    assert _rules(_v(A_N="yes", A_I="yes"), _v(A_I="yes"))["main_model"][0] == "unchanged"


def test_rules_incomplete():
    out = dict((n, s) for n, s, _ in e15.read_rules({"Spatial-VRD": _v(A_I="yes")}))
    assert set(out.values()) == {"incomplete"}


def _write_cell(root, ds, cell, seed, ranks):
    """Rank files of one seed as noself_eval writes them (stem as E3)."""
    d = os.path.join(root, ds, cell)
    os.makedirs(d, exist_ok=True)
    stem = f"geometry_{ds}_{cell}_tag_seed{seed}"
    keys = np.array([[1, 0, 2], [3, 1, 4], [5, 0, 6]])
    with open(os.path.join(d, f"ranks_{stem}_test_noself.csv"), "w", encoding="utf-8") as fh:
        fh.write("h_id,r_id,t_id,rank_head,rank_tail\n")
        for (h, r, t), (a, b) in zip(keys, ranks["N"]):
            fh.write(f"{h},{r},{t},{a},{b}\n")
    with open(os.path.join(d, f"ranks_{stem}_test_noself_aux.csv"), "w", encoding="utf-8") as fh:
        fh.write("h_id,r_id,t_id,rank_head_img,rank_tail_img,rank_rel\n")
        for (h, r, t), (a, b), c in zip(keys, ranks["I"], ranks["R"]):
            fh.write(f"{h},{r},{t},{a},{b},{c}\n")
    with open(os.path.join(d, f"metrics_noself_{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "stem": stem, "normal": {"mrr": 0.1}, "noself": {"mrr": 0.2,
                   "in_image": {"known_beats_truth": 0.0}}, "e3_known_beats_truth": 0.5}, fh)


def test_load_cell_refuses_in_image_rank_above_all_entity_rank():
    with tempfile.TemporaryDirectory() as root:
        _write_cell(root, "Spatial-VRD", "box", 42, {"N": [(1, 2), (2, 4), (2, 1)], "I": [(1, 1), (3, 4), (1, 2)],
                                                      "R": [1, 2, 5]})
        try:
            e15.load_cell(os.path.join(root, "Spatial-VRD"), "box")
            raise AssertionError("an in-image rank above the all-entity rank must be refused")
        except ValueError:
            pass


def test_load_cell_reciprocal_ranks():
    with tempfile.TemporaryDirectory() as root:
        _write_cell(root, "Spatial-VRD", "box", 42, {"N": [(1, 2), (4, 4), (2, 1)], "I": [(1, 1), (2, 4), (1, 1)],
                                                      "R": [1, 2, 5]})
        c = e15.load_cell(os.path.join(root, "Spatial-VRD"), "box")
    s = c[42]
    assert np.allclose(s["N"], [(1 + 0.5) / 2, 0.25, (0.5 + 1) / 2])
    assert np.allclose(s["I"], [1.0, (0.5 + 0.25) / 2, 1.0])
    assert np.allclose(s["R"], [1.0, 0.5, 0.2])
    # X: rank among the truth and the other-image candidates = rank_N - rank_I + 1 per direction
    assert np.allclose(s["X"], [(1 / 1 + 1 / 2) / 2, (1 / 3 + 1 / 1) / 2, (1 / 2 + 1 / 1) / 2])
    assert s["metrics"]["seed"] == 42


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(exc).__name__, exc)
    print("done fail=%d" % fails)
    sys.exit(1 if fails else 0)
