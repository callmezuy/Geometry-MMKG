"""
E12 summary (scripts/e12_summary.py; docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 4.3, 4.4, 6, test
list 10): Shapley values of text, RGB and depth on Spatial-VRD per query, the empty coalition in closed form (half
tie rule), and the MMKG pairs and readings of 6.2 / 6.3.
Run from Code/:  python tests/test_e12_summary.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import e3_cells  # noqa: E402
import e12_summary as e12  # noqa: E402

VRD = "Spatial-VRD"
R = 4


# ---------------------------------------------------------------- the game itself

def _game(rng, n=50):
    return {c: rng.random(n) for c in ("", "T", "R", "D", "TR", "TD", "RD", "TRD")}


def test_coalition_cells():
    assert e12.COALITIONS == {"TRD": "depth_stats_only", "TR": "no_depth", "TD": "depth_stats_no_rgb",
                              "RD": "depth_stats_no_text", "T": "text_only", "R": "rgb_only",
                              "D": "depth_alone_stats"}


def test_efficiency():
    v = _game(np.random.default_rng(0))
    phi = e12.shapley(v)
    assert set(phi) == {"T", "R", "D"}
    assert np.allclose(phi["T"] + phi["R"] + phi["D"], v["TRD"] - v[""], atol=1e-12, rtol=0)


def test_additive_game_gives_the_own_values():
    rng = np.random.default_rng(1)
    a = {p: rng.random(30) for p in "TRD"}
    base = rng.random(30)
    v = {c: base + sum((a[p] for p in c), np.zeros(30)) for c in ("", "T", "R", "D", "TR", "TD", "RD", "TRD")}
    phi = e12.shapley(v)
    for p in "TRD":
        assert np.allclose(phi[p], a[p], atol=1e-12, rtol=0), p
    assert np.allclose(e12.interaction(v, "T", "R"), 0.0, atol=1e-12)


def test_symmetric_game_gives_equal_shares():
    w = {0: 0.0, 1: 0.2, 2: 0.5, 3: 0.9}
    v = {c: np.full(4, w[len(c)]) for c in ("", "T", "R", "D", "TR", "TD", "RD", "TRD")}
    phi = e12.shapley(v)
    assert np.allclose(phi["T"], 0.3) and np.allclose(phi["R"], 0.3) and np.allclose(phi["D"], 0.3)


def test_unanimity_game():
    """v(S) = 1 when S contains T and R: T and R split it, D gets nothing, the T-R interaction is 1."""
    v = {c: np.full(3, 1.0 if {"T", "R"} <= set(c) else 0.0) for c in ("", "T", "R", "D", "TR", "TD", "RD", "TRD")}
    phi = e12.shapley(v)
    assert np.allclose(phi["T"], 0.5) and np.allclose(phi["R"], 0.5) and np.allclose(phi["D"], 0.0)
    assert np.allclose(e12.interaction(v, "T", "R"), 1.0)


# ---------------------------------------------------------------- the empty coalition

def _vrd_data(d):
    """Two images of 6 boxes ('a_k', 'b_k'), R relations, triples inside one image only; some queries have other
    true answers (filters) in train / valid, some (h, t) pairs have two relations."""
    names = [f"a_{k}" for k in range(6)] + [f"b_{k}" for k in range(6)]
    with open(os.path.join(d, "entity2id.txt"), "w") as f:
        f.write(f"{len(names)}\n" + "".join(f"{n}\t{i}\n" for i, n in enumerate(names)))
    with open(os.path.join(d, "relation2id.txt"), "w") as f:
        f.write(f"{R}\n" + "".join(f"r{i}\t{i}\n" for i in range(R)))
    trip = []
    for off in (0, 6):
        for h in range(6):
            for k in (1, 2):
                trip.append((off + h, off + (h + k) % 6, (h + k) % R))
        trip += [(off + 0, off + 1, 3), (off + 2, off + 4, 2), (off + 0, off + 3, 1)]   # (0, r1) has two tails
    rng = np.random.default_rng(3)
    order = rng.permutation(len(trip))
    trip = [trip[i] for i in order]
    splits = {"train": trip[:12], "valid": trip[12:16], "test": trip[16:]}
    for s, rows in splits.items():
        with open(os.path.join(d, f"{s}2id.txt"), "w") as f:
            f.write(f"{len(rows)}\n" + "".join(f"{h} {t} {r}\n" for h, t, r in rows))   # OpenKE order h t r
    n, dim = len(names), 8
    g = torch.Generator().manual_seed(0)
    for k in ("text", "rgb", "depth"):
        torch.save(torch.randn(n, dim, generator=g), os.path.join(d, f"ent_{k}_emb.pt"))
    torch.save(torch.ones(n, dtype=torch.bool), os.path.join(d, "ent_img_mask.pt"))
    return np.array([(h, r, t) for h, t, r in splits["test"]], dtype=np.int64)


def test_empty_coalition_matches_a_model_with_one_representation():
    """A model that gives every entity the same representation ranks every query by the half tie rule; its main
    and in-image ranks are the closed form of e12.empty_ranks."""
    from core.data_engineering.fast_dataset import TripleBatches, entity_image_ids, get_all_true_triplets
    from core.models.end_to_end import VARIANTS, GeometryMMKGModel, effective_options
    from core.models.evaluation import evaluate_link_prediction
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, VRD)
        os.makedirs(data)
        keys = _vrd_data(data)
        kw = VARIANTS["depth_alone_stats"]
        model = GeometryMMKGModel(R, embed_dim=8, dropout=0.0, **kw,
                                  **effective_options(kw, depth_stats_dim=9, depth_stats=True)).eval()
        n = 12
        text, rgb, depth = (torch.load(os.path.join(data, f"ent_{k}_emb.pt")) for k in ("text", "rgb", "depth"))
        mask = torch.ones(n, dtype=torch.bool)
        all_true = get_all_true_triplets(data)
        img = entity_image_ids(data)
        test = torch.tensor(keys[:, [0, 1, 2]])
        m = evaluate_link_prediction(model, text, rgb, depth, TripleBatches(test, 4), all_true, torch.device("cpu"),
                                     return_ranks=True, all_mask=mask, all_geo=torch.zeros(n, 9), entity_image=img)
        e = e12.empty_ranks(keys, n, all_true, entity_image=img.numpy(), n_relations=R)
        rk = m["ranks"]
        assert np.allclose(e["rank_head"], rk["rank_head"]) and np.allclose(e["rank_tail"], rk["rank_tail"])
        assert np.allclose(e["rank_head_img"], rk["rank_head_img"])
        assert np.allclose(e["rank_tail_img"], rk["rank_tail_img"])
        assert np.all(e["rank_head"] > e["rank_head_img"])      # the other image adds candidates


def test_empty_relation_rank_by_hand():
    """All relations score the same: rank = 1 + (number of other relations not filtered) / 2."""
    keys = np.array([[0, 3, 1], [0, 1, 2]])
    all_true = {(0, 3): {1}, (0, 0): {1}, (0, 1): {2}}        # (0, 1) also holds with relation 0
    e = e12.empty_ranks(keys, 3, all_true, entity_image=np.zeros(3, dtype=int), n_relations=R)
    assert np.allclose(e["rank_rel"], [1 + (R - 2) / 2, 1 + (R - 1) / 2])
    # main ranking: 3 candidates; query (0, 3, ?) tail: no other true tail -> 1 + 2 / 2
    assert np.allclose(e["rank_tail"], [2.0, 2.0])


# ---------------------------------------------------------------- the Spatial-VRD pipeline

HALF_CELLS = ("depth_stats_no_rgb", "depth_stats_no_text", "text_only", "rgb_only", "depth_alone_stats")


def _write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n" + "".join(",".join(r) + "\n" for r in rows))


def _write_cell(root, ds, cell, keys, by_seed, half, aux_by_seed=None):
    """by_seed: {seed: (rank_head, rank_tail)}; aux_by_seed: {seed: (head_img, tail_img, rel)}. A strict-rule cell
    (E3) gets the half-rule files of the recheck, and its own strict files filled with other numbers."""
    d = os.path.join(root, ds, cell)
    os.makedirs(d, exist_ok=True)
    json.dump({"dataset": ds, "cell": cell, "variant": cell, "options_tag": "tag", "lower_bound": False},
              open(os.path.join(d, "e3_cell.json"), "w"))
    for s, (rh, rt) in by_seed.items():
        stem = e3_cells.stem(ds, cell, "tag", s)
        test = {"mrr": 0.3}
        if half:
            test.update(tie_rule="half", tie_share=0.0)
        json.dump({"seed": s, "variant": cell, "test": test}, open(os.path.join(d, f"metrics_{stem}.json"), "w"))
        rows = [[str(h), str(r), str(t), repr(float(a)), repr(float(b))] for (h, r, t), a, b in zip(keys, rh, rt)]
        bad = [[str(h), str(r), str(t), "1", "1"] for h, r, t in keys]
        head = ("h_id", "r_id", "t_id", "rank_head", "rank_tail")
        aux_head = ("h_id", "r_id", "t_id", "rank_head_img", "rank_tail_img", "rank_rel")
        aux = None
        if aux_by_seed is not None:
            hi, ti, rel = aux_by_seed[s]
            aux = [[str(h), str(r), str(t), repr(float(a)), repr(float(b)), str(int(c))]
                   for (h, r, t), a, b, c in zip(keys, hi, ti, rel)]
            bad_aux = [[str(h), str(r), str(t), "1", "1", "1"] for h, r, t in keys]
        if half:
            _write_csv(os.path.join(d, f"ranks_{stem}_test.csv"), head, rows)
            if aux is not None:
                _write_csv(os.path.join(d, f"ranks_{stem}_test_aux.csv"), aux_head, aux)
        else:
            _write_csv(os.path.join(d, f"ranks_{stem}_test.csv"), head, bad)
            _write_csv(os.path.join(d, f"ranks_{stem}_test_tiehalf.csv"), head, rows)
            json.dump({"tie_share": 0.0}, open(os.path.join(d, f"metrics_{stem}_tiehalf.json"), "w"))
            if aux is not None:
                _write_csv(os.path.join(d, f"ranks_{stem}_test_aux.csv"), aux_head, bad_aux)
                _write_csv(os.path.join(d, f"ranks_{stem}_test_tiehalf_aux.csv"), aux_head, aux)


def _own(seed, n):
    rng = np.random.default_rng(100 + seed)
    return {p: 0.05 * rng.random(n) for p in "TRD"}


def _vrd_cells(root, data_root, seeds=(42, 43, 44), skip=()):
    """An additive game per query and seed on the main and in-image MRR: RR(S) = RR(empty) + sum of own values."""
    from core.data_engineering.fast_dataset import entity_image_ids, get_all_true_triplets
    data = os.path.join(data_root, VRD)
    os.makedirs(data)
    keys = _vrd_data(data)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    e = e12.empty_ranks(keys, 12, get_all_true_triplets(data), entity_image=entity_image_ids(data).numpy(),
                        n_relations=R)
    base = (1 / e["rank_head"] + 1 / e["rank_tail"]) / 2     # RR of the empty coalition; the cells below get
    base_img = (1 / e["rank_head_img"] + 1 / e["rank_tail_img"]) / 2   # equal head and tail ranks, RR = 1 / rank
    for coalition, cell in e12.COALITIONS.items():
        if cell in skip:
            continue
        by, aux = {}, {}
        for s in seeds:
            a = _own(s, len(keys))
            rr = base + sum((a[p] for p in coalition), np.zeros(len(keys)))
            rr_img = base_img + sum((a[p] for p in coalition), np.zeros(len(keys)))
            by[s] = (1 / rr, 1 / rr)
            rel = np.random.default_rng(s + len(coalition)).integers(1, R + 1, len(keys))
            aux[s] = (1 / rr_img, 1 / rr_img, rel)
        _write_cell(root, VRD, cell, keys, by, half=cell in HALF_CELLS, aux_by_seed=aux)
    return keys, e


def test_vrd_shapley_from_the_cells():
    with tempfile.TemporaryDirectory() as tmp:
        root, data_root = os.path.join(tmp, "e3"), os.path.join(tmp, "data")
        keys, e = _vrd_cells(root, data_root)
        md, data = e12.summarize(root, data_root, n_boot=200, mmkg=())
        sh = data[VRD]["shapley"]
        assert set(sh) == {"mrr", "in_image", "relation"}
        for metric in ("mrr", "in_image"):
            for s in (42, 43, 44):
                a = _own(s, len(keys))
                for p in "TRD":
                    assert abs(sh[metric]["players"][p]["seeds"][s]["phi"] - a[p].mean()) < 1e-9, (metric, p, s)
            shares = [sh[metric]["players"][p]["share"] for p in "TRD"]
            assert abs(sum(shares) - 1.0) < 1e-9
        rel = sh["relation"]
        for s in (42, 43, 44):                           # efficiency on the integer relation ranks
            total = sum(rel["players"][p]["seeds"][s]["phi"] for p in "TRD")
            assert abs(total - rel["seeds"][s]["v_full_minus_empty"]) < 1e-9
        assert rel["empty_mrr"] == float(np.mean(1 / e["rank_rel"]))
        assert set(sh["mrr"]["ratio_D_R"]) >= {"ratio", "lo", "hi", "reading"}
        assert "interaction_T_R" in sh["mrr"]
        assert "Shapley" in md


def test_command_line_run_from_another_folder():
    """The script imports core/ itself: run as `python scripts/e12_summary.py` in a fresh process, from a folder that
    is not Code/, it writes the summary files."""
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        root, data_root = os.path.join(tmp, "e3"), os.path.join(tmp, "data")
        _vrd_cells(root, data_root)
        out = os.path.join(tmp, "e12")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "e12_summary.py"), "--root", root,
                            "--data", data_root, "--n-boot", "20", "--out", out], cwd=tmp, env=env,
                           capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr[-2000:]
        assert "Shapley" in open(out + ".md", encoding="utf-8").read()
        assert json.load(open(out + ".json", encoding="utf-8"))[VRD]["shapley"] is not None


def test_vrd_incomplete_without_a_coalition():
    with tempfile.TemporaryDirectory() as tmp:
        root, data_root = os.path.join(tmp, "e3"), os.path.join(tmp, "data")
        _vrd_cells(root, data_root, skip=("rgb_only",))
        md, data = e12.summarize(root, data_root, n_boot=50, mmkg=())
        assert data[VRD]["shapley"] is None and "rgb_only" in data[VRD]["missing"]
        assert "incomplete" in md


def test_e3_cell_needs_the_half_rule_auxiliary_ranks():
    with tempfile.TemporaryDirectory() as tmp:
        root, data_root = os.path.join(tmp, "e3"), os.path.join(tmp, "data")
        _vrd_cells(root, data_root)
        d = os.path.join(root, VRD, "no_depth")
        for fn in os.listdir(d):
            if fn.endswith("_tiehalf_aux.csv"):
                os.remove(os.path.join(d, fn))
        try:
            e12.load_coalition(os.path.join(root, VRD), "no_depth")
            raise AssertionError("a strict-rule cell without half-rule auxiliary ranks must be refused")
        except ValueError as err:
            assert "e7_tie_recheck" in str(err)


# ---------------------------------------------------------------- MMKG pairs (6.2, 6.3)

def _mmkg(root, ds, better, seeds=(42, 43, 44)):
    """better: {cell: shift of the tail rank}; strict-rule E3 cells (fixed, no_depth) carry the recheck files."""
    n = 300
    i = np.arange(n)
    keys = np.stack([i % 61, i % 5, (i * 7 + 3) % 61 + 70], axis=1)
    keys = keys[np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))]
    for cell, b in better.items():
        by = {}
        for s in seeds:
            rng = np.random.default_rng(s)
            rh = rng.integers(1, 60, n).astype(float)
            rt = np.maximum(1, rng.integers(1, 60, n) - b).astype(float)
            by[s] = (rh, rt)
        _write_cell(root, ds, cell, keys, by, half=cell not in ("fixed", "no_depth"))


def test_mmkg_pairs_and_readings():
    with tempfile.TemporaryDirectory() as root:
        _mmkg(root, "FB15k-237-IMG", {"fixed": 10, "no_depth": 10, "text_only": 0, "fixed_no_text": 0,
                                      "rgb_only": 0})
        _mmkg(root, "MKG-Y", {"fixed": 0, "no_depth": 0, "text_only": 0}, seeds=(42,))
        md, data = e12.summarize(root, None, n_boot=200, vrd=False)
        p = data["mmkg"]["pairs"]
        assert p["FB15k-237-IMG"]["fixed_no_text - rgb_only"]["verdict"] == "equal"
        assert p["FB15k-237-IMG"]["no_depth - text_only"]["verdict"] == "yes"
        assert p["FB15k-237-IMG"]["fixed - no_depth"]["verdict"] == "equal"
        assert p["MKG-Y"]["no_depth - text_only"]["verdict"] == "equal"
        assert "fixed_no_text - rgb_only" not in p["MKG-Y"]
        r = data["readings"]
        assert r["6.2"] == e12.read_fb_depth("equal")
        assert r["6.3"]["action"] == "keep C2"
        assert "FB15K-237-ind" not in p                     # no cell there: not run, not reported


def test_mmkg_no_image_help_asks_for_the_inductive_run():
    with tempfile.TemporaryDirectory() as root:
        _mmkg(root, "FB15k-237-IMG", {"fixed": 0, "no_depth": 0, "text_only": 0, "fixed_no_text": 0, "rgb_only": 0})
        _mmkg(root, "MKG-Y", {"fixed": 0, "no_depth": 0, "text_only": 0}, seeds=(42,))
        _, data = e12.summarize(root, None, n_boot=200, vrd=False)
        assert data["readings"]["6.3"]["action"] == "run FB15K-237-ind text_only"


def test_fb_depth_reading():
    assert "only without text" in e12.read_fb_depth("yes")
    for v in ("equal", "yes (negative)"):
        assert "adds nothing even when" in e12.read_fb_depth(v)
    assert "as is" in e12.read_fb_depth("unclear")


def test_mmkg_reading_rule():
    keep = e12.read_mmkg_images({"FB15k-237-IMG": ("equal", "equal"), "MKG-Y": ("yes", "equal")})
    assert keep["action"] == "keep C2" and keep["datasets"] == ["MKG-Y"]
    run = e12.read_mmkg_images({"FB15k-237-IMG": ("unclear", "equal"), "MKG-Y": ("equal", "equal")})
    assert run["action"] == "run FB15K-237-ind text_only"
    narrow = e12.read_mmkg_images({"FB15k-237-IMG": ("equal", "equal"), "MKG-Y": ("equal", "equal"),
                                   "FB15K-237-ind": ("unclear", "equal")})
    assert narrow["action"] == "narrow C2"
    ind = e12.read_mmkg_images({"FB15k-237-IMG": ("equal", "equal"), "MKG-Y": ("equal", "equal"),
                                "FB15K-237-ind": ("yes", "equal")})
    assert ind["action"] == "keep C2" and ind["datasets"] == ["FB15K-237-ind"]
    odd = e12.read_mmkg_images({"FB15k-237-IMG": ("yes", "unclear"), "MKG-Y": ("equal", "equal")})
    assert odd["action"] == "not covered"


def test_ratio_reading():
    assert "less than RGB" in e12.read_ratio(0.2, 0.8, True)
    assert "about the same" in e12.read_ratio(0.6, 1.4, True)
    assert "more than RGB" in e12.read_ratio(1.1, 2.0, True)
    assert "not positive" in e12.read_ratio(0.2, 0.8, False)


def test_ratio_interval():
    rng = np.random.default_rng(5)
    d = {s: 0.01 + 0.001 * rng.standard_normal(400) for s in (42, 43, 44)}
    r = {s: 0.04 + 0.001 * rng.standard_normal(400) for s in (42, 43, 44)}
    out = e12.ratio_ci(d, r, n_boot=300)
    assert out["lo"] < out["ratio"] < out["hi"] < 1 and abs(out["ratio"] - 0.25) < 0.01 and out["r_positive"]


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E12 summary tests passed")
