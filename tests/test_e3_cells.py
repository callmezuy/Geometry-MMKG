"""
E3 cells (scripts/e3_cells.py): cell list, configuration resolution through tune_summary.choose, e3_cell.json,
train.py arguments and seed state (docs/superpowers/specs/2026-11-27-e3-official-runs-design.md 5.1, 5.3-5.5).
Run from Code/:  python tests/test_e3_cells.py
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_cells as e3  # noqa: E402


def _run(root, variant, lr, do, mrr, epochs=100, best_epoch=20, tag="inorm-ddrop0.3-tproj-dstat", commit="abc"):
    cfg = f"lr{lr:g}-do{do:g}" + (f"-ep{epochs}" if epochs != 100 else "")
    d = os.path.join(root, variant, cfg)
    os.makedirs(d, exist_ok=True)
    m = {"tune": True, "variant": variant, "config": {"lr": lr, "dropout": do}, "seed": 42, "options_tag": tag,
         "epoch_budget": {"epochs": epochs}, "best_epoch": best_epoch, "code_commit": commit,
         "best_valid": {"mrr": mrr, "hits@1": 0.1, "hits@10": 0.5, "mr": 10.0}}
    with open(os.path.join(d, f"metrics_geometry_x_{variant}_{tag}_{cfg}_seed42.json"), "w", encoding="utf-8") as f:
        json.dump(m, f)


def _grid(root, variant, best, best_mrr=0.30, tag="inorm-ddrop0.3-tproj-dstat"):
    """Base grid with every point at 0.20 except `best` (lr, dropout) at best_mrr."""
    for lr in (1e-4, 3e-4, 1e-3):
        for do in (0.1, 0.3):
            _run(root, variant, lr, do, best_mrr if (lr, do) == best else 0.20, tag=tag)


def test_cells_and_seeds():
    # 59 E3 runs + E7 (3 cells x 3 seeds on FB15k-237-IMG and Spatial-VRD) + E11 (1 + 2 + 2 cells x 3 seeds)
    # + E12 (2 cells x 3 seeds on Spatial-VRD, 1 x 3 on FB15k-237-IMG, 1 x 1 on MKG-Y)
    # + E13 7.4 (grid25_stats x 3 seeds on Spatial-VRD and Spatial-VRD-Trans)
    # + E14 H3 (crop_stats x 3 seeds on Spatial-VRD and Spatial-VRD-Trans)
    # + E15 H4 (depth_stats_mlp x 3 seeds on Spatial-VRD and Spatial-VRD-Trans) + its box_mlp control (same)
    # + E16 (3 cells x 3 seeds on FB15k-237-IMG, x 1 on MKG-Y)
    assert sum(len(e3.CELLS[d]) * len(e3.SEEDS[d]) for d in e3.CELLS) == 59 + 18 + 15 + 10 + 6 + 6 + 6 + 6 + 12
    assert set(e3.CELLS) == set(e3.SEEDS)
    assert e3.SEEDS["MKG-Y"] == (42,) and e3.SEEDS["Spatial-VG"] == (42,) and e3.SEEDS["Spatial-VRD"] == (42, 43, 44)
    assert e3.CELLS["FB15k-237-IMG"] == ("no_depth", "fixed", "fixed_no_rgb", "fixed_no_text", "text_only",
                                         "fixed_dav2", "rgb_only", "dstat_mlp", "dpca_mlp", "rand_mlp")
    assert e3.CELLS["Spatial-VRD"][7:10] == ("depth_stats_no_rgb", "depth_stats_no_text", "text_only")
    assert e3.CELLS["Spatial-VRD"][10:12] == e3.CELLS["Spatial-VRD-Trans"][-6:-4] == ("dav2_stats", "dav2_box_grid9")
    assert e3.CELLS["Spatial-VRD"][-6:] == ("rgb_only", "depth_alone_stats", "grid25_stats", "crop_stats",
                                            "depth_stats_mlp", "box_mlp")
    assert e3.CELLS["MKG-Y"] == ("no_depth", "fixed", "text_only", "dstat_mlp", "dpca_mlp", "rand_mlp")
    assert e3.CELLS["FB15K-237-ind"] == ("no_depth", "fixed")
    for ds, cells in e3.E7_CELLS.items():
        for c in cells:
            assert e3.cell_variant(c) == c and e3.source_dir(ds, c) == f"geometry-tune/{ds}"
    assert e3.CELLS["Spatial-VG"] == ("no_depth", "fixed", "depth_stats_only")
    assert e3.CELLS["Spatial-VRD-Trans"] == ("no_depth", "depth_stats_only", "depth_map_only", "fixed", "box",
                                             "box_grid9", "boxnorm", "dav2_stats", "dav2_box_grid9",
                                             "grid25_stats", "crop_stats", "depth_stats_mlp", "box_mlp")
    assert e3.cell_variant("boxnorm") == e3.cell_variant("box") == "depth_stats_only"
    assert e3.cell_variant("fixed") == "fixed"


def test_e11_cells():
    assert e3.cell_variant("fixed_dav2") == "fixed" and e3.cell_variant("dav2_stats") == "depth_stats_only"
    assert e3.cell_variant("dav2_box_grid9") == "depth_stats_only" and e3.is_e11("dav2_stats")
    assert e3.source_dir("Spatial-VRD", "dav2_box_grid9") == "geometry-e11/Spatial-VRD/dav2_box_grid9"
    assert e3.source_dir("FB15k-237-IMG", "fixed_dav2") == "geometry-e11/FB15k-237-IMG/fixed_dav2"
    r = {"variant": "fixed", "lr": 1e-3, "dropout": 0.1, "epochs": 200,
         "expected": {"valid_mrr": 0.33, "best_epoch": 110}}
    a = e3.train_args(r, "d", 43, "o", depth_emb="/x/ent_depth_emb_dav2.pt")
    assert a[a.index("--depth-emb") + 1] == "/x/ent_depth_emb_dav2.pt" and "--depth-stats" not in a
    assert "--depth-emb" not in e3.train_args(r, "d", 43, "o")
    rec = e3.cell_record(r, None, "abc", "c1", depth_emb="/x/ent_depth_emb_dav2.pt")
    assert rec["depth_emb"] == "ent_depth_emb_dav2.pt"
    assert "depth_emb" not in e3.cell_record(r, None, None, "c1")


def test_e13_cells():
    """E13 7.4 (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.3, 7.3 passed with n* = 25 on 06/12/2026):
    depth_stats_only fed the 25-number ZipDepth grid, tuned in geometry-e13/<dataset>/grid25_stats/, one table for
    both VRD sets (same entities and image mask)."""
    assert e3.E13_CELLS == {"Spatial-VRD": ("grid25_stats",), "Spatial-VRD-Trans": ("grid25_stats",)}
    assert e3.cell_variant("grid25_stats") == "depth_stats_only" and e3.is_e13("grid25_stats")
    assert not e3.is_e13("dav2_stats") and not e3.is_e11("grid25_stats")
    for ds in ("Spatial-VRD", "Spatial-VRD-Trans"):
        assert e3.source_dir(ds, "grid25_stats") == f"geometry-e13/{ds}/grid25_stats"
    assert e3.E13_TABLE == {"grid25_stats": ("geometry-e13/Spatial-VRD/depth_stats_grids.pt", "grid25")}
    assert "grid25_stats" not in e3.ablation_names()


def test_e15_pair_cells():
    """E15 H4 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 7.3): the variant depth_stats_mlp with the
    dataset's own depth table (no --depth-stats), tuned in geometry-e15/<dataset>/depth_stats_mlp/."""
    assert all(e3.E15_CELLS[ds][0] == "depth_stats_mlp" for ds in ("Spatial-VRD", "Spatial-VRD-Trans"))
    assert e3.cell_variant("depth_stats_mlp") == "depth_stats_mlp" and e3.is_e15("depth_stats_mlp")
    assert not e3.is_e15("crop_stats") and not e3.is_e14("depth_stats_mlp") and not e3.is_e13("depth_stats_mlp")
    for ds in e3.E15_CELLS:
        assert e3.source_dir(ds, "depth_stats_mlp") == f"geometry-e15/{ds}/depth_stats_mlp"
    assert "depth_stats_mlp" not in e3.ablation_names()
    assert "depth_stats_mlp" not in e3.CELLS["Spatial-VG"] and "depth_stats_mlp" not in e3.CELLS["MKG-Y"]
    # the E3 command uses the dataset table (no --depth-stats), like depth_stats_only
    r = {"variant": "depth_stats_mlp", "lr": 3e-4, "dropout": 0.1, "epochs": 40,
         "expected": {"valid_mrr": 0.3, "best_epoch": 20}}
    a = e3.train_args(r, "data/Spatial-VRD", 43, "out")
    assert "--depth-stats" not in a and a[a.index("--variant") + 1] == "depth_stats_mlp"


def test_e14_crop_cells():
    """E14 H3 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 6.3): depth_stats_only fed the grid9 of
    each box's own depth map (box cropped, run through ZipDepth as an image of its own), tuned in
    geometry-e14/<dataset>/crop_stats/; one plain [n_ent, 9] table for both VRD sets (same entities and image mask)."""
    assert e3.E14_CELLS == {"Spatial-VRD": ("crop_stats",), "Spatial-VRD-Trans": ("crop_stats",)}
    assert e3.cell_variant("crop_stats") == "depth_stats_only" and e3.is_e14("crop_stats")
    assert not e3.is_e14("grid25_stats") and not e3.is_e13("crop_stats") and not e3.is_e11("crop_stats")
    for ds in ("Spatial-VRD", "Spatial-VRD-Trans"):
        assert e3.source_dir(ds, "crop_stats") == f"geometry-e14/{ds}/crop_stats"
    assert e3.E14_TABLE == {"crop_stats": ("geometry-e14/Spatial-VRD/ent_depth_stats_crop.pt", None)}
    assert "crop_stats" not in e3.ablation_names()
    assert e3.E14_CELLS.keys() <= e3.E13_CELLS.keys()      # only the VRD sets
    assert "crop_stats" not in e3.CELLS["Spatial-VG"] and "crop_stats" not in e3.CELLS["FB15k-237-IMG"]


def test_box_source_dirs():
    assert e3.source_dir("Spatial-VRD", "box_grid9") == "geometry-e2/Spatial-VRD/box_grid9"
    assert e3.source_dir("Spatial-VRD", "boxnorm") == "geometry-e2b/Spatial-VRD/boxnorm"
    assert e3.source_dir("Spatial-VRD", "fixed") == "geometry-tune/Spatial-VRD"


def test_resolve_picks_the_choice():
    with tempfile.TemporaryDirectory() as hf:
        root = os.path.join(hf, "geometry-tune", "Spatial-VRD")
        # fixed: 3e-4 / 0 wins, late at 100 epochs, doubled to 200 and still late -> final, lower bound
        _grid(root, "fixed", None)
        _run(root, "fixed", 3e-4, 0.0, 0.31, epochs=100, best_epoch=100)
        _run(root, "fixed", 3e-4, 0.0, 0.33021234, epochs=200, best_epoch=200, commit="def")
        r = e3.resolve(hf, "Spatial-VRD", "fixed")
        assert (r["lr"], r["dropout"], r["epochs"]) == (3e-4, 0.0, 200), r
        assert r["expected"] == {"valid_mrr": 0.33021234, "best_epoch": 200} and r["lower_bound"] is True
        assert r["variant"] == "fixed" and r["cell"] == "fixed" and r["tune_code_commit"] == "def"
        assert r["source_dir"] == "geometry-tune/Spatial-VRD" and r["source_file"].endswith("-ep200_seed42.json")
        assert r["options_tag"] == "inorm-ddrop0.3-tproj-dstat" and r["n_configs"] == 8
        assert not os.path.isabs(r["source_file"])
        # no_depth: best at the lr edge, the edge point is missing -> not final
        _grid(root, "no_depth", (1e-3, 0.3))
        for bad in ("no_depth", "depth_map_only"):            # not final / no runs at all
            try:
                e3.resolve(hf, "Spatial-VRD", bad)
                raise AssertionError(f"{bad} must not resolve")
            except ValueError:
                pass
        # a box cell reads its own E2 folder, variant depth_stats_only
        box = os.path.join(hf, "geometry-e2", "Spatial-VRD", "box")
        _grid(box, "depth_stats_only", (3e-4, 0.1), 0.28)
        _run(box, "depth_stats_only", 3e-4, 0.0, 0.27)
        r = e3.resolve(hf, "Spatial-VRD", "box")
        assert r["variant"] == "depth_stats_only" and (r["lr"], r["dropout"], r["epochs"]) == (3e-4, 0.1, 100)
        assert r["lower_bound"] is False and r["source_dir"] == "geometry-e2/Spatial-VRD/box"


def test_table_digest_ignores_source():
    with tempfile.TemporaryDirectory() as d:
        t = {"box": torch.arange(18, dtype=torch.float32).reshape(2, 9), "box_grid9": torch.ones(2, 18)}
        t["box"][1, 3] = float("nan")
        a, b, c = (os.path.join(d, n) for n in ("a.pt", "b.pt", "c.pt"))
        torch.save({**t, "model": "box", "source": "/machine/one/path"}, a)
        torch.save({**t, "model": "box", "source": "/another/machine"}, b)
        t2 = {k: v.clone() for k, v in t.items()}
        t2["box"][0, 0] = 0.5
        torch.save({**t2, "source": "x"}, c)
        assert e3.table_digest(a, ("box",)) == e3.table_digest(b, ("box",))
        assert len(e3.table_digest(a, ("box",))) == 64
        assert e3.table_digest(a, ("box",)) != e3.table_digest(c, ("box",))
        assert e3.table_digest(a, ("box",)) != e3.table_digest(a, ("box_grid9",))


def _resolved():
    return {"dataset": "Spatial-VRD", "cell": "box", "variant": "depth_stats_only", "lr": 1e-4, "dropout": 0.0,
            "epochs": 100, "source_dir": "geometry-e2/Spatial-VRD/box", "source_file": "depth_stats_only/x/m.json",
            "tune_code_commit": "d8e426f", "options_tag": "inorm-ddrop0.3-tproj-dstat_box_geometry_box",
            "n_configs": 8, "expected": {"valid_mrr": 0.2853, "best_epoch": 60}, "lower_bound": False}


def test_cell_record_check():
    rec = e3.cell_record(_resolved(), "/work/e2/Spatial-VRD/box_geometry.pt:box", "f" * 64, "aaa")
    assert rec["depth_stats"] == "box_geometry.pt:box" and rec["table_sha256"] == "f" * 64
    assert rec["e3_code_commit"] == "aaa" and rec["lr"] == 1e-4 and rec["expected"]["best_epoch"] == 60
    assert "/work" not in json.dumps(rec)
    e3.check_cell_record(rec, {**rec, "e3_code_commit": "bbb"})
    for key, value in (("lr", 3e-4), ("table_sha256", "0" * 64), ("epochs", 200)):
        try:
            e3.check_cell_record(rec, {**rec, key: value})
            raise AssertionError(f"a different {key} must be refused")
        except ValueError as err:
            assert key in str(err)
    plain = e3.cell_record({**_resolved(), "cell": "fixed", "variant": "fixed"}, None, None, "aaa")
    assert plain["depth_stats"] is None and plain["table_sha256"] is None


def test_train_args():
    r = {**_resolved(), "expected": {"valid_mrr": 0.33021234, "best_epoch": 60}}
    a42 = e3.train_args(r, "/data/Spatial-VRD", 42, "/out", "/t/box_geometry.pt:box")
    i = a42.index("--expect-valid")
    mrr, epoch = a42[i + 1].split(":")
    assert float(mrr) == 0.33021234 and int(epoch) == 60
    for flag, value in (("--variant", "depth_stats_only"), ("--seed", "42"), ("--epochs", "100"), ("--out", "/out"),
                        ("--depth-stats", "/t/box_geometry.pt:box"), ("--data", "/data/Spatial-VRD")):
        assert a42[a42.index(flag) + 1] == value, flag
    assert float(a42[a42.index("--lr") + 1]) == 1e-4 and float(a42[a42.index("--dropout") + 1]) == 0.0
    a43 = e3.train_args(r, "/data/Spatial-VRD", 43, "/out")
    assert "--expect-valid" not in a43 and "--depth-stats" not in a43 and a43[a43.index("--epochs") + 1] == "100"
    assert "--tune" not in a42 and "--dev" not in a42
    assert e3.stem("Spatial-VRD", "fixed", "inorm-ddrop0.3-tproj-dstat", 43) == \
        "geometry_Spatial-VRD_fixed_inorm-ddrop0.3-tproj-dstat_seed43"


def test_seed_state():
    assert e3.seed_state(None) == "todo"
    assert e3.seed_state({"test": {"mrr": 0.3}}) == "done"
    assert e3.seed_state({"test": {"mrr": 0.3}, "expect_valid": {"ok": True}}) == "done"
    assert e3.seed_state({"expect_valid": {"ok": False}}) == "mismatch"
    try:
        e3.seed_state({"best_valid": {}})
        raise AssertionError("metrics without test and without expect_valid must be refused")
    except ValueError:
        pass


def test_resolve_refuses_mixed_tags():
    with tempfile.TemporaryDirectory() as hf:
        root = os.path.join(hf, "geometry-tune", "Spatial-VRD")
        _grid(root, "fixed", (3e-4, 0.1))
        _run(root, "fixed", 3e-4, 0.0, 0.25, tag="inorm-tproj-dstat")          # an ablation run in the same folder
        try:
            e3.resolve(hf, "Spatial-VRD", "fixed")
            raise AssertionError("mixed options tags must be refused")
        except ValueError as err:
            assert "tag" in str(err)


def test_predicted_options_tag():
    r = _resolved()
    with tempfile.TemporaryDirectory() as root:
        vrd, kg = os.path.join(root, "Spatial-VRD"), os.path.join(root, "FB15k-237-IMG")
        os.makedirs(vrd)
        os.makedirs(kg)
        torch.save(torch.zeros(2, 9), os.path.join(vrd, "ent_depth_stats.pt"))
        plain = {**r, "variant": "fixed"}
        assert e3.predicted_options_tag(e3.train_args(plain, vrd, 42, "/o")) == "inorm-ddrop0.3-tproj-dstat"
        assert e3.predicted_options_tag(e3.train_args(plain, kg, 43, "/o")) == "inorm-ddrop0.3-tproj"
        assert e3.predicted_options_tag(e3.train_args(r, vrd, 42, "/o", "/w/e2/Spatial-VRD/box_geometry.pt:box"))             == "inorm-ddrop0.3-tproj-dstat_box_geometry_box"
        assert e3.predicted_options_tag(e3.train_args(r, vrd, 42, "/o", "/w/depth_stats_boxnorm.pt:grid9"))             == "inorm-ddrop0.3-tproj-dstat_boxnorm_grid9"


def _ft_resolved(hf, dataset, cell, tag):
    root = os.path.join(hf, "feature-transe-tune", dataset)
    _grid(root, cell, (3e-4, 0.1), tag=tag)
    _run(root, cell, 3e-4, 0.0, 0.20, tag=tag)          # the point below the best dropout: the choice is final
    return e3.resolve(hf, dataset, cell, model="feature_transe")


def test_feature_transe_cells():
    ft = e3.cells("feature_transe")
    assert sum(len(ft[d]) * len(e3.SEEDS[d]) for d in e3.SEEDS) == 35
    assert ft["Spatial-VG"] == ("no_depth", "depth", "depth_stats_only")
    assert ft["FB15k-237-IMG"] == ("no_depth", "depth") == e3.FT_CELLS["MKG-Y"]
    assert e3.cells() is e3.CELLS and e3.cells("geometry") is e3.CELLS


def test_feature_transe_resolve_record_args():
    with tempfile.TemporaryDirectory() as hf:
        r = _ft_resolved(hf, "Spatial-VRD", "depth", "dstat")
        assert r["source_dir"] == "feature-transe-tune/Spatial-VRD" and r["model"] == "feature_transe"
        assert r["variant"] == "depth" and r["lr"] == 3e-4 and r["dropout"] == 0.1
        assert e3.source_dir("Spatial-VRD", "depth", "feature_transe") == "feature-transe-tune/Spatial-VRD"
        rec = e3.cell_record(r, None, None, "c")
        assert rec["model"] == "feature_transe"
        a = e3.train_args(r, "/d/Spatial-VRD", 42, "/o")
        assert a[a.index("--model") + 1] == "feature_transe" and "--expect-valid" in a


def test_geometry_record_keys_unchanged():
    with tempfile.TemporaryDirectory() as hf:
        root = os.path.join(hf, "geometry-tune", "Spatial-VRD")
        _grid(root, "fixed", (3e-4, 0.1))
        _run(root, "fixed", 3e-4, 0.0, 0.20)          # the point below the best dropout: the choice is final
        r = e3.resolve(hf, "Spatial-VRD", "fixed")
        assert set(e3.cell_record(r, None, None, "c")) == {
            "dataset", "cell", "variant", "lr", "dropout", "epochs", "source_dir", "source_file",
            "tune_code_commit", "options_tag", "n_configs", "expected", "lower_bound", "depth_stats",
            "table_sha256", "e3_code_commit"}
        assert "--model" not in e3.train_args(r, "/d/Spatial-VRD", 42, "/o")
        assert e3.e3_root() == "geometry-e3"


def test_feature_transe_stems_and_tags():
    assert (
        e3.stem("Spatial-VRD", "no_depth", "base", 43, model="feature_transe")
        == "feature-transe_Spatial-VRD_no_depth_seed43"
    )
    assert (
        e3.stem("Spatial-VRD", "depth_stats_only", "dstat", 42, model="feature_transe")
        == "feature-transe_Spatial-VRD_depth_stats_only_dstat_seed42"
    )
    assert e3.e3_root("feature_transe") == "feature-transe-e3" and e3.e3_root("geometry") == "geometry-e3"
    with tempfile.TemporaryDirectory() as hf, tempfile.TemporaryDirectory() as root:
        vrd, kg = os.path.join(root, "Spatial-VRD"), os.path.join(root, "FB15k-237-IMG")
        os.makedirs(vrd)
        os.makedirs(kg)
        torch.save(torch.zeros(2, 9), os.path.join(vrd, "ent_depth_stats.pt"))
        nd = _ft_resolved(hf, "Spatial-VRD", "no_depth", "base")
        d = _ft_resolved(hf, "Spatial-VRD", "depth", "dstat")
        dk = _ft_resolved(hf, "FB15k-237-IMG", "depth", "base")
        assert e3.predicted_options_tag(e3.train_args(nd, vrd, 42, "/o")) == "base"
        assert e3.predicted_options_tag(e3.train_args(d, vrd, 42, "/o")) == "dstat"
        assert e3.predicted_options_tag(e3.train_args(dk, kg, 42, "/o")) == "base"


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E3 cell tests passed")
