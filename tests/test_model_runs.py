"""
scripts/model_runs.py: per-model result folders, options tag and tune points (spec 5.2).
Run from Code/:  python tests/test_model_runs.py
"""
import os
import sys
import tempfile

import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, CODE)
import model_runs as mr  # noqa: E402
import train  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402


def _data_dirs(root):
    vrd = os.path.join(root, "Spatial-VRD")
    kg = os.path.join(root, "FB15k-237-IMG")
    os.makedirs(vrd)
    os.makedirs(kg)
    torch.save(torch.zeros(3, 9), os.path.join(vrd, "ent_depth_stats.pt"))
    return vrd, kg


def test_results_dirs():
    assert mr.MODELS == ("geometry", "feature_transe")
    assert mr.results_dir("geometry", "tune") == "geometry-tune"
    assert mr.results_dir("geometry", "e3") == "geometry-e3"
    assert mr.results_dir("feature_transe", "tune") == "feature-transe-tune"
    assert mr.results_dir("feature_transe", "e3") == "feature-transe-e3"


def test_geometry_tune_point_is_unchanged():
    with tempfile.TemporaryDirectory() as root:
        vrd, kg = _data_dirs(root)
        p = mr.tune_point("geometry", "Spatial-VRD", vrd, "fixed", 3e-4, 0.1, "/w")
        out = os.path.join("/w", "results", "geometry-tune", "Spatial-VRD", "fixed", "lr0.0003-do0.1")
        assert p["cfg"] == "lr0.0003-do0.1"
        assert p["stem"] == "geometry_Spatial-VRD_fixed_inorm-ddrop0.3-tproj-dstat_lr0.0003-do0.1_seed42"
        assert p["out"] == out
        assert p["args"] == ["--data", vrd, "--variant", "fixed", "--seed", "42", "--tune", "--lr", "0.0003",
                             "--dropout", "0.1", "--out", out]
        assert p["hf_subdir"] == "geometry-tune/Spatial-VRD/fixed/lr0.0003-do0.1"
        k = mr.tune_point("geometry", "FB15k-237-IMG", kg, "fixed", 3e-4, 0.1, "/w")
        assert k["stem"] == "geometry_FB15k-237-IMG_fixed_inorm-ddrop0.3-tproj_lr0.0003-do0.1_seed42"
        e = mr.tune_point("geometry", "Spatial-VRD", vrd, "fixed", 3e-4, 0.1, "/w", epochs=200)
        assert e["cfg"] == "lr0.0003-do0.1-ep200"
        assert e["args"][-2:] == ["--epochs", "200"]
        assert e["out"].endswith("lr0.0003-do0.1-ep200")


def test_feature_transe_tune_points():
    with tempfile.TemporaryDirectory() as root:
        vrd, kg = _data_dirs(root)
        want = {"no_depth": "feature-transe_Spatial-VRD_no_depth_lr0.0003-do0.1_seed42",
                "depth": "feature-transe_Spatial-VRD_depth_dstat_lr0.0003-do0.1_seed42",
                "depth_stats_only": "feature-transe_Spatial-VRD_depth_stats_only_dstat_lr0.0003-do0.1_seed42"}
        for v, stem in want.items():
            p = mr.tune_point("feature_transe", "Spatial-VRD", vrd, v, 3e-4, 0.1, "/w")
            assert p["stem"] == stem, p["stem"]
            assert p["args"][-2:] == ["--model", "feature_transe"]
            assert p["hf_subdir"] == f"feature-transe-tune/Spatial-VRD/{v}/lr0.0003-do0.1"
            assert "geometry" not in p["out"] and "geometry" not in p["hf_subdir"]
        k = mr.tune_point("feature_transe", "FB15k-237-IMG", kg, "depth", 3e-4, 0.1, "/w")
        assert k["stem"] == "feature-transe_FB15k-237-IMG_depth_lr0.0003-do0.1_seed42"


def test_feature_transe_stem_is_what_train_writes():
    with tempfile.TemporaryDirectory() as root:
        d = os.path.join(root, "Spatial-VRD")
        os.makedirs(d)
        _tiny_dataset(d, scene_graph=True)
        torch.save(torch.randn(12, 9), os.path.join(d, "ent_depth_stats.pt"))
        for v in ("no_depth", "depth_stats_only"):
            p = mr.tune_point("feature_transe", "Spatial-VRD", d, v, 3e-4, 0.1, root, epochs=1)
            train.main(p["args"] + ["--valid-every", "1", "--batch-size", "8"])
            assert os.path.exists(os.path.join(p["out"], f"metrics_{p['stem']}.json")), p["stem"]


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all model_runs tests passed")
