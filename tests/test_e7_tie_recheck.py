"""
E7 5.4 (scripts/e7_tie_recheck.py): re-evaluating a checkpoint with the half tie rule leaves the ranks of a model
without identical inputs unchanged, and counts ties when inputs are shared.
Run from Code/:  python tests/test_e7_tie_recheck.py
"""
import csv
import glob
import json
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import e7_tie_recheck as rc  # noqa: E402
import train  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402


def _ranks(path):
    with open(path, encoding="utf-8") as f:
        return sorted((int(r["h_id"]), int(r["r_id"]), int(r["t_id"]), float(r["rank_head"]), float(r["rank_tail"]))
                      for r in csv.DictReader(f))


def _run(root, data):
    out = os.path.join(root, "cell")
    train.main(["--data", data, "--variant", "no_depth", "--epochs", "2", "--valid-every", "1", "--batch-size", "8",
                "--out", out, "--seed", "42"])
    return out


def test_no_shared_inputs_keeps_the_ranks():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data, missing=())
        out = _run(root, data)
        rec = rc.recheck(out, data, device=torch.device("cpu"))[0]
        assert rec["ok"] and rec["abs_delta"] < 1e-12 and rec["entities_sharing_inputs"] == 0
        stem = rec["stem"]
        assert _ranks(os.path.join(out, f"ranks_{stem}_test.csv")) == _ranks(
            os.path.join(out, f"ranks_{stem}_test_tiehalf.csv"))
        assert json.load(open(os.path.join(out, f"metrics_{stem}_tiehalf.json")))["tie_share"] == 0.0


def test_shared_inputs_are_counted():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data, missing=())
        for k in ("text", "rgb", "depth"):                        # entities 0 and 6 get the same inputs
            x = torch.load(os.path.join(data, f"ent_{k}_emb.pt"))
            x[6] = x[0]
            torch.save(x, os.path.join(data, f"ent_{k}_emb.pt"))
        out = _run(root, data)
        rec = rc.recheck(out, data, device=torch.device("cpu"))[0]
        assert rec["entities_sharing_inputs"] == 2
        assert glob.glob(os.path.join(out, "ranks_*_test_tiehalf.csv"))


def _aux(path):
    with open(path, encoding="utf-8") as f:
        return sorted((int(r["h_id"]), int(r["r_id"]), int(r["t_id"]), float(r["rank_head_img"]),
                       float(r["rank_tail_img"]), int(r["rank_rel"])) for r in csv.DictReader(f))


def test_scene_graph_writes_the_half_rule_auxiliary_ranks():
    """E12 (spec 4.3): the Shapley values of the in-image and relation MRR need half-rule auxiliary ranks for the E3
    cells too, so on a scene graph the recheck also writes ranks_<stem>_test_tiehalf_aux.csv."""
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Spatial-VRD")
        os.makedirs(data)
        _tiny_dataset(data, missing=(), scene_graph=True)
        torch.save(torch.randn(12, 9, generator=torch.Generator().manual_seed(1)),
                   os.path.join(data, "ent_depth_stats.pt"))
        out = _run(root, data)
        rec = rc.recheck(out, data, device=torch.device("cpu"))[0]
        stem = rec["stem"]
        path = os.path.join(out, f"ranks_{stem}_test_tiehalf_aux.csv")
        assert os.path.exists(path)
        assert _aux(path) == _aux(os.path.join(out, f"ranks_{stem}_test_aux.csv"))   # no shared inputs
        assert "in_image" in rec["test"] and "relation" in rec["test"]


def test_knowledge_graph_writes_no_auxiliary_ranks():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data, missing=())
        out = _run(root, data)
        rc.recheck(out, data, device=torch.device("cpu"))
        assert not glob.glob(os.path.join(out, "ranks_*_tiehalf_aux.csv"))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E7 tie recheck tests passed")
