"""
E11 data-level options (docs/superpowers/specs/2026-12-01-e11-depth-estimator-design.md 5.1, test list 9):
train.py --depth-emb, the DAV2 table names of scripts/depth_stats.py.
Run from Code/:  python tests/test_e11.py
"""
import json
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import depth_stats as dst  # noqa: E402
import train  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402


def test_table_names_and_models():
    assert dst.table_names("zipdepth") == ("ent_depth_stats.pt", "depth_stats.json")
    assert dst.table_names("dav2") == ("ent_depth_stats_dav2.pt", "depth_stats_dav2.json")
    assert dst.MODELS == ("zipdepth", "dav2") and dst.DAV2_RES == 518
    try:
        dst.load_depth_model("midas", torch.device("cpu"))
        raise AssertionError("an unknown depth model must be refused")
    except ValueError:
        pass


def test_depth_emb_name_and_tag():
    a = train.parse_args(["--data", "x/FB15k-237-IMG", "--variant", "fixed", "--depth-emb", "t/ent_depth_emb_dav2.pt"])
    b = train.parse_args(["--data", "x/FB15k-237-IMG", "--variant", "fixed"])
    assert train.depth_emb_name("t/ent_depth_emb_dav2.pt") == "dav2"
    assert train.options_tag(a) == train.options_tag(b) + "-demb_dav2"
    assert "demb" not in train.options_tag(b)                              # no flag: the tag of every earlier run


def test_train_reads_the_other_depth_table():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data)
        depth = torch.load(os.path.join(data, "ent_depth_emb.pt"))
        other = os.path.join(root, "ent_depth_emb_dav2.pt")
        torch.save(depth.flip(0).contiguous(), other)
        outs = {}
        for name, extra in (("v0", []), ("dav2", ["--depth-emb", other])):
            out = os.path.join(root, name)
            train.main(["--data", data, "--variant", "fixed", "--epochs", "1", "--valid-every", "1",
                        "--batch-size", "8", "--out", out, "--dev"] + extra)
            outs[name] = out
        tag = "inorm-ddrop0.3-tproj"
        m0 = json.load(open(os.path.join(outs["v0"], f"metrics_geometry_Tiny_fixed_{tag}_seed42.json")))
        m1 = json.load(open(os.path.join(outs["dav2"], f"metrics_geometry_Tiny_fixed_{tag}-demb_dav2_seed42.json")))
        assert m1["args"]["depth_emb"] == other and m0["args"]["depth_emb"] is None
        assert m0["best_valid"]["mrr"] != m1["best_valid"]["mrr"]             # the depth table changed the model input
        torch.save(depth[:5], other)
        try:
            train.main(["--data", data, "--variant", "fixed", "--epochs", "1", "--out", os.path.join(root, "bad"),
                        "--dev", "--depth-emb", other])
            raise AssertionError("a depth table with the wrong row count must be refused")
        except ValueError as e:
            assert "ent_depth_emb.pt" in str(e) or "depth" in str(e)
        try:
            train.main(["--data", data, "--model", "feature_transe", "--variant", "depth", "--epochs", "1",
                        "--out", os.path.join(root, "ft"), "--dev", "--depth-emb", other])
            raise AssertionError("--depth-emb is GeometryMMKG only")
        except SystemExit as e:
            assert "GeometryMMKG" in str(e)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E11 tests passed")
