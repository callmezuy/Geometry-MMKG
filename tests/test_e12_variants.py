"""
E12 modality share (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 4.1, test list 10): two new
variants built like the E7 ones, a dropped modality replaced by zeros for every entity inside the model.
* rgb_only = no_depth without text;
* depth_alone_stats = depth_stats_only without RGB and text (only the 9 depth numbers carry entity information).
Run from Code/:  python tests/test_e12_variants.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.models.end_to_end import VARIANT_DEPTH_STATS, VARIANTS  # noqa: E402
from test_modality_ablation import K, N, _inputs, _model, _out  # noqa: E402

NEW = {"rgb_only": "no_depth", "depth_alone_stats": "depth_stats_only"}


def test_variants_and_statistics_flags():
    assert VARIANTS["rgb_only"] == {**VARIANTS["no_depth"], "drop_modalities": ("text",)}
    assert VARIANTS["depth_alone_stats"] == {**VARIANTS["depth_stats_only"], "drop_modalities": ("rgb", "text")}
    assert VARIANT_DEPTH_STATS["depth_alone_stats"] is True
    assert "rgb_only" not in VARIANT_DEPTH_STATS


def test_parameter_count_equals_the_source_variant():
    for v, src in NEW.items():
        a = sum(p.numel() for p in _model(v).parameters())
        b = sum(p.numel() for p in _model(src).parameters())
        assert a == b, (v, a, b)


def test_output_ignores_the_dropped_tables():
    text, rgb, depth, mask, geo = _inputs()
    t2, r2, d2, _, _ = _inputs(1)
    m = _model("rgb_only")
    base = _out(m, text, rgb, depth, mask, geo)
    assert torch.equal(base, _out(m, t2, rgb, d2, mask, geo))
    assert not torch.equal(base, _out(m, text, r2, depth, mask, geo))      # RGB still enters
    m = _model("depth_alone_stats")
    base = _out(m, text, rgb, depth, mask, geo)
    assert torch.equal(base, _out(m, t2, r2, d2, mask, geo))
    assert not torch.equal(base, _out(m, text, rgb, depth, mask, torch.randn(N, K)))  # the numbers still enter


def test_depth_alone_entities_differ_only_through_the_numbers():
    """With every feature table dropped, two entities with the same depth numbers (or both without an image) get the
    same representation, whatever their text and RGB."""
    text, rgb, depth, mask, geo = _inputs()
    geo[1] = geo[0]
    mask[0] = mask[1] = True
    h = _out(_model("depth_alone_stats"), text, rgb, depth, mask, geo)
    assert torch.allclose(h[0], h[1], atol=1e-6)
    assert torch.allclose(h[2], h[5], atol=1e-6)                          # both without an image
    assert not torch.allclose(h[0], h[3], atol=1e-6)


def test_masks():
    text, rgb, depth, mask, geo = _inputs()
    full = torch.ones(N, dtype=torch.bool)
    m = _model("rgb_only")                       # RGB enters, so an entity without an image uses v_miss
    assert not torch.equal(_out(m, text, rgb, depth, mask, geo), _out(m, text, rgb, depth, full, geo))
    m = _model("depth_alone_stats")              # the vision part ignores the mask, the numbers keep it
    zero_geo = torch.zeros_like(geo)
    assert torch.equal(_out(m, text, rgb, depth, mask, zero_geo), _out(m, text, rgb, depth, full, zero_geo))
    assert not torch.equal(_out(m, text, rgb, depth, mask, geo), _out(m, text, rgb, depth, full, geo))


def test_tie_inputs_follow_the_dropped_modalities():
    from core.models.evaluation import tie_groups
    text, rgb, depth, mask, geo = _inputs()
    text[3] = text[4] + 1.0                       # different text and RGB, same depth numbers
    rgb[3] = rgb[4] + 1.0
    geo[3] = geo[4]
    mask[3] = mask[4] = True
    g = tie_groups(_model("depth_alone_stats"), None, text, rgb, depth, mask, geo)
    assert g[3] == g[4]
    g = tie_groups(_model("rgb_only"), None, text, rgb, depth, mask, geo)
    assert g[3] != g[4]
    text[3] = text[4] + 5.0                       # text is not an input of rgb_only
    rgb[3] = rgb[4]
    g = tie_groups(_model("rgb_only"), None, text, rgb, depth, mask, geo)
    assert g[3] == g[4]


def test_cells():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import e3_cells as e3
    assert e3.E12_CELLS == {"Spatial-VRD": ("rgb_only", "depth_alone_stats"), "FB15k-237-IMG": ("rgb_only",),
                            "MKG-Y": ("text_only",)}
    for ds, cells in e3.E12_CELLS.items():
        for c in cells:
            assert c in e3.CELLS[ds]
            assert e3.cell_variant(c) == c and e3.source_dir(ds, c) == f"geometry-tune/{ds}"
    assert "text_only" not in e3.CELLS["FB15K-237-ind"]     # only if the condition of spec 6.3 happens
    # the notebook tune cell: the ablation cells (E7 + E12) of a dataset, and the names of all of them
    assert e3.ablation_cells("Spatial-VRD") == ("depth_stats_no_rgb", "depth_stats_no_text", "text_only",
                                                "rgb_only", "depth_alone_stats")
    assert e3.ablation_cells("MKG-Y") == ("text_only",)
    assert e3.ablation_cells("Spatial-VG") == ()
    assert {"rgb_only", "depth_alone_stats", "text_only", "fixed_no_rgb"} <= e3.ablation_names()


def test_train_runs_and_names_match_the_notebook():
    import json
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import model_runs
    import train
    from test_feature_transe import _tiny_dataset
    with tempfile.TemporaryDirectory() as root:
        for ds, variants in (("Spatial-VRD", ("rgb_only", "depth_alone_stats")), ("Tiny", ("rgb_only",))):
            data = os.path.join(root, ds)
            os.makedirs(data)
            _tiny_dataset(data, scene_graph=ds == "Spatial-VRD")
            if ds == "Spatial-VRD":
                torch.save(torch.randn(12, 9, generator=torch.Generator().manual_seed(1)),
                           os.path.join(data, "ent_depth_stats.pt"))
            for v in variants:
                p = model_runs.tune_point("geometry", ds, data, v, 1e-3, 0.1, root, epochs=1)
                train.main(p["args"] + ["--valid-every", "1", "--batch-size", "8"])
                m = json.load(open(os.path.join(p["out"], f"metrics_{p['stem']}.json")))
                assert m["variant"] == v and list(m["model_kwargs"]["drop_modalities"]) == list(
                    VARIANTS[v]["drop_modalities"])
                assert (m["options"]["depth_stats_dim"] > 0) == bool(VARIANT_DEPTH_STATS.get(v, False))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E12 variant tests passed")
