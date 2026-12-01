"""
E7 modality ablation variants of GeometryMMKG (docs/superpowers/specs/2026-11-29-e7-modality-ablation-design.md 5.1,
test list 9.1 / 9.2): a dropped modality is replaced by zeros for every entity inside the model.
Run from Code/:  python tests/test_modality_ablation.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.models.end_to_end import (  # noqa: E402
    VARIANT_DEPTH_STATS, VARIANTS, GeometryMMKGModel, effective_options)

D, N, R, K = 12, 9, 3, 9
OPTS = dict(input_norm=True, depth_dropout=0.3, text_proj=True)
NEW = {"text_only": "no_depth", "depth_stats_no_rgb": "depth_stats_only", "depth_stats_no_text": "depth_stats_only",
       "fixed_no_rgb": "fixed", "fixed_no_text": "fixed"}


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    text, rgb, depth = (torch.randn(N, D, generator=g) for _ in range(3))
    geo = torch.randn(N, K, generator=g)
    mask = torch.ones(N, dtype=torch.bool)
    mask[[2, 5]] = False
    return text, rgb, depth, mask, geo


def _model(variant, seed=0):
    kw = VARIANTS[variant]
    opts = effective_options(kw, depth_stats_dim=K, depth_stats=VARIANT_DEPTH_STATS.get(variant), **OPTS)
    torch.manual_seed(seed)
    m = GeometryMMKGModel(R, embed_dim=D, dropout=0.0, **kw, **opts).eval()
    with torch.no_grad():                               # make every learned map non-trivial
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m


def _out(m, text, rgb, depth, mask, geo):
    with torch.no_grad():
        return m.forward_fusion(text, rgb, depth, mask, geo=geo if m.uses_depth_stats else None)


def test_variants_and_statistics_flags():
    for v in NEW:
        assert v in VARIANTS
    assert VARIANT_DEPTH_STATS["depth_stats_no_rgb"] is True and VARIANT_DEPTH_STATS["depth_stats_no_text"] is True
    for v in ("text_only", "fixed_no_rgb", "fixed_no_text"):
        assert v not in VARIANT_DEPTH_STATS


def test_output_ignores_the_dropped_table():
    text, rgb, depth, mask, geo = _inputs()
    t2, r2, _, _, _ = _inputs(1)
    for v in NEW:
        m = _model(v)
        base = _out(m, text, rgb, depth, mask, geo)
        if "rgb" in VARIANTS[v]["drop_modalities"]:
            assert torch.equal(base, _out(m, text, r2, depth, mask, geo)), v
        if "text" in VARIANTS[v]["drop_modalities"]:
            assert torch.equal(base, _out(m, t2, rgb, depth, mask, geo)), v


def test_parameter_count_equals_the_source_variant():
    for v, src in NEW.items():
        a = sum(p.numel() for p in _model(v).parameters())
        b = sum(p.numel() for p in _model(src).parameters())
        assert a == b, (v, a, b)


def test_vision_without_features_ignores_the_mask():
    text, rgb, depth, mask, geo = _inputs()
    full = torch.ones(N, dtype=torch.bool)
    m = _model("text_only")
    assert torch.equal(_out(m, text, rgb, depth, mask, geo), _out(m, text, rgb, depth, full, geo))
    m = _model("depth_stats_no_rgb")             # the vision part ignores the mask, the statistics term keeps it
    zero_geo = torch.zeros_like(geo)
    assert torch.equal(_out(m, text, rgb, depth, mask, zero_geo), _out(m, text, rgb, depth, full, zero_geo))
    assert not torch.equal(_out(m, text, rgb, depth, mask, geo), _out(m, text, rgb, depth, full, geo))
    m = _model("fixed_no_rgb")                   # depth still enters, so an entity without an image uses v_miss
    assert not torch.equal(_out(m, text, rgb, depth, mask, geo), _out(m, text, rgb, depth, full, geo))


def test_old_variants_unchanged():
    """No new draw from the generator and no new computation for drop_modalities = () (spec 9.2)."""
    text, rgb, depth, mask, geo = _inputs()
    for v in ("no_depth", "fixed", "depth_stats_only", "depth_map_only", "full"):
        kw = {k: x for k, x in VARIANTS[v].items() if k != "drop_modalities"}
        opts = effective_options(kw, depth_stats_dim=K, depth_stats=VARIANT_DEPTH_STATS.get(v), **OPTS)
        torch.manual_seed(5)
        a = GeometryMMKGModel(R, embed_dim=D, **kw, **opts)
        torch.manual_seed(5)
        b = GeometryMMKGModel(R, embed_dim=D, **kw, **opts, drop_modalities=())
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
        a.train(); b.train()
        torch.manual_seed(9)
        oa = a.forward_fusion(text, rgb, depth, mask, geo=geo if a.uses_depth_stats else None)
        torch.manual_seed(9)
        ob = b.forward_fusion(text, rgb, depth, mask, geo=geo if b.uses_depth_stats else None)
        assert torch.equal(oa, ob), v


def test_tie_inputs_follow_the_dropped_modalities():
    text, rgb, depth, mask, geo = _inputs()
    rgb[3] = rgb[4] + 1.0                         # different RGB, same text
    text[3] = text[4]
    depth[3] = depth[4]
    geo[3] = geo[4]
    mask[3] = mask[4] = True
    from core.models.evaluation import tie_groups
    g = tie_groups(_model("text_only"), None, text, rgb, depth, mask, geo)
    assert g[3] == g[4]                           # RGB is not an input of text_only
    g = tie_groups(_model("no_depth"), None, text, rgb, depth, mask, geo)
    assert g[3] != g[4]


def test_train_runs_and_names_match_the_notebook():
    """A tune run of each new variant goes through train.py, and the stem the notebook predicts
    (model_runs.tune_point) is the file train.py writes."""
    import json
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import model_runs
    import train
    from test_feature_transe import _tiny_dataset
    with tempfile.TemporaryDirectory() as root:
        for ds, variants in (("Spatial-VRD", ("text_only", "depth_stats_no_rgb", "depth_stats_no_text")),
                             ("Tiny", ("text_only", "fixed_no_rgb", "fixed_no_text"))):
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
    print("all modality ablation tests passed")
