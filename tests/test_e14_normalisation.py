"""
Depth normalisation (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 4, 11; second teacher, point 4:
"depth is relative, through h it becomes absolute, TransE is trained on absolute values").
Characterisation tests of the existing code, written for the answer in spec section 4:
1. the grid9 table only sees the per-image min-max map, so any positive affine change a * D + b of the raw depth
   (the unknown scale and shift of a relative depth estimator) gives the same table;
2. in depth_stats_only the statistics enter h as W_s z (no bias) and TransE scores h + r - t, so the depth part of
   a score is W_s (z_h - z_t): adding one constant to the statistics of every entity leaves every score unchanged.
   The control (the constant added to the head only) shows the term is active, so the test can fail.
Run from Code/:  python tests/test_e14_normalisation.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, os.path.join(CODE, "tests"))
import depth_stats as ds  # noqa: E402
import extract_features as ef  # noqa: E402
from core.models.end_to_end import VARIANTS, GeometryMMKGModel  # noqa: E402
from test_e14_depth_tables import _zip, fake_depth  # noqa: E402

CPU = torch.device("cpu")


def _main_table(zp, scenes, n_ent, zd):
    saved = ds.load_depth_model
    ds.load_depth_model = lambda name, device: zd
    try:
        return ds.compute(ef.ZipPool([zp]), scenes, n_ent, CPU, img_batch=2, workers=0)[0][ds.CELLS]
    finally:
        ds.load_depth_model = saved


def test_grid9_table_is_invariant_to_a_positive_affine_map_of_the_raw_depth():
    with tempfile.TemporaryDirectory() as tmp:
        zp = _zip(tmp, {"s.png": (50, 40, 7), "t.png": (64, 48, 8)})
        scenes = [((0, "s.png"), [(0, (2, 3, 20, 30)), (1, (10, 10, 45, 35))]),
                  ((0, "t.png"), [(2, (0, 0, 64, 48)), (3, (5, 20, 25, 40))])]
        base = _main_table(zp, scenes, 4, fake_depth)
        for a, b in ((3.0, 5.0), (0.2, -1.0)):
            got = _main_table(zp, scenes, 4, lambda x, a=a, b=b: a * fake_depth(x) + b)
            np.testing.assert_allclose(got, base, atol=1e-5)
        flipped = _main_table(zp, scenes, 4, lambda x: -fake_depth(x))     # a < 0 reverses near / far: not invariant
        assert not np.allclose(flipped, base, atol=1e-3)


def test_transe_depth_term_depends_only_on_the_head_tail_difference():
    torch.manual_seed(0)
    d, k, n, n_rel = 16, 9, 12, 3
    m = GeometryMMKGModel(n_rel, embed_dim=d, depth_stats_dim=k, **VARIANTS["depth_stats_only"]).eval()
    with torch.no_grad():
        m.fusion_module.depth_stats_proj.weight.normal_()               # trained W_s instead of the zero init
    text, rgb, depth = torch.randn(n, d), torch.randn(n, d), torch.randn(n, d)
    mask = torch.ones(n, dtype=torch.bool)
    geo = torch.randn(n, k)
    h_i, t_i, r = torch.arange(0, 6), torch.arange(6, 12), torch.tensor([0, 1, 2, 0, 1, 2])

    def scores(g_head, g_tail):
        with torch.no_grad():
            H = m.forward_fusion(text[h_i], rgb[h_i], depth[h_i], mask[h_i], geo=g_head)
            T = m.forward_fusion(text[t_i], rgb[t_i], depth[t_i], mask[t_i], geo=g_tail)
            return m.score(H, r, T)

    base = scores(geo[h_i], geo[t_i])
    c = 5.0 * torch.randn(k)
    torch.testing.assert_close(scores(geo[h_i] + c, geo[t_i] + c), base, atol=1e-4, rtol=1e-5)
    assert not torch.allclose(scores(geo[h_i] + c, geo[t_i]), base, atol=1e-2)   # control: the term is active


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E14 normalisation tests passed")
