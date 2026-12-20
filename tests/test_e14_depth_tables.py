"""
E14 depth tables without DINOv2 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 5.4, 6.2, 11):
scripts/e14_depth_tables.py. `img` (H2): 9 whole-image grid means + 8 depth-histogram shares per image, mean over the
entity's images. `crop` (H3): each entity box cropped and run through the depth model as its own image, 3 x 3 grid
of the crop's own min-max normalised map.
The depth model is replaced by a small deterministic function, so the tests run on the CPU in seconds.
Run from Code/:  python tests/test_e14_depth_tables.py
"""
import io
import os
import sys
import tempfile
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
import depth_stats as ds  # noqa: E402
import e14_depth_tables as dt  # noqa: E402
import extract_features as ef  # noqa: E402

CPU = torch.device("cpu")


def fake_depth(x):
    """[B,3,R,R] in [0, 1] -> [B,1,R/2,R/2]: a local, non-constant function of the image, at half resolution so the
    resize back to DEPTH_RES is exercised (ZipDepth also returns a smaller map)."""
    d = 0.3 * x[:, :1] + 0.5 * x[:, 1:2] ** 2 + 0.2 * x[:, 2:3]
    return F.avg_pool2d(d, 2)


def _zip(root, images):
    """{member: (W, H, seed)} -> zip path with random RGB PNGs."""
    path = os.path.join(root, "img.zip")
    with zipfile.ZipFile(path, "w") as z:
        for m, (W, H, seed) in images.items():
            a = np.random.default_rng(seed).integers(0, 256, size=(H, W, 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            z.writestr(m, buf.getvalue())
    return path


def _data(root, n_ent, mask, train_pairs):
    """Minimal dataset dir for ds.fill_table: ent_img_mask.pt and train2id.txt (count header, h t r)."""
    data = os.path.join(root, "data")
    os.makedirs(data)
    torch.save(torch.tensor(mask, dtype=torch.bool), os.path.join(data, "ent_img_mask.pt"))
    with open(os.path.join(data, "train2id.txt"), "w", encoding="utf-8") as f:
        f.write(f"{len(train_pairs)}\n")
        for h, t in train_pairs:
            f.write(f"{h}\t{t}\t0\n")
    return data


# ---------- per-image numbers ----------

def test_histogram_shares_sum_to_one_and_the_maximum_falls_in_the_last_bin():
    d = torch.rand(3, 1, 16, 16, generator=torch.Generator().manual_seed(0))
    d[0, 0, 0, 0] = 1.0
    h = dt.depth_hist(d)
    assert h.shape == (3, dt.BINS)
    assert torch.allclose(h.sum(1), torch.ones(3), atol=1e-6)
    one = torch.ones(1, 1, 4, 4)
    assert torch.equal(dt.depth_hist(one), torch.tensor([[0.0] * (dt.BINS - 1) + [1.0]]))
    ramp = (torch.arange(dt.BINS, dtype=torch.float32) + 0.5) / dt.BINS      # one pixel in the middle of each bin
    assert torch.allclose(dt.depth_hist(ramp.view(1, 1, 1, dt.BINS)), torch.full((1, dt.BINS), 1 / dt.BINS))


def test_constant_depth_map_gives_a_flat_grid_and_one_full_bin():
    s = dt.image_stats(torch.full((2, 1, 32, 32), 3.7))
    assert s.shape == (2, dt.IMG_DIM)
    grid, hist = s[:, :9], s[:, 9:]
    assert torch.allclose(grid, grid[:, :1].expand_as(grid))
    assert torch.allclose(hist.sum(1), torch.ones(2), atol=1e-6) and bool((hist.max(1).values == 1).all())


def test_image_stats_do_not_change_under_a_positive_affine_map_of_the_raw_depth():
    """Spec 4 / 11: the tables only see the per-image min-max map, so a * D + b (a > 0) gives the same numbers."""
    d = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(1))
    base = dt.image_stats(d)
    for a, b in ((2.5, 0.0), (0.5, 3.0), (40.0, -3.0)):
        assert torch.allclose(dt.image_stats(a * d + b), base, atol=1e-5), (a, b)


def test_whole_image_grid_is_the_main_table_grid_of_a_box_covering_the_image():
    d = torch.rand(2, 1, ef.DEPTH_RES, ef.DEPTH_RES, generator=torch.Generator().manual_seed(2))
    rois = torch.tensor([[0, 0.0, 0.0, ef.DEPTH_RES, ef.DEPTH_RES], [1, 0.0, 0.0, ef.DEPTH_RES, ef.DEPTH_RES]])
    assert torch.equal(dt.whole_grid(d), ds.grid_means(d, rois))


# ---------- entity tables ----------

def test_img_table_is_the_mean_over_the_entity_images_and_missing_entities_get_the_train_mean():
    with tempfile.TemporaryDirectory() as tmp:
        zp = _zip(tmp, {"a.png": (40, 30, 0), "b.png": (25, 50, 1), "c.png": (33, 33, 2)})
        # entity 0: a + b; entity 1: c; entity 2: no image; entity 3: an unreadable member
        scenes = [((0, "a.png"), [(0, None)]), ((0, "b.png"), [(0, None)]), ((0, "c.png"), [(1, None)])]
        raw, run = dt.compute_img(ef.ZipPool([zp]), scenes, 4, fake_depth, CPU, img_batch=2, workers=0)
        assert raw.shape == (4, dt.IMG_DIM) and run["n_images"] == 3
        per = {}
        for m in ("a.png", "b.png", "c.png"):
            r, _ = dt.compute_img(ef.ZipPool([zp]), [((0, m), [(0, None)])], 1, fake_depth, CPU, 1, 0)
            per[m] = r[0]
        np.testing.assert_allclose(raw[0], (per["a.png"] + per["b.png"]) / 2, atol=1e-6)
        np.testing.assert_allclose(raw[1], per["c.png"], atol=1e-6)
        assert np.isnan(raw[2]).all() and np.isnan(raw[3]).all()
        data = _data(tmp, 4, [True, True, False, False], [(0, 2), (1, 3)])
        table, info = ds.fill_table(raw, data)
        np.testing.assert_allclose(table[2], raw[:2].astype(np.float64).mean(0), atol=1e-6)
        np.testing.assert_allclose(table[3], table[2])
        assert info["filled_entities"] == 2


def test_crop_of_a_box_covering_the_image_equals_the_main_table_row():
    """Spec 11: a box equal to the whole image gives the same 9 numbers as the main grid9 pipeline (ds.compute)."""
    with tempfile.TemporaryDirectory() as tmp:
        zp = _zip(tmp, {"s.png": (60, 45, 3)})
        scenes = [((0, "s.png"), [(0, (0, 0, 60, 45)), (1, (5, 4, 30, 40))])]
        crop, _ = dt.compute_crop(ef.ZipPool([zp]), scenes, 2, fake_depth, CPU, img_batch=1, crop_batch=4,
                                  workers=0)
        saved = ds.load_depth_model
        ds.load_depth_model = lambda name, device: fake_depth
        try:
            main, _ = ds.compute(ef.ZipPool([zp]), scenes, 2, CPU, img_batch=1, workers=0)
        finally:
            ds.load_depth_model = saved
        np.testing.assert_allclose(crop[0], main[3][0], atol=1e-6)
        assert not np.allclose(crop[1], main[3][1], atol=1e-3)     # a smaller box: its own depth map, not the scene's


def test_crop_uses_the_box_clipping_rule_and_leaves_missing_entities_nan():
    with tempfile.TemporaryDirectory() as tmp:
        zp = _zip(tmp, {"s.png": (50, 40, 4)})
        # 0: inside; 1: partly outside (clipped); 2: entirely outside (no image); 3: thinner than MIN_BOX; 4: no scene
        scenes = [((0, "s.png"), [(0, (2, 3, 20, 30)), (1, (-10, -5, 15, 12)), (2, (60, 50, 80, 70)),
                                   (3, (10.2, 5, 10.7, 30))]),
                  ((0, "missing.png"), [(5, (0, 0, 5, 5))])]
        crop, run = dt.compute_crop(ef.ZipPool([zp]), scenes, 6, fake_depth, CPU, img_batch=2, crop_batch=2,
                                    workers=0)
        assert crop.shape == (6, 9) and crop.dtype == np.float32
        assert np.isfinite(crop[[0, 1, 3]]).all()
        assert np.isnan(crop[[2, 4, 5]]).all()
        assert run["n_crops"] == 3 and run["n_outside"] == 1 and run["n_unreadable"] == 1
        # entity 1 is the crop (0, 0, 15, 12) of the image, after clipping
        alone, _ = dt.compute_crop(ef.ZipPool([zp]), [((0, "s.png"), [(1, (0, 0, 15, 12))])], 2, fake_depth, CPU,
                                   1, 1, 0)
        np.testing.assert_allclose(crop[1], alone[1], atol=1e-6)


def test_crop_values_do_not_depend_on_the_crop_batch():
    with tempfile.TemporaryDirectory() as tmp:
        zp = _zip(tmp, {"s.png": (50, 40, 5), "t.png": (30, 60, 6)})
        scenes = [((0, "s.png"), [(0, (2, 3, 20, 30)), (1, (10, 10, 45, 35))]),
                  ((0, "t.png"), [(2, (0, 0, 30, 30)), (3, (5, 20, 25, 58)), (4, (1, 1, 9, 9))])]
        a, _ = dt.compute_crop(ef.ZipPool([zp]), scenes, 5, fake_depth, CPU, 2, 1, 0)
        b, _ = dt.compute_crop(ef.ZipPool([zp]), scenes, 5, fake_depth, CPU, 1, 64, 0)
        np.testing.assert_allclose(a, b, atol=1e-6)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E14 depth table tests passed")
