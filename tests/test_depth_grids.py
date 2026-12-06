"""
E13 granularity tables (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.1, 7.3, 10): n x n grids of
the per-image normalised depth map in the entity box, n = 1..5, from the same 32 x 32 roi_align samples as the v0
table; n = 3 must equal the existing grid9 table bit for bit.
Run from Code/:  python tests/test_depth_grids.py
"""
import json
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
from core.data_engineering.fast_dataset import load_depth_stats, load_triples  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402

R = 64
ROIS = torch.tensor([[0, 4.0, 4.0, 28.0, 30.0],
                     [0, 30.0, 10.0, 60.0, 50.0],
                     [1, 0.0, 0.0, 64.0, 64.0],
                     [1, 10.5, 3.25, 40.0, 61.0]])
CELLS = (1, 2, 3, 4, 5)


def _depth(seed=0):
    return torch.rand(2, 1, R, R, generator=torch.Generator().manual_seed(seed))


def test_three_cells_is_grid9_bit_for_bit():
    d = _depth()
    g = ds.grids(d, ROIS, CELLS)
    assert torch.equal(g[3], ds.grid_means(d, ROIS))


def test_shapes_and_cell_order():
    """A depth map that grows from left to right: every row of a grid holds the same increasing values."""
    x = torch.arange(R, dtype=torch.float32).repeat(R, 1) / R           # depth = column
    d = torch.stack([x, x])[:, None]
    g = ds.grids(d, ROIS, CELLS)
    assert sorted(g) == list(CELLS)
    for n in CELLS:
        assert g[n].shape == (len(ROIS), n * n), (n, g[n].shape)
        cells = g[n].view(len(ROIS), n, n)
        assert torch.allclose(cells, cells[:, :1, :].expand_as(cells), atol=1e-6)   # same across rows
        if n > 1:
            assert bool((cells[:, 0, 1:] > cells[:, 0, :-1]).all())                  # grows along a row


def test_one_cell_is_the_mean_and_two_cells_the_quadrants():
    from torchvision.ops import roi_align
    d = _depth(1)
    s = roi_align(d, ROIS, output_size=(ds.GRID, ds.GRID), spatial_scale=1.0, sampling_ratio=2, aligned=True)[:, 0]
    g = ds.grids(d, ROIS, CELLS)
    assert torch.allclose(g[1][:, 0], s.flatten(1).mean(1), atol=1e-6)
    h = ds.GRID // 2
    quads = torch.stack([s[:, :h, :h].mean((1, 2)), s[:, :h, h:].mean((1, 2)),
                         s[:, h:, :h].mean((1, 2)), s[:, h:, h:].mean((1, 2))], 1)
    assert torch.allclose(g[2], quads, atol=1e-6)


def _data(root):
    data = os.path.join(root, "Spatial-VRD")
    os.makedirs(data)
    _tiny_dataset(data, missing=(2, 5), scene_graph=True)
    mask = torch.load(os.path.join(data, "ent_img_mask.pt")).numpy().astype(bool)
    rng = np.random.default_rng(0)
    raw = {n: rng.random((len(mask), n * n)).astype(np.float32) for n in CELLS}
    for n in CELLS:
        raw[n][~mask] = np.nan
    table = raw[3].copy()
    table[~mask] = raw[3][mask].mean(0)                    # a filled data table, like ds.fill_table
    torch.save(torch.from_numpy(table), os.path.join(data, ds.TABLE))
    return data, raw, mask


def test_write_grids_checks_grid9_and_feeds_training():
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        out = os.path.join(root, "out")
        info = ds.write_grids(raw, os.path.join(data, ds.TABLE), data, out, "zipdepth", {"n_images": 2})
        path = os.path.join(out, "depth_stats_grids.pt")
        blob = torch.load(path, weights_only=False)
        for n in CELLS:
            assert blob[f"grid{n * n}"].dtype == torch.float32
            assert np.array_equal(blob[f"grid{n * n}"].numpy(), raw[n], equal_nan=True), n
        assert blob["model"] == "zipdepth" and list(blob["cells"]) == list(CELLS)
        saved = json.load(open(os.path.join(out, "depth_stats_grids.json"), encoding="utf-8"))
        assert saved["grid9_equals_table"] is True and saved["sha256"] == info["sha256"] and saved["n_images"] == 2
        # train.py --depth-stats PATH:grid9 gives exactly what the data table gives; grid25 has 25 columns
        m, tr = torch.from_numpy(mask), load_triples(data, "train")
        z_table, _ = load_depth_stats(os.path.join(data, ds.TABLE), len(mask), m, tr)
        z_grid, _ = load_depth_stats(path + ":grid9", len(mask), m, tr)
        assert torch.equal(z_table, z_grid)
        assert load_depth_stats(path + ":grid25", len(mask), m, tr)[0].shape == (len(mask), 25)
        assert ds.write_grids(raw, os.path.join(data, ds.TABLE), data, os.path.join(root, "o2"), "dav2",
                              {})["table"] == "depth_stats_grids_dav2.pt"


def test_write_grids_refuses_a_grid9_that_differs():
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        i = int(np.flatnonzero(mask)[0])
        raw[3][i, 4] = np.nextafter(raw[3][i, 4], np.float32(2))     # one ulp on an entity with an image
        out = os.path.join(root, "out")
        try:
            ds.write_grids(raw, os.path.join(data, ds.TABLE), data, out, "zipdepth", {})
            raise AssertionError("a grid9 one ulp away was accepted")
        except ValueError as e:
            assert "grid9" in str(e)
        assert not os.path.exists(os.path.join(out, "depth_stats_grids.pt"))


def test_dav2_tolerance():
    """Spec section 11 (06/12/2026): the DAV2 grid9 may differ from the E11 table by float noise up to 2e-3 (the
    rebuild on the same laptop differed by at most 1.1e-3); ZipDepth stays bit for bit."""
    assert ds.GRID9_TOL == {"zipdepth": 0.0, "dav2": 2e-3}
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        ref = os.path.join(data, ds.TABLE)
        i = int(np.flatnonzero(mask)[0])
        raw[3][i, 4] += np.float32(1e-3)
        info = ds.write_grids(raw, ref, data, os.path.join(root, "a"), "dav2", {})
        saved = json.load(open(os.path.join(root, "a", "depth_stats_grids_dav2.json"), encoding="utf-8"))
        assert saved["grid9_equals_table"] is False and saved["grid9_tol"] == 2e-3
        assert abs(saved["grid9_max_abs_diff"] - 1e-3) < 1e-6 and saved["grid9_rows_differing"] == 1
        assert info["sha256"] == saved["sha256"]
        for model in ("zipdepth",):                                    # the same raw is refused for ZipDepth
            try:
                ds.write_grids(raw, ref, data, os.path.join(root, "b"), model, {})
                raise AssertionError("ZipDepth accepted a grid9 1e-3 away")
            except ValueError as e:
                assert "grid9" in str(e)
        raw[3][i, 4] += np.float32(2e-3)                               # 3e-3 in all: refused for DAV2 too
        try:
            ds.write_grids(raw, ref, data, os.path.join(root, "c"), "dav2", {})
            raise AssertionError("DAV2 accepted a grid9 3e-3 away")
        except ValueError as e:
            assert "grid9" in str(e)
        assert not os.path.exists(os.path.join(root, "b")) and not os.path.exists(os.path.join(root, "c"))


def test_command_line_cells_writes_the_grids_not_the_table():
    """`depth_stats.py vrd --cells 1 2 3 4 5` runs one depth pass for every n (compute(..., cells)) and writes the
    grids file; the data table of the main model is not rewritten."""
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        seen = {}

        def fake_compute(pool, scenes, n_ent, device, img_batch, workers, model="zipdepth", cells=(ds.CELLS,)):
            seen["cells"], seen["model"] = tuple(cells), model
            return {n: raw[n] for n in cells}, {"n_images": 2, "n_boxes": int(mask.sum())}

        old = ds.compute, ds.ef.vrd_scenes
        ds.compute, ds.ef.vrd_scenes = fake_compute, lambda d, z: (None, [], len(mask), None)
        try:
            out = os.path.join(root, "out")
            ds.main(["vrd", "--data", data, "--zip", "x.zip", "--out", out, "--cells", "1", "2", "3", "4", "5"])
        finally:
            ds.compute, ds.ef.vrd_scenes = old
        assert seen == {"cells": CELLS, "model": "zipdepth"}
        assert os.path.exists(os.path.join(out, "depth_stats_grids.pt"))
        assert not os.path.exists(os.path.join(out, ds.TABLE))


def test_compute_default_returns_the_nine_numbers():
    """Without --cells the v0 path is unchanged: compute gives the [n, 9] table under key 3."""
    import inspect
    assert inspect.signature(ds.compute).parameters["cells"].default == (ds.CELLS,)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all depth grid tests passed")
