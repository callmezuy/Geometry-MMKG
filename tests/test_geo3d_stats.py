"""
E13 3D tables (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.1, 10): metric depth grid, 3D position in
the camera frame and in the gravity frame, per entity box, from UniDepthV2 points and the GeoCalib up direction.
The models are not loaded here: the estimator is a fake that returns known geometry.
Run from Code/:  python tests/test_geo3d_stats.py
"""
import io
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, os.path.join(CODE, "tests"))
import depth_stats as ds  # noqa: E402
import geo3d_stats as gs  # noqa: E402
from core.data_engineering.fast_dataset import load_depth_stats, load_triples  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402

UP = torch.tensor([0.0, -1.0, 0.0])        # camera frame X right, Y down, Z forward: "up" of a level camera


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ground(H=60, W=80, f=70.0, pitch_down=math.radians(50), roll=math.radians(10), height=1.5):
    """Points map [3, H, W] of a camera `height` m above a flat ground, tilted down and rolled; and its up vector.
    C maps gravity-frame vectors (X right, Y down, Z forward, level) to the camera frame."""
    C = _rot_z(roll) @ _rot_x(pitch_down)           # pitch the optical axis down, then roll about it
    up = C @ UP
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    rays = torch.stack([(u + 0.5 - W / 2) / f, (v + 0.5 - H / 2) / f, torch.ones_like(u)])
    down = -up
    t = height / torch.einsum("k,khw->hw", down, rays)
    assert bool((t > 0).all()), "every pixel must see the ground"
    return (rays * t).float(), up


def test_gravity_rotation_is_identity_for_a_level_camera():
    assert torch.allclose(gs.gravity_rotation(UP), torch.eye(3), atol=1e-7)


def test_gravity_rotation_maps_up_to_up_and_is_a_rotation():
    g = torch.Generator().manual_seed(0)
    ups = [torch.randn(3, generator=g) for _ in range(20)] + [torch.tensor([0.0, 1.0, 0.0]),  # upside down
                                                              torch.tensor([0.3, -0.9, -0.2])]
    for up in ups:
        up = up / up.norm()
        R = gs.gravity_rotation(up)
        assert torch.allclose(R @ up, UP, atol=1e-6), up
        assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-6)
        assert abs(float(torch.det(R)) - 1.0) < 1e-6


def test_tilted_ground_has_one_height_after_the_rotation():
    """Spec section 10: a synthetic image with known intrinsics and gravity (tilted ground plane) gives the right
    coordinates after the rotation: every sample of every box lies 1.5 m below the camera."""
    pts, up = _ground()
    rois = torch.tensor([[2.0, 3.0, 30.0, 40.0], [40.0, 10.0, 79.0, 59.0], [0.0, 0.0, 80.0, 60.0]])
    out = gs.entity_stats(pts, rois, up)
    assert set(out) == set(gs.KEYS)
    grav, cam = out["geo3d_grav"], out["geo3d_cam"]
    assert grav.shape == (3, 6) and cam.shape == (3, 6) and out["m_grid9"].shape == (3, 9)
    assert torch.allclose(grav[:, 1], torch.full((3,), -1.5), atol=1e-4)      # median height
    assert torch.allclose(grav[:, 4], torch.zeros(3), atol=1e-4)              # height spread
    assert bool((cam[:, 4] > 0.1).all())                                       # in the camera frame Y varies
    assert bool((grav[:, 5] > 0).all()) and bool((grav[:, 2] > 0).all())      # horizontal distance ahead


def test_level_camera_gravity_frame_is_camera_frame_with_height_up():
    pts, _ = _ground(pitch_down=math.radians(40), roll=0.0)
    rois = torch.tensor([[5.0, 5.0, 50.0, 50.0]])
    out = gs.entity_stats(pts, rois, UP)
    cam, grav = out["geo3d_cam"], out["geo3d_grav"]
    sign = torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])                       # height = -Y; spreads unchanged
    assert torch.allclose(grav, cam * sign, atol=1e-5)


def test_metric_grid_is_the_three_by_three_mean_of_z_samples():
    from torchvision.ops import roi_align
    pts, up = _ground()
    rois = torch.tensor([[2.0, 3.0, 30.0, 40.0], [40.5, 10.25, 79.0, 59.0]])
    out = gs.entity_stats(pts, rois, up)
    full = torch.cat([torch.zeros(len(rois), 1), rois], 1)
    s = roi_align(pts[None, 2:3], full, output_size=(ds.GRID, ds.GRID), spatial_scale=1.0, sampling_ratio=2,
                  aligned=True)
    assert torch.allclose(out["m_grid9"], torch.nn.functional.adaptive_avg_pool2d(s, 3).flatten(1), atol=1e-6)


def test_summary_is_median_and_p90_minus_p10():
    x = torch.tensor(np.random.default_rng(0).normal(size=(4, 3, 1024)), dtype=torch.float32)
    s = gs.summary(x)
    ref = np.percentile(x.numpy(), [10, 50, 90], axis=2)                        # linear, as torch.quantile
    assert s.shape == (4, 6)
    assert np.allclose(s[:, :3].numpy(), ref[1], atol=1e-5)
    assert np.allclose(s[:, 3:].numpy(), ref[2] - ref[0], atol=1e-5)


def test_box_clipping_is_the_one_of_the_depth_tables():
    """Same boxes as depth_stats.py: dropped when entirely outside, clipped to the image, widened to MIN_BOX; the 3D
    rois stay in original pixels (the depth tables scale them to the 384 px map)."""
    W, H = 120, 90
    boxes = [(0, (10, 5, 50, 40)), (1, (-20, -10, 30, 200)), (2, (130, 10, 150, 20)), (3, (60, 30, 60.5, 30.2)),
             (4, None), (5, (119.5, 89.5, 140, 100))]
    buf = io.BytesIO()
    Image.new("RGB", (W, H), (10, 20, 30)).save(buf, format="PNG")

    class Pool:
        def read(self, zi, member):
            return buf.getvalue()

    ref = ds.DepthSceneSet(Pool(), [((0, "a.png"), boxes)])[0]
    item = gs.Geo3DSceneSet(Pool(), [((0, "a.png"), boxes)])[0]
    assert item["ids"] == ref["ids"] and item["outside"] == ref["outside"] == [2]
    scale = torch.tensor([ds.ef.DEPTH_RES / W, ds.ef.DEPTH_RES / H] * 2)
    assert torch.allclose(item["rois"] * scale, ref["rois"], atol=1e-4)
    assert item["rgb"].dtype == torch.uint8 and tuple(item["rgb"].shape) == (3, H, W)


def test_paddings_fix_the_unidepth_rounding():
    """UniDepth's get_paddings takes int(685 * (1024 / 685)) = 1023, pads -1 column and returns a 1 px wide map
    (seen on VRD 5526173107_447a4419bf_b.jpg); the fixed version pads nothing inside the ratio range and keeps the
    original formula outside it."""
    assert gs.fixed_paddings((685, 1024), (0.5, 2.5)) == ((0, 0, 0, 0), (685, 1024))
    assert gs.fixed_paddings((100, 300), (0.5, 2.5)) == ((0, 0, 10, 10), (120, 300))     # too wide
    assert gs.fixed_paddings((300, 100), (0.5, 2.5)) == ((25, 25, 0, 0), (300, 150))     # too tall
    for H in range(300, 1100, 7):
        for W in (480, 640, 683, 768, 1024):
            pads, shape = gs.fixed_paddings((H, W), (0.5, 2.5))
            if 0.5 <= W / H <= 2.5:
                assert pads == (0, 0, 0, 0) and shape == (H, W), (H, W)


def _data(root):
    data = os.path.join(root, "Spatial-VRD")
    os.makedirs(data)
    _tiny_dataset(data, missing=(2, 5), scene_graph=True)
    mask = torch.load(os.path.join(data, "ent_img_mask.pt")).numpy().astype(bool)
    rng = np.random.default_rng(0)
    raw = {k: rng.random((len(mask), d)).astype(np.float32) for k, d in gs.DIMS.items()}
    for k in raw:
        raw[k][~mask] = np.nan
    return data, raw, mask


def test_write_tables_and_training_reads_them():
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        out = os.path.join(root, "out")
        images = [{"image": "a.jpg", "W": 80, "H": 60, "n_boxes": 3, "fx": 500.0, "fy": 500.0, "cx": 40.0,
                   "cy": 30.0, "gc_focal": 520.0, "up_x": 0.0, "up_y": -0.99, "up_z": -0.1, "roll_deg": 1.0,
                   "pitch_deg": -5.0, "roll_unc_deg": 0.5, "pitch_unc_deg": 0.7, "z_median": 3.0}]
        info = gs.write_tables(raw, images, data, out, {"n_images": 1})
        blob = torch.load(os.path.join(out, gs.TABLE), weights_only=False)
        for k, d in gs.DIMS.items():
            assert blob[k].dtype == torch.float32 and blob[k].shape == (len(mask), d)
            assert np.array_equal(blob[k].numpy(), raw[k], equal_nan=True), k
        saved = json.load(open(os.path.join(out, gs.INFO), encoding="utf-8"))
        assert saved["sha256"] == info["sha256"] and saved["n_images"] == 1
        assert saved["upright_fraction"] == 1.0 and abs(saved["focal_ratio_geocalib_unidepth"]["median"] - 1.04) < 1e-9
        assert os.path.exists(os.path.join(out, gs.IMAGES))
        m, tr = torch.from_numpy(mask), load_triples(data, "train")
        z, _ = load_depth_stats(os.path.join(out, gs.TABLE) + ":geo3d_grav", len(mask), m, tr)
        assert z.shape == (len(mask), 6) and bool(torch.isfinite(z).all())


def test_write_tables_refuses_a_mask_mismatch():
    with tempfile.TemporaryDirectory() as root:
        data, raw, mask = _data(root)
        bad = {k: v.copy() for k, v in raw.items()}
        bad["geo3d_cam"][int(np.flatnonzero(mask)[0])] = np.nan               # an entity with an image lacks stats
        bad2 = {k: v.copy() for k, v in raw.items()}
        bad2["m_grid9"][int(np.flatnonzero(~mask)[0])] = 1.0                  # an entity without an image has them
        for b in (bad, bad2):
            try:
                gs.write_tables(b, [], data, os.path.join(root, "out"), {})
                raise AssertionError("a table that does not match ent_img_mask.pt was written")
            except ValueError:
                pass
        assert not os.path.exists(os.path.join(root, "out", gs.TABLE))


def test_compute_with_a_fake_estimator():
    """Two images of different sizes; the estimator returns a tilted ground for each. Entities without a box stay NaN,
    every box gets one height in the gravity frame, and one row per image is kept."""
    sizes = {"a.png": (80, 60), "b.png": (64, 48)}

    class Pool:
        def read(self, zi, member):
            buf = io.BytesIO()
            Image.new("RGB", sizes[member], (1, 2, 3)).save(buf, format="PNG")
            return buf.getvalue()

    def estimate(rgb):
        H, W = rgb.shape[1:]
        pts, up = _ground(H=H, W=W, f=60.0)
        return {"points": pts, "K": torch.tensor([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]]), "up": up,
                "roll_deg": 10.0, "pitch_deg": -50.0, "roll_unc_deg": 0.5, "pitch_unc_deg": 0.6, "gc_focal": 58.0}

    scenes = [((0, "a.png"), [(0, (5, 5, 40, 30)), (1, (300, 5, 310, 9))]),
              ((0, "b.png"), [(3, (0, 0, 64, 48)), (4, None)])]
    raw, images, run = gs.compute(Pool(), scenes, 6, estimate, workers=0)
    for k, d in gs.DIMS.items():
        assert raw[k].shape == (6, d)
    has = np.isfinite(raw["geo3d_grav"]).all(1)
    assert has.tolist() == [True, False, False, True, True, False]
    assert np.allclose(raw["geo3d_grav"][has, 1], -1.5, atol=1e-4)
    assert [r["image"] for r in images] == ["a.png", "b.png"] and images[1]["W"] == 64 and images[0]["n_boxes"] == 1
    assert run["n_images"] == 2 and run["n_boxes"] == 3 and run["n_outside"] == 1


_SIZES = {"a.png": (80, 60), "b.png": (64, 48), "c.png": (72, 54), "d.png": (60, 60)}


class _Pool:
    def read(self, zi, member):
        if member not in _SIZES:
            raise OSError("unreadable")
        buf = io.BytesIO()
        Image.new("RGB", _SIZES[member], (1, 2, 3)).save(buf, format="PNG")
        return buf.getvalue()


def _estimate(rgb):
    H, W = rgb.shape[1:]
    pts, up = _ground(H=H, W=W, f=60.0)
    return {"points": pts, "K": torch.tensor([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]]), "up": up,
            "roll_deg": 10.0, "pitch_deg": -50.0, "roll_unc_deg": 0.5, "pitch_unc_deg": 0.6, "gc_focal": 58.0}


def _scenes():
    return [((0, "a.png"), [(0, (5, 5, 40, 30)), (1, (300, 5, 310, 9))]),
            ((0, "bad.png"), [(2, (0, 0, 10, 10))]),
            ((0, "b.png"), [(3, (0, 0, 64, 48)), (4, None)]),
            ((0, "c.png"), [(5, (10, 10, 50, 40))])]


def test_compute_resumes_after_a_stop():
    """Stopped after two estimated images, the run resumes from its checkpoint, estimates only the images left, and
    gives exactly the tables, image rows and counts of a run in one go (failures are not counted twice)."""
    with tempfile.TemporaryDirectory() as root:
        ckpt = os.path.join(root, "part.pt")
        full_raw, full_img, full_run = gs.compute(_Pool(), _scenes(), 7, _estimate, workers=0)
        calls = []

        def stopping(rgb):
            if len(calls) == 2:
                raise KeyboardInterrupt
            calls.append(1)
            return _estimate(rgb)

        try:
            gs.compute(_Pool(), _scenes(), 7, stopping, workers=0, ckpt=ckpt, save_every=1)
            raise AssertionError("the stop did not happen")
        except KeyboardInterrupt:
            pass
        assert os.path.exists(ckpt)
        seen = []

        def counting(rgb):
            seen.append(tuple(rgb.shape))
            return _estimate(rgb)

        raw, images, run = gs.compute(_Pool(), _scenes(), 7, counting, workers=0, ckpt=ckpt, resume=True, save_every=1)
        assert seen == [(3, 54, 72)]                                          # only c.png was left
        for k in gs.KEYS:
            assert np.array_equal(raw[k], full_raw[k], equal_nan=True), k
        assert images == full_img
        for key in ("n_images", "n_boxes", "n_unreadable", "n_outside"):
            assert run[key] == full_run[key], key
        assert run["resumed_after"] == 3                                     # a, bad, b were done


def test_checkpoint_of_another_run_is_refused():
    with tempfile.TemporaryDirectory() as root:
        ckpt = os.path.join(root, "part.pt")
        gs.compute(_Pool(), _scenes(), 7, _estimate, workers=0, ckpt=ckpt, save_every=1)
        for n_ent, scenes in ((8, _scenes()), (7, _scenes()[:3])):
            try:
                gs.compute(_Pool(), scenes, n_ent, _estimate, workers=0, ckpt=ckpt, resume=True)
                raise AssertionError("a checkpoint of another run was resumed")
            except ValueError as e:
                assert "checkpoint" in str(e)
        try:                                                                  # never overwritten without resume
            gs.compute(_Pool(), _scenes(), 7, _estimate, workers=0, ckpt=ckpt)
            raise AssertionError("an existing checkpoint was overwritten")
        except ValueError as e:
            assert "--resume" in str(e)


def test_command_line_resume_writes_the_tables_and_removes_the_checkpoint():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Spatial-VRD")
        os.makedirs(data)
        _tiny_dataset(data, missing=(2, 5), scene_graph=True)               # 12 entities, 2 and 5 without image
        scenes = [((0, "a.png"), [(0, (5, 5, 40, 30)), (1, (10, 10, 70, 50)), (3, None), (4, (0, 0, 20, 20))]),
                  ((0, "b.png"), [(i, (i, 2, 40 + i, 40)) for i in (6, 7, 8, 9, 10, 11)])]
        old = gs.ef.vrd_scenes, gs.make_estimator
        gs.ef.vrd_scenes = lambda d, z: (_Pool(), scenes, 12, None)
        gs.make_estimator = lambda device, name: (_estimate, {"unidepth": name})
        out = os.path.join(root, "out")
        args = ["--data", data, "--zip", "x.zip", "--out", out, "--workers", "0"]
        try:
            os.makedirs(out)
            gs.compute(_Pool(), scenes[:1], 12, _estimate, workers=0, ckpt=os.path.join(out, "tmp.pt"))
            os.replace(os.path.join(out, "tmp.pt"), os.path.join(out, gs.PARTIAL))
            try:
                gs.main(args)                                                 # a checkpoint exists: refused
                raise AssertionError("ran over an existing checkpoint without --resume")
            except SystemExit as e:
                assert e.code == 1
            os.remove(os.path.join(out, gs.PARTIAL))
            info = gs.main(args)
        finally:
            gs.ef.vrd_scenes, gs.make_estimator = old
        assert os.path.exists(os.path.join(out, gs.TABLE)) and info["n_images"] == 2
        assert not os.path.exists(os.path.join(out, gs.PARTIAL))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all geo3d tests passed")
