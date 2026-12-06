"""
E13 3D tables of Spatial-VRD (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.1, 7.1-7.2, 10, 11):
what 3D information beyond 2D boxes and relative depth a single image gives per entity box.

Per image (one at a time: the images differ in size):
  UniDepthV2 (lpiccinelli/unidepth-v2-vitl14, CC BY-NC 4.0, research use): metric points map X, Y, Z in the camera frame
    (X right, Y down, Z forward; metres) at the original resolution, and the intrinsics K. fp32, the model's default
    pixel range (0.2-0.6 MP). UniDepth's get_paddings recomputes the width of an in-range image as
    int(685 * (1024 / 685)) = 1023, pads -1 column and returns a 1 px wide map (273 of the 5,000 VRD images);
    fixed_paddings (no padding inside the ratio range, the original formula outside) is patched in.
  GeoCalib (pinhole weights; code Apache 2.0, weights CC BY 4.0): the up direction in the camera frame (vec3d of its
    gravity: [0, -1, 0] for a level camera), roll / pitch and their uncertainty, and its focal length (reported against
    UniDepth's, not used).
Per entity box (the box rule of depth_stats.py, in original pixels): 32 x 32 roi_align samples of the points map, then
  m_grid9    [9]: 3 x 3 grid means of Z (metric depth, no per-image min-max)
  geo3d_cam  [6]: median of X, Y, Z over the samples, then P90 - P10 of X, Y, Z (camera frame: adds intrinsics)
  geo3d_grav [6]: the same after the smallest rotation taking up to [0, -1, 0], with the height axis flipped so it points
                  up: (horizontal, height above the camera, horizontal distance) (adds gravity; yaw stays the camera's)
Boxes are rectangles, not object masks, so the samples mix object and background; medians limit that.

Output <out>/geo3d_tables.pt = {"m_grid9": [N, 9], "geo3d_cam": [N, 6], "geo3d_grav": [N, 6]} float32, raw (training and
the probe standardise), NaN exactly for the entities without an image (checked against ent_img_mask.pt, else nothing is
written); geo3d_tables.json (run, models, sha256, gravity / focal summary); geo3d_images.csv (one row per image).
Read by `depth_probe.py --extra g3=PATH:geo3d_grav` and `train.py --depth-stats PATH:geo3d_grav`.

Needs UniDepth and GeoCalib installed (pip install --no-deps -e <clone>; plus einops, timm, kornia, opencv).
  python scripts/geo3d_stats.py --data data/Spatial-VRD --zip data/raw/vrd/visual-relationship-detection-vrd-dataset.zip --out results/geometry-e13/Spatial-VRD
  python scripts/geo3d_stats.py ... --limit 20      # smoke: first 20 images, prints, writes nothing
  python scripts/geo3d_stats.py ... --resume        # after a stop: continue from <out>/geo3d_partial.pt
A full run writes <out>/geo3d_partial.pt every 200 images (scenes in order, the images done and their rows), so a stop
loses at most 200 images; the checkpoint is removed once the tables are written. Each image is estimated on its own,
so a resumed table equals one run in one go up to GeoCalib's GPU noise.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.ops import roi_align

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_stats as ds  # noqa: E402
import extract_features as ef  # noqa: E402

GRID = ds.GRID                  # 32 x 32 samples per box, as the depth tables
CELLS = ds.CELLS                # 3 x 3 metric grid
DIMS = {"m_grid9": CELLS * CELLS, "geo3d_cam": 6, "geo3d_grav": 6}
KEYS = tuple(DIMS)
TABLE, INFO, IMAGES = "geo3d_tables.pt", "geo3d_tables.json", "geo3d_images.csv"
PARTIAL = "geo3d_partial.pt"    # checkpoint of an unfinished run (--resume); removed once the tables are written
SAVE_EVERY = 200                # images between two checkpoints
UNIDEPTH = "lpiccinelli/unidepth-v2-vitl14"
GEOCALIB = "pinhole"
UP = (0.0, -1.0, 0.0)           # up of a level camera in the camera frame (Y down)
UPRIGHT_Y = -0.9                # an image counts as upright when up_y < -0.9 (within about 26 degrees of level)


def fixed_paddings(original_shape, aspect_ratio_range):
    """UniDepthV2's get_paddings -> (pad_left, pad_right, pad_top, pad_bottom), (H, W), except that an aspect ratio
    inside the range gets no padding (the original recomputes the width as int(H * W / H), which can lose a pixel and
    give a padding of -1); outside the range the original formula is kept unchanged."""
    H_ori, W_ori = original_shape
    ratio = W_ori / H_ori
    lo, hi = aspect_ratio_range
    if lo <= ratio <= hi:
        return (0, 0, 0, 0), (H_ori, W_ori)
    target = min(hi, max(lo, ratio))
    if ratio > target:                                  # too wide: pad top and bottom
        H_new, W_new = int(W_ori / target), W_ori
        top = (H_new - H_ori) // 2
        return (0, 0, top, H_new - H_ori - top), (H_new, W_new)
    H_new, W_new = H_ori, int(H_ori * target)          # too tall: pad left and right
    left = (W_new - W_ori) // 2
    return (left, W_new - W_ori - left, 0, 0), (H_new, W_new)


def gravity_rotation(up):
    """[3, 3] rotation R with R @ up = [0, -1, 0], the smallest one (Rodrigues); identity for a level camera."""
    u = up.double() / up.double().norm()
    t = torch.tensor(UP, dtype=torch.float64, device=up.device)
    c = float(u @ t)
    if c < -1 + 1e-9:                                   # upside down: half turn about the optical axis
        return torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=up.dtype, device=up.device))
    v = torch.linalg.cross(u, t)
    vx = torch.zeros(3, 3, dtype=torch.float64, device=up.device)
    vx[0, 1], vx[0, 2], vx[1, 0], vx[1, 2], vx[2, 0], vx[2, 1] = -v[2], v[1], v[2], -v[0], -v[1], v[0]
    R = torch.eye(3, dtype=torch.float64, device=up.device) + vx + vx @ vx / (1 + c)
    return R.to(up.dtype)


def summary(x):
    """x [n, 3, S] samples per box -> [n, 6]: median of each axis, then P90 - P10 of each axis (linear quantiles)."""
    q = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], dtype=x.dtype, device=x.device), dim=2)   # [3, n, 3]
    return torch.cat([q[1], q[2] - q[0]], 1)


def entity_stats(points, rois, up):
    """points [3, H, W] (camera frame, metres), rois [n, 4] (x1, y1, x2, y2 in pixels), up [3] -> {key: [n, dim]}."""
    full = torch.cat([torch.zeros(len(rois), 1, dtype=points.dtype, device=points.device),
                      rois.to(points.device, points.dtype)], 1)
    s = roi_align(points[None], full, output_size=(GRID, GRID), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flat = s.flatten(2)                                                          # [n, 3, GRID * GRID]
    g = torch.einsum("ij,njk->nik", gravity_rotation(up.to(points.device, points.dtype)), flat)
    g = g * torch.tensor([1.0, -1.0, 1.0], dtype=g.dtype, device=g.device)[None, :, None]   # height points up
    return {"m_grid9": F.adaptive_avg_pool2d(s[:, 2:3], CELLS).flatten(1),
            "geo3d_cam": summary(flat), "geo3d_grav": summary(g)}


class Geo3DSceneSet(ef.SceneSet):
    """The full image as uint8 [3, H, W] and the clipped boxes in original pixels (depth_stats.clip_boxes)."""

    def __getitem__(self, i):
        (zi, member), boxes = self.scenes[i]
        try:
            img = Image.open(io.BytesIO(self.pool.read(zi, member)))
            img.load()
            img = img.convert("RGB")
        except Exception as e:
            return {"ok": False, "ids": [b[0] for b in boxes], "err": f"{member}: {e}", "outside": []}
        W, H = img.size
        ids, rois, outside = ds.clip_boxes(boxes, W, H)
        if not ids:
            return {"ok": False, "ids": [], "err": None, "outside": outside}
        return {"ok": True, "ids": ids, "rgb": torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous(),
                "rois": torch.tensor(rois, dtype=torch.float32), "outside": outside, "image": member, "W": W, "H": H}


def _scenes_sha(scenes):
    return hashlib.sha256(repr(scenes).encode("utf-8")).hexdigest()


def _save_ckpt(path, state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)                                # a stop while saving leaves the previous checkpoint intact


@torch.no_grad()
def compute(pool, scenes, n_ent, estimate, workers=4, log_every=200, ckpt=None, resume=False, save_every=200):
    """estimate(rgb uint8 [3, H, W]) -> {"points": [3, H, W], "K": [3, 3], "up": [3], "roll_deg", "pitch_deg",
    "roll_unc_deg", "pitch_unc_deg", "gc_focal"}. Returns raw tables {key: [n_ent, dim]} (NaN where no box was
    encoded), one row per image, run statistics.
    ckpt: checkpoint file, rewritten every save_every images and at the end (scenes are processed in order, so it
    holds the first `done` scenes). resume=True continues from it (same scenes and n_ent, else ValueError); without
    resume an existing checkpoint is never overwritten (ValueError)."""
    raw = {k: np.full((n_ent, d), np.nan, dtype=np.float32) for k, d in DIMS.items()}
    images, errors, outside, n_box, done, sec0 = [], [], [], 0, 0, 0.0
    sha = _scenes_sha(scenes)
    if ckpt and os.path.exists(ckpt):
        if not resume:
            raise ValueError(f"checkpoint {ckpt} exists: pass --resume to continue it, or delete it to start over")
        st = torch.load(ckpt, weights_only=False)
        if st["n_ent"] != n_ent or st["scenes_sha"] != sha:
            raise ValueError(f"checkpoint {ckpt} belongs to another run (other entities or images)")
        raw, images, errors, outside = st["raw"], st["images"], st["errors"], st["outside"]
        n_box, done, sec0 = st["n_box"], st["done"], st["sec"]
        print(f"resuming after {done:,} of {len(scenes):,} images ({len(images):,} estimated)", flush=True)
    resumed_after, t0 = done, time.time()

    def state():
        return {"n_ent": n_ent, "scenes_sha": sha, "raw": raw, "images": images, "errors": errors,
                "outside": outside, "n_box": n_box, "done": done, "sec": sec0 + time.time() - t0}

    loader = DataLoader(Geo3DSceneSet(pool, scenes[done:]), batch_size=1, num_workers=workers, collate_fn=ef.collate)
    for b in (batch[0] for batch in loader):
        done += 1
        pending = bool(ckpt) and done % save_every == 0
        outside += b["outside"]
        if not b["ok"]:
            if b["err"]:
                errors.append(b["err"])
            if pending:
                _save_ckpt(ckpt, state())
            continue
        est = estimate(b["rgb"])
        pts = est["points"].float()
        assert tuple(pts.shape) == (3, b["H"], b["W"]), (b["image"], tuple(pts.shape))
        ids = np.array(b["ids"])
        for k, v in entity_stats(pts, b["rois"], est["up"].float()).items():
            raw[k][ids] = v.cpu().numpy()
        K, up = est["K"].float().cpu(), est["up"].float().cpu()
        images.append({"image": b["image"], "W": b["W"], "H": b["H"], "n_boxes": len(ids),
                       "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "gc_focal": float(est["gc_focal"]), "up_x": float(up[0]), "up_y": float(up[1]),
                       "up_z": float(up[2]), "roll_deg": float(est["roll_deg"]), "pitch_deg": float(est["pitch_deg"]),
                       "roll_unc_deg": float(est["roll_unc_deg"]), "pitch_unc_deg": float(est["pitch_unc_deg"]),
                       "z_median": float(pts[2].median())})
        n_box += len(ids)
        if pending:
            _save_ckpt(ckpt, state())
        if len(images) % log_every == 0:
            print(f"{len(images):,} images, {n_box:,} boxes, {sec0 + time.time() - t0:.0f}s", flush=True)
    if ckpt:
        _save_ckpt(ckpt, state())
    return raw, images, {"n_images": len(images), "n_boxes": n_box, "n_unreadable": len(errors),
                         "errors": errors[:20], "n_outside": len(outside), "resumed_after": resumed_after,
                         "sec": round(sec0 + time.time() - t0, 1)}


def image_summary(images):
    """Gravity and focal summary over the images (reported, not used by the tables)."""
    if not images:
        return {}
    col = {k: np.array([r[k] for r in images], dtype=np.float64)
           for k in ("up_y", "roll_deg", "pitch_deg", "roll_unc_deg", "pitch_unc_deg", "gc_focal", "fx", "fy",
                     "z_median")}
    ratio = col["gc_focal"] / ((col["fx"] + col["fy"]) / 2)

    def q(x):
        return {"p10": float(np.percentile(x, 10)), "median": float(np.median(x)), "p90": float(np.percentile(x, 90))}

    return {"upright_fraction": float((col["up_y"] < UPRIGHT_Y).mean()), "upright_rule": f"up_y < {UPRIGHT_Y}",
            "abs_roll_deg": q(np.abs(col["roll_deg"])), "pitch_deg": q(col["pitch_deg"]),
            "roll_unc_deg": q(col["roll_unc_deg"]), "pitch_unc_deg": q(col["pitch_unc_deg"]),
            "focal_ratio_geocalib_unidepth": q(ratio), "image_z_median_m": q(col["z_median"])}


def write_tables(raw, images, data_dir, out_dir, info):
    """Check that exactly the entities with an image (ent_img_mask.pt of data_dir) have finite values in every table,
    then write <out_dir>/geo3d_tables.pt, .json and geo3d_images.csv. ValueError otherwise, and nothing is written."""
    mask = torch.load(os.path.join(data_dir, "ent_img_mask.pt"), weights_only=True).numpy().astype(bool)
    for k in KEYS:
        if raw[k].shape != (len(mask), DIMS[k]):
            raise ValueError(f"{k}: shape {raw[k].shape} != {(len(mask), DIMS[k])}")
        has = np.isfinite(raw[k]).all(1)
        if not np.array_equal(has, mask):
            raise ValueError(f"{k}: entities with values ({int(has.sum())}) != entities with an image "
                             f"({int(mask.sum())}); {int((has & ~mask).sum())} extra, {int((~has & mask).sum())} "
                             "missing")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TABLE)
    torch.save({**{k: torch.from_numpy(np.ascontiguousarray(raw[k], dtype=np.float32)) for k in KEYS},
                "keys": list(KEYS)}, path)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if images:
        cols = list(images[0])
        with open(os.path.join(out_dir, IMAGES), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(images)
    info = {**info, "table": TABLE, "keys": list(KEYS), "dims": DIMS, "grid_samples": GRID,
            "entities_with_image": int(mask.sum()), **image_summary(images), "sha256": sha}
    with open(os.path.join(out_dir, INFO), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"wrote {path} (sha256 {sha}), {INFO}, {IMAGES}", flush=True)
    return info


def _git_head(module):
    """Short commit of the git clone a package is installed from (editable install), or None."""
    path = os.path.dirname(list(module.__path__)[0])
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def make_estimator(device, unidepth_name=UNIDEPTH):
    """UniDepthV2 + GeoCalib as estimate(rgb uint8 [3, H, W]) for compute(); and the version info of both."""
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))     # imported by UniDepth's training utilities only
    warnings.filterwarnings("ignore", message=".*resolution_level not set.*")
    import geocalib
    import unidepth
    import unidepth.models.unidepthv2.unidepthv2 as udm
    from geocalib import GeoCalib
    from unidepth.models import UniDepthV2

    udm.get_paddings = fixed_paddings
    ud = UniDepthV2.from_pretrained(unidepth_name).to(device).eval()
    gc = GeoCalib(weights=GEOCALIB).to(device).eval()

    @torch.no_grad()
    def estimate(rgb):
        out = ud.infer(rgb.to(device))
        res = gc.calibrate((rgb.float() / 255.0).to(device), camera_model="pinhole")
        g = res["gravity"]
        return {"points": out["points"][0], "K": out["intrinsics"][0], "up": g.vec3d[0],
                "roll_deg": float(torch.rad2deg(g.roll[0])), "pitch_deg": float(torch.rad2deg(g.pitch[0])),
                "roll_unc_deg": float(torch.rad2deg(res["roll_uncertainty"].flatten()[0])),
                "pitch_unc_deg": float(torch.rad2deg(res["pitch_uncertainty"].flatten()[0])),
                "gc_focal": float(res["camera"].f[0].mean())}

    versions = {"unidepth": unidepth_name, "unidepth_license": "CC BY-NC 4.0",
                "unidepth_commit": _git_head(unidepth),
                "unidepth_settings": "fp32, default pixel range 0.2-0.6 MP, fixed_paddings (no padding inside the ratio range)",
                "geocalib": f"GeoCalib weights={GEOCALIB}, camera_model=pinhole",
                "geocalib_license": "code Apache 2.0, weights CC BY 4.0",
                "geocalib_commit": _git_head(geocalib)}
    return estimate, versions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Spatial-VRD dir (entity2id.txt, sg_*_annotations.json, ...)")
    ap.add_argument("--zip", required=True, help="Kaggle VRD zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--unidepth", default=UNIDEPTH, help="UniDepthV2 weights (spec 11: record the size used)")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N images, print a summary, write nothing")
    ap.add_argument("--resume", action="store_true", help=f"continue from <out>/{PARTIAL} (written every "
                                                          f"{SAVE_EVERY} images)")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool, scenes, n_ent, _ = ef.vrd_scenes(a.data, a.zip)
    ckpt = None
    if a.limit:
        scenes = scenes[: a.limit]
    else:
        ckpt = os.path.join(a.out, PARTIAL)
        if os.path.exists(ckpt) and not a.resume:
            print(f"checkpoint {ckpt} exists: pass --resume to continue it, or delete it to start over", flush=True)
            sys.exit(1)
        os.makedirs(a.out, exist_ok=True)
    print(f"vrd: {len(scenes):,} images, {n_ent:,} entities, device {device}", flush=True)
    estimate, versions = make_estimator(device, a.unidepth)
    try:
        raw, images, run = compute(pool, scenes, n_ent, estimate, a.workers, ckpt=ckpt, resume=a.resume,
                                   save_every=SAVE_EVERY)
    except ValueError as e:
        print(f"FAILED: {e}", flush=True)
        sys.exit(1)
    if device.type == "cuda":
        run["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    if a.limit:
        has = np.isfinite(raw["geo3d_grav"]).all(1)
        print(json.dumps({**run, **image_summary(images)}, indent=1))
        for k in KEYS:
            print(k, "median per column:", np.round(np.median(raw[k][has], 0), 3).tolist())
        return None
    base = {"content": "E13 3D tables per entity box (spec 2026-12-05 5.1)", "data": a.data, **versions,
            "code_commit": ds.code_commit()}
    try:
        info = write_tables(raw, images, a.data, a.out, {**base, **run})
    except ValueError as e:
        print(f"check FAILED: {e} (checkpoint kept: {ckpt})", flush=True)
        sys.exit(1)
    os.remove(ckpt)
    return info


if __name__ == "__main__":
    main()
