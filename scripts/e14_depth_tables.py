"""
E14 depth tables that do not go through DINOv2 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 5.4,
6.2). Same depth model, input size and per-image min-max as scripts/extract_features.py / scripts/depth_stats.py
(ZipDepth zipdepth_base, 384 x 384, 1 = nearest point of the map); only what is summarised changes.

img (H2, knowledge graphs) -> <out>/ent_img_dstat.pt = float32 [n_ent, 17] and ent_img_dstat.json:
  per image, 9 = 3 x 3 grid means of the WHOLE min-max map (32 x 32 roi_align samples, as the grid9 table) and
  8 = share of pixels in 8 equal depth bins of [0, 1] (the value 1 falls in the last bin); per entity, the mean over
  its images (image_index.tsv status ok, as the RGB / depth vectors). Scene geometry with no RGB encoder in between.
crop (H3, scene graphs) -> <out>/ent_depth_stats_crop.pt = float32 [n_ent, 9] and depth_stats_crop.json:
  each entity box (depth_stats.clip_boxes: boxes outside the image dropped, small boxes widened to MIN_BOX) is cut
  out of the original image, resized to 384 x 384 and run through the depth model as an image of its own; the 3 x 3
  grid means of the crop's own min-max map. The depth of an object estimated without its scene, as in an MMKG.

Entities without an image hold the mean of the TRAIN entities that have one (depth_stats.fill_table, checked against
ent_img_mask.pt of --data). train.py / e14_mmkg_probe.py standardise the raw numbers themselves.
--refill DATA [DATA ...] (crop) also writes the table re-filled for datasets with the same entity2id
(Spatial-VRD-Trans) to <out>/../<dataset name>/.

  python scripts/e14_depth_tables.py img --data data/MKG-Y --zip data/raw/mmrns_official/MKG-Y_img.zip --out results/geometry-e14/MKG-Y
  python scripts/e14_depth_tables.py img --data data/FB15k-237-IMG --zip data/raw/fb15k237/fb15k_wn18_images.zip --out results/geometry-e14/FB15k-237-IMG
  python scripts/e14_depth_tables.py crop --data data/Spatial-VRD --zip data/raw/vrd/visual-relationship-detection-vrd-dataset.zip --out results/geometry-e14/Spatial-VRD --refill data/Spatial-VRD-Trans
--limit N (debug / timing): only the first N images, nothing is written.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_stats as ds  # noqa: E402
import extract_features as ef  # noqa: E402

BINS = 8
IMG_DIM = ds.CELLS * ds.CELLS + BINS
IMG_TABLE, IMG_INFO = "ent_img_dstat.pt", "ent_img_dstat.json"
CROP_TABLE, CROP_INFO = "ent_depth_stats_crop.pt", "depth_stats_crop.json"


# ---------- per-image numbers ----------

def minmax(depth):
    """[B,1,H,W] -> per-image min-max map in [0, 1] (as extract_features / depth_stats)."""
    lo = depth.amin(dim=(1, 2, 3), keepdim=True)
    hi = depth.amax(dim=(1, 2, 3), keepdim=True)
    return (depth - lo) / (hi - lo).clamp_min(1e-6)


def whole_grid(depth):
    """[B,1,R,R] normalised map -> [B, 9]: depth_stats.grid_means of a box covering the whole map."""
    B, R = depth.shape[0], float(depth.shape[-1])
    rois = torch.tensor([[float(i), 0.0, 0.0, R, R] for i in range(B)], device=depth.device)
    return ds.grid_means(depth, rois)


def depth_hist(depth):
    """[B,1,H,W] normalised map -> [B, BINS] share of pixels per equal bin of [0, 1]; 1 falls in the last bin."""
    idx = (depth.flatten(1) * BINS).floor().clamp(0, BINS - 1).long()
    counts = torch.zeros(idx.shape[0], BINS, device=depth.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float32))
    return counts / idx.shape[1]


def image_stats(depth):
    """[B,1,R,R] raw depth -> [B, 17]: whole-image grid9 and histogram of the per-image min-max map."""
    m = minmax(depth)
    return torch.cat([whole_grid(m), depth_hist(m)], 1)


@torch.no_grad()
def run_depth(zd, x, device):
    """Depth model on [B,3,R,R] images in [0, 1], back to DEPTH_RES (as depth_stats.compute)."""
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        d = zd(x.to(device)).float()
    if d.shape[-1] != ef.DEPTH_RES or d.shape[-2] != ef.DEPTH_RES:
        d = F.interpolate(d, size=(ef.DEPTH_RES, ef.DEPTH_RES), mode="bilinear", align_corners=False)
    return d


# ---------- entity tables ----------

@torch.no_grad()
def compute_img(pool, scenes, n_ent, zd, device, img_batch, workers):
    """Raw [n_ent, 17] (NaN for entities with no readable image): mean of image_stats over the entity's images."""
    loader = DataLoader(ds.DepthSceneSet(pool, scenes), batch_size=img_batch, num_workers=workers, collate_fn=ef.collate)
    sums, cnt = np.zeros((n_ent, IMG_DIM), dtype=np.float64), np.zeros(n_ent, dtype=np.int64)
    n_img, errors, t0 = 0, [], time.time()
    for bi, batch in enumerate(loader):
        good = [b for b in batch if b["ok"]]
        errors += [b["err"] for b in batch if not b["ok"] and b["err"]]
        if not good:
            continue
        s = image_stats(run_depth(zd, torch.stack([b["full"] for b in good]), device)).cpu().numpy()
        for k, b in enumerate(good):
            np.add.at(sums, np.array(b["ids"]), s[k])
            np.add.at(cnt, np.array(b["ids"]), 1)
        n_img += len(good)
        if bi % 200 == 0:
            el = time.time() - t0
            print(f"[{el:6.0f}s] {n_img:,}/{len(scenes):,} images, eta {el / n_img * (len(scenes) - n_img) / 60:.0f} min",
                  flush=True)
    raw = np.full((n_ent, IMG_DIM), np.nan, dtype=np.float32)
    has = cnt > 0
    raw[has] = (sums[has] / cnt[has, None]).astype(np.float32)
    return raw, {"n_images": n_img, "n_unreadable": len(errors), "errors": errors[:20],
                 "images_per_entity_max": int(cnt.max()) if n_ent else 0, "sec": round(time.time() - t0, 1)}


class CropSet(Dataset):
    """Per image: every entity box (depth_stats.clip_boxes) cut out of the original image and resized to DEPTH_RES,
    uint8 [n, 3, R, R]."""

    def __init__(self, pool, scenes):
        self.pool, self.scenes = pool, scenes

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        (zi, member), boxes = self.scenes[i]
        try:
            img = Image.open(io.BytesIO(self.pool.read(zi, member)))
            img.load()
            img = img.convert("RGB")
        except Exception as e:
            return {"ok": False, "ids": [b[0] for b in boxes], "err": f"{member}: {e}", "outside": []}
        ids, rois, outside = ds.clip_boxes(boxes, *img.size)
        if not ids:
            return {"ok": False, "ids": [], "err": None, "outside": outside}
        crops = [torch.from_numpy(np.array(img.crop(r).resize((ef.DEPTH_RES, ef.DEPTH_RES), Image.BICUBIC),
                                           dtype=np.uint8)).permute(2, 0, 1) for r in rois]
        return {"ok": True, "ids": ids, "crops": torch.stack(crops), "outside": outside}


@torch.no_grad()
def compute_crop(pool, scenes, n_ent, zd, device, img_batch, crop_batch, workers):
    """Raw [n_ent, 9] (NaN where no box was encoded): grid9 of each box's own depth map."""
    loader = DataLoader(CropSet(pool, scenes), batch_size=img_batch, num_workers=workers, collate_fn=ef.collate)
    out = np.full((n_ent, ds.CELLS * ds.CELLS), np.nan, dtype=np.float32)
    n_img, n_crop, errors, outside, t0 = 0, 0, [], [], time.time()
    for bi, batch in enumerate(loader):
        good = [b for b in batch if b["ok"]]
        errors += [b["err"] for b in batch if not b["ok"] and b["err"]]
        outside += [e for b in batch for e in b["outside"]]
        if not good:
            continue
        crops = torch.cat([b["crops"] for b in good])
        ids = np.array([e for b in good for e in b["ids"]])
        for i in range(0, len(crops), crop_batch):
            x = crops[i:i + crop_batch].float() / 255.0
            out[ids[i:i + crop_batch]] = whole_grid(minmax(run_depth(zd, x, device))).cpu().numpy()
        n_img += len(good)
        n_crop += len(ids)
        if bi % 100 == 0:
            el = time.time() - t0
            print(f"[{el:6.0f}s] {n_img:,}/{len(scenes):,} images, {n_crop:,} crops, "
                  f"eta {el / n_img * (len(scenes) - n_img) / 60:.0f} min", flush=True)
    return out, {"n_images": n_img, "n_crops": n_crop, "n_unreadable": len(errors), "errors": errors[:20],
                 "n_outside": len(outside), "sec": round(time.time() - t0, 1)}


# ---------- output ----------

def save(table, info, out_dir, name, info_name):
    assert table.dtype == np.float32 and np.isfinite(table).all()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    torch.save(torch.from_numpy(np.ascontiguousarray(table)), path)
    with open(path, "rb") as f:
        info = {**info, "table": name, "shape": list(table.shape), "sha256": hashlib.sha256(f.read()).hexdigest()}
    with open(os.path.join(out_dir, info_name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"wrote {path} {tuple(table.shape)} (sha256 {info['sha256']})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["img", "crop"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--zip", required=True, help="img: the dataset's image zip; crop: the Kaggle VRD zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--refill", nargs="*", default=[], help="crop: datasets with the same entity2id to re-fill for")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--img-batch", type=int, default=16, help="images per DataLoader batch (img: per depth batch)")
    ap.add_argument("--crop-batch", type=int, default=16, help="crop: crops per depth-model batch")
    ap.add_argument("--limit", type=int, default=0, help="debug / timing: first N images only, nothing written")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.table == "img":
        pool, scenes, n_ent, extra = ef.kg_scenes(a.data, a.zip)
    else:
        pool, scenes, n_ent, extra = ef.vrd_scenes(a.data, a.zip)
    n_total = len(scenes)
    if a.limit:
        scenes = scenes[:a.limit]
    print(f"{a.table}: {len(scenes):,} images, {sum(len(b) for _, b in scenes):,} boxes, {n_ent:,} entities, "
          f"device {device}", flush=True)
    zd = ef.load_depth_model("zipdepth", device)
    base = {"data": a.data, "depth_model": f"ZipDepth zipdepth_base ({ef.DEPTH_RES}px, per-image min-max)",
            "grid_samples": ds.GRID, "code_commit": ds.code_commit(), **extra}
    if a.table == "img":
        raw, run = compute_img(pool, scenes, n_ent, zd, device, a.img_batch, a.workers)
        content = (f"{ds.CELLS}x{ds.CELLS} grid means of the whole per-image min-max ZipDepth map (1 = nearest) + share "
                   f"of pixels in {BINS} equal depth bins of [0, 1]; mean over the entity's images")
        names = (IMG_TABLE, IMG_INFO)
    else:
        raw, run = compute_crop(pool, scenes, n_ent, zd, device, a.img_batch, a.crop_batch, a.workers)
        content = (f"{ds.CELLS}x{ds.CELLS} grid means of the min-max ZipDepth map of the entity box crop, the crop run "
                   "through ZipDepth as an image of its own (1 = nearest point of the crop)")
        names = (CROP_TABLE, CROP_INFO)
    print(json.dumps({k: v for k, v in run.items() if k != "errors"}), flush=True)
    if a.limit:
        print(f"--limit {a.limit}: about {run['sec'] / max(run['n_images'], 1) * n_total / 3600:.2f} h for all "
              f"{n_total:,} images; nothing written", flush=True)
        return
    table, finfo = ds.fill_table(raw, a.data)
    save(table, {**base, "content": content, **run, **finfo}, a.out, *names)
    for other in a.refill:
        same = (open(os.path.join(a.data, "entity2id.txt"), "rb").read()
                == open(os.path.join(other, "entity2id.txt"), "rb").read())
        assert same, f"--refill: entity2id.txt of {a.data} and {other} differ"
        t2, f2 = ds.fill_table(raw, other)
        save(t2, {**base, "data": other, "content": content, "refilled_from": a.data, **run, **f2},
             os.path.join(os.path.dirname(os.path.abspath(a.out)), os.path.basename(os.path.normpath(other))), *names)


if __name__ == "__main__":
    main()
