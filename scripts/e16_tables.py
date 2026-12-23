"""
E16 tables (docs/superpowers/specs/2026-12-23-e16-c2-pair-scorer-design.md section 5): the three 17-number tables the
E16 cells feed to depth_stats_mlp on a knowledge graph, written to <out>/ with a record e16_tables.json.

* rand17.pt  [n_ent, 17]  N(0, 1) from torch.Generator().manual_seed(0): the control (same pair term and width, no
  depth or image information). Entities without an image get numbers too; load_depth_stats masks them to 0.
* dpca17.pt  [n_ent, 17]  the first 17 principal components of the depth vector ent_depth_emb.pt (DINOv2 of the depth
  map), fit on the train entities that have an image, every entity projected. Sign: on each component the loading of
  largest magnitude is positive, so another machine gives the same table.
* ent_img_dstat.pt  the E14 H2 table (scripts/e14_depth_tables.py img), copied after its sha256 is checked against
  the E14 record ent_img_dstat.json.

Every table is a plain float32 tensor (train.py --depth-stats PATH). The record holds each table's sha256 (the notebook
checks it on Molab), the code commit, the source and, for the PCA, the variance kept.
  python scripts/e16_tables.py --data data/FB15k-237-IMG --e14 results/geometry-e14/FB15k-237-IMG \
      --out results/geometry-e16/FB15k-237-IMG
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from core.data_engineering.fast_dataset import load_triples  # noqa: E402

K = 17
SEED = 0
RAND, PCA, DSTAT = "rand17.pt", "dpca17.pt", "ent_img_dstat.pt"
DSTAT_INFO = "ent_img_dstat.json"
RECORD = "e16_tables.json"


def random_table(n, k=K, seed=SEED):
    """float32 [n, k] N(0, 1) from a CPU generator seeded with `seed`."""
    return torch.randn(n, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)


def fit_rows(mask, train, n):
    """bool [n]: entities that appear as head or tail of a train triple (h, r, t) and have an image."""
    tr = torch.zeros(n, dtype=torch.bool)
    tr[train[:, [0, 2]].reshape(-1)] = True
    return tr & mask.bool()


def pca_table(emb, fit, k=K):
    """(float32 [n, k] projections of every row of emb on the first k principal components of emb[fit], numpy
    variance ratio [k] = eigenvalue / total variance of emb[fit]). Computed in float64 by SVD."""
    x = emb.double()
    ref = x[fit]
    mu = ref.mean(0)
    _, s, vt = torch.linalg.svd(ref - mu, full_matrices=False)
    comp = vt[:k]                                            # [k, d]
    sign = torch.sign(comp.gather(1, comp.abs().argmax(1, keepdim=True)))
    comp = comp * sign
    var = s ** 2
    ratio = (var[:k] / var.sum()).numpy()
    return ((x - mu) @ comp.T).float().contiguous(), ratio


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _code_commit():
    try:
        return subprocess.run(["git", "-C", CODE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def build(data_dir, e14_dir, out_dir, k=K):
    """Write the three tables and the record to out_dir; returns the record. ValueError when the E14 table does not
    match its record."""
    mask = torch.load(os.path.join(data_dir, "ent_img_mask.pt"), weights_only=True).bool()
    emb = torch.load(os.path.join(data_dir, "ent_depth_emb.pt"), weights_only=True)
    n = len(mask)
    if emb.dim() != 2 or emb.shape[0] != n:
        raise ValueError(f"ent_depth_emb.pt: expected [{n}, d], got {tuple(emb.shape)}")
    train = load_triples(data_dir, "train")
    fit = fit_rows(mask, train, n)

    src = os.path.join(e14_dir, DSTAT)
    with open(os.path.join(e14_dir, DSTAT_INFO), encoding="utf-8") as f:
        want = json.load(f)["sha256"]
    got = _sha256(src)
    if got != want:
        raise ValueError(f"{src}: sha256 {got} differs from the E14 record {want}")
    dstat = torch.load(src, weights_only=True)
    if tuple(dstat.shape) != (n, k):
        raise ValueError(f"{src}: expected [{n}, {k}], got {tuple(dstat.shape)}")

    os.makedirs(out_dir, exist_ok=True)
    rand = random_table(n, k, SEED)
    pca, ratio = pca_table(emb, fit, k)
    torch.save(rand, os.path.join(out_dir, RAND))
    torch.save(pca, os.path.join(out_dir, PCA))
    shutil.copyfile(src, os.path.join(out_dir, DSTAT))
    tables = {
        RAND: {"content": f"N(0, 1), torch.Generator().manual_seed({SEED}), float32 [{n}, {k}]", "seed": SEED},
        PCA: {"content": f"first {k} principal components of ent_depth_emb.pt (DINOv2 of the depth map), fit on the "
                         "train entities with an image, every entity projected; largest loading of each component "
                         "positive", "n_fit": int(fit.sum()), "emb_dim": int(emb.shape[1]),
              "variance_ratio": [round(float(r), 6) for r in ratio], "variance_kept": round(float(ratio.sum()), 6)},
        DSTAT: {"content": "E14 H2 table (scripts/e14_depth_tables.py img), copied", "source": src.replace(os.sep, "/")},
    }
    for name, t in tables.items():
        t["sha256"] = _sha256(os.path.join(out_dir, name))
        t["shape"] = [n, k]
    rec = {"data": data_dir.replace(os.sep, "/"), "code_commit": _code_commit(), "n_entities": n,
           "n_with_image": int(mask.sum()), "tables": tables}
    with open(os.path.join(out_dir, RECORD), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    for name, t in tables.items():
        print(f"wrote {os.path.join(out_dir, name)} (sha256 {t['sha256']})", flush=True)
    print(f"PCA: {k} components keep {tables[PCA]['variance_kept']:.3f} of the variance ({tables[PCA]['n_fit']} fit "
          "rows)", flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder (ent_img_mask.pt, ent_depth_emb.pt, train2id.txt)")
    ap.add_argument("--e14", required=True, help="folder with the E14 ent_img_dstat.pt and ent_img_dstat.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    build(a.data, a.e14, a.out)


if __name__ == "__main__":
    main()
