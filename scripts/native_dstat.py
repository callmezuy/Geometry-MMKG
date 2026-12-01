"""
NativE +Dstat table (spec docs/superpowers/specs/2026-11-28-baseline-dstat-design.md, section 5.5).

NativE (original code, never modified) reads one image-feature table per entity. The +Dstat scenario feeds it
ent_rgb_emb.pt ‖ the 9 standardised per-entity depth statistics of `load_depth_stats` (the same z that
Feature-TransE +Dstat reads), built here at the data layer: table [N, d_rgb + 9], float32.

The table is rebuilt in a Molab notebook from two v0 tables and checked there. The check is EXACT on the inputs
(sha256 of ent_rgb_emb.pt and ent_depth_stats.pt, counts) and TOLERANT on the derived numbers (mean / std, rtol 1e-6):
mean / std in float32 on CPU can differ in the last bit between machines (thread count, SIMD path, torch version),
so the sha256 of the output table cannot be a gate; it is only recorded.

    python scripts/native_dstat.py --data data/Spatial-VRD-Trans
"""
import argparse
import hashlib
import json
import os
import sys

import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
from core.data_engineering.fast_dataset import load_depth_stats, load_triples, read_count  # noqa: E402

DSTAT_FILE = "ent_rgb_dstat_emb.pt"
RECORD_FILE = "dstat_table.json"
RTOL = 1e-6
Z_ATOL = 1e-4

# Filled in from the laptop run (reference of the v0 data); only Spatial-VRD-Trans is used for NativE +Dstat.
EXPECTED: dict[str, dict] = {
    "Spatial-VRD-Trans": {
        "rgb_sha256": 'cc3022d986cc8eb62cfd8bd08fd3d707468a42a0315f2e29432888d4a35a2249',
        "depth_stats_sha256": '0f8b2c2c89de94622a5e9c2f8979d6c1943655cacd0d5e8f553a328b92cd2742',
        "mu": [0.47384767988992776, 0.4707314549074565, 0.46159174154212945, 0.5149830869378442, 0.512322725881706, 0.5047392034150463, 0.5572444694923641, 0.5554004874361989, 0.5498905904133059],
        "sd": [0.17528627785272638, 0.17375609167282471, 0.1782607409054415, 0.1720870250008873, 0.17174448186180388, 0.1738162663381443, 0.1750640094952582, 0.17523490420702226, 0.17641285276664798],
        "n_with_stats": 93807,
        "n_train_ref": 83483,
    },
}


def _load(data_dir, name):
    return torch.load(os.path.join(data_dir, name), map_location="cpu", weights_only=False)


def tensor_sha256(t):
    return hashlib.sha256(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def _file_sha256(data_dir, name):
    return tensor_sha256(_load(data_dir, name))


def build_dstat_table(data_dir):
    """(table float32 [N, d_rgb + k], depth statistics info with the file name only)."""
    n = read_count(os.path.join(data_dir, "entity2id.txt"))
    rgb = _load(data_dir, "ent_rgb_emb.pt")
    mask = _load(data_dir, "ent_img_mask.pt")
    z, info = load_depth_stats(os.path.join(data_dir, "ent_depth_stats.pt"), n, mask, load_triples(data_dir, "train"))
    info = dict(info, path=os.path.basename(info["path"]))
    return torch.cat([rgb.float(), z], dim=1).contiguous(), info


def _stats_rows(data_dir):
    """Raw statistics [N, k] (float64) and the rows load_depth_stats standardises with."""
    x = _load(data_dir, "ent_depth_stats.pt").float()
    mask = _load(data_dir, "ent_img_mask.pt").cpu()
    ok = torch.isfinite(x).all(dim=1) & mask
    tr = torch.zeros(x.shape[0], dtype=torch.bool)
    tr[load_triples(data_dir, "train")[:, [0, 2]].reshape(-1)] = True
    return x.double(), ok, tr & ok


def reference(data_dir):
    """Machine-independent description of the inputs: file hashes, mean / std (float64) and counts."""
    x, ok, ref = _stats_rows(data_dir)
    r = x[ref]
    return {"rgb_sha256": _file_sha256(data_dir, "ent_rgb_emb.pt"),
            "depth_stats_sha256": _file_sha256(data_dir, "ent_depth_stats.pt"),
            "mu": [float(v) for v in r.mean(0)],
            "sd": [float(v) for v in r.std(0).clamp_min(1e-6)],
            "n_with_stats": int(ok.sum()), "n_train_ref": int(ref.sum())}


def _close(a, b, rtol):
    return len(a) == len(b) and all(abs(x - y) <= rtol * max(abs(x), abs(y)) for x, y in zip(a, b))


def check_dstat_table(table, info, data_dir, expected, rtol=RTOL):
    """Collect every failure and raise one ValueError; return the record of the table otherwise."""
    bad = []
    rgb = _load(data_dir, "ent_rgb_emb.pt")
    n, d_rgb = rgb.shape
    ref = reference(data_dir)
    x, ok, _ = _stats_rows(data_dir)
    k = x.shape[1]
    shape_ok = tuple(table.shape) == (n, d_rgb + k)
    if not shape_ok:
        bad.append(f"shape: {tuple(table.shape)}, expected {(n, d_rgb + k)}")
    if not torch.isfinite(table).all():
        bad.append("finite: the table has non-finite values")
    if shape_ok:
        if not torch.equal(table[:, :d_rgb], rgb.to(table.dtype)):
            bad.append("rgb columns: differ from ent_rgb_emb.pt")
        fill = _load(data_dir, "ent_fill.pt")["rgb"].to(table.dtype)
        miss = ~_load(data_dir, "ent_img_mask.pt").cpu()
        want = torch.cat([fill, torch.zeros(k, dtype=table.dtype)])
        if not torch.equal(table[miss], want.expand(int(miss.sum()), -1)):
            bad.append("missing rows: rows without an image are not [fill rgb, zeros]")
        mu = torch.tensor(ref["mu"], dtype=torch.float64)
        sd = torch.tensor(ref["sd"], dtype=torch.float64)
        z = ((x - mu) / sd)[ok]
        err = (table[:, d_rgb:][ok].double() - z).abs().max().item() if ok.any() else 0.0
        if not err <= Z_ATOL:
            bad.append(f"z columns: max abs deviation {err:.3g} from (x - mu) / sd (atol {Z_ATOL})")
    for key in ("rgb_sha256", "depth_stats_sha256"):
        if ref[key] != expected[key]:
            bad.append(f"{key}: {ref[key]} != expected {expected[key]}")
    for key in ("n_with_stats", "n_train_ref"):
        if info[key] != expected[key] or ref[key] != expected[key]:
            bad.append(f"{key}: built {info[key]}, data {ref[key]}, expected {expected[key]}")
    for key in ("mu", "sd"):
        if not _close(ref[key], expected[key], rtol):
            bad.append(f"{key}: differs from expected beyond rtol {rtol}: {ref[key]} vs {expected[key]}")
    if bad:
        raise ValueError("NativE +Dstat table check failed:\n  " + "\n  ".join(bad))
    return {"sha256": tensor_sha256(table), "shape": [int(table.shape[0]), int(table.shape[1])],
            "depth_stats": info, "reference": ref}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(reference(a.data), indent=2))
    table, _ = build_dstat_table(a.data)
    print(json.dumps({"shape": list(table.shape), "sha256": tensor_sha256(table)}))


if __name__ == "__main__":
    main()
