"""
E3 cells (RESEARCH_PLAN P6.0 E3; docs/superpowers/specs/2026-11-27-e3-official-runs-design.md 5.1, 5.3-5.5): the
official test runs, everything the notebook cell "E3" needs that has no user interface.

* CELLS / SEEDS: the cells of every dataset and their seeds (section 4.8: 3 seeds, MKG-Y and Spatial-VG 1 seed).
* resolve(): the configuration of one cell = the tune run chosen by scripts/tune_summary.py `choose` in the cell's
  source folder (P2.10 tune, E2 box arms, E2b boxnorm), with the valid MRR / best epoch the seed-42 official run must
  repeat (train.py --expect-valid). A cell whose choice is not final is refused.
* cell_record() / check_cell_record(): e3_cell.json, written once per cell; every later seed must find the same
  configuration and the same table.
* table_digest(): sha256 of the tensors of a table (not of the file: box_geometry.pt also stores a `source` that
  depends on the machine).
* train_args(), stem(), seed_state(): the train.py command of one seed, its file stem, and whether it is done.

The Feature-TransE baseline (docs/superpowers/specs/2026-11-28-baseline-dstat-design.md 5.3) goes through the same
functions with model="feature_transe" (FT_CELLS, folders feature-transe-tune / feature-transe-e3, stems from
train.run_stem, `--model feature_transe` in the train.py arguments). The default model="geometry" leaves every
GeometryMMKG name, folder, command and e3_cell.json key exactly as before; only a Feature-TransE record carries
"model".
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_summary as ts  # noqa: E402
from model_runs import predicted_options_tag  # noqa: E402,F401  (re-export; moved to model_runs)

MMKG_CELLS = ("no_depth", "fixed")
VRD_CELLS = ("no_depth", "depth_stats_only", "depth_map_only", "fixed", "box", "box_grid9", "boxnorm")
# E7 modality ablation (docs/superpowers/specs/2026-11-29-e7-modality-ablation-design.md 5.1): one modality removed
# from the main model, plus a text-only floor; FB15k-237-IMG and Spatial-VRD only, tuned like P2.10 (geometry-tune)
E7_CELLS = {
    "FB15k-237-IMG": ("fixed_no_rgb", "fixed_no_text", "text_only"),
    "Spatial-VRD": ("depth_stats_no_rgb", "depth_stats_no_text", "text_only"),
}
# E12 modality share (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 4.1): the coalitions E7 lacks for
# the Shapley values on Spatial-VRD, RGB alone on FB15k-237-IMG (no Shapley there), and the text-only floor on MKG-Y;
# tuned like E7 (geometry-tune). FB15K-237-ind text_only only if the condition of spec 6.3 happens (not listed).
E12_CELLS = {
    "Spatial-VRD": ("rgb_only", "depth_alone_stats"),
    "FB15k-237-IMG": ("rgb_only",),
    "MKG-Y": ("text_only",),
}
# E11 depth model (docs/superpowers/specs/2026-12-01-e11-depth-estimator-design.md 5.2): the same cells with Depth
# Anything V2 instead of ZipDepth; tuned in geometry-e11/<dataset>/<cell>/, tables in geometry-e11/<dataset>/
E11_CELLS = {
    "FB15k-237-IMG": ("fixed_dav2",),
    "Spatial-VRD": ("dav2_stats", "dav2_box_grid9"),
    "Spatial-VRD-Trans": ("dav2_stats", "dav2_box_grid9"),
}
E11_VARIANT = {"fixed_dav2": "fixed", "dav2_stats": "depth_stats_only", "dav2_box_grid9": "depth_stats_only"}
E11_TABLES = {"stats": "ent_depth_stats_dav2.pt", "emb": "ent_depth_emb_dav2.pt"}
# E13 7.4 (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.3; the probe gate 7.3 passed with n* = 25 on
# 06/12/2026): depth_stats_only fed the 25-number ZipDepth grid instead of 9 numbers; tuned in
# geometry-e13/<dataset>/<cell>/. One table for both VRD sets (same entities and image mask): (repo path, key).
E13_CELLS = {
    "Spatial-VRD": ("grid25_stats",),
    "Spatial-VRD-Trans": ("grid25_stats",),
}
E13_VARIANT = {"grid25_stats": "depth_stats_only"}
E13_TABLE = {"grid25_stats": ("geometry-e13/Spatial-VRD/depth_stats_grids.pt", "grid25")}
# E14 H3 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 6.3): depth_stats_only fed the grid9 of each
# box's own depth map (the box cropped and run through ZipDepth as an image of its own, scripts/e14_depth_tables.py
# crop), tuned in geometry-e14/<dataset>/<cell>/. One plain [n_ent, 9] table for both VRD sets (key None).
E14_CELLS = {
    "Spatial-VRD": ("crop_stats",),
    "Spatial-VRD-Trans": ("crop_stats",),
}
E14_VARIANT = {"crop_stats": "depth_stats_only"}
E14_TABLE = {"crop_stats": ("geometry-e14/Spatial-VRD/ent_depth_stats_crop.pt", None)}
# E15 H4 (same spec 7.3): the variant depth_stats_mlp (depth_stats_only + a relation-specific non-linear depth term,
# core/models/depth_pair.py) with the dataset's own depth table, tuned in geometry-e15/<dataset>/<cell>/. The control
# box_mlp (spec 14.3): the same variant fed the E2 box table (box_geometry.pt key E15_BOX_KEY) instead of grid9.
E15_CELLS = {
    "Spatial-VRD": ("depth_stats_mlp", "box_mlp"),
    "Spatial-VRD-Trans": ("depth_stats_mlp", "box_mlp"),
}
E15_VARIANT = {"depth_stats_mlp": "depth_stats_mlp", "box_mlp": "depth_stats_mlp"}
E15_BOX_KEY = {"box_mlp": "box"}
# E16 (docs/superpowers/specs/2026-12-23-e16-c2-pair-scorer-design.md, approved 23/12/2026): C2 with the pair
# scorer. depth_stats_mlp fed one of three 17-number tables (scripts/e16_tables.py, on HF geometry-e16/<dataset>/):
# the E14 whole-image depth numbers, the PCA-17 of the depth vector, or random numbers (the control); tuned in
# geometry-e16/<dataset>/<cell>/ on the reduced grid E16_GRID (the edge rule of tune_summary unchanged).
E16_CELLS = {
    "FB15k-237-IMG": ("dstat_mlp", "dpca_mlp", "rand_mlp"),
    "MKG-Y": ("dstat_mlp", "dpca_mlp", "rand_mlp"),
}
E16_VARIANT = {"dstat_mlp": "depth_stats_mlp", "dpca_mlp": "depth_stats_mlp", "rand_mlp": "depth_stats_mlp"}
E16_TABLE = {"dstat_mlp": "ent_img_dstat.pt", "dpca_mlp": "dpca17.pt", "rand_mlp": "rand17.pt"}
E16_GRID = {"lr": [3e-4, 1e-3], "dropout": [0.0, 0.1]}
CELLS = {
    "FB15k-237-IMG": (MMKG_CELLS + E7_CELLS["FB15k-237-IMG"] + E11_CELLS["FB15k-237-IMG"] + E12_CELLS["FB15k-237-IMG"]
                      + E16_CELLS["FB15k-237-IMG"]),
    "FB15K-237-ind": MMKG_CELLS,
    "MKG-Y": MMKG_CELLS + E12_CELLS["MKG-Y"] + E16_CELLS["MKG-Y"],
    "Spatial-VRD": (VRD_CELLS + E7_CELLS["Spatial-VRD"] + E11_CELLS["Spatial-VRD"] + E12_CELLS["Spatial-VRD"]
                    + E13_CELLS["Spatial-VRD"] + E14_CELLS["Spatial-VRD"] + E15_CELLS["Spatial-VRD"]),
    "Spatial-VRD-Trans": (VRD_CELLS + E11_CELLS["Spatial-VRD-Trans"] + E13_CELLS["Spatial-VRD-Trans"]
                          + E14_CELLS["Spatial-VRD-Trans"] + E15_CELLS["Spatial-VRD-Trans"]),
    "Spatial-VG": ("no_depth", "fixed", "depth_stats_only"),
}
FT_MMKG_CELLS = ("no_depth", "depth")
FT_CELLS = {
    "FB15k-237-IMG": FT_MMKG_CELLS,
    "FB15K-237-ind": FT_MMKG_CELLS,
    "MKG-Y": FT_MMKG_CELLS,
    "Spatial-VRD": ("no_depth", "depth", "depth_stats_only"),
    "Spatial-VRD-Trans": ("no_depth", "depth", "depth_stats_only"),
    "Spatial-VG": ("no_depth", "depth", "depth_stats_only"),
}
SEEDS = {ds: (42,) if ds in ("MKG-Y", "Spatial-VG") else (42, 43, 44) for ds in CELLS}
BOX_CELLS = ("box", "box_grid9")
BOXNORM_CELL = "boxnorm"
TABLE_VARIANT = "depth_stats_only"   # the model of the box and boxnorm cells (E2, E2b)
RECORD = "e3_cell.json"


def ablation_cells(dataset):
    """The modality-ablation cells (E7, then E12) of a dataset, tuned in geometry-tune/<dataset>."""
    return tuple(E7_CELLS.get(dataset, ())) + tuple(c for c in E12_CELLS.get(dataset, ())
                                                    if c not in E7_CELLS.get(dataset, ()))


def ablation_names():
    """Every modality-ablation variant name (E7, E12), whatever the dataset."""
    return {c for d in (E7_CELLS, E12_CELLS) for cs in d.values() for c in cs}


def cells(model="geometry"):
    """The cells of every dataset for a model."""
    return FT_CELLS if model == "feature_transe" else CELLS


def e3_root(model="geometry"):
    """Folder of the official runs under results/ (geometry-e3, feature-transe-e3)."""
    import model_runs
    return model_runs.results_dir(model, "e3")


def cell_variant(cell):
    if cell in E11_VARIANT:
        return E11_VARIANT[cell]
    if cell in E13_VARIANT:
        return E13_VARIANT[cell]
    if cell in E14_VARIANT:
        return E14_VARIANT[cell]
    if cell in E15_VARIANT:
        return E15_VARIANT[cell]
    if cell in E16_VARIANT:
        return E16_VARIANT[cell]
    return TABLE_VARIANT if cell in BOX_CELLS or cell == BOXNORM_CELL else cell


def is_e11(cell):
    return cell in E11_VARIANT


def is_e13(cell):
    return cell in E13_VARIANT


def is_e14(cell):
    return cell in E14_VARIANT


def is_e15(cell):
    return cell in E15_VARIANT


def is_e16(cell):
    return cell in E16_VARIANT


def e16_table_path(dataset, cell):
    """Repo path of the E16 table of a cell on the results repo."""
    return f"geometry-e16/{dataset}/{E16_TABLE[cell]}"


def source_dir(dataset, cell, model="geometry"):
    """Repo-relative folder that tune_summary.load_runs reads for this cell (<root>/<variant>/<config>/metrics)."""
    if model == "feature_transe":
        import model_runs
        return f"{model_runs.results_dir(model, 'tune')}/{dataset}"
    if cell in BOX_CELLS:
        return f"geometry-e2/{dataset}/{cell}"
    if cell == BOXNORM_CELL:
        return f"geometry-e2b/{dataset}/{BOXNORM_CELL}"
    if is_e11(cell):
        return f"geometry-e11/{dataset}/{cell}"
    if is_e13(cell):
        return f"geometry-e13/{dataset}/{cell}"
    if is_e14(cell):
        return f"geometry-e14/{dataset}/{cell}"
    if is_e15(cell):
        return f"geometry-e15/{dataset}/{cell}"
    if is_e16(cell):
        return f"geometry-e16/{dataset}/{cell}"
    return f"geometry-tune/{dataset}"


def resolve(results_dir, dataset, cell, model="geometry"):
    """Configuration of one cell from a local copy of the results repo (results_dir/<source_dir>/...)."""
    variant = cell_variant(cell)
    src = source_dir(dataset, cell, model)
    root = os.path.join(results_dir, *src.split("/"))
    runs = ts.load_runs(root) if os.path.isdir(root) else []
    c = ts.choose(runs).get(variant)
    if c is None:
        raise ValueError(f"{dataset} {cell}: no tune run of {variant} in {src}")
    if c["mixed_options_tags"]:
        raise ValueError(f"{dataset} {cell}: the tune runs of {variant} in {src} mix options tags "
                         f"{c['mixed_options_tags']}; the choice is ambiguous")
    if not c["final"]:
        raise ValueError(f"{dataset} {cell}: the tune choice is not final ({c['action']}; edge points "
                         f"{c['edge_points']})")
    resolved = {
        "dataset": dataset, "cell": cell, "variant": variant, "lr": c["config"]["lr"],
        "dropout": c["config"]["dropout"], "epochs": c["epochs"], "source_dir": src,
        "source_file": c["file"].replace(os.sep, "/"), "tune_code_commit": c["code_commit"],
        "options_tag": c["options_tag"], "n_configs": c["n_configs"],
        "expected": {"valid_mrr": c["valid_mrr"], "best_epoch": c["best_epoch"]},
        "lower_bound": bool(c["late_best_epoch"]),
    }
    if model == "feature_transe":
        resolved["model"] = model
    return resolved


def table_digest(path, keys):
    """sha256 over the float32 bytes of blob[k] for k in keys, in that order (other entries ignored)."""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    h = hashlib.sha256()
    for k in keys:
        h.update(k.encode())
        h.update(np.ascontiguousarray(blob[k].to(torch.float32).numpy()).tobytes())
    return h.hexdigest()


def cell_record(resolved, depth_stats, table_sha256, e3_code_commit, depth_emb=None):
    """e3_cell.json content; depth_stats is reduced to '<file name>[:<key>]' and depth_emb to its file name (no
    machine path). depth_emb (E11) is recorded only when given, so earlier records keep their keys."""
    if depth_stats:
        path, sep, key = depth_stats.rpartition(":") if ":" in os.path.basename(depth_stats) else (depth_stats, "", "")
        depth_stats = os.path.basename(path) + (f":{key}" if sep else "")
    rec = {**resolved, "depth_stats": depth_stats or None, "table_sha256": table_sha256,
           "e3_code_commit": e3_code_commit}
    if depth_emb:
        rec["depth_emb"] = os.path.basename(depth_emb)
    return rec


def check_cell_record(existing, new):
    """ValueError when two records of one cell differ in anything but the E3 code commit."""
    keys = (set(existing) | set(new)) - {"e3_code_commit"}
    diff = sorted(k for k in keys if existing.get(k) != new.get(k))
    if diff:
        raise ValueError(f"{RECORD} differs from the one on record in: "
                         + ", ".join(f"{k} ({existing.get(k)!r} -> {new.get(k)!r})" for k in diff))


def stem(dataset, variant, options_tag, seed, model="geometry"):
    import train
    return train.run_stem(model, dataset, variant, options_tag, seed)


def train_args(resolved, data_dir, seed, out, depth_stats_spec=None, depth_emb=None):
    """train.py arguments of one official seed; seed 42 carries the --expect-valid gate (exact float repr).
    depth_emb (E11): the depth vector table of another depth model."""
    a = ["--data", data_dir, "--variant", resolved["variant"], "--seed", str(seed), "--lr", repr(resolved["lr"]),
         "--dropout", repr(resolved["dropout"]), "--epochs", str(resolved["epochs"]), "--out", out]
    if resolved.get("model") == "feature_transe":
        a += ["--model", "feature_transe"]
    if depth_stats_spec:
        a += ["--depth-stats", depth_stats_spec]
    if depth_emb:
        a += ["--depth-emb", depth_emb]
    if seed == 42:
        e = resolved["expected"]
        a += ["--expect-valid", f"{e['valid_mrr']!r}:{e['best_epoch']}"]
    return a


def seed_state(metrics):
    """'todo' (no metrics), 'done' (test evaluated) or 'mismatch' (the seed-42 gate stopped it)."""
    if metrics is None:
        return "todo"
    if "test" in metrics:
        return "done"
    if (metrics.get("expect_valid") or {}).get("ok") is False:
        return "mismatch"
    raise ValueError("metrics without test and without a failed expect_valid: not an official E3 run")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
