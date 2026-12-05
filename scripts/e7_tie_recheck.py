"""
E7 5.4: re-evaluate E3 checkpoints on test with the half tie rule (core/models/evaluation.py, E7,
docs/superpowers/specs/2026-11-29-e7-modality-ablation-design.md 5.3 / 5.4). The E3 numbers were computed with the
strict OpenKE rule; this checks they do not move (|delta MRR| <= 0.0005 per checkpoint keeps them) and writes the
half-rule ranks the E7 table uses for every row.

  python scripts/e7_tie_recheck.py --cell-dir results/geometry-e3/Spatial-VRD/no_depth --data data/Spatial-VRD

For every ckpt_<stem>.pt in --cell-dir: ranks_<stem>_test_tiehalf.csv and metrics_<stem>_tiehalf.json (MRR before /
after, the number of entities that share their model inputs with another entity, the share of tied queries). On a
scene graph with image ids (Spatial-VRD, Spatial-VRD-Trans) also ranks_<stem>_test_tiehalf_aux.csv, the half-rule
in-image and relation ranks the E12 Shapley values need (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md
4.3).
"""
import argparse
import glob
import json
import os
import sys

import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "scripts"))

from core.data_engineering.fast_dataset import (  # noqa: E402
    TripleBatches, entity_image_ids, get_all_true_triplets, load_depth_stats, load_entity_features, load_triples,
    read_count)
from core.models.evaluation import (  # noqa: E402
    evaluate_link_prediction, format_metrics, save_aux_ranks, save_ranks, save_tie_counts, tie_groups)
from e3_mask_eval import load_model  # noqa: E402

TOLERANCE = 0.0005


def geo_for(ckpt, data_dir, n, mask, train):
    """Depth statistics of a checkpoint that uses them: only the dataset table ('auto' / 'data') is supported."""
    if not ckpt["options"].get("depth_stats_dim"):
        return None
    spec = ckpt["args"].get("depth_stats", "auto")
    if spec not in ("auto", "data"):
        raise SystemExit(f"depth statistics spec {spec!r}: only the dataset table is supported here")
    return load_depth_stats(os.path.join(data_dir, "ent_depth_stats.pt"), n, mask, train)[0]


def recheck(cell_dir, data_dir, eval_batch_size=512, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = sorted(glob.glob(os.path.join(cell_dir, "ckpt_*.pt")))
    if not ckpts:
        raise SystemExit(f"no ckpt_*.pt in {cell_dir}")
    feats = load_entity_features(data_dir, device)
    n_rel = read_count(os.path.join(data_dir, "relation2id.txt"))
    train, test = load_triples(data_dir, "train"), load_triples(data_dir, "test")
    all_true = get_all_true_triplets(data_dir)
    entity_image = entity_image_ids(data_dir)
    out = []
    for path in ckpts:
        stem = os.path.basename(path)[len("ckpt_"):-len(".pt")]
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = load_model(ckpt, n_rel, feats.text.shape[1], device)
        geo = geo_for(ckpt, data_dir, len(feats.text), feats.mask.cpu(), train)
        m = evaluate_link_prediction(model, feats.text, feats.rgb, feats.depth, TripleBatches(test, eval_batch_size),
                                     all_true, device, return_ranks=True, desc="test (half tie rule)",
                                     all_mask=feats.mask, all_geo=None if geo is None else geo.to(device),
                                     entity_image=entity_image)
        groups = tie_groups(model, None, feats.text, feats.rgb, feats.depth, feats.mask,
                            None if geo is None else geo)
        sizes = torch.bincount(groups)
        shared = int(sizes[sizes > 1].sum())
        with open(os.path.join(cell_dir, f"metrics_{stem}.json"), encoding="utf-8") as f:
            old = json.load(f)["test"]["mrr"]
        rec = {"stem": stem, "mrr_strict": old, "mrr_half": m["mrr"], "abs_delta": abs(m["mrr"] - old),
               "ok": abs(m["mrr"] - old) <= TOLERANCE, "entities_sharing_inputs": shared,
               "tie_share": m["tie_share"], "test": {k: v for k, v in m.items() if k != "ranks"}}
        if not rec["ok"]:
            print(f"WARNING {stem}: |delta MRR| above {TOLERANCE}: E3 verdicts must be re-read (spec 5.4)")
        save_ranks(m["ranks"], os.path.join(cell_dir, f"ranks_{stem}_test_tiehalf.csv"))
        save_tie_counts(m["ranks"], os.path.join(cell_dir, f"ranks_{stem}_test_tiehalf_ties.csv"))
        if entity_image is not None:
            save_aux_ranks(m["ranks"], os.path.join(cell_dir, f"ranks_{stem}_test_tiehalf_aux.csv"))
        with open(os.path.join(cell_dir, f"metrics_{stem}_tiehalf.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        print(f"{stem}: strict {old:.6f} -> half {m['mrr']:.6f} (|delta| {rec['abs_delta']:.2e}, "
              f"{'ok' if rec['ok'] else 'ABOVE 0.0005'}); {shared} entities share their inputs; tied queries "
              f"{m['tie_share']:.4f} | {format_metrics(m)}", flush=True)
        out.append(rec)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell-dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--eval-batch-size", type=int, default=512)
    a = p.parse_args(argv)
    recheck(a.cell_dir, a.data, a.eval_batch_size)


if __name__ == "__main__":
    main()
