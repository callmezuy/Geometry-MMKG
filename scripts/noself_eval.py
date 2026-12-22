"""
E15 follow-up (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 14.4): re-evaluate one E3 checkpoint on test
without the query entity itself among the candidates. Trains nothing.

1. The model is rebuilt from the checkpoint (variant, model_kwargs, options) with the cell's depth table.
2. Test is evaluated as in E3; its MRR must repeat the E3 test MRR within TOL, else the run stops (Mismatch, exit 3)
   and writes nothing.
3. Test is evaluated again with core.models.evaluation.add_self_filter (the known entity of every query filtered),
   and the rank files (all entities, in-image, relation) and a metrics file are written:
     <out>/ranks_<stem>_test_noself.csv, <out>/ranks_<stem>_test_noself_aux.csv, <out>/metrics_noself_<stem>.json
   (<stem> = the stem of the E3 metrics file).

  python scripts/noself_eval.py --data data/Spatial-VRD --ckpt <E3 cell>/ckpt_<stem>.pt \
      --e3-metrics <E3 cell>/metrics_<stem>.json [--depth-stats data | PATH[:KEY]] --out <folder>
"""
import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
import core.models.evaluation as ev  # noqa: E402

TOL = 1e-4
CELLS = ("no_depth", "depth_stats_only", "box", "box_grid9", "depth_stats_mlp", "box_mlp")
ROOT = "geometry-e15-noself"
MISMATCH_EXIT = 3


class Mismatch(ValueError):
    """The normal test evaluation does not repeat the E3 test MRR."""


def out_dir(dataset, cell):
    """Repo-relative folder of one cell's re-evaluation."""
    return f"{ROOT}/{dataset}/{cell}"


def load_model(ckpt_path, n_rel, embed_dim, device):
    """GeometryMMKGModel of an E3 checkpoint (train.py format), in eval mode."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = T.GeometryMMKGModel(n_rel, embed_dim=embed_dim, dropout=ck["args"]["dropout"], **ck["model_kwargs"],
                                **ck["options"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def run(model, feats, triples, all_true, device, entity_image, batch_size, expected_mrr, tol=TOL):
    """{"normal": metrics, "noself": metrics with ranks}; Mismatch when |normal MRR - expected_mrr| > tol."""
    def evaluate(filt, desc, ranks):
        return ev.evaluate_link_prediction(
            model, feats.text, feats.rgb, feats.depth, T.TripleBatches(triples, batch_size), filt, device,
            return_ranks=ranks, desc=desc, all_mask=feats.mask,
            all_geo=feats.geo if model.uses_depth_stats else None, entity_image=entity_image)

    normal = evaluate(all_true, "test (as E3)", False)
    if abs(normal["mrr"] - expected_mrr) > tol:
        raise Mismatch(f"test MRR {normal['mrr']:.6f} does not repeat the E3 test MRR {expected_mrr:.6f} "
                       f"(tolerance {tol:g})")
    return {"normal": normal, "noself": evaluate(ev.add_self_filter(all_true, triples), "test (no self)", True)}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--e3-metrics", required=True, help="the E3 metrics_<stem>.json of the same seed")
    p.add_argument("--depth-stats", default="data", help="data (the dataset table) or PATH[:KEY]; ignored by "
                                                         "models without depth statistics")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.abspath(args.data)
    e3m = json.load(open(args.e3_metrics, encoding="utf-8"))
    stem = os.path.basename(args.e3_metrics)[len("metrics_"):-len(".json")]
    n_ent = T.read_count(os.path.join(data_dir, "entity2id.txt"))
    n_rel = T.read_count(os.path.join(data_dir, "relation2id.txt"))
    feats = T.load_entity_features(data_dir, device, keep_on_gpu=None)
    model = load_model(args.ckpt, n_rel, feats.text.shape[1], device)
    train = T.load_triples(data_dir, "train")
    test = T.load_triples(data_dir, "test")
    spec = None
    if model.uses_depth_stats:
        spec = os.path.join(data_dir, "ent_depth_stats.pt") if args.depth_stats == "data" else args.depth_stats
        feats.geo, _ = T.load_depth_stats(spec, n_ent, feats.mask, train)
        feats.geo = feats.geo.to(feats.store)
    batch = T.parse_args(["--data", args.data, "--variant", "no_depth"]).eval_batch_size
    try:
        res = run(model, feats, test, T.get_all_true_triplets(data_dir), device, T.aux_entity_image(data_dir, model),
                  batch, e3m["test"]["mrr"])
    except Mismatch as e:
        print(f"MISMATCH: {e}; nothing written.", flush=True)
        raise SystemExit(MISMATCH_EXIT)
    os.makedirs(args.out, exist_ok=True)
    ev.save_ranks(res["noself"]["ranks"], os.path.join(args.out, f"ranks_{stem}_test_noself.csv"))
    ev.save_aux_ranks(res["noself"]["ranks"], os.path.join(args.out, f"ranks_{stem}_test_noself_aux.csv"))
    out = {"seed": e3m.get("seed"), "stem": stem, "ckpt": os.path.basename(args.ckpt),
           "ckpt_sha256": _sha256(args.ckpt), "depth_stats": None if spec is None else os.path.basename(spec),
           "code_commit": T.code_commit(), "e3_test_mrr": e3m["test"]["mrr"],
           "e3_known_beats_truth": (e3m["test"].get("in_image") or {}).get("known_beats_truth"),
           "normal": T.strip_ranks(res["normal"]), "noself": T.strip_ranks(res["noself"])}
    with open(os.path.join(args.out, f"metrics_noself_{stem}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"{stem}: test MRR {res['normal']['mrr']:.4f} (E3 {e3m['test']['mrr']:.4f}) -> without self "
          f"{res['noself']['mrr']:.4f}; in-image {res['noself']['in_image']['mrr']:.4f}; relation "
          f"{res['noself']['relation']['mrr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
