"""
E9: does depth disambiguate relation decisions? (RESEARCH_PLAN P6.0, chain link 4;
docs/superpowers/specs/2026-12-01-e9-disambiguation-design.md, rules fixed before any E9 number was computed.)
Re-evaluates the E3 checkpoints of Spatial-VRD and Spatial-VRD-Trans on relation prediction (h, ?, t); trains nothing.

* Ambiguity without the label: gap = top-1 - top-2 score of the `no_depth` model over the 52 relations, after the
  filter of _rank_relation (the other true relations of the pair are removed). Terciles over the test set:
  ambiguous (smallest gaps) / middle / confident.
* Binning on one seed, measuring on the two others (regression to the mean): for binning seed b, d = mean over the
  other seeds of (RR_rel,A - RR_rel,B); D_b = mean(d | ambiguous) - mean(d | confident), stratified bootstrap
  (e6_summary.diff_bootstrap, first child for the ambiguous part). Three rotations; e3_summary.verdict over them.
* Check (0): the recomputed relation ranks match the E3 aux files (every rank within 1, relation MRR within 1e-4).
  python scripts/e9_disambiguation.py --root <geometry-e3> --data-root data --box-table-dir DIR [--out ...]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import e3_summary as es  # noqa: E402
import e6_summary as e6  # noqa: E402

SEEDS = (42, 43, 44)
PAIRS = [("depth_stats_only", "no_depth", "main: depth"), ("box_grid9", "box", "depth beyond the box")]
CONFUSABLE = [("behind", "in front of"), ("on", "above"), ("under", "below"), ("near", "next to")]
CHECK_MAX_DIFF = 1
CHECK_MRR = 1e-4


# ---------------------------------------------------------------- scores
@torch.no_grad()
def relation_scores(fused, h, t, R, batch=4096):
    """[n, R] scores s(r') = -||f(h) + r' - f(t)||_1."""
    out = []
    for i in range(0, len(h), batch):
        diff = fused[torch.as_tensor(h[i:i + batch])] - fused[torch.as_tensor(t[i:i + batch])]
        out.append(-torch.cdist(diff, -R, p=1))
    return torch.cat(out)


def filter_scores(s, h, t, r, rel_filter):
    """The other true relations of each (h, t) set to -inf (the true relation stays)."""
    m = s.clone()
    for i, (hh, tt, rr) in enumerate(zip(h.tolist(), t.tolist(), r.tolist())):
        other = rel_filter.get((hh, tt), set()) - {rr}
        if other:
            m[i, sorted(other)] = -np.inf
    return m


def true_ranks(m, r):
    """1 + number of finite candidates with a strictly higher score than the true relation."""
    rt = torch.as_tensor(r)
    true = m[torch.arange(len(m)), rt]
    return ((m > true[:, None]) & torch.isfinite(m)).sum(1).numpy() + 1


def top_gap(m):
    top2 = torch.topk(m, 2, dim=1).values
    return (top2[:, 0] - top2[:, 1]).numpy()


def terciles(gap):
    """0 = ambiguous (smallest third of the gaps), 1 = middle, 2 = confident; split by sorted order."""
    order = np.argsort(gap, kind="stable")
    lab = np.empty(len(gap), np.int64)
    n = len(gap)
    lab[order[: n // 3]] = 0
    lab[order[n // 3: 2 * n // 3]] = 1
    lab[order[2 * n // 3:]] = 2
    return lab


def rotations(seeds=SEEDS):
    return [(b, tuple(s for s in seeds if s != b)) for b in seeds]


def cross_seed_delta(rr_a, rr_b, eval_seeds):
    return np.mean([np.asarray(rr_a[s]) - np.asarray(rr_b[s]) for s in eval_seeds], axis=0)


def d_stat(d, lab, n_boot=es.N_BOOT):
    keep = lab != 1
    D, lo, hi = e6.diff_bootstrap(np.asarray(d)[keep], lab[keep] == 0, n_boot)
    return {"D": D, "lo": lo, "hi": hi}


def check_ranks(py, ref, mrr_py, mrr_ref):
    diff = np.abs(np.asarray(py, float) - np.asarray(ref, float))
    ok = bool(diff.max() <= CHECK_MAX_DIFF and abs(mrr_py - mrr_ref) <= CHECK_MRR)
    return ok, float(np.mean(diff == 0)), float(diff.max()), float(abs(mrr_py - mrr_ref))


# ---------------------------------------------------------------- readings (spec 6)
E9_TEXT = {
    "disambiguates": "depth helps most on the relation decisions the model without depth hesitates on: depth "
                     "disambiguates",
    "helps ambiguous, not more": "depth helps the ambiguous decisions, but not more than the confident ones",
    "no disambiguation": "depth does not disambiguate relation decisions",
    "inconsistent": "inconsistent between the two sets; reported per set",
    "negative": "depth makes ambiguous decisions worse on at least one set",
}


def read_e9(v):
    """{VRD dataset: (verdict of D, verdict of the ambiguous-bin delta)} -> (status, text)."""
    miss = es._missing(v, es.VRD_SETS)
    if miss:
        return "incomplete", f"E9 needs {', '.join(miss)}"
    if any(x == "yes (negative)" for d in es.VRD_SETS for x in v[d]):
        st = "negative"
    elif all(v[d][0] == "yes" for d in es.VRD_SETS):
        st = "disambiguates"
    elif all(v[d][1] == "yes" for d in es.VRD_SETS):
        st = "helps ambiguous, not more"
    elif all(v[d][1] == "equal" for d in es.VRD_SETS):
        st = "no disambiguation"
    else:
        st = "inconsistent"
    return st, f"{E9_TEXT[st]} (" + ", ".join(f"{d}: D {v[d][0]}, ambiguous Δ {v[d][1]}" for d in es.VRD_SETS) + ")"


# ---------------------------------------------------------------- loading and the run
def _geo(cell_dir, rec, data_dir, n, mask, train, box_dir):
    from core.data_engineering.fast_dataset import load_depth_stats
    import e3_cells
    spec = rec.get("depth_stats")
    if rec["variant"] == "no_depth" and not spec:
        return None
    if spec in (None, "data") or rec["cell"] == "depth_stats_only":
        return load_depth_stats(os.path.join(data_dir, "ent_depth_stats.pt"), n, mask, train)[0]
    fname, key = spec.rsplit(":", 1)
    path = os.path.join(box_dir, os.path.basename(data_dir), fname)
    if e3_cells.table_digest(path, [key]) != rec["table_sha256"]:
        raise ValueError(f"{rec['dataset']} {rec['cell']}: the rebuilt box table differs from the E3 one")
    return load_depth_stats(f"{path}:{key}", n, mask, train)[0]


def evaluate_cell(cell_dir, data_dir, box_dir, device, feats, test, all_true, rel_filter, keys):
    """{seed: {rank, rr, gap, scores}} for every checkpoint of an E3 cell, checked against the E3 aux files."""
    from e3_mask_eval import load_model
    from core.models.evaluation import fused_entity_table
    from core.data_engineering.fast_dataset import load_triples
    import e3_cells
    rec = e3_cells.read_json(os.path.join(cell_dir, e3_cells.RECORD))
    train = load_triples(data_dir, "train")
    n_rel = int(open(os.path.join(data_dir, "relation2id.txt"), encoding="utf-8").readline())
    geo = _geo(cell_dir, rec, data_dir, len(feats.text), feats.mask.cpu(), train, box_dir)
    out = {}
    for path in sorted(glob.glob(os.path.join(cell_dir, "ckpt_*.pt"))):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        seed = ckpt["args"]["seed"]
        model = load_model(ckpt, n_rel, feats.text.shape[1], device)
        fused = fused_entity_table(model, feats.text, feats.rgb, feats.depth, device, torch.device("cpu"),
                                   all_mask=feats.mask, all_geo=geo).cpu()
        R = model.relation_embeddings.weight.detach().cpu()
        s = relation_scores(fused, keys[:, 0], keys[:, 2], R)
        m = filter_scores(s, keys[:, 0], keys[:, 2], keys[:, 1], rel_filter)
        rank = true_ranks(m, keys[:, 1])
        stem = e3_cells.stem(rec["dataset"], rec["variant"], rec["options_tag"], seed)
        _, aux = e6._sorted_csv(os.path.join(cell_dir, f"ranks_{stem}_test_aux.csv"), ("rank_rel",))
        metrics = e3_cells.read_json(os.path.join(cell_dir, f"metrics_{stem}.json"))
        ok, share, dmax, dmrr = check_ranks(rank, aux["rank_rel"], float(np.mean(1 / rank)),
                                            metrics["test"]["relation"]["mrr"])
        if not ok:
            raise ValueError(f"{rec['dataset']} {rec['cell']} seed {seed}: check (0) failed (equal {share:.4f}, "
                             f"largest difference {dmax}, |Δ MRR| {dmrr:.2e})")
        out[seed] = {"rank": rank, "rr": 1 / rank, "gap": top_gap(m), "scores": s.numpy(),
                     "check": {"share_equal": share, "max_diff": dmax, "abs_delta_mrr": dmrr}}
    return out


def summarize_dataset(ds, root, data_root, box_dir, n_boot=es.N_BOOT, device=None):
    from core.data_engineering.fast_dataset import get_all_true_triplets, load_entity_features, load_triples
    from core.models.evaluation import _relation_filter
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.join(data_root, ds)
    feats = load_entity_features(data_dir, device)
    test = load_triples(data_dir, "test").numpy()
    keys = test[np.lexsort((test[:, 2], test[:, 1], test[:, 0]))]
    all_true = get_all_true_triplets(data_dir)
    rel_filter = _relation_filter(all_true)
    cells = {c: evaluate_cell(os.path.join(root, ds, c), data_dir, box_dir, device, feats, keys, all_true,
                              rel_filter, keys)
             for c in ("no_depth", "depth_stats_only", "box", "box_grid9")}
    names = {i: n for i, (n, _) in e6.read_categories(data_root, ds).items()}
    d = {"check": {c: {s: v["check"] for s, v in cells[c].items()} for c in cells}, "pairs": {}, "confusion": {}}
    md = [f"## E9 `{ds}`", "", "Check (0) against the E3 aux files: every checkpoint passed (largest rank difference "
          f"{max(v['check']['max_diff'] for c in cells for v in cells[c].values()):.0f}).", ""]
    for a, b, label in PAIRS:
        rows, Ds, Dci, As, Aci, terc = [], [], [], [], [], []
        for bseed, ev in rotations():
            lab = terciles(cells["no_depth"][bseed]["gap"])
            dd = cross_seed_delta({s: cells[a][s]["rr"] for s in ev}, {s: cells[b][s]["rr"] for s in ev}, ev)
            st = d_stat(dd, lab, n_boot)
            amb, alo, ahi, _ = es.bootstrap(dd[lab == 0], n_boot)
            Ds.append(st["D"]); Dci.append((st["lo"], st["hi"]))
            As.append(float(amb)); Aci.append((float(alo), float(ahi)))
            t3 = [float(dd[lab == k].mean()) for k in (0, 1, 2)]
            acc = {c: [float(np.mean([(cells[c][s]["rank"][lab == k] == 1).mean() for s in ev])) for k in (0, 1, 2)]
                   for c in (a, b)}
            terc.append(t3)
            rows.append(f"| {bseed} → {ev[0]}, {ev[1]} | {st['D']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}] | "
                        f"{amb:+.4f} [{alo:+.4f}, {ahi:+.4f}] | {t3[0]:+.4f} / {t3[1]:+.4f} / {t3[2]:+.4f} | "
                        f"{acc[a][0]:.3f} / {acc[b][0]:.3f} | {acc[a][2]:.3f} / {acc[b][2]:.3f} |")
        vD, vA = es.verdict(Ds, Dci), es.verdict(As, Aci)
        d["pairs"][f"{a} - {b}"] = {"label": label, "D": Ds, "D_ci": Dci, "verdict_D": vD, "ambiguous": As,
                                    "ambiguous_ci": Aci, "verdict_ambiguous": vA, "terciles": terc}
        md += [f"### `{a}` − `{b}` ({label})", "",
               "| Binning seed → measured on | D = Δ(ambiguous) − Δ(confident) [95% CI] | Δ ambiguous [95% CI] | "
               "Δ relation MRR ambiguous / middle / confident | acc@1 ambiguous `A` / `B` | acc@1 confident `A` / `B` |",
               "|---|---|---|---|---|---|", *rows, "",
               f"Verdict over the three rotations (not independent: they share measuring seeds): D **{vD}** "
               f"(mean {np.mean(Ds):+.4f}), ambiguous Δ **{vA}** (mean {np.mean(As):+.4f}).", ""]
    # confusion (reported only)
    md += ["### Confusable pairs (reported only): share of triples labelled x where y scores above x", "",
           "| x → y | n (x) | `no_depth` | `depth_stats_only` | `no_depth` ambiguous / confident (seed-42 bins) | "
           "`depth_stats_only` ambiguous / confident |", "|---|---|---|---|---|---|"]
    ids = {n: i for i, n in names.items()}
    lab42 = terciles(cells["no_depth"][42]["gap"])
    for x, y in CONFUSABLE:
        if x not in ids or y not in ids:
            continue
        for xx, yy in ((x, y), (y, x)):
            sel = keys[:, 1] == ids[xx]
            if not sel.any():
                continue
            share = {c: [(cells[c][s]["scores"][sel, ids[yy]] > cells[c][s]["scores"][sel, ids[xx]]) for s in SEEDS]
                     for c in ("no_depth", "depth_stats_only")}
            row = {c: float(np.mean([v.mean() for v in share[c]])) for c in share}
            by = {c: [float(np.mean([v[lab42[sel] == k].mean() if (lab42[sel] == k).any() else np.nan
                                     for v in share[c]])) for k in (0, 2)] for c in share}
            d["confusion"][f"{xx} -> {yy}"] = {"n": int(sel.sum()), "share": row, "by_bin": by}
            md.append(f"| {xx} → {yy} | {int(sel.sum())} | {row['no_depth']:.3f} | {row['depth_stats_only']:.3f} | "
                      f"{by['no_depth'][0]:.3f} / {by['no_depth'][1]:.3f} | {by['depth_stats_only'][0]:.3f} / "
                      f"{by['depth_stats_only'][1]:.3f} |")
    md.append("")
    return md, d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e3/ with the checkpoints")
    p.add_argument("--data-root", required=True)
    p.add_argument("--box-table-dir", required=True, help="<dir>/<dataset>/box_geometry.pt built by box_geometry.py")
    p.add_argument("--datasets", nargs="+", default=list(es.VRD_SETS))
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    md, data = [], {}
    for ds in a.datasets:
        m, d = summarize_dataset(ds, a.root, a.data_root, a.box_table_dir, a.n_boot)
        md += m
        data[ds] = d
    v = {ds: (data[ds]["pairs"]["depth_stats_only - no_depth"]["verdict_D"],
              data[ds]["pairs"]["depth_stats_only - no_depth"]["verdict_ambiguous"]) for ds in data}
    st, text = read_e9(v)
    box = {ds: (data[ds]["pairs"]["box_grid9 - box"]["verdict_D"],
                data[ds]["pairs"]["box_grid9 - box"]["verdict_ambiguous"]) for ds in data}
    bst, btext = read_e9(box)
    data["reading"] = {"main": [st, text], "box": [bst, btext]}
    md += ["## Readings (pre-registered rules, spec 6)", "", f"- **Main pair: {st}**: {text}",
           f"- **With the box given (`box_grid9` − `box`, does not change the main reading): {bst}**: {btext}",
           "- The models were trained and selected on entity ranking, not on relation prediction.", ""]
    text_md = "\n".join(md) + "\n"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text_md)
    if a.out:
        with open(a.out + ".md", "w", encoding="utf-8", newline="\n") as f:
            f.write(text_md)
        with open(a.out + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
