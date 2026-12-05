"""
E12 summary: the share of text, RGB and depth in the results (RESEARCH_PLAN P6.0 E12;
docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 4.3, 4.4, 6; rules fixed before the runs).
Reads geometry-e3/<dataset>/<cell>/ like e7_summary (half tie rule for every row).

* Spatial-VRD: Shapley values of the three players text (T), RGB (R) and depth (D, the 9 depth numbers) on three
  metrics (main MRR, in-image MRR, relation MRR). The 7 trained coalitions are the cells of COALITIONS; the empty
  coalition is not trained: a model without any feature gives every entity the same representation, so every
  candidate ties and the half tie rule gives rank = 1 + (candidates other than the answer, not filtered) / 2
  (empty_ranks). The Shapley value of a player is computed per query (MRR is a mean of reciprocal ranks, so the
  value is the mean of the per-query values), with a paired bootstrap over the queries of each seed, the share of
  v(TRD) - v(empty), the ratio phi_D / phi_R with a bootstrap over the queries pooled over the seeds (spec 6.1), and
  the T-R interaction (reported only).
* FB15k-237-IMG, MKG-Y (and FB15K-237-ind when its text_only cell exists): the pairs of spec 6.2 / 6.3 with the
  E3 verdicts (e3_summary.pair_stats).

The E3 cells (strict rule) need the half-rule files of scripts/e7_tie_recheck.py, on the scene graph also the
auxiliary ones (ranks_<stem>_test_tiehalf_aux.csv). Relation ranks have no tie rule (a relation never ties with the
true one in a trained model: continuous relation embeddings); the empty coalition ties every relation (spec 4.3).

  python scripts/e12_summary.py --root results/geometry-e3 --data data [--out experiment_results/e12_summary]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # core/
import e3_summary as es  # noqa: E402
import e7_summary as e7  # noqa: E402

VRD = "Spatial-VRD"
PLAYERS = "TRD"
COALITIONS = {"TRD": "depth_stats_only", "TR": "no_depth", "TD": "depth_stats_no_rgb", "RD": "depth_stats_no_text",
              "T": "text_only", "R": "rgb_only", "D": "depth_alone_stats"}
METRICS = ("mrr", "in_image", "relation")
MMKG = ("FB15k-237-IMG", "MKG-Y", "FB15K-237-ind")
IND = "FB15K-237-ind"
MMKG_PAIRS = {"FB15k-237-IMG": [("fixed_no_text", "rgb_only", "depth vector without text (6.2)"),
                                ("no_depth", "text_only", "RGB without depth (6.3)"),
                                ("fixed", "no_depth", "depth (E3, half rule)")]}
DEFAULT_PAIRS = [("no_depth", "text_only", "RGB without depth (6.3)"), ("fixed", "no_depth", "depth (E3, half rule)")]
R_POSITIVE = 0.975          # phi_R > 0 in at least this share of the resamples, else no ratio sentence


def _key(players):
    return "".join(p for p in PLAYERS if p in players)


def shapley(v):
    """v: {coalition ("" = empty, "T", "TR", ...): per-query values}; returns {player: per-query Shapley value}."""
    out = {}
    for i in PLAYERS:
        others = [j for j in PLAYERS if j != i]
        pairs = sum(np.asarray(v[_key(i + j)]) - np.asarray(v[j]) for j in others)
        out[i] = ((np.asarray(v[i]) - np.asarray(v[""])) / 3 + pairs / 6
                  + (np.asarray(v["TRD"]) - np.asarray(v[_key(others)])) / 3)
    return out


def interaction(v, i, j):
    """Shapley interaction index of players i and j (three players)."""
    k = next(p for p in PLAYERS if p not in (i, j))
    d0 = np.asarray(v[_key(i + j)]) - v[i] - v[j] + v[""]
    d1 = np.asarray(v["TRD"]) - v[_key(i + k)] - v[_key(j + k)] + v[k]
    return (d0 + d1) / 2


def empty_ranks(keys, n_entities, all_true, entity_image=None, n_relations=None):
    """Ranks of the empty coalition (every candidate tied, half tie rule) for the (h, r, t) rows of keys: main head /
    tail ranks; with entity_image the in-image ranks, with n_relations the relation rank. Filtered like
    core/models/evaluation.py: the answer and the other true answers are never candidates."""
    head_filter, rel_filter = defaultdict(set), defaultdict(set)
    for (h, r), tails in all_true.items():
        for t in tails:
            head_filter[(r, t)].add(h)
            rel_filter[(h, t)].add(r)
    members = None
    if entity_image is not None:
        entity_image = np.asarray(entity_image)
        members = defaultdict(set)
        for e, im in enumerate(entity_image.tolist()):
            members[im].add(e)
    out = {k: np.zeros(len(keys)) for k in ("rank_head", "rank_tail")}
    if members is not None:
        out.update(rank_head_img=np.zeros(len(keys)), rank_tail_img=np.zeros(len(keys)))
    if n_relations is not None:
        out["rank_rel"] = np.zeros(len(keys))
    for q, (h, r, t) in enumerate(np.asarray(keys).tolist()):
        other_t = all_true.get((h, r), set()) - {t}
        other_h = head_filter.get((r, t), set()) - {h}
        out["rank_tail"][q] = 1 + (n_entities - 1 - len(other_t)) / 2
        out["rank_head"][q] = 1 + (n_entities - 1 - len(other_h)) / 2
        if members is not None:
            m = members[int(entity_image[h])]
            out["rank_tail_img"][q] = 1 + (len(m) - 1 - len(other_t & m)) / 2
            out["rank_head_img"][q] = 1 + (len(m) - 1 - len(other_h & m)) / 2
        if n_relations is not None:
            out["rank_rel"][q] = 1 + (n_relations - 1 - len(rel_filter.get((h, t), set()) - {r})) / 2
    return out


def load_coalition(ds_root, cell):
    """e7_summary.load_half plus the half-rule in-image RR (rr_img) and relation RR (rr_rel) of every seed."""
    import e3_cells
    c = e7.load_half(ds_root, cell)
    if c is None:
        return None
    rec = c["record"]
    for seed, s in c["seeds"].items():
        stem = e3_cells.stem(rec["dataset"], rec["variant"], rec["options_tag"], seed)
        d = os.path.join(ds_root, cell)
        if s["metrics"]["test"].get("tie_rule") == "half":
            path = os.path.join(d, f"ranks_{stem}_test_aux.csv")
        else:
            path = os.path.join(d, f"ranks_{stem}_test_tiehalf_aux.csv")
            if not os.path.exists(path):
                raise ValueError(f"{cell} seed {seed}: strict-rule E3 cell without ranks_{stem}_test_tiehalf_aux.csv; "
                                 "run scripts/e7_tie_recheck.py on this cell first")
        keys, a = e7._read(path, ("rank_head_img", "rank_tail_img", "rank_rel"))
        if not np.array_equal(keys, s["keys"]):
            raise ValueError(f"{cell} seed {seed}: the auxiliary ranks have other triples")
        s["rr_img"] = (1 / a["rank_head_img"] + 1 / a["rank_tail_img"]) / 2
        s["rr_rel"] = 1 / a["rank_rel"]
    return c


def ratio_ci(phi_d, phi_r, n_boot=es.N_BOOT, seed=es.BOOT_SEED, chunk=es.BOOT_CHUNK):
    """phi_D / phi_R with the seed means pooled; bootstrap over the queries (one index draw shared by the seeds,
    which rank the same test triples). r_positive: phi_R > 0 in at least R_POSITIVE of the resamples."""
    seeds = sorted(phi_d)
    d = np.stack([np.asarray(phi_d[s], dtype=np.float64) for s in seeds])
    r = np.stack([np.asarray(phi_r[s], dtype=np.float64) for s in seeds])
    n = d.shape[1]
    rng = np.random.default_rng(seed)
    num, den = [], []
    for i in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - i), n))
        num.append(d[:, idx].mean(axis=2).mean(axis=0))
        den.append(r[:, idx].mean(axis=2).mean(axis=0))
    num, den = np.concatenate(num), np.concatenate(den)
    r_pos = bool(np.mean(den > 0) >= R_POSITIVE)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = num / den
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"ratio": float(d.mean() / r.mean()), "lo": float(lo), "hi": float(hi), "r_positive": r_pos}


def read_ratio(lo, hi, r_positive):
    """Spec 6.1, on one metric."""
    if not r_positive:
        return "RGB share not positive: no ratio sentence, report the Shapley values only"
    if hi < 1:
        return "depth contributes less than RGB"
    if lo > 1:
        return "depth contributes more than RGB"
    return "depth and RGB contribute about the same"


def read_fb_depth(verdict):
    """Spec 6.2: fixed_no_text - rgb_only on FB15k-237-IMG."""
    if verdict == "yes":
        return "on FB15k-237-IMG depth adds something only without text, i.e. when the model must rely on the image"
    if verdict in ("equal", "yes (negative)"):
        return "depth adds nothing even when the model must rely on the image (supports C2)"
    return "reported as is"


def read_mmkg_images(rows):
    """Spec 6.3. rows: {dataset: (verdict of no_depth - text_only, verdict of fixed - no_depth)}, in reading order."""
    yes = [ds for ds, (vr, _) in rows.items() if vr == "yes"]
    keep = [ds for ds in yes if rows[ds][1] == "equal"]
    if keep:
        return {"action": "keep C2", "datasets": keep,
                "text": "C2 unchanged: depth adds nothing to MMKG, even on a dataset where the images help"}
    if yes:
        return {"action": "not covered", "datasets": yes,
                "text": "images help but the depth verdict there is not 'equal': not covered by the rule, report as is"}
    if IND not in rows:
        return {"action": "run FB15K-237-ind text_only", "datasets": [],
                "text": "no MMKG dataset where the images help: run text_only on FB15K-237-ind (1 seed, condition of "
                        "6.3) and read again"}
    return {"action": "narrow C2", "datasets": [],
            "text": "C2 narrowed: on the MMKG datasets tried the model hardly uses the images and depth adds nothing; "
                    "the paper does not test a case where images help MMKG (limitations)"}


def _metric_values(c, seed, metric):
    s = c["seeds"][seed]
    return {"mrr": s["rr"], "in_image": s["rr_img"], "relation": s["rr_rel"]}[metric]


def _empty_values(e, metric):
    if metric == "mrr":
        return (1 / e["rank_head"] + 1 / e["rank_tail"]) / 2
    if metric == "in_image":
        return (1 / e["rank_head_img"] + 1 / e["rank_tail_img"]) / 2
    return 1 / e["rank_rel"]


def vrd_shapley(loaded, empty, n_boot):
    seeds = sorted(loaded["TRD"]["seeds"])
    out = {}
    for metric in METRICS:
        v_empty = _empty_values(empty, metric)
        players = {p: {"seeds": {}} for p in PLAYERS}
        per_seed, phis, inter = {}, {p: {} for p in PLAYERS}, []
        for s in seeds:
            v = {k: _metric_values(c, s, metric) for k, c in loaded.items()}
            v[""] = v_empty
            phi = shapley(v)
            per_seed[s] = {"v_full": float(np.mean(v["TRD"])),
                           "v_full_minus_empty": float(np.mean(v["TRD"] - v_empty))}
            for p in PLAYERS:
                _, lo, hi, _ = es.bootstrap(phi[p], n_boot, es.BOOT_SEED)
                players[p]["seeds"][s] = {"phi": float(phi[p].mean()), "lo": float(lo), "hi": float(hi)}
                phis[p][s] = phi[p]
            inter.append(float(interaction(v, "T", "R").mean()))
        total = float(np.mean([per_seed[s]["v_full_minus_empty"] for s in seeds]))
        for p in PLAYERS:
            xs = [players[p]["seeds"][s]["phi"] for s in seeds]
            players[p].update(mean=float(np.mean(xs)), std=float(np.std(xs, ddof=1)) if len(xs) > 1 else None,
                              share=float(np.mean(xs)) / total if total else float("nan"))
        ratio = ratio_ci(phis["D"], phis["R"], n_boot)
        ratio["reading"] = read_ratio(ratio["lo"], ratio["hi"], ratio["r_positive"])
        out[metric] = {"players": players, "seeds": per_seed, "empty_mrr": float(np.mean(v_empty)),
                       "v_full_minus_empty": total, "ratio_D_R": ratio,
                       "interaction_T_R": {"seeds": dict(zip(seeds, inter)), "mean": float(np.mean(inter))}}
    return out


def summarize_vrd(root, data_root, n_boot):
    from core.data_engineering.fast_dataset import entity_image_ids, get_all_true_triplets, read_count
    ds_root = os.path.join(root, VRD)
    loaded = {k: load_coalition(ds_root, cell) for k, cell in COALITIONS.items()}
    missing = [COALITIONS[k] for k, c in loaded.items() if c is None or not c["seeds"]]
    seed_sets = {tuple(sorted(c["seeds"])) for c in loaded.values() if c is not None and c["seeds"]}
    d = {"cells": {}, "missing": missing, "shapley": None}
    md = [f"## E12 `{VRD}`: Shapley values of text (T), RGB (R), depth (D) (test, half tie rule)", ""]
    if missing or len(seed_sets) != 1:
        why = (f"missing cells {', '.join(missing)}" if missing else
               f"the cells have different seeds {sorted(seed_sets)}")
        md += [f"Shapley values incomplete: {why}.", ""]
        return md, d
    data = os.path.join(data_root, VRD)
    first = loaded["TRD"]["seeds"][min(loaded["TRD"]["seeds"])]["keys"]
    for k, c in loaded.items():
        for s, x in c["seeds"].items():
            if not np.array_equal(x["keys"], first):
                raise ValueError(f"{COALITIONS[k]} seed {s}: other test triples than {COALITIONS['TRD']}")
    empty = empty_ranks(first, read_count(os.path.join(data, "entity2id.txt")), get_all_true_triplets(data),
                        entity_image=entity_image_ids(data).numpy(),
                        n_relations=read_count(os.path.join(data, "relation2id.txt")))
    for k, c in loaded.items():
        d["cells"][COALITIONS[k]] = {"coalition": k, "seeds": sorted(c["seeds"]),
                                     "mrr": [float(c["seeds"][s]["rr"].mean()) for s in sorted(c["seeds"])]}
    d["shapley"] = sh = vrd_shapley(loaded, empty, n_boot)
    names = {"mrr": "main MRR", "in_image": "in-image MRR", "relation": "relation MRR"}
    for metric in METRICS:
        m = sh[metric]
        md += [f"### {names[metric]}: v(TRD) − v(∅) = {m['v_full_minus_empty']:.4f} (v(∅) = {m['empty_mrr']:.4f})",
               "", "| Player | φ (mean ± sd over seeds) | Share | φ per seed [95% CI] |", "|---|---|---|---|"]
        for p in PLAYERS:
            x = m["players"][p]
            per = " / ".join(f"{y['phi']:+.4f} [{y['lo']:+.4f}, {y['hi']:+.4f}]" for _, y in sorted(x["seeds"].items()))
            sd = "" if x["std"] is None else f" ± {x['std']:.4f}"
            md.append(f"| {p} | {x['mean']:+.4f}{sd} | {100 * x['share']:.1f} % | {per} |")
        r = m["ratio_D_R"]
        md += ["", f"φ_D / φ_R = {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]: **{r['reading']}**. "
               f"T-R interaction (reported only): {m['interaction_T_R']['mean']:+.4f}.", ""]
    return md, d


def summarize_mmkg(root, n_boot, datasets=MMKG):
    md, pairs = [], {}
    for ds in datasets:
        ds_root = os.path.join(root, ds)
        if ds == IND and not os.path.isdir(os.path.join(ds_root, "text_only")):
            continue                                   # spec 6.3: only when its condition happened
        cells = {c for a, b, _ in MMKG_PAIRS.get(ds, DEFAULT_PAIRS) for c in (a, b)}
        loaded = {c: e7.load_half(ds_root, c) for c in cells}
        pairs[ds] = {}
        md += [f"## E12 `{ds}` (test, half tie rule)", "", *es.PAIR_HEAD]
        for a, b, label in MMKG_PAIRS.get(ds, DEFAULT_PAIRS):
            ca, cb = loaded[a], loaded[b]
            if not ca or not cb or not ca["seeds"] or sorted(ca["seeds"]) != sorted(cb["seeds"]):
                md.append(f"| `{a}` − `{b}` | {label} | incomplete | | | | |")
                continue
            seeds = sorted(ca["seeds"])
            st = es.pair_stats({s: ca["seeds"][s]["rr"] for s in seeds}, {s: cb["seeds"][s]["rr"] for s in seeds},
                               n_boot)
            pairs[ds][f"{a} - {b}"] = st
            md.append(es._pair_row(label, a, b, st))
        md.append("")
    return md, pairs


def summarize(root, data_root, n_boot=es.N_BOOT, vrd=True, mmkg=MMKG):
    md, data = [], {"readings": {}}
    if vrd:
        m, data[VRD] = summarize_vrd(root, data_root, n_boot)
        md += m
    if mmkg:
        m, pairs = summarize_mmkg(root, n_boot, mmkg)
        md += m
        data["mmkg"] = {"pairs": pairs}
        v = lambda ds, k: (pairs.get(ds, {}).get(k) or {}).get("verdict")  # noqa: E731
        if v("FB15k-237-IMG", "fixed_no_text - rgb_only"):
            data["readings"]["6.2"] = read_fb_depth(v("FB15k-237-IMG", "fixed_no_text - rgb_only"))
        rows = {ds: (v(ds, "no_depth - text_only"), v(ds, "fixed - no_depth")) for ds in pairs}
        rows = {ds: x for ds, x in rows.items() if None not in x}
        if "FB15k-237-IMG" in rows and "MKG-Y" in rows:
            data["readings"]["6.3"] = read_mmkg_images(rows)
    md += ["## Readings (pre-registered rules, spec 6)", ""]
    if vrd and data[VRD]["shapley"]:
        for metric in METRICS:
            md.append(f"- **{VRD}, {metric}**: {data[VRD]['shapley'][metric]['ratio_D_R']['reading']}")
    if "6.2" in data["readings"]:
        md.append(f"- **6.2 FB15k-237-IMG**: {data['readings']['6.2']}")
    if "6.3" in data["readings"]:
        r = data["readings"]["6.3"]
        md.append(f"- **6.3 MMKG** ({r['action']}{': ' + ', '.join(r['datasets']) if r['datasets'] else ''}): "
                  f"{r['text']}")
    md.append("")
    return "\n".join(md) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e3/")
    p.add_argument("--data", default=None, help=f"folder with the dataset folders (needs {VRD}/ for the Shapley part)")
    p.add_argument("--no-vrd", action="store_true")
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if not a.no_vrd and a.data is None:
        p.error("--data is needed for the Spatial-VRD Shapley values (or pass --no-vrd)")
    md, data = summarize(a.root, a.data, a.n_boot, vrd=not a.no_vrd)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if a.out:
        with open(a.out + ".md", "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        with open(a.out + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
