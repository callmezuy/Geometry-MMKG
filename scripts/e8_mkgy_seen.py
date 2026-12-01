"""
E8a: the same ID model on the same MKG-Y test set, queries with only seen entities against queries with a new entity
(RESEARCH_PLAN P6.0, C1; docs/superpowers/specs/2026-12-01-e8-id-models-design.md 5.1 and 6.1, rules fixed before any
E8 number was computed).

* "New" = not in a train triple of MKG-Y v0. Every test triple gives two queries: tail (known h, answer t) and head
  (known t, answer h). A query falls in one of four cells: known seen / new x answer seen / new.
* Main test, per ID-model run: d = RR_ID - RR_feature per query (feature model = GeometryMMKG `fixed`, no ID table);
  D = mean(d | seen/seen) - mean(d | the other three cells), 95% CI by the stratified bootstrap of E6
  (e6_summary.diff_bootstrap, first child for seen/seen). Verdict as E3 for one seed: "yes" when D > 0.003 and the CI
  excludes 0.
* Reported only: MRR per cell and model, the random-ranking MRR of each cell, D per new cell, D against GeometryMMKG
  `no_depth`, and extra runs (SNAG with the authors' features).
  python scripts/e8_mkgy_seen.py --data data/MKG-Y --id-run "MoMoK=PATH" ... --feature-run "GeometryMMKG fixed=PATH"
      [--extra-feature "GeometryMMKG no_depth=PATH"] [--extra-id "SNAG=PATH"] [--out experiment_results/e8a_mkgy]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import e3_summary as es  # noqa: E402
import e6_summary as e6  # noqa: E402

CELLS = ("seen/seen", "seen/new", "new/seen", "new/new")      # known / answer


def read_sorted(path):
    """(keys sorted by (h, r, t), rank_head, rank_tail) as float ranks (x.5 allowed)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = np.array([(int(r["h_id"]), int(r["r_id"]), int(r["t_id"])) for r in rows], dtype=np.int64)
    rh = np.array([float(r["rank_head"]) for r in rows])
    rt = np.array([float(r["rank_tail"]) for r in rows])
    o = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    return keys[o], rh[o], rt[o]


def check_same(runs):
    for k, _, _ in runs[1:]:
        if not np.array_equal(k, runs[0][0]):
            raise ValueError("the rank files were evaluated on other test triples")


def query_cells(keys, seen):
    """(known seen, answer seen) per query; queries = [tail queries..., head queries...]."""
    h, t = keys[:, 0], keys[:, 2]
    return np.concatenate([seen[h], seen[t]]), np.concatenate([seen[t], seen[h]])


def query_rr(rh, rt):
    return np.concatenate([1 / rt, 1 / rh])


def cell_names(known_seen, answer_seen):
    k = np.where(known_seen, "seen", "new")
    a = np.where(answer_seen, "seen", "new")
    return np.char.add(np.char.add(k, "/"), a)


def filtered_candidates(keys, true, n_ent):
    """Candidates per query after the filter (the answer and every entity that is not another true answer)."""
    heads = {}
    for (h, r), ts in true.items():
        for t in ts:
            heads.setdefault((r, t), set()).add(h)
    tail = [n_ent - (len(true.get((h, r), ())) - 1) for h, r, t in keys.tolist()]
    head = [n_ent - (len(heads.get((r, t), ())) - 1) for h, r, t in keys.tolist()]
    return np.array(tail + head)


def random_rr(n):
    """E[1 / rank] when the answer stands at a uniformly random place among n candidates: H(n) / n."""
    n = np.asarray(n, dtype=np.int64)
    harmonic = np.cumsum(1.0 / np.arange(1, int(n.max()) + 1))
    return harmonic[n - 1] / n


def d_stat(rr_id, rr_feat, sel_seen, n_boot=es.N_BOOT):
    D, lo, hi = e6.diff_bootstrap(np.asarray(rr_id) - np.asarray(rr_feat), sel_seen, n_boot)
    return {"D": D, "lo": lo, "hi": hi, "verdict": es.verdict([D], [(lo, hi)]),
            "n_seen": int(np.sum(sel_seen)), "n_new": int(np.sum(~np.asarray(sel_seen)))}


def read_e8a(verdicts):
    """{ID run: verdict of D} -> (status, text), spec 6.1."""
    if verdicts and all(v == "yes" for v in verdicts.values()):
        return "visual example", ("same ID model, same test set: the queries with a new entity drop much more than for "
                                  "the model without an ID table (" + ", ".join(f"{k} {v}" for k, v in verdicts.items())
                                  + ")")
    return "report as is", "not used as the visual example: " + ", ".join(f"{k} {v}" for k, v in verdicts.items())


def _labelled(items):
    out = []
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"expected LABEL=PATH, got {s!r}")
        label, path = s.split("=", 1)
        out.append((label, path))
    return out


def summarize(data_dir, id_runs, feature_run, extra_feature=(), extra_id=(), n_boot=es.N_BOOT):
    from core.data_engineering.fast_dataset import get_all_true_triplets, load_triples
    runs = {label: read_sorted(p) for label, p in [*id_runs, feature_run, *extra_feature, *extra_id]}
    check_same(list(runs.values()))
    keys = next(iter(runs.values()))[0]
    with open(os.path.join(data_dir, "entity2id.txt"), encoding="utf-8") as f:
        n_ent = int(f.readline())
    train = load_triples(data_dir, "train").numpy()
    seen = np.zeros(n_ent, bool)
    seen[train[:, 0]] = True
    seen[train[:, 2]] = True
    ks, an = query_cells(keys, seen)
    names = cell_names(ks, an)
    sel_seen = names == "seen/seen"
    rnd = random_rr(filtered_candidates(keys, get_all_true_triplets(data_dir), n_ent))
    rr = {label: query_rr(r[1], r[2]) for label, r in runs.items()}
    data = {"n_queries": int(len(names)), "cells": {}, "main": {}, "per_cell": {}, "reported": {}}
    md = ["## E8a: MKG-Y, queries with seen entities only vs with a new entity", "",
          "Query cell = known entity / answer (seen = in a train triple). MRR per cell; last column = MRR of a "
          "random ranking among the filtered candidates.", "",
          "| Cell | Queries | " + " | ".join(runs) + " | random |", "|---|---|" + "---|" * (len(runs) + 1)]
    for c in CELLS:
        m = names == c
        row = {label: float(v[m].mean()) if m.any() else None for label, v in rr.items()}
        data["cells"][c] = {"n": int(m.sum()), "mrr": row, "random": float(rnd[m].mean()) if m.any() else None}
        md.append(f"| {c} | {int(m.sum())} | " + " | ".join("–" if row[k] is None else f"{row[k]:.4f}" for k in runs)
                  + f" | {'–' if not m.any() else format(float(rnd[m].mean()), '.4f')} |")
    feat_label = feature_run[0]
    md += ["", f"### Main test: D = (ID − `{feat_label}`) on seen/seen − (same) on the other cells (one seed)", "",
           "| ID run | D [95% CI] | Verdict | Queries seen/seen / other |", "|---|---|---|---|"]
    for label, _ in id_runs:
        st = d_stat(rr[label], rr[feat_label], sel_seen, n_boot)
        data["main"][label] = st
        md.append(f"| {label} | {st['D']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}] | **{st['verdict']}** | "
                  f"{st['n_seen']} / {st['n_new']} |")
    md += ["", "### Reported only", "", "| ID run | Against | Cells compared | D [95% CI] |", "|---|---|---|---|"]
    for label, _ in [*id_runs, *extra_id]:
        for flabel, _ in [feature_run, *extra_feature]:
            for c in ("seen/new", "new/seen", "new/new"):
                keep = sel_seen | (names == c)
                st = d_stat(rr[label][keep], rr[flabel][keep], sel_seen[keep], n_boot)
                data["per_cell"].setdefault(label, {}).setdefault(flabel, {})[c] = st
                md.append(f"| {label} | {flabel} | seen/seen vs {c} | {st['D']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}] |")
            if (label, flabel) != (label, feat_label) or label in dict(extra_id):
                st = d_stat(rr[label], rr[flabel], sel_seen, n_boot)
                data["reported"].setdefault(label, {})[flabel] = st
                md.append(f"| {label} | {flabel} | seen/seen vs all others | {st['D']:+.4f} [{st['lo']:+.4f}, "
                          f"{st['hi']:+.4f}] ({st['verdict']}) |")
    status, text = read_e8a({k: v["verdict"] for k, v in data["main"].items()})
    data["reading"] = {"status": status, "text": text}
    md += ["", "## Reading (pre-registered rule, spec 6.1)", "", f"- **{status}**: {text}", ""]
    return "\n".join(md) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--id-run", action="append", required=True, help="LABEL=rank file of an ID model")
    p.add_argument("--feature-run", required=True, help="LABEL=rank file of GeometryMMKG fixed")
    p.add_argument("--extra-feature", action="append", default=[])
    p.add_argument("--extra-id", action="append", default=[])
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    md, data = summarize(a.data, _labelled(a.id_run), _labelled([a.feature_run])[0], _labelled(a.extra_feature),
                         _labelled(a.extra_id), a.n_boot)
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
