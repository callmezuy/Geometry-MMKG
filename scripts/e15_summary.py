"""
E15 follow-up summary (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 14.4-14.5; rules fixed on
22/12/2026 before any number of box_mlp). Reads only geometry-e15-noself/<dataset>/<cell>/ (scripts/noself_eval.py:
metrics_noself_<stem>.json and the two rank files of each seed); trains and evaluates nothing.

Three measures, each a per-triple reciprocal rank:
  N = all-entity MRR without the query entity ((1 / rank_head + 1 / rank_tail) / 2),
  I = in-image MRR without the query entity (same with rank_head_img, rank_tail_img),
  R = relation-prediction MRR (1 / rank_rel),
  X = the truth against the other-image candidates only: rank_X = rank_N - rank_I + 1 in each direction (both ranks
      use the same filter and tie rule, and the in-image candidates are a subset of all entities).
Three pairs, judged per measure with e3_summary.pair_stats / verdict (paired bootstrap over test triples within each
seed, threshold 0.003) on Spatial-VRD and Spatial-VRD-Trans:
  A = depth_stats_mlp - depth_stats_only, B = box_mlp - box, C = depth_stats_mlp - box_mlp.
Rules (14.5; rule 2 "shortcut" amended on 22/12/2026 to read X): in_image, shortcut, relation, form, main_model
(read_rules). Reported only: N / I / R of every cell, the
share of queries whose known entity beat the truth in E3, and box_grid9 - box on N and I.

  python scripts/e15_summary.py --root results/geometry-e15-noself [--datasets ...] [--out e15]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_summary as es  # noqa: E402

METRICS = ("N", "I", "R", "X")
METRIC_NAMES = {"N": "all entities, without self", "I": "in-image, without self", "R": "relation prediction",
                "X": "other-image candidates only"}
PAIRS = {"A": ("depth_stats_mlp", "depth_stats_only"), "B": ("box_mlp", "box"), "C": ("depth_stats_mlp", "box_mlp")}
REPORT_PAIRS = {"C4": ("box_grid9", "box")}
CELLS = ("no_depth", "depth_stats_only", "box", "box_grid9", "depth_stats_mlp", "box_mlp")
SETS = es.VRD_SETS


def _read_aux(path):
    keys, ih, it, rr = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keys.append((int(row["h_id"]), int(row["r_id"]), int(row["t_id"])))
            ih.append(float(row["rank_head_img"]))
            it.append(float(row["rank_tail_img"]))
            rr.append(float(row["rank_rel"]))
    keys = np.asarray(keys, dtype=np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    ih, it, rr = (np.asarray(x)[order] for x in (ih, it, rr))
    return keys[order], ih, it, rr


def _read_all(path):
    """(keys, rank_head, rank_tail) of an all-entity rank file, sorted by (h, r, t)."""
    from compute_metrics import read_ranks
    keys, rh, rt = read_ranks(path)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    return keys[order], np.asarray(rh, dtype=np.float64)[order], np.asarray(rt, dtype=np.float64)[order]


def load_cell(ds_root, cell):
    """{seed: {"keys", "N", "I", "R", "metrics"}} of one cell, or None when the folder is missing."""
    d = os.path.join(ds_root, cell)
    if not os.path.isdir(d):
        return None
    out = {}
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("metrics_noself_") and fn.endswith(".json")):
            continue
        stem = fn[len("metrics_noself_"):-len(".json")]
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            m = json.load(f)
        seed = m["seed"]
        if seed in out:
            raise ValueError(f"{cell}: two files for seed {seed}")
        keys, nh, nt = _read_all(os.path.join(d, f"ranks_{stem}_test_noself.csv"))
        akeys, ih, it, rr = _read_aux(os.path.join(d, f"ranks_{stem}_test_noself_aux.csv"))
        if not np.array_equal(keys, akeys):
            raise ValueError(f"{cell} seed {seed}: the two rank files hold other triples")
        if (ih > nh).any() or (it > nt).any():
            raise ValueError(f"{cell} seed {seed}: an in-image rank is above the all-entity rank")
        xh, xt = nh - ih + 1, nt - it + 1
        out[seed] = {"keys": keys, "N": (1 / nh + 1 / nt) / 2, "I": (1 / ih + 1 / it) / 2, "R": 1 / rr,
                     "X": (1 / xh + 1 / xt) / 2, "metrics": m}
    return out


def pair_measures(ca, cb, n_boot=es.N_BOOT):
    """{measure: e3_summary.pair_stats} of cell a - cell b (same seeds, same triples)."""
    for s in ca:
        if s in cb and not np.array_equal(ca[s]["keys"], cb[s]["keys"]):
            raise ValueError(f"seed {s}: the two cells hold other triples")
    return {m: es.pair_stats({s: v[m] for s, v in ca.items()}, {s: v[m] for s, v in cb.items()}, n_boot)
            for m in METRICS}


def _all(v, pair, metric, value, sets=SETS):
    return all(v[d][pair][metric] == value for d in sets)


def read_rules(v):
    """v: {dataset: {pair: {measure: verdict}}} -> [(rule, status, text)] (spec 14.5). A rule whose pairs are missing on
    a VRD set is "incomplete"."""
    def have(*pairs):
        return all(d in v and all(p in v[d] for p in pairs) for d in SETS)

    def detail(pair, metric):
        return ", ".join(f"{d} {v[d][pair][metric]}" for d in SETS)

    out = []
    if not have("A"):
        out.append(("in_image", "incomplete", "needs A = depth_stats_mlp - depth_stats_only on both VRD sets"))
    elif _all(v, "A", "I", "yes"):
        out.append(("in_image", "helps", f"non-linear depth helps pick the right object in the image ({detail('A', 'I')})"))
    else:
        out.append(("in_image", "no", "non-linear depth does not help pick the right object in the image "
                                      f"({detail('A', 'I')})"))

    if not have("A"):
        out.append(("shortcut", "incomplete", "needs A on both VRD sets"))
    else:
        box = ""
        if have("B"):
            box = f"; box_mlp - box: N {detail('B', 'N')}, I {detail('B', 'I')}"
        if have("B"):
            box += f", X {detail('B', 'X')}"
        if _all(v, "A", "X", "yes"):
            out.append(("shortcut", "same-image shortcut",
                        "the pair term lifts the truth above the candidates of other images (X "
                        f"{detail('A', 'X')}; N {detail('A', 'N')}, I {detail('A', 'I')}){box}"))
        else:
            out.append(("shortcut", "no shortcut", f"no gain against the other-image candidates (X {detail('A', 'X')}; "
                                                   f"N {detail('A', 'N')}, I {detail('A', 'I')}){box}"))

    if not have("A"):
        out.append(("relation", "incomplete", "needs A on both VRD sets"))
    elif not _all(v, "A", "R", "yes"):
        out.append(("relation", "no evidence", f"no evidence of relation information ({detail('A', 'R')})"))
    elif not have("C"):
        out.append(("relation", "incomplete", f"A on R yes ({detail('A', 'R')}); needs C = depth_stats_mlp - box_mlp"))
    else:
        base = "non-linear depth carries relation-type information the linear form wastes"
        if _all(v, "C", "R", "yes"):
            st, txt = "more than the box", f"{base}, more than the box"
        elif _all(v, "C", "R", "equal"):
            st, txt = "as the box", f"{base}, as much as the box"
        elif _all(v, "C", "R", "yes (negative)"):
            st, txt = "box carries more", f"{base}; the box carries more"
        else:
            st, txt = "inconsistent", f"{base}; depth vs box not consistent"
        out.append(("relation", st, f"{txt} (A {detail('A', 'R')}; C {detail('C', 'R')})"))

    if not have("B"):
        out.append(("form", "incomplete", "needs B = box_mlp - box on both VRD sets"))
    elif _all(v, "B", "I", "yes"):
        out.append(("form", "scorer", "the pair term also helps the box pick the right object: the gain belongs to the "
                                      f"scorer, not to depth alone ({detail('B', 'I')})"))
    elif _all(v, "B", "I", "equal"):
        out.append(("form", "not for the box", f"the pair term does not help the box in the image ({detail('B', 'I')})"))
    else:
        out.append(("form", "inconsistent", f"not consistent ({detail('B', 'I')})"))

    if not have("A"):
        out.append(("main_model", "incomplete", "needs A on both VRD sets"))
    elif _all(v, "A", "N", "yes") and _all(v, "A", "I", "yes"):
        out.append(("main_model", "consider", "A yes on N and I on both sets: a main model with the pair term may be "
                                              "considered"))
    else:
        out.append(("main_model", "unchanged", "the main model does not change; the relation rule (if it holds) is "
                                               "reported as an analysis result"))
    return out


def _mean_std(xs):
    return es._ms(xs, ".4f")


def summarize(root, datasets, n_boot=es.N_BOOT):
    lines, js, v = ["# E15 without the query entity (spec 14.4-14.5)", ""], {}, {}
    for ds in datasets:
        data = {c: load_cell(os.path.join(root, ds), c) for c in CELLS}
        data = {c: d for c, d in data.items() if d}
        js[ds] = {"cells": {}, "pairs": {}}
        lines += [f"## `{ds}` (test)", "",
                  "| Cell | Seeds | N | I | R | X | known beats truth in E3 | test MRR (E3) |",
                  "|---|---|---|---|---|---|---|---|"]
        for c, d in data.items():
            row = {m: [float(np.mean(s[m])) for s in d.values()] for m in METRICS}
            known = [s["metrics"].get("e3_known_beats_truth") for s in d.values()]
            e3m = [s["metrics"]["normal"]["mrr"] for s in d.values()]
            js[ds]["cells"][c] = {**row, "known_beats_truth": known, "test_mrr": e3m, "seeds": sorted(d)}
            lines.append(f"| `{c}` | {len(d)} | " + " | ".join(_mean_std(row[m]) for m in METRICS)
                         + f" | {es._ms(known, '.3f')} | {_mean_std(e3m)} |")
        lines += [""] + es.PAIR_HEAD
        v[ds] = {}
        for name, (a, b) in {**PAIRS, **REPORT_PAIRS}.items():
            if a not in data or b not in data or set(data[a]) != set(data[b]):
                continue
            st = pair_measures(data[a], data[b], n_boot)
            js[ds]["pairs"][name] = {m: st[m] for m in METRICS}
            if name in PAIRS:
                v[ds][name] = {m: st[m]["verdict"] for m in METRICS}
            for m in METRICS:
                lines.append(es._pair_row(f"{name}: {METRIC_NAMES[m]}" + (" (reported only)" if name in REPORT_PAIRS
                                                                         else ""), a, b, st[m]))
        lines.append("")
    rules = read_rules({d: x for d, x in v.items() if x})
    js["rules"] = [{"rule": n, "status": s, "text": t} for n, s, t in rules]
    lines += ["## Rules 14.5", ""] + [f"- **{n}: {s}**: {t}" for n, s, t in rules] + [""]
    return "\n".join(lines), js


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e15-noself/")
    p.add_argument("--datasets", nargs="+", default=list(SETS))
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None, help="output prefix (.md and .json)")
    args = p.parse_args(argv)
    md, js = summarize(args.root, args.datasets, args.n_boot)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(md)
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(js, f, indent=2)


if __name__ == "__main__":
    main()
