"""
E7 summary: the modality ablation (RESEARCH_PLAN P6.0 E7; docs/superpowers/specs/2026-11-29-e7-modality-ablation-
design.md 5.5 and 6, rules fixed before the runs). Reads geometry-e3/<dataset>/<cell>/ like e3_summary.

* Every row uses the half tie rule: the new E7 cells were evaluated with it (metrics test.tie_rule == "half"); the E3
  cells (main model, no_depth) use ranks_<stem>_test_tiehalf.csv from scripts/e7_tie_recheck.py (refused without).
* Pairs (M = main model: fixed on FB15k-237-IMG, depth_stats_only on Spatial-VRD): M - no_text, M - no_rgb,
  M - no_depth (contributions); no_depth - no_text, no_depth - no_rgb (depth against the other modality);
  no_rgb - text_only (depth without RGB); M - text_only (the whole vision part, reported only).
  Verdicts as E3 (e3_summary.pair_stats / verdict).
* Ties (spec 6.3): a cell with more than 1 % of tied queries is noted; the strict-rule MRR (rank - tied / 2) is
  reported next to it, and a verdict that changes under the strict rule is flagged.
  python scripts/e7_summary.py --root results/geometry-e3 [--datasets ...] [--out experiment_results/e7_summary]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_summary as es  # noqa: E402

MAIN = {"FB15k-237-IMG": "fixed", "Spatial-VRD": "depth_stats_only"}
TIE_NOTE = 0.01
# (role A, role B, label, verdict?)
PAIRS = [("main", "no_text", "contribution of text", True),
         ("main", "no_rgb", "contribution of RGB", True),
         ("main", "no_depth", "contribution of depth", True),
         ("no_depth", "no_text", "depth vs text (removing depth vs removing text)", True),
         ("no_depth", "no_rgb", "depth vs RGB (removing depth vs removing RGB)", True),
         ("no_rgb", "text_only", "depth without RGB", True),
         ("main", "text_only", "the whole vision part (floor; reported only)", False)]


def cells_of(dataset):
    m = MAIN[dataset]
    pre = "depth_stats" if m == "depth_stats_only" else "fixed"
    return {"main": m, "no_depth": "no_depth", "no_rgb": f"{pre}_no_rgb", "no_text": f"{pre}_no_text",
            "text_only": "text_only"}


def _read(path, cols):
    import e6_summary as e6
    return e6._sorted_csv(path, cols)


def load_half(root, cell):
    """e3_summary.load_cell with the half-rule RR of every seed (rr) and the strict-rule RR (rr_strict)."""
    import e3_cells
    c = es.load_cell(root, cell)
    if c is None:
        return None
    rec = c["record"]
    for seed, s in c["seeds"].items():
        stem = e3_cells.stem(rec["dataset"], rec["variant"], rec["options_tag"], seed)
        d = os.path.join(root, cell)
        if s["metrics"]["test"].get("tie_rule") == "half":
            keys, r = _read(os.path.join(d, f"ranks_{stem}_test.csv"), ("rank_head", "rank_tail"))
            ties_path = os.path.join(d, f"ranks_{stem}_test_ties.csv")
            s["tie_share"] = s["metrics"]["test"].get("tie_share", 0.0)
        else:
            path = os.path.join(d, f"ranks_{stem}_test_tiehalf.csv")
            if not os.path.exists(path):
                raise ValueError(f"{cell} seed {seed}: strict-rule E3 ranks without ranks_{stem}_test_tiehalf.csv; "
                                 "run scripts/e7_tie_recheck.py on this cell first")
            keys, r = _read(path, ("rank_head", "rank_tail"))
            ties_path = os.path.join(d, f"ranks_{stem}_test_tiehalf_ties.csv")
            with open(os.path.join(d, f"metrics_{stem}_tiehalf.json"), encoding="utf-8") as f:
                s["tie_share"] = json.load(f)["tie_share"]
        if not np.array_equal(keys, s["keys"]):
            raise ValueError(f"{cell} seed {seed}: the half-rule ranks have other triples")
        th, tt = np.zeros(len(keys)), np.zeros(len(keys))
        if os.path.exists(ties_path):
            tkeys, t = _read(ties_path, ("tied_head", "tied_tail"))
            if not np.array_equal(tkeys, keys):
                raise ValueError(f"{cell} seed {seed}: the tie counts have other triples")
            th, tt = t["tied_head"], t["tied_tail"]
        s["rr"] = (1 / r["rank_head"] + 1 / r["rank_tail"]) / 2
        s["rr_strict"] = (1 / (r["rank_head"] - th / 2) + 1 / (r["rank_tail"] - tt / 2)) / 2
    return c


def read_comparison(verdict, other):
    """(removing depth) - (removing `other`), spec 6.2."""
    if verdict == "yes":
        return f"depth contributes less than {other}"
    if verdict == "yes (negative)":
        return f"depth contributes more than {other}"
    if verdict == "equal":
        return f"comparable: depth and {other} contribute about the same"
    return f"reported as is, no order between depth and {other}"


def read_without_rgb(v_without_rgb, v_main_depth):
    """no_rgb - text_only read with M - no_depth (spec 6.2)."""
    if v_without_rgb == "yes" and v_main_depth != "yes":
        return "depth helps only without RGB: what depth carries is already carried by RGB (redundant)"
    if v_without_rgb == "yes" and v_main_depth == "yes":
        return "depth helps with and without RGB: it carries information not carried by RGB"
    if v_without_rgb == "equal":
        return "depth adds nothing even without RGB"
    return "reported as is"


def summarize(root, datasets, n_boot=es.N_BOOT):
    md, data = [], {}
    for ds in datasets:
        roles = cells_of(ds)
        loaded = {role: load_half(os.path.join(root, ds), cell) for role, cell in roles.items()}
        loaded = {k: v for k, v in loaded.items() if v is not None and v["seeds"]}
        d = {"cells": {}, "pairs": {}, "readings": {}}
        data[ds] = d
        md += [f"## E7 `{ds}` (test, half tie rule for every row)", "",
               "| Role | Cell | Seeds | MRR (half) | MRR (strict) | Tied queries | Note |", "|---|---|---|---|---|---|---|"]
        for role, cell in roles.items():
            c = loaded.get(role)
            if c is None:
                md.append(f"| {role} | `{cell}` | 0 | missing | | | |")
                continue
            seeds = sorted(c["seeds"])
            mrr = [float(c["seeds"][s]["rr"].mean()) for s in seeds]
            strict = [float(c["seeds"][s]["rr_strict"].mean()) for s in seeds]
            tie = float(np.mean([c["seeds"][s]["tie_share"] for s in seeds]))
            note = tie > TIE_NOTE
            d["cells"][cell] = {"role": role, "seeds": seeds, "mrr": mrr, "mrr_strict": strict, "tie_share": tie,
                                "tie_note": note}
            md.append(f"| {role} | `{cell}` | {len(seeds)} | {es._ms(mrr, '.4f')} | {es._ms(strict, '.4f')} | "
                      f"{tie:.3f} | {'more than 1% of the queries are tied (half rule)' if note else ''} |")
        md += ["", *es.PAIR_HEAD]
        for ra, rb, label, has_verdict in PAIRS:
            a, b = loaded.get(ra), loaded.get(rb)
            if a is None or b is None or sorted(a["seeds"]) != sorted(b["seeds"]):
                md.append(f"| `{roles[ra]}` − `{roles[rb]}` | {label} | incomplete | | | | |")
                continue
            seeds = sorted(a["seeds"])
            st = es.pair_stats({s: a["seeds"][s]["rr"] for s in seeds}, {s: b["seeds"][s]["rr"] for s in seeds},
                               n_boot)
            strict = es.pair_stats({s: a["seeds"][s]["rr_strict"] for s in seeds},
                                   {s: b["seeds"][s]["rr_strict"] for s in seeds}, n_boot)
            if not has_verdict:
                st["verdict"] = "—"
            st["verdict_strict"] = strict["verdict"] if has_verdict else "—"
            d["pairs"][f"{ra} - {rb}"] = st
            note = ("" if st["verdict_strict"] == st["verdict"] else
                    f"verdict under the strict rule: {st['verdict_strict']} (write it in the appendix)")
            md.append(es._pair_row(label, roles[ra], roles[rb], st, note))
        md.append("")
        v = lambda k: (d["pairs"].get(k) or {}).get("verdict")  # noqa: E731
        if v("no_depth - no_text"):
            d["readings"]["text"] = read_comparison(v("no_depth - no_text"), "text")
        if v("no_depth - no_rgb"):
            d["readings"]["rgb"] = read_comparison(v("no_depth - no_rgb"), "RGB")
        if v("no_rgb - text_only") and v("main - no_depth"):
            d["readings"]["without_rgb"] = read_without_rgb(v("no_rgb - text_only"), v("main - no_depth"))
    md += ["## Readings (pre-registered rules, spec 6.2; a reading holds for its dataset only)", ""]
    for ds in datasets:
        for k, text in data[ds]["readings"].items():
            md.append(f"- **{ds}, {k}**: {text}")
    md.append("")
    return "\n".join(md) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e3/")
    p.add_argument("--datasets", nargs="+", default=list(MAIN))
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    md, data = summarize(a.root, a.datasets, a.n_boot)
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
