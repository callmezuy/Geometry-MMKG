"""
P5.1 + E6: the E3 pairs of the scene graphs split by relation group (RESEARCH_PLAN P5, P6.0;
docs/superpowers/specs/2026-11-28-e6-relation-groups-design.md, rules fixed before any group number was computed).
Reads only geometry-e3/<scene graph>/<cell>/ (e3_cell.json, metrics, test rank files, E1 auxiliary rank files) and
data/<dataset>/relation_category.tsv; trains and evaluates nothing.

* Groups: the 4 categories of relation_category.tsv (GEOMETRIC / POSSESSIVE / SEMANTIC / MISC), the sub-groups
  BOX2D (labels that only compare the two boxes on the image plane) and DEPTH-ORDER (behind / in front of), REST
  (outside BOX2D) and OUTSIDE-DEPTH-ORDER.
* Per group and pair of e3_summary.PAIRS: delta per seed, paired bootstrap, verdict as in E3 (groups below 500 triples
  and MISC: no verdict); contributions (group delta x share of the test set).
* Differences between two parts (BOX2D vs REST, DEPTH-ORDER vs outside): stratified bootstrap, two generators
  (SeedSequence(BOOT_SEED).spawn(2): first for the selected part, second for the rest), independent of the chunk size.
* The box question (spec 6.2), the front / back question T1-T4 (spec 6.4); E1 auxiliary metrics per group and the
  per-relation table are reported only.
  python scripts/e6_summary.py --root results/geometry-e3 --data-root data [--datasets ...] [--out e6]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_summary as es  # noqa: E402

BOX2D = ("left of", "right of", "above", "under", "over", "taller than", "larger than", "underneath")
DEPTH_ORDER = ("behind", "in front of")
CATEGORIES = ("GEOMETRIC", "POSSESSIVE", "SEMANTIC", "MISC")
GROUPS = CATEGORIES + ("BOX2D", "DEPTH-ORDER", "REST", "OUTSIDE-DEPTH-ORDER")
NO_VERDICT = ("MISC",)
MIN_REL = 100
AUX_METRICS = {"in_image_mrr": ("in_image", "mrr"), "image_first": ("in_image", "image_first"),
               "relation_mrr": ("relation", "mrr")}
AUX_TOL = 1e-6
SUM_TOL = 1e-9
MMSG_SETS = es.VRD_SETS + ("Spatial-VG",)


# ---------------------------------------------------------------- groups
def read_categories(data_root, ds):
    """{relation id: (name, category)} from data/<ds>/relation_category.tsv."""
    out = {}
    with open(os.path.join(data_root, ds, "relation_category.tsv"), encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out[int(row["id"])] = (row["relation"], row["category"])
    return out


def _subgroup(cats, names, label):
    ids = sorted(i for i, (n, _) in cats.items() if n in names)
    if not ids:
        raise ValueError(f"{label}: none of {list(names)} is a relation of this dataset")
    bad = [cats[i][0] for i in ids if cats[i][1] != "GEOMETRIC"]
    if bad:
        raise ValueError(f"{label}: {bad} must be GEOMETRIC in relation_category.tsv")
    return ids


def relation_groups(keys, cats):
    """{group: bool mask over the (h, r, t) rows of keys}."""
    r = np.asarray(keys)[:, 1]
    unknown = sorted(set(r.tolist()) - set(cats))
    if unknown:
        raise ValueError(f"test relations without a category: {unknown}")
    box = _subgroup(cats, BOX2D, "BOX2D")
    order = _subgroup(cats, DEPTH_ORDER, "DEPTH-ORDER")
    cat = np.array([cats[int(x)][1] for x in r])
    g = {c: cat == c for c in CATEGORIES}
    g["BOX2D"] = np.isin(r, box)
    g["DEPTH-ORDER"] = np.isin(r, order)
    g["REST"] = ~g["BOX2D"]
    g["OUTSIDE-DEPTH-ORDER"] = ~g["DEPTH-ORDER"]
    return g


# ---------------------------------------------------------------- statistics
def _boots(v, seed_seq, n_boot, chunk):
    rng = np.random.default_rng(seed_seq)
    n = len(v)
    return np.concatenate([v[rng.integers(0, n, size=(min(chunk, n_boot - i), n))].mean(axis=1)
                           for i in range(0, n_boot, chunk)])


def diff_bootstrap(d, sel, n_boot=es.N_BOOT, seed=es.BOOT_SEED, chunk=es.BOOT_CHUNK):
    """D = mean(d[sel]) - mean(d[~sel]) with a stratified bootstrap (spec 6.3). Returns (D, lo, hi)."""
    d = np.asarray(d, dtype=np.float64)
    sel = np.asarray(sel, dtype=bool)
    x, y = d[sel], d[~sel]
    s1, s2 = np.random.SeedSequence(seed).spawn(2)
    boots = _boots(x, s1, n_boot, chunk) - _boots(y, s2, n_boot, chunk)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(x.mean() - y.mean()), float(lo), float(hi)


def _over_seeds(per, seeds):
    deltas = [per[s]["delta"] for s in seeds]
    out = {"seeds": per, "mean": float(np.mean(deltas)), "std": None, "t": None, "p_t": None}
    if len(seeds) > 1:
        from scipy.stats import ttest_1samp
        out["std"] = float(np.std(deltas, ddof=1))
        t = ttest_1samp(deltas, 0.0)
        out["t"], out["p_t"] = float(t.statistic), float(t.pvalue)
    out["verdict"] = es.verdict(deltas, [(per[s]["lo"], per[s]["hi"]) for s in seeds])
    return out


def diff_pair_stats(rr_a, rr_b, sel, n_boot=es.N_BOOT):
    """Per seed D_s of the per-triple differences rr_a - rr_b between the selected part and the rest; verdict as E3."""
    seeds = sorted(rr_a)
    per = {}
    for s in seeds:
        D, lo, hi = diff_bootstrap(np.asarray(rr_a[s]) - np.asarray(rr_b[s]), sel, n_boot)
        per[s] = {"delta": D, "lo": lo, "hi": hi}
    return _over_seeds(per, seeds)


def group_pair_stats(rr_a, rr_b, sel, group, n_boot=es.N_BOOT):
    st = es.pair_stats({s: v[sel] for s, v in rr_a.items()}, {s: v[sel] for s, v in rr_b.items()}, n_boot)
    if int(sel.sum()) < es.MIN_GROUP or group in NO_VERDICT:
        st["verdict"] = "—"
    return st


# ---------------------------------------------------------------- readings (spec 6.2, 6.4)
BOX_TEXT = {
    1: "box gains more on BOX2D (partly re-learning the labelling rule) but still helps outside BOX2D",
    2: "the box gain is not concentrated on BOX2D; the E2 caveat weakens",
    3: "the box gain lies in BOX2D: the `box` row is read only as an oracle reference",
    4: "unclear: reported as is, no conclusion",
}


def box_row(q1, q2):
    if q1 == "yes":
        return 1 if q2 == "yes" else 2
    if q1 in ("equal", "yes (negative)"):
        return 3
    return 4


def read_box_question(v):
    """{VRD dataset: (verdict of box - depth_stats_only on REST, verdict of D BOX2D vs REST)} -> (status, text)."""
    miss = es._missing(v, es.VRD_SETS)
    if miss:
        return "incomplete", f"the box question needs {', '.join(miss)}"
    rows = {d: box_row(*v[d]) for d in es.VRD_SETS}
    detail = ", ".join(f"{d} row {rows[d]} (outside BOX2D {v[d][0]}, BOX2D vs rest {v[d][1]})" for d in es.VRD_SETS)
    if len(set(rows.values())) > 1:
        return "inconsistent", f"inconsistent between the two sets: {detail}"
    r = rows[es.VRD_SETS[0]]
    return f"row {r}", f"{BOX_TEXT[r]} ({detail})"


DEPTH_ORDER_TEXT = {
    1: "with the 2D box given, depth still improves front / back relations, and what depth adds to the box is "
       "concentrated there",
    2: "with the 2D box given, depth improves front / back relations, but not more than the other relations",
    3: "on front / back relations depth adds nothing to the 2D box: the depth gain of C4 does not lie in the "
       "front / back order",
    4: "adding depth to the box lowers front / back relations",
    5: "unclear: reported as is, no conclusion",
}
IMAGE_CLAUSE = "mainly through finding the image of the pair of objects, not through ordering them within the image"


def depth_order_row(t3, t4):
    if t3 == "yes":
        return 1 if t4 == "yes" else 2
    return {"equal": 3, "yes (negative)": 4}.get(t3, 5)


def read_depth_order(v):
    """{VRD dataset: (T3 verdict, T4 verdict, mean in-image delta of box_grid9 - box on DEPTH-ORDER)}."""
    miss = es._missing(v, es.VRD_SETS)
    if miss:
        return "incomplete", f"the front / back question needs {', '.join(miss)}"
    rows = {d: depth_order_row(v[d][0], v[d][1]) for d in es.VRD_SETS}
    clause = [d for d in es.VRD_SETS if v[d][0] == "yes" and v[d][2] <= es.THRESHOLD + es.EPS]
    detail = ", ".join(f"{d} row {rows[d]} (T3 {v[d][0]}, T4 {v[d][1]}, in-image Δ {v[d][2]:+.4f})"
                       for d in es.VRD_SETS)
    tail = f"; on {', '.join(clause)}: {IMAGE_CLAUSE}" if clause else ""
    if len(set(rows.values())) > 1:
        return "inconsistent", f"inconsistent between the two sets: {detail}{tail}"
    r = rows[es.VRD_SETS[0]]
    return f"row {r}", f"{DEPTH_ORDER_TEXT[r]}{tail} ({detail})"


def _nobox_phrase(t1, t2):
    p = {"yes": "depth helps front / back relations", "equal": "depth does not change front / back relations",
         "yes (negative)": "depth lowers front / back relations"}.get(t1, "unclear on front / back relations")
    if t1 == "yes" and t2 == "yes":
        p += ", and the depth gain is concentrated there"
    return p


def read_depth_order_nobox(v):
    """{scene graph: (T1 verdict, T2 verdict)} -> (status, text); without the box, on every set given."""
    if not v:
        return "incomplete", "T1 / T2 need at least one scene graph"
    phr = {d: _nobox_phrase(*v[d]) for d in v}
    tag = lambda d: f"{d}{' (1 seed)' if d == 'Spatial-VG' else ''}"  # noqa: E731
    if len(set(phr.values())) == 1:
        return "same on all sets", f"{next(iter(phr.values()))} ({', '.join(tag(d) for d in v)})"
    return "per set", "; ".join(f"{tag(d)}: {phr[d]} (T1 {v[d][0]}, T2 {v[d][1]})" for d in v)


# ---------------------------------------------------------------- loading
def _sorted_csv(path, cols):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = np.array([(int(r["h_id"]), int(r["r_id"]), int(r["t_id"])) for r in rows], dtype=np.int64)
    vals = {c: np.array([float(r[c]) for r in rows], dtype=np.float64) for c in cols}
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    return keys[order], {c: v[order] for c, v in vals.items()}


def load_aux(cell_dir, rec, seed, keys, metrics):
    """Per-triple in-image RR, image-first and relation RR of one seed, checked against the metrics (spec 5.4)."""
    import e3_cells
    stem = e3_cells.stem(rec["dataset"], rec["variant"], rec["options_tag"], seed)
    akeys, a = _sorted_csv(os.path.join(cell_dir, f"ranks_{stem}_test_aux.csv"),
                           ("rank_head_img", "rank_tail_img", "rank_rel"))
    mkeys, m = _sorted_csv(os.path.join(cell_dir, f"ranks_{stem}_test.csv"), ("rank_head", "rank_tail"))
    if not (np.array_equal(akeys, keys) and np.array_equal(mkeys, keys)):
        raise ValueError(f"{rec['cell']} seed {seed}: the auxiliary rank file has other triples than the main one")
    out = {"in_image_mrr": (1 / a["rank_head_img"] + 1 / a["rank_tail_img"]) / 2,
           "image_first": ((m["rank_head"] - a["rank_head_img"] <= 0).astype(float)
                           + (m["rank_tail"] - a["rank_tail_img"] <= 0).astype(float)) / 2,
           "relation_mrr": 1 / a["rank_rel"]}
    for k, path in AUX_METRICS.items():
        want = es._get(metrics["test"], path)
        if want is None or abs(float(out[k].mean()) - want) > AUX_TOL:
            raise ValueError(f"{rec['cell']} seed {seed}: {k} from the aux file {out[k].mean():.6f} does not match "
                             f"test.{'.'.join(path)} {want} in the metrics")
    return out


def _load(e3_root, ds, cells):
    loaded = {c: es.load_cell(os.path.join(e3_root, ds), c) for c in cells}
    loaded = {c: v for c, v in loaded.items() if v is not None and v["seeds"]}
    ref = None
    for c, v in loaded.items():
        for s, x in v["seeds"].items():
            if ref is None:
                ref = (c, s, x["keys"])
            elif not np.array_equal(ref[2], x["keys"]):
                raise ValueError(f"{ds}: {c} seed {s} was evaluated on other test triples than {ref[0]} seed {ref[1]}")
    return loaded, (None if ref is None else ref[2])


# ---------------------------------------------------------------- summary
def _cell_mrr(loaded, c, seeds, sel):
    return [float(loaded[c]["seeds"][s]["rr"][sel].mean()) for s in seeds]


def summarize(e3_root, data_root, datasets, cells=None, seeds=None, kinds=None, n_boot=es.N_BOOT):
    """(markdown, data) for the scene graphs given; cells / seeds / kinds default to e3_cells and e3_summary."""
    import e3_cells
    cells = cells or e3_cells.CELLS
    seeds = seeds or e3_cells.SEEDS
    kinds = kinds or es.KINDS
    md, data = [], {}
    for ds in datasets:
        kind = kinds[ds]
        if kind == "mmkg":
            raise ValueError(f"{ds}: E6 runs on the scene graphs only")
        loaded, keys = _load(e3_root, ds, cells[ds])
        planned = tuple(seeds[ds])
        complete = sorted(c for c, v in loaded.items() if tuple(sorted(v["seeds"])) == planned)
        lower = {c for c, v in loaded.items() if (v["record"] or {}).get("lower_bound")}
        nseed = f"{len(planned)} seed{'s' if len(planned) > 1 else ''}"
        d = {"groups": {}, "contributions": {}, "relations": {}, "box_question": None, "depth_order": {}}
        data[ds] = d
        md += [f"## E6 `{ds}` (test; {nseed})", ""]
        if keys is None:
            md += ["no cell with test results", ""]
            continue
        cats = read_categories(data_root, ds)
        groups = relation_groups(keys, cats)
        N = len(keys)
        pairs = [(a, b, label) for a, b, label in es.PAIRS[kind] if a in complete and b in complete]
        rr = {c: {s: loaded[c]["seeds"][s]["rr"] for s in planned} for c in complete}
        aux = {}
        if kind == "vrd":
            for c in complete:
                cdir = os.path.join(e3_root, ds, c)
                aux[c] = {s: load_aux(cdir, loaded[c]["record"], s, keys, loaded[c]["seeds"][s]["metrics"])
                          for s in planned}

        # group sizes and cell MRR per group
        md += ["### Groups", "", "| Group | Test triples | Share | " + " | ".join(f"`{c}` MRR" for c in complete) + " |",
               "|---|---|---|" + "---|" * len(complete)]
        for g in GROUPS:
            sel = groups[g]
            n = int(sel.sum())
            gd = {"n": n, "share": n / N, "mrr": {}, "pairs": {}}
            for c in complete:
                gd["mrr"][c] = float(np.mean(_cell_mrr(loaded, c, planned, sel))) if n else None
            d["groups"][g] = gd
            md.append(f"| {g} | {n} | {n / N:.3f} | " + " | ".join(
                es._ms(_cell_mrr(loaded, c, planned, sel), ".4f") if n else "–" for c in complete) + " |")
        md.append("")

        # every pair, per group
        for a, b, label in pairs:
            key = f"{a} - {b}"
            md += [f"### `{a}` − `{b}` by group ({label})", "", *es.PAIR_HEAD]
            for g in GROUPS:
                sel = groups[g]
                if not sel.any():
                    continue
                st = group_pair_stats(rr[a], rr[b], sel, g, n_boot)
                d["groups"][g]["pairs"][key] = st
                md.append(es._pair_row(f"{g} ({int(sel.sum())} triples)", a, b, st, es.lower_bound_note(a, b, lower)))
            total = float(np.mean([(rr[a][s] - rr[b][s]).mean() for s in planned]))
            contrib = {g: d["groups"][g]["pairs"][key]["mean"] * d["groups"][g]["share"]
                       for g in GROUPS if key in d["groups"][g]["pairs"]}
            cs = sum(contrib.get(g, 0.0) for g in CATEGORIES)
            br = contrib.get("BOX2D", 0.0) + contrib.get("REST", 0.0)
            if abs(cs - total) > SUM_TOL or abs(br - total) > SUM_TOL:
                raise ValueError(f"{ds} {key}: group contributions {cs} / {br} do not add up to {total}")
            d["contributions"][key] = {"total": total, "by_group": contrib, "categories_sum": cs, "box2d_rest_sum": br}
            md += ["", "Contribution (group Δ × share): " + ", ".join(
                f"{g} {contrib[g]:+.4f} ({d['groups'][g]['share']:.2f})" for g in GROUPS if g in contrib)
                   + f"; full test {total:+.4f}", ""]

        # E1 auxiliary metrics per group (reported only)
        if aux:
            md += ["### E1 auxiliary metrics by group (reported only)", "",
                   "| Group | Cell | In-image MRR | Image-first | Relation MRR |", "|---|---|---|---|---|"]
            for g in GROUPS:
                sel = groups[g]
                if not sel.any():
                    continue
                ga = {"cells": {}, "pairs": {}}
                for c in complete:
                    ga["cells"][c] = {k: [float(aux[c][s][k][sel].mean()) for s in planned] for k in AUX_METRICS}
                    md.append(f"| {g} | `{c}` | " + " | ".join(
                        es._ms(ga["cells"][c][k], ".4f") for k in AUX_METRICS) + " |")
                for a, b, _ in pairs:
                    ga["pairs"][f"{a} - {b}"] = {k: float(np.mean(ga["cells"][a][k]) - np.mean(ga["cells"][b][k]))
                                                 for k in AUX_METRICS}
                d["groups"][g]["aux"] = ga
            md.append("")

        # the box question (spec 6.2)
        if kind == "vrd" and {"box", "depth_stats_only"} <= set(complete):
            q1 = d["groups"]["REST"]["pairs"]["box - depth_stats_only"]
            q2 = diff_pair_stats(rr["box"], rr["depth_stats_only"], groups["BOX2D"], n_boot)
            d["box_question"] = {"q1": q1, "q2": q2}
            md += ["### Box question (spec 6.2)", "", *es.PAIR_HEAD,
                   es._pair_row("Q1: box outside BOX2D", "box", "depth_stats_only", q1),
                   es._pair_row("Q2: D = Δ(BOX2D) − Δ(rest)", "box", "depth_stats_only", q2), ""]

        # the front / back question (spec 6.4)
        do = groups["DEPTH-ORDER"]
        rows = []
        if {"depth_stats_only", "no_depth"} <= set(complete):
            d["depth_order"]["T1"] = d["groups"]["DEPTH-ORDER"]["pairs"]["depth_stats_only - no_depth"]
            d["depth_order"]["T2"] = diff_pair_stats(rr["depth_stats_only"], rr["no_depth"], do, n_boot)
            rows += [es._pair_row("T1: depth on DEPTH-ORDER", "depth_stats_only", "no_depth", d["depth_order"]["T1"],
                                  es.lower_bound_note("depth_stats_only", "no_depth", lower)),
                     es._pair_row("T2: D = Δ(DEPTH-ORDER) − Δ(outside)", "depth_stats_only", "no_depth",
                                  d["depth_order"]["T2"], es.lower_bound_note("depth_stats_only", "no_depth", lower))]
        if kind == "vrd" and {"box_grid9", "box"} <= set(complete):
            d["depth_order"]["T3"] = d["groups"]["DEPTH-ORDER"]["pairs"]["box_grid9 - box"]
            d["depth_order"]["T4"] = diff_pair_stats(rr["box_grid9"], rr["box"], do, n_boot)
            d["depth_order"]["T3_in_image"] = d["groups"]["DEPTH-ORDER"]["aux"]["pairs"]["box_grid9 - box"][
                "in_image_mrr"]
            rows += [es._pair_row("T3: depth beyond the box on DEPTH-ORDER", "box_grid9", "box", d["depth_order"]["T3"]),
                     es._pair_row("T4: D = Δ(DEPTH-ORDER) − Δ(outside)", "box_grid9", "box", d["depth_order"]["T4"],
                                  f"in-image Δ on DEPTH-ORDER {d['depth_order']['T3_in_image']:+.4f}")]
        if kind == "vrd" and {"box", "depth_stats_only"} <= set(complete):
            d["depth_order"]["box_vs_depth"] = d["groups"]["DEPTH-ORDER"]["pairs"]["box - depth_stats_only"]
            rows.append(es._pair_row("box vs depth statistics on DEPTH-ORDER (no rule)", "box", "depth_stats_only",
                                     d["depth_order"]["box_vs_depth"]))
        if rows:
            md += [f"### Front / back question (spec 6.4; {nseed})", "", *es.PAIR_HEAD, *rows, ""]

        # the same tests with Depth Anything V2 (E11 spec 6.3)
        rows = []
        dd = d.setdefault("depth_order_dav2", {})
        if {"dav2_stats", "no_depth"} <= set(complete):
            dd["T1"] = d["groups"]["DEPTH-ORDER"]["pairs"]["dav2_stats - no_depth"]
            dd["T2"] = diff_pair_stats(rr["dav2_stats"], rr["no_depth"], do, n_boot)
            rows += [es._pair_row("T1 (DAV2): depth on DEPTH-ORDER", "dav2_stats", "no_depth", dd["T1"]),
                     es._pair_row("T2 (DAV2): D = Δ(DEPTH-ORDER) − Δ(outside)", "dav2_stats", "no_depth", dd["T2"])]
        if kind == "vrd" and {"dav2_box_grid9", "box"} <= set(complete):
            dd["T3"] = d["groups"]["DEPTH-ORDER"]["pairs"]["dav2_box_grid9 - box"]
            dd["T4"] = diff_pair_stats(rr["dav2_box_grid9"], rr["box"], do, n_boot)
            dd["T3_in_image"] = d["groups"]["DEPTH-ORDER"]["aux"]["pairs"]["dav2_box_grid9 - box"]["in_image_mrr"]
            rows += [es._pair_row("T3 (DAV2): depth beyond the box on DEPTH-ORDER", "dav2_box_grid9", "box", dd["T3"]),
                     es._pair_row("T4 (DAV2): D = Δ(DEPTH-ORDER) − Δ(outside)", "dav2_box_grid9", "box", dd["T4"],
                                  f"in-image Δ on DEPTH-ORDER {dd['T3_in_image']:+.4f}")]
        if rows:
            md += [f"### Front / back question with DAV2 (E11 spec 6.3; {nseed})", "", *es.PAIR_HEAD, *rows, ""]

        # per relation (reported only)
        rel_pairs = [p for p in (("depth_stats_only", "no_depth"), ("box", "depth_stats_only"))
                     if p[0] in complete and p[1] in complete]
        for rid in sorted(set(keys[:, 1].tolist())):
            sel = keys[:, 1] == rid
            name, cat = cats[rid]
            rd = {"id": rid, "category": cat, "n": int(sel.sum()),
                  "mrr": {c: float(np.mean(_cell_mrr(loaded, c, planned, sel))) for c in complete}, "pairs": {}}
            for a, b, _ in pairs:
                per = [float((rr[a][s][sel] - rr[b][s][sel]).mean()) for s in planned]
                rd["pairs"][f"{a} - {b}"] = {"mean": float(np.mean(per)), "seeds": dict(zip(planned, per))}
            d["relations"][name] = rd
        head = "| Relation | Group | Test triples | " + " | ".join(f"`{a}` − `{b}` (per seed)" for a, b in rel_pairs) + " |"
        md += [f"### Per relation (≥ {MIN_REL} test triples; reported only)", "", head,
               "|" + "---|" * (head.count("|") - 1)]
        for name, rd in sorted(d["relations"].items(), key=lambda kv: -kv[1]["n"]):
            if rd["n"] < MIN_REL:
                continue
            cols = []
            for a, b in rel_pairs:
                p = rd["pairs"][f"{a} - {b}"]
                cols.append(f"{p['mean']:+.4f} (" + " / ".join(f"{v:+.4f}" for v in p["seeds"].values()) + ")")
            md.append(f"| {name} | {rd['category']} | {rd['n']} | " + " | ".join(cols) + " |")
        md.append("")
    md += _claims(data, datasets, kinds)
    return "\n".join(md) + "\n", data


def read_depth_order_e11(t3_zip, t3_dav2):
    """E11 spec 6.3: {VRD dataset: T3 verdict} with ZipDepth (E6) and with DAV2 -> (status, text)."""
    miss = es._missing(t3_dav2, es.VRD_SETS)
    if miss:
        return "incomplete", f"the DAV2 front / back test needs {', '.join(miss)}"
    dav2_yes = all(t3_dav2[d] == "yes" for d in es.VRD_SETS)
    zip_yes = all(t3_zip.get(d) == "yes" for d in es.VRD_SETS)
    detail = ", ".join(f"{d}: ZipDepth {t3_zip.get(d)}, DAV2 {t3_dav2[d]}" for d in es.VRD_SETS)
    if dav2_yes and not zip_yes:
        return "only with DAV2", ("the front / back gain beyond the 2D box appears only with a depth model that "
                                  "separates front and back (DAV2): link 3 of the chain is rewritten as a positive "
                                  f"result ({detail})")
    if not dav2_yes:
        return "not with either", f"depth does not help front / back relations with either depth model ({detail})"
    return "with both", f"depth helps front / back relations beyond the box with both depth models ({detail})"


def _claims(data, datasets, kinds):
    v = lambda st: (st or {}).get("verdict")  # noqa: E731
    box, order, nobox, order_dav2, t3_zip = {}, {}, {}, {}, {}
    for ds in datasets:
        d = data.get(ds) or {}
        if d.get("box_question"):
            box[ds] = (v(d["box_question"]["q1"]), v(d["box_question"]["q2"]))
        do = d.get("depth_order") or {}
        if "T3" in do and "T4" in do:
            order[ds] = (v(do["T3"]), v(do["T4"]), do["T3_in_image"])
            t3_zip[ds] = v(do["T3"])
        if "T1" in do and "T2" in do:
            nobox[ds] = (v(do["T1"]), v(do["T2"]))
        dd = d.get("depth_order_dav2") or {}
        if "T3" in dd and "T4" in dd:
            order_dav2[ds] = (v(dd["T3"]), v(dd["T4"]), dd["T3_in_image"])
    lines = []
    if any(kinds.get(d) == "vrd" for d in datasets):
        lines += [("Box question", read_box_question(box)), ("Front / back with the box (T3, T4)",
                                                             read_depth_order(order))]
    if nobox:
        lines.append(("Front / back without the box (T1, T2)", read_depth_order_nobox(nobox)))
    if order_dav2:
        lines.append(("Front / back with the box, DAV2 (T3, T4; E11)", read_depth_order(order_dav2)))
        lines.append(("ZipDepth vs DAV2 on front / back (E11 spec 6.3)",
                      read_depth_order_e11(t3_zip, {k: x[0] for k, x in order_dav2.items()})))
    if not lines:
        return []
    return ["## Readings (pre-registered rules, spec 6.2 and 6.4)", ""] + [
        f"- **{name}: {st}**: {text}" for name, (st, text) in lines] + [""]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e3/ (<root>/<dataset>/<cell>/)")
    p.add_argument("--data-root", required=True, help="folder with <dataset>/relation_category.tsv")
    p.add_argument("--datasets", nargs="+", default=None, help="default: every scene graph folder under --root")
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None, help="output prefix (.md and .json)")
    a = p.parse_args(argv)
    datasets = a.datasets or [d for d in MMSG_SETS if os.path.isdir(os.path.join(a.root, d))]
    md, data = summarize(a.root, a.data_root, datasets, n_boot=a.n_boot)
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
