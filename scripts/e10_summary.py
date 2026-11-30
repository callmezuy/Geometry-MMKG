"""
E10: is the depth gain on the scene graphs a co-location cue? (RESEARCH_PLAN P6.0;
docs/superpowers/specs/2026-11-29-e10-co-location-design.md, rules fixed before any E10 number was computed.)
The hypothesis came from the per-relation numbers of E6 (larger depth gain on contact relations); E10 tests it with
quantities nobody has looked at: the depth gap of a pair, and the gain against that gap WITHIN a relation.

* gap(h, t) = mean over the 9 cells of |s_h - s_t|, s = ent_depth_stats.pt (3 x 3 grid of the per-image normalised
  ZipDepth map, raw values); triples with an end without an image are dropped (their rows are fill vectors).
* M1 (data only, train triples): gap of the true pairs vs a random other box of the same image and a random box of
  another image; median gap of the true pairs per relation. Reported only.
* M2 (main test, test triples, every seed): d = RR_A - RR_B per triple, q = percentile rank of the gap within the
  triple's relation (relations with >= 100 test triples), beta = slope of d on q with relation fixed effects,
  95% CI by a bootstrap stratified by relation. Verdict: "yes" (beta < 0 and the CI excludes 0 in every seed),
  "reverse" (mirrored), "unclear".
* M3 (reported only): Spearman rho over relations between the train median gap (M1) and the E6 per-relation delta.
  python scripts/e10_summary.py --root results/geometry-e3 --data-root data --e6 experiment_results/e6_summary.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import e3_summary as es  # noqa: E402

MIN_REL = 100
PAIRS = {"vrd": [("depth_stats_only", "no_depth", "main: depth"), ("box_grid9", "box", "depth beyond the box")],
         "vg": [("depth_stats_only", "no_depth", "main: depth")]}
MAIN_PAIR = "depth_stats_only - no_depth"
MAX_CELLS = 20_000_000          # bootstrap chunk x triples kept in memory at once
PARTNER_TRIES = 64


# ---------------------------------------------------------------- data
def gap(s, h, t):
    """Mean over the cells of |s_h - s_t| (spec 5.1)."""
    return np.abs(s[h] - s[t]).mean(axis=1)


def gap_of_means(s, h, t):
    """|mean(s_h) - mean(s_t)| (secondary, reported only)."""
    return np.abs(s[h].mean(axis=1) - s[t].mean(axis=1))


def with_image(mask, h, t):
    keep = np.asarray(mask)[h] & np.asarray(mask)[t]
    return keep, int((~keep).sum())


def entity_images(data_root, ds):
    """Image id of every entity: from the entity names on the VRD sets, from VG-SGG.h5 on Spatial-VG (-1: none)."""
    if ds == "Spatial-VG":
        import h5py
        with h5py.File(os.path.join(data_root, ds, "VG-SGG.h5"), "r") as h:
            n = h["boxes_1024"].shape[0]
            fb, lb = h["img_to_first_box"][:], h["img_to_last_box"][:]
        img = np.full(n, -1, np.int64)
        for i, (a, b) in enumerate(zip(fb, lb)):
            if a >= 0:
                img[a:b + 1] = i
        return img
    from core.data_engineering.fast_dataset import entity_image_ids
    ids = entity_image_ids(os.path.join(data_root, ds))
    if ids is None:
        raise ValueError(f"{ds}: no image ids")
    return ids.numpy()


def load_depth(data_root, ds):
    import torch
    s = torch.load(os.path.join(data_root, ds, "ent_depth_stats.pt"), weights_only=True).double().numpy()
    mask = torch.load(os.path.join(data_root, ds, "ent_img_mask.pt"), weights_only=True).numpy().astype(bool)
    if len(s) != len(mask):
        raise ValueError(f"{ds}: {len(s)} depth rows vs {len(mask)} mask rows")
    return s, mask


def train_triples(data_root, ds):
    from core.data_engineering.fast_dataset import load_triples
    return load_triples(os.path.join(data_root, ds), "train").numpy()


def random_partners(h, t, img, mask, same_image, seed=es.BOOT_SEED):
    """One random partner per triple: an entity with an image in the image of h, other than h and t (same_image),
    or an entity with an image in another image; -1 when the image of h has no such entity."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(mask & (img >= 0))
    out = np.full(len(h), -1, np.int64)
    if same_image:
        order = pool[np.argsort(img[pool], kind="stable")]
        starts = np.searchsorted(img[order], img[h], side="left")
        ends = np.searchsorted(img[order], img[h], side="right")
        size = ends - starts
        # candidates other than h and t: the pool of the image minus h and t when they are in it
        in_pool = mask & (img >= 0)
        eligible = size - in_pool[h] - (in_pool[t] & (img[t] == img[h]) & (t != h))
        todo = np.flatnonzero(eligible > 0)
        for _ in range(PARTNER_TRIES):
            if not len(todo):
                break
            p = order[starts[todo] + rng.integers(0, size[todo])]
            ok = (p != h[todo]) & (p != t[todo])
            out[todo[ok]] = p[ok]
            todo = todo[~ok]
        if len(todo):
            raise RuntimeError(f"{len(todo)} triples found no same-image partner in {PARTNER_TRIES} draws")
        return out
    todo = np.arange(len(h))
    for _ in range(PARTNER_TRIES):
        if not len(todo):
            break
        p = pool[rng.integers(0, len(pool), len(todo))]
        ok = img[p] != img[h[todo]]
        out[todo[ok]] = p[ok]
        todo = todo[~ok]
    return out


# ---------------------------------------------------------------- statistics
def within_rank(g, rel):
    """Percentile rank of g within each relation: 0 = smallest, 1 = largest, ties get the average rank."""
    from scipy.stats import rankdata
    q = np.zeros(len(g))
    for r in np.unique(rel):
        idx = np.flatnonzero(rel == r)
        q[idx] = 0.5 if len(idx) == 1 else (rankdata(g[idx]) - 1) / (len(idx) - 1)
    return q


def big_relations(rel, min_n=MIN_REL):
    u, c = np.unique(rel, return_counts=True)
    return np.isin(rel, u[c >= min_n])


def _demean(x, rel):
    u, inv = np.unique(rel, return_inverse=True)
    return x - (np.bincount(inv, weights=x) / np.bincount(inv))[inv]


def slope(d, q, rel):
    """OLS slope of d on q with relation fixed effects."""
    dm, qm = _demean(np.asarray(d, float), rel), _demean(np.asarray(q, float), rel)
    return float((dm * qm).sum() / (qm * qm).sum())


def slope_bootstrap(d, q, rel, n_boot=es.N_BOOT, seed=es.BOOT_SEED, chunk=None):
    """(beta, lo, hi): resampling within each relation, one generator per relation
    (SeedSequence(seed).spawn(n relations), relations in sorted order), so the result does not depend on chunk."""
    d, q, rel = np.asarray(d, float), np.asarray(q, float), np.asarray(rel)
    rels = np.unique(rel)
    members = [np.flatnonzero(rel == r) for r in rels]
    gens = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(rels))]
    sizes = np.array([len(m) for m in members])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    n = int(sizes.sum())
    chunk = chunk or max(1, min(es.BOOT_CHUNK, MAX_CELLS // max(n, 1)))
    boots = []
    for i in range(0, n_boot, chunk):
        c = min(chunk, n_boot - i)
        idx = np.concatenate([m[g.integers(0, len(m), size=(c, len(m)))] for m, g in zip(members, gens)], axis=1)
        db, qb = d[idx], q[idx]
        dm = db - np.repeat(np.add.reduceat(db, starts, axis=1) / sizes, sizes, axis=1)
        qm = qb - np.repeat(np.add.reduceat(qb, starts, axis=1) / sizes, sizes, axis=1)
        boots.append((dm * qm).sum(axis=1) / (qm * qm).sum(axis=1))
    lo, hi = np.percentile(np.concatenate(boots), [2.5, 97.5])
    return slope(d, q, rel), float(lo), float(hi)


def spearman_bootstrap(x, y, n_boot=es.N_BOOT, seed=es.BOOT_SEED):
    """Spearman rho over items and a bootstrap CI over items (resampled with replacement)."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        boots.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return rho, float(lo), float(hi)


# ---------------------------------------------------------------- readings (spec 6)
def m2_verdict(betas, cis):
    b = np.asarray(betas, float)
    lo = np.array([c[0] for c in cis])
    hi = np.array([c[1] for c in cis])
    if (b < 0).all() and (hi < 0).all():
        return "yes"
    if (b > 0).all() and (lo > 0).all():
        return "reverse"
    return "unclear"


M2_TEXT = {
    "co-location (all three)": "within a relation, depth helps more when the two objects lie at nearly the same depth: "
                               "depth acts as a co-location cue",
    "co-location (VRD sets)": "within a relation, depth helps more when the two objects lie at nearly the same depth "
                              "(both VRD sets); Spatial-VG (1 seed) reported separately",
    "inconsistent": "inconsistent: reported per set, no mechanism is written",
    "not supported": "the co-location hypothesis is not supported: the small depth gain on the scene graphs is not "
                     "explained",
    "reverse": "against the hypothesis: depth helps more when the two objects lie far apart in depth",
}


def read_m2(v):
    """{dataset: verdict of the main pair} -> (status, text), spec 6.2."""
    miss = es._missing(v, es.VRD_SETS)
    if miss:
        return "incomplete", f"M2 needs {', '.join(miss)}"
    vrd = [v[d] for d in es.VRD_SETS]
    if "reverse" in vrd:
        st = "reverse"
    elif all(x == "yes" for x in vrd):
        st = "co-location (all three)" if v.get("Spatial-VG") == "yes" else "co-location (VRD sets)"
    elif vrd.count("yes") == 1:
        st = "inconsistent"
    else:
        st = "not supported"
    return st, f"{M2_TEXT[st]} (" + ", ".join(f"{d} {v[d]}" for d in v) + ")"


def relation_deltas(e6, ds, pair, min_n=MIN_REL):
    rel = ((e6 or {}).get(ds) or {}).get("relations") or {}
    return {k: r["pairs"][pair]["mean"] for k, r in rel.items() if r["n"] >= min_n and pair in r["pairs"]}


# ---------------------------------------------------------------- summary
def _relation_names(data_root, ds):
    from e6_summary import read_categories
    return {i: name for i, (name, _) in read_categories(data_root, ds).items()}


def _q(x):
    return {"median": float(np.median(x)), "mean": float(np.mean(x)), "n": int(len(x))}


def summarize(e3_root, data_root, datasets, e6, cells=None, seeds=None, kinds=None, n_boot=es.N_BOOT,
              min_rel=MIN_REL):
    import e3_cells
    cells = cells or e3_cells.CELLS
    seeds = seeds or e3_cells.SEEDS
    kinds = kinds or es.KINDS
    md, data = [], {}
    for ds in datasets:
        kind = kinds[ds]
        if kind == "mmkg":
            raise ValueError(f"{ds}: E10 runs on the scene graphs only")
        planned = tuple(seeds[ds])
        s, mask = load_depth(data_root, ds)
        img = entity_images(data_root, ds)
        names = _relation_names(data_root, ds)
        d = {"m1": {}, "m2": {}, "m3": {}}
        data[ds] = d
        md += [f"## E10 `{ds}` ({len(planned)} seed{'s' if len(planned) > 1 else ''})", ""]

        # M1: data only, train triples
        tr = train_triples(data_root, ds)
        keep, dropped = with_image(mask, tr[:, 0], tr[:, 2])
        h, r, t = tr[keep, 0], tr[keep, 1], tr[keep, 2]
        g_true = gap(s, h, t)
        same = random_partners(h, t, img, mask, same_image=True)
        other = random_partners(h, t, img, mask, same_image=False)
        ok = same >= 0
        g_same, g_other = gap(s, h[ok], same[ok]), gap(s, h, other)
        d["m1"] = {"n_true": int(len(h)), "n_dropped_no_image": dropped, "true": _q(g_true), "same_image": _q(g_same),
                   "other_image": _q(g_other), "n_same_image_skipped": int((~ok).sum()),
                   "p_true_below_same": float(np.mean(g_true[ok] < g_same)),
                   "true_gap_of_means": _q(gap_of_means(s, h, t)), "per_relation": {}}
        for rid in np.unique(r):
            sel = r == rid
            if sel.sum() >= min_rel:
                d["m1"]["per_relation"][names.get(int(rid), str(rid))] = {"n": int(sel.sum()),
                                                                          "median_gap": float(np.median(g_true[sel]))}
        m1 = d["m1"]
        md += ["### M1: depth gap of the pairs (train triples, data only; reported only)", "",
               "| Pairs | n | Median gap | Mean gap |", "|---|---|---|---|",
               f"| true pairs | {m1['true']['n']} | {m1['true']['median']:.4f} | {m1['true']['mean']:.4f} |",
               f"| random box, same image | {m1['same_image']['n']} | {m1['same_image']['median']:.4f} | "
               f"{m1['same_image']['mean']:.4f} |",
               f"| random box, other image | {m1['other_image']['n']} | {m1['other_image']['median']:.4f} | "
               f"{m1['other_image']['mean']:.4f} |", "",
               f"True gap below the same-image partner's in {m1['p_true_below_same']:.3f} of the triples; "
               f"{m1['n_dropped_no_image']} train triples dropped (an end without an image), "
               f"{m1['n_same_image_skipped']} without a same-image partner.", "",
               "| Relation (train ≥ 100) | n | Median gap of the true pairs |", "|---|---|---|"]
        md += [f"| {k} | {v['n']} | {v['median_gap']:.4f} |"
               for k, v in sorted(m1["per_relation"].items(), key=lambda kv: kv[1]["median_gap"])]
        md.append("")

        # M2: test triples, every seed
        pairs = [p for p in PAIRS[kind] if p[0] in cells[ds] and p[1] in cells[ds]]
        loaded = {c: es.load_cell(os.path.join(e3_root, ds), c) for c in {x for p in pairs for x in p[:2]}}
        md += ["### M2: gain against the depth gap within a relation (main test)", "",
               "| Pair | β per seed [95% CI] | Verdict | Δ MRR by gap tercile (low / mid / high), mean over seeds | "
               "`no_depth`-side slope (difficulty) | Triples used |", "|---|---|---|---|---|---|"]
        for a, b, label in pairs:
            ca, cb = loaded.get(a), loaded.get(b)
            if not ca or not cb or tuple(sorted(ca["seeds"])) != planned or tuple(sorted(cb["seeds"])) != planned:
                md.append(f"| `{a}` − `{b}` | incomplete (needs seeds {list(planned)} of both) | | | | |")
                continue
            keys = ca["seeds"][planned[0]]["keys"]
            for c in (ca, cb):
                for sd in planned:
                    if not np.array_equal(c["seeds"][sd]["keys"], keys):
                        raise ValueError(f"{ds}: the test triples differ between cells / seeds")
            kimg, dropped = with_image(mask, keys[:, 0], keys[:, 2])
            big = big_relations(keys[:, 1], min_rel) & kimg
            big &= big_relations(np.where(big, keys[:, 1], -1), min_rel)    # >= min_rel after dropping
            hh, rr_, tt = keys[big, 0], keys[big, 1], keys[big, 2]
            gq = gap(s, hh, tt)
            q = within_rank(gq, rr_)
            per, terc, diff = {}, [], []
            for sd in planned:
                dd = ca["seeds"][sd]["rr"][big] - cb["seeds"][sd]["rr"][big]
                beta, lo, hi = slope_bootstrap(dd, q, rr_, n_boot)
                per[sd] = {"beta": beta, "lo": lo, "hi": hi}
                terc.append([float(dd[(q >= x) & (q < y)].mean()) for x, y in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))])
                diff.append(slope(cb["seeds"][sd]["rr"][big], q, rr_))
            v = m2_verdict([per[x]["beta"] for x in planned], [(per[x]["lo"], per[x]["hi"]) for x in planned])
            tm = np.mean(terc, axis=0)
            d["m2"][f"{a} - {b}"] = {"label": label, "seeds": per, "verdict": v, "terciles": tm.tolist(),
                                    "b_side_slope": float(np.mean(diff)), "n_used": int(big.sum()),
                                    "n_dropped_no_image": dropped}
            md.append(f"| `{a}` − `{b}` ({label}) | " + " / ".join(
                f"{per[x]['beta']:+.4f} [{per[x]['lo']:+.4f}, {per[x]['hi']:+.4f}]" for x in planned)
                + f" | **{v}** | {tm[0]:+.4f} / {tm[1]:+.4f} / {tm[2]:+.4f} | {np.mean(diff):+.4f} | "
                f"{int(big.sum())} ({dropped} without an image) |")
        md.append("")

        # M3: across relations (reported only)
        md += ["### M3: train median gap vs E6 per-relation Δ (reported only)", "",
               "| Pair | Relations | Spearman ρ [95% CI] |", "|---|---|---|"]
        for a, b, _ in pairs:
            key = f"{a} - {b}"
            deltas = relation_deltas(e6, ds, key, min_rel)
            common = sorted(set(deltas) & set(m1["per_relation"]))
            if len(common) < 3:
                md.append(f"| `{a}` − `{b}` | {len(common)} | too few |")
                continue
            rho, lo, hi = spearman_bootstrap([m1["per_relation"][k]["median_gap"] for k in common],
                                             [deltas[k] for k in common], n_boot)
            d["m3"][key] = {"n_relations": len(common), "rho": rho, "lo": lo, "hi": hi}
            md.append(f"| `{a}` − `{b}` | {len(common)} | {rho:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        md.append("")
    main = {ds: data[ds]["m2"][MAIN_PAIR]["verdict"] for ds in datasets if MAIN_PAIR in data[ds]["m2"]}
    st, text = read_m2(main)
    box = {ds: data[ds]["m2"]["box_grid9 - box"]["verdict"] for ds in datasets if "box_grid9 - box" in data[ds]["m2"]}
    md += ["## Readings (pre-registered rules, spec 6)", "", f"- **Main pair `{MAIN_PAIR}`: {st}**: {text}"]
    if box:
        md.append("- **With the box given (`box_grid9 − box`, same rule, does not change the main reading)**: "
                  + ", ".join(f"{k} {v}" for k, v in box.items()))
    md.append("")
    return "\n".join(md) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of geometry-e3/ (<root>/<dataset>/<cell>/)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--e6", required=True, help="experiment_results/e6_summary.json")
    p.add_argument("--datasets", nargs="+", default=None, help="default: every scene graph folder under --root")
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None, help="output prefix (.md and .json)")
    a = p.parse_args(argv)
    datasets = a.datasets or [d for d in es.VRD_SETS + ("Spatial-VG",) if os.path.isdir(os.path.join(a.root, d))]
    with open(a.e6, encoding="utf-8") as f:
        e6 = json.load(f)
    md, data = summarize(a.root, a.data_root, datasets, e6, n_boot=a.n_boot)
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
