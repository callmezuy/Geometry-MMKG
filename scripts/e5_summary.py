"""
E5 summary of the baselines NativE, SNAG and MoMoK (RESEARCH_PLAN E5; docs/superpowers/specs/2026-12-03-baseline-tune-design.md
section 6, rule fixed before the tune). Reads <root>/<baseline>-e3/<dataset>/<scenario>/ (cell.json, ranks_<stem>.csv per
seed) and, for a chosen run that was reused, the rank file named by `test_ranks` in its tune record.

* Pair `dmean - control` on every dataset, and `dstat - control` for NativE on Spatial-VRD-Trans: per seed (same seed, same
  test triples) e3_summary.pair_stats, verdict e3_summary.verdict. Seeds: 42 plus baseline_tune.OFFICIAL_SEEDS (MKG-Y: 42).
* C2 (+D mean - Control on FB15k-237-IMG and MKG-Y): any "yes" -> narrow C2; none "yes" and none "unclear" -> C2 extends
  (a "yes (negative)" is noted separately); else not refuted. VRD-Trans +D mean: reported only.
* NativE +Dstat - Control on Spatial-VRD-Trans (RESEARCH_PLAN 3.2 point 4, one dataset): "yes" -> C3 extends to NativE;
  "yes (negative)" -> C3 stays GeometryMMKG only; otherwise not refuted. A missing file is reported as "missing", never raised.
  python scripts/e5_summary.py --root <dir> --baseline native --out e5_native
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_tune as bt  # noqa: E402
import e3_summary as e3  # noqa: E402

SEED = 42
MMKG = ("FB15k-237-IMG", "MKG-Y")
VRD = "Spatial-VRD-Trans"
LABELS = ("equal", "yes", "yes (negative)", "unclear")


def seeds_of(dataset):
    return (SEED,) + tuple(bt.OFFICIAL_SEEDS[dataset])


def read_c2(verdicts_fb, verdict_mkgy):
    """Spec section 6: any "yes" -> "narrow C2"; none "yes" and none "unclear" -> "C2 extends"; else "not refuted".
    A verdict that is not one of the four labels (e.g. "missing") and no "yes" -> "incomplete"."""
    v = (verdicts_fb, verdict_mkgy)
    if "yes" in v:
        return "narrow C2"
    if any(x not in LABELS for x in v):
        return "incomplete"
    if "unclear" not in v:
        return "C2 extends"
    return "not refuted"


def read_dstat(verdict):
    """RESEARCH_PLAN 3.2 point 4 on the one dataset Spatial-VRD-Trans."""
    if verdict == "yes":
        return "C3 extends to NativE"
    if verdict == "yes (negative)":
        return "C3 stays GeometryMMKG only"
    if verdict in LABELS:
        return "not refuted"
    return "incomplete"


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _tune_record(root, baseline, cell, seed):
    d = os.path.join(root, f"{baseline}-tune", cell["dataset"], cell["scenario"], cell["config_tag"])
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if fn.startswith("record_") and fn.endswith(f"_seed{seed}.json"):
            return _json(os.path.join(d, fn))
    return None


def rank_paths(root, baseline, dataset, scenario):
    """({seed: path}, cell or None, [problems]); a path is only listed when the file exists."""
    cdir = os.path.join(root, f"{baseline}-e3", dataset, scenario)
    cpath = os.path.join(cdir, "cell.json")
    if not os.path.exists(cpath):
        return {}, None, [f"{dataset}/{scenario}: cell.json missing"]
    cell = _json(cpath)
    B = cell["budget"]
    found, problems = {}, []
    for seed in seeds_of(dataset):
        if seed == SEED and cell.get("reused"):
            rec = _tune_record(root, baseline, cell, seed)
            rel = (rec or {}).get("test_ranks") or cell.get("test_ranks")
            path = os.path.join(root, rel) if rel else None
        else:
            if seed == SEED:   # the runner's test spec: the chosen run's own epochs
                ep = cell["epochs"]
            elif "formal_epochs" in cell:   # written by finalize_cell (baseline_tune.final_choice)
                ep = cell["formal_epochs"]
            else:
                ep = cell["epochs"] if cell["epochs"] in (B, 2 * B) and not cell.get("reused") else B
            # an AUTHOR_ONLY cell has no tune budget, so the runner always writes the epoch suffix
            tag = bt.config_tag(baseline, cell["lr"], cell["axis2"], ep,
                                None if (baseline, dataset) in bt.AUTHOR_ONLY else B)
            path = os.path.join(cdir, f"ranks_{baseline}_{dataset}_{scenario}_{tag}_seed{seed}.csv")
        if path and os.path.exists(path):
            found[seed] = path
        else:
            problems.append(f"{dataset}/{scenario} seed {seed}: rank file missing")
    return found, cell, problems


def _load(paths):
    keys, rr = {}, {}
    for s, p in paths.items():
        keys[s], rr[s] = e3._rr(p)
    return keys, rr


def pair(root, baseline, dataset, a, b, n_boot=e3.N_BOOT):
    """Stats of scenario a - scenario b on one dataset: {"verdict": ..., ...} or {"verdict": "missing"|"mismatch", ...}."""
    pa, _, qa = rank_paths(root, baseline, dataset, a)
    pb, _, qb = rank_paths(root, baseline, dataset, b)
    if qa or qb:
        return {"verdict": "missing", "problems": qa + qb}
    ka, ra = _load(pa)
    kb, rb = _load(pb)
    for s in ra:
        if not np.array_equal(ka[s], kb[s]):
            return {"verdict": "mismatch", "problems": [f"{dataset} seed {s}: {a} and {b} have other test triples"]}
    return e3.pair_stats(ra, rb, n_boot)


def summarize(root, baseline, datasets, n_boot=e3.N_BOOT):
    """dict(datasets={ds: {pair name: stats}}, c2, dstat, markdown)."""
    data = {}
    for ds in datasets:
        scs = bt.CELLS[baseline].get(ds, ())
        data[ds] = {}
        for sc, name in (("dmean", "dmean - control"), ("dstat", "dstat - control")):
            if sc in scs:
                data[ds][name] = pair(root, baseline, ds, sc, "control", n_boot)
    verdict_of = lambda ds, n: (data.get(ds, {}).get(n) or {}).get("verdict", "missing")  # noqa: E731
    out = {"datasets": data, "c2": None, "dstat": None}
    md = [f"## E5 `{baseline}` (test; paired bootstrap per seed, rule of spec section 6)", "",
          "| Dataset | Pair | Mean Δ MRR | Δ per seed [95% CI] | Verdict |", "|---|---|---|---|---|"]
    for ds, pairs in data.items():
        for name, st in pairs.items():
            if "seeds" not in st:
                md.append(f"| {ds} | `{name}` | | {'; '.join(st.get('problems', []))} | **{st['verdict']}** |")
                continue
            seeds = " / ".join(f"{v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for _, v in sorted(st["seeds"].items()))
            md.append(f"| {ds} | `{name}` | {st['mean']:+.4f} | {seeds} | **{st['verdict']}** |")
    md.append("")
    if all(d in data for d in MMKG):
        fb, mk = (verdict_of(d, "dmean - control") for d in MMKG)
        out["c2"] = {"FB15k-237-IMG": fb, "MKG-Y": mk, "reading": read_c2(fb, mk)}
        note = " (a \"yes (negative)\" dataset: depth makes the baseline worse)" if "yes (negative)" in (fb, mk) else ""
        md.append(f"- **C2** (FB15k-237-IMG {fb}, MKG-Y {mk}): {out['c2']['reading']}{note}")
    if VRD in data and "dmean - control" in data[VRD]:
        md.append(f"- +D mean on {VRD}: {verdict_of(VRD, 'dmean - control')} (reported only)")
    if baseline == "native" and VRD in data and "dstat - control" in data[VRD]:
        v = verdict_of(VRD, "dstat - control")
        out["dstat"] = {"verdict": v, "reading": read_dstat(v)}
        md.append(f"- **NativE +Dstat − Control on {VRD}** ({v}): {out['dstat']['reading']}")
    out["markdown"] = "\n".join(md) + "\n"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="folder mirroring the results repo (<baseline>-e3/..., <baseline>-tune/...)")
    p.add_argument("--baseline", required=True, choices=sorted(bt.SPECS))
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--n-boot", type=int, default=e3.N_BOOT)
    p.add_argument("--out", default=None, help="output prefix (.md and .json)")
    a = p.parse_args(argv)
    r = summarize(a.root, a.baseline, a.datasets or list(bt.CELLS[a.baseline]), a.n_boot)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(r["markdown"])
    if a.out:
        with open(a.out + ".md", "w", encoding="utf-8", newline="\n") as f:
            f.write(r["markdown"])
        with open(a.out + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump({k: v for k, v in r.items() if k != "markdown"}, f, indent=2)


if __name__ == "__main__":
    main()
