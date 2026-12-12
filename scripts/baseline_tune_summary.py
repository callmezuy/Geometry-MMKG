"""
Tune table of one cell (baseline, dataset, scenario) of the baseline tune (docs/superpowers/specs/2026-12-03-baseline-tune-design.md).
Reads only <root>/<dataset>/<scenario>/<config_tag>/record_*.json, where root is a local copy of <baseline>-tune/.
Lists every seed-42 run, the choice (highest valid MRR over baseline_tune.final_pool: the grid points at the budget, reusable
author runs and the convergence rerun of the grid choice), the edge-rule points still to run and the convergence rerun. Without an epoch budget for the (baseline, dataset) only the runs are listed.
  python scripts/baseline_tune_summary.py --root <dir> --baseline native [--datasets ...] [--scenarios ...] [--out prefix]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_tune as bt  # noqa: E402

SEED = 42


def load_records(root, dataset, scenario):
    """Seed-42 run records under <root>/<dataset>/<scenario>/*/record_*.json."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, dataset, scenario, "*", "record_*.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("seed", SEED) == SEED:
            out.append(r)
    return out


def summarize(root, baseline, dataset, scenario):
    """dict(runs, chosen, edge, rerun, budget, markdown)."""
    recs = load_records(root, dataset, scenario)
    B = bt.BUDGETS.get((baseline, dataset))
    title = f"### {baseline} {dataset} {scenario}"
    axis = bt.SPECS[baseline]["axis2"]
    out = {"runs": [], "chosen": None, "edge": [], "rerun": None, "budget": B}
    for r in sorted(recs, key=lambda r: (r["epochs"], r["lr"], r["axis2"])):
        out["runs"].append({"config_tag": r.get("config_tag"), "lr": r["lr"], "axis2": r["axis2"],
                            "epochs": r["epochs"], "best_epoch": r.get("best_epoch"),
                            "best_valid_mrr": r.get("best_valid_mrr"), "stopped_early": r.get("stopped_early"),
                            "reused": bool(r.get("reused"))})
    only = bt.AUTHOR_ONLY.get((baseline, dataset))
    if only is not None:
        run = bt.author_run(baseline, recs, only)
        pool = [run] if run else []
        note = f"not tuned: the authors' configuration only, at most {only} epochs"
    elif B is None:
        pool = []
        note = "no epoch budget for this (baseline, dataset) yet: runs listed, no choice"
    else:
        grid = bt.grid_records(recs, B)
        pool = bt.final_pool(baseline, recs, B)   # the same pool as the runner's test / formal choice
        top = bt.choose(grid)
        if top is not None:
            out["edge"] = bt.edge_points(baseline, [(r["lr"], r["axis2"]) for r in grid], (top["lr"], top["axis2"]))
            out["rerun"] = bt.convergence_rerun(top, recs, B)
        note = f"budget B = {B}"
    chosen = bt.choose(pool) if pool else None
    if chosen is not None:
        out["chosen"] = {k: chosen.get(k) for k in ("config_tag", "lr", "axis2", "epochs", "best_epoch",
                                                    "best_valid_mrr", "stopped_early")}
        out["chosen"]["reused"] = bool(chosen.get("reused"))
    md = [title, "", note, "", f"| config | lr | {axis} | epochs | best epoch | valid MRR | early stop | note |",
          "|---|---|---|---|---|---|---|---|"]
    for run in out["runs"]:
        is_ch = chosen is not None and run["config_tag"] == chosen.get("config_tag")
        notes = (["chosen"] if is_ch else []) + (["reused"] if run["reused"] else [])
        mrr = "–" if run["best_valid_mrr"] is None else f"{run['best_valid_mrr']:.4f}"
        md.append(f"| `{run['config_tag']}` | {run['lr']:g} | {run['axis2']:g} | {run['epochs']} | "
                  f"{run['best_epoch']} | {mrr} | {run['stopped_early']} | {', '.join(notes)} |")
    if not out["runs"]:
        md.append("| (no records) | | | | | | | |")
    md += ["", "Edge points to add: " + (", ".join(f"lr {e['lr']:g}, {axis} {e['axis2']:g} ({e['axis']} {e['edge']})"
                                                for e in out["edge"]) or "none"),
           f"Convergence rerun: {out['rerun'] if out['rerun'] else 'none'}"]
    out["markdown"] = "\n".join(md) + "\n"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="local copy of <baseline>-tune/")
    p.add_argument("--baseline", required=True, choices=sorted(bt.SPECS))
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--scenarios", nargs="+", default=None)
    p.add_argument("--out", default=None, help="output prefix (.md and .json)")
    a = p.parse_args(argv)
    cells = bt.CELLS[a.baseline]
    parts, data = [], {}
    for ds in a.datasets or list(cells):
        for sc in a.scenarios or cells.get(ds, ()):
            if sc not in cells.get(ds, ()):
                continue
            r = summarize(a.root, a.baseline, ds, sc)
            parts.append(r["markdown"])
            data[f"{ds}/{sc}"] = {k: v for k, v in r.items() if k != "markdown"}
    md = "\n".join(parts)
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
