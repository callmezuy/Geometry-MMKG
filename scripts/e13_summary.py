"""
E13 summary (RESEARCH_PLAN P6.0 E13; docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.2, 7.3, 11; rules
fixed before the runs). Reads scripts/depth_probe.py outputs (valid only, the test split is never read).

granularity: the probe of the n x n depth grids (scripts/depth_stats.py --cells) with the feature sets
text+rgb (reference) and text+rgb+<p><c>, p = z (ZipDepth) or d (DAV2), c = 1, 4, 9, 16, 25 numbers:

  python scripts/depth_probe.py --feature-sets text+rgb text+rgb+z1 ... text+rgb+d25 \
      --extra z1=<grids.pt>:grid1 ... d25=<grids_dav2.pt>:grid25 --out experiment_results/e13_granularity
  python scripts/e13_summary.py granularity experiment_results/e13_granularity_mlp.json --out experiment_results/e13_granularity

Gate 7.3 (ZipDepth only; DAV2 is reported): per task (front, rel52) the gain of K numbers over 9 is the mean over the
probe seeds of the paired per-seed difference (same seeds, same pairs, same hold-out); K = the one of 16, 25 with
the larger mean gain (the smaller on a tie). The task passes if its gain >= threshold (front 0.02, rel52 0.005;
EPS absorbs float noise of the accuracies) and every per-seed difference of that K is > 0. The gate passes if
either task passes. n* = K of the passing task; if both pass with different K, K of rel52 (the task closest to the
link prediction, spec section 11). No pass: "9 số là đủ" at probe level, the curve goes to the appendix.
"""
import argparse
import json
import sys

import numpy as np

CELLS = (1, 4, 9, 16, 25)
MODELS = {"zipdepth": "z", "dav2": "d"}
TASKS = ("rel52", "front", "vertical", "horizontal")
METRIC = {"rel52": "all"}                       # binary tasks: "acc"
THRESHOLD = {"front": 0.02, "rel52": 0.005}
FINER = (16, 25)
EPS = 1e-9


def _scores(probe, task, fs):
    """Per-seed accuracy of a feature set; KeyError naming the feature set if it is not in the probe."""
    sets = probe["tasks"][task]["feature_sets"]
    if fs not in sets:
        raise KeyError(f"{task}: feature set {fs} not in the probe output")
    return np.asarray(sets[fs][METRIC.get(task, "acc")]["per_seed"], dtype=np.float64)


def _fs(prefix, cells):
    return f"text+rgb+{prefix}{cells}"


def granularity_gate(probe, model="zipdepth"):
    """Pre-registered gate 7.3 on the probe of one depth model (the gate itself uses ZipDepth)."""
    p = MODELS[model]
    tasks = {}
    for task, thr in THRESHOLD.items():
        base = _scores(probe, task, _fs(p, 9))
        cand = []
        for k in FINER:
            d = _scores(probe, task, _fs(p, k)) - base
            cand.append((float(d.mean()), -k, k, d))
        gain, _, k, d = max(cand, key=lambda c: (c[0], c[1]))
        positive = bool((d > 0).all())
        tasks[task] = {"cells": k, "gain": gain, "per_seed": [float(x) for x in d], "threshold": thr,
                       "all_seeds_positive": positive, "passed": bool(gain >= thr - EPS and positive),
                       "gains": {c[2]: c[0] for c in cand}}
    passing = [t for t in THRESHOLD if tasks[t]["passed"]]
    if not passing:
        n_star = None
        reading = ("9 số là đủ (mức probe): lưới 16 / 25 số không thêm đủ so với 9 số theo cổng 7.3; "
                   "đường cong 1 / 4 / 9 / 16 / 25 vào phụ lục")
    else:
        n_star = tasks["rel52"]["cells"] if "rel52" in passing else tasks[passing[0]]["cells"]
        reading = (f"qua cổng 7.3 ({', '.join(passing)}): chạy KGC `depth_stats_only` với lưới {n_star} số so với 9 số "
                   "(mục 7.4); mô hình chính vẫn giữ 9 số")
    return {"model": model, "tasks": tasks, "passed": bool(passing), "n_star": n_star, "reading": reading}


def curve(probe, model):
    p = MODELS[model]
    out = {}
    for task in TASKS:
        if task not in probe["tasks"]:
            continue
        row = {}
        for key, fs in [("text+rgb", "text+rgb")] + [(c, _fs(p, c)) for c in CELLS]:
            s = _scores(probe, task, fs)
            row[key] = {"mean": float(s.mean()), "std": float(s.std()), "per_seed": [float(x) for x in s]}
        out[task] = row
    return out


def summarize_granularity(probe):
    gate = granularity_gate(probe, "zipdepth")
    dav2 = granularity_gate(probe, "dav2")
    data = {"gate": gate, "dav2_reported": dav2, "curve": {m: curve(probe, m) for m in MODELS}}
    md = ["## E13 độ mịn của số độ sâu (probe, valid, Spatial-VRD)", "",
          f"Seed probe: {probe.get('args', {}).get('seeds')}. Độ chính xác top-1 (rel52: mọi cặp), trung bình ± độ lệch "
          "chuẩn qua seed.", ""]
    for m in MODELS:
        md += [f"### Đường cong {m}", "", "| Bài | text+rgb | " + " | ".join(f"+{c}" for c in CELLS) + " |",
               "|---|" + "---|" * (len(CELLS) + 1)]
        for task, row in data["curve"][m].items():
            md.append(f"| {task} | " + " | ".join(f"{row[k]['mean']:.4f} ± {row[k]['std']:.4f}"
                                               for k in ["text+rgb", *CELLS]) + " |")
        md.append("")
    md += ["### Cổng độ mịn 7.3 (ZipDepth quyết định; DAV2 chỉ báo)", "",
           "| Mô hình | Bài | K | Gain (K − 9) | Theo seed | Ngưỡng | Qua |", "|---|---|---|---|---|---|---|"]
    for name, g in (("zipdepth", gate), ("dav2 (báo)", dav2)):
        for task, t in g["tasks"].items():
            md.append(f"| {name} | {task} | {t['cells']} | {t['gain']:+.4f} | "
                      + ", ".join(f"{x:+.4f}" for x in t["per_seed"])
                      + f" | {t['threshold']:+.3f} | {'có' if t['passed'] else 'không'} |")
    md += ["", f"**Đọc theo luật 7.3:** {gate['reading']}.", ""]
    return "\n".join(md) + "\n", data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    g = sub.add_parser("granularity")
    g.add_argument("probe", help="scripts/depth_probe.py output (json)")
    g.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    with open(a.probe, encoding="utf-8") as f:
        probe = json.load(f)
    md, data = summarize_granularity(probe)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if a.out:
        with open(a.out + ".md", "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        with open(a.out + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump({**data, "source": a.probe}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
