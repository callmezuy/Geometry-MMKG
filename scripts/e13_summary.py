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

geo3d: the probe of the 3D tables (scripts/geo3d_stats.py) in one run, each set adding ONE table to its base:
with the box text+rgb+box(+z9 | +m9 | +gc | +gg), without it text+rgb(+z9 | +gc | +gg); z9 = ZipDepth grid9
(depth_stats_grids.pt:grid9, the table of the main model), m9 = m_grid9, gc = geo3d_cam, gg = geo3d_grav:

  python scripts/depth_probe.py --feature-sets text+rgb+box text+rgb+box+z9 text+rgb+box+m9 text+rgb+box+gc \
      text+rgb+box+gg text+rgb text+rgb+z9 text+rgb+gc text+rgb+gg \
      --extra z9=<grids.pt>:grid9 m9=<geo3d_tables.pt>:m_grid9 gc=<geo3d_tables.pt>:geo3d_cam \
      gg=<geo3d_tables.pt>:geo3d_grav --out experiment_results/e13_geo3d
  python scripts/e13_summary.py geo3d experiment_results/e13_geo3d_mlp.json --out experiment_results/e13_geo3d_summary

Gate 7.1: per task (front, rel52) the gain is the mean over the seeds of the paired per-seed difference
(text+rgb+box+gg) - (text+rgb+box+z9); the task passes if gain >= threshold (as 7.3, with EPS) and every per-seed
difference is > 0; the gate passes if either task passes. Steps m9 - z9 (metres), gc - m9 (intrinsics), gg - gc
(gravity), and the branch without the box, are reported only.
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


GEO_GATE = ("text+rgb+box+gg", "text+rgb+box+z9")
GEO_STEPS = {"metric (m9 - z9)": ("text+rgb+box+m9", "text+rgb+box+z9"),
             "intrinsics (gc - m9)": ("text+rgb+box+gc", "text+rgb+box+m9"),
             "gravity (gg - gc)": ("text+rgb+box+gg", "text+rgb+box+gc"),
             "no box: gg - z9": ("text+rgb+gg", "text+rgb+z9")}
GEO_SETS = ("text+rgb+box", "text+rgb+box+z9", "text+rgb+box+m9", "text+rgb+box+gc", "text+rgb+box+gg",
            "text+rgb", "text+rgb+z9", "text+rgb+gc", "text+rgb+gg")


def _paired(probe, task, a, b):
    d = _scores(probe, task, a) - _scores(probe, task, b)
    return {"gain": float(d.mean()), "per_seed": [float(x) for x in d], "all_seeds_positive": bool((d > 0).all())}


def geo3d_gate(probe):
    """Pre-registered gate 7.1 on the probe of the 3D tables."""
    tasks = {}
    for task, thr in THRESHOLD.items():
        t = _paired(probe, task, *GEO_GATE)
        tasks[task] = {**t, "threshold": thr, "passed": bool(t["gain"] >= thr - EPS and t["all_seeds_positive"])}
    passing = [t for t in THRESHOLD if tasks[t]["passed"]]
    if passing:
        reading = (f"qua cổng 7.1 ({', '.join(passing)}): chạy KGC `box_geo3d` − `box_grid9` và `geo3d` − "
                   "`depth_stats_only` trên Spatial-VRD và VRD-Trans (mục 7.2)")
    else:
        reading = ("thông tin 3D ước lượng (intrinsics và hướng trọng lực) không thêm gì ngoài box 2D và độ sâu tương "
                   "đối, ở mức probe; dừng E13 3D ở probe")
    return {"tasks": tasks, "passed": bool(passing), "reading": reading}


def summarize_geo3d(probe):
    gate = geo3d_gate(probe)
    table, steps = {}, {}
    for task in TASKS:
        if task not in probe["tasks"]:
            continue
        table[task] = {}
        for fs in GEO_SETS:
            s = _scores(probe, task, fs)
            table[task][fs] = {"mean": float(s.mean()), "std": float(s.std()), "per_seed": [float(x) for x in s]}
        steps[task] = {name: _paired(probe, task, a, b) for name, (a, b) in GEO_STEPS.items()}
    data = {"gate": gate, "table": table, "steps": steps}
    md = ["## E13 thông tin 3D (probe, valid, Spatial-VRD)", "",
          f"Seed probe: {probe.get('args', {}).get('seeds')}. Độ chính xác top-1 (rel52: mọi cặp), trung bình ± độ lệch "
          "chuẩn qua seed. z9 = 9 số ZipDepth (bảng của mô hình chính), m9 = 9 số độ sâu theo mét, gc = 3D trong hệ "
          "camera, gg = 3D trong hệ trọng lực.", "",
          "| Bài | " + " | ".join(GEO_SETS) + " |", "|---|" + "---|" * len(GEO_SETS)]
    for task, row in table.items():
        md.append(f"| {task} | " + " | ".join(f"{row[fs]['mean']:.4f} ± {row[fs]['std']:.4f}" for fs in GEO_SETS)
                  + " |")
    md += ["", "### Cổng 3D 7.1: (text+rgb+box+gg) − (text+rgb+box+z9)", "",
           "| Bài | Gain | Theo seed | Ngưỡng | Qua |", "|---|---|---|---|---|"]
    for task, t in gate["tasks"].items():
        md.append(f"| {task} | {t['gain']:+.4f} | " + ", ".join(f"{x:+.4f}" for x in t["per_seed"])
                  + f" | {t['threshold']:+.3f} | {'có' if t['passed'] else 'không'} |")
    md += ["", "### Từng bước (chỉ báo, không vào cổng)", "",
           "| Bài | " + " | ".join(GEO_STEPS) + " |", "|---|" + "---|" * len(GEO_STEPS)]
    for task, row in steps.items():
        md.append(f"| {task} | " + " | ".join(f"{row[n]['gain']:+.4f}" + (" (3/3 dương)" if row[n]["all_seeds_positive"]
                                                                          else "") for n in GEO_STEPS) + " |")
    md += ["", f"**Đọc theo luật 7.1:** {gate['reading']}.", ""]
    return "\n".join(md) + "\n", data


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
    for part in ("granularity", "geo3d"):
        g = sub.add_parser(part)
        g.add_argument("probe", help="scripts/depth_probe.py output (json)")
        g.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    with open(a.probe, encoding="utf-8") as f:
        probe = json.load(f)
    md, data = (summarize_granularity if a.part == "granularity" else summarize_geo3d)(probe)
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
