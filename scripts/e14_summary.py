"""
E14 reading rules (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 8.1): place one MMKG dataset in cell
(a) / (b) / (c) / (d) of spec 5.1 from a scripts/e14_mmkg_probe.py output (MLP probe).

Gain of feature set A over B = mean over seeds of the per-seed accuracy difference (same pairs, holdout and seeds).
  "them"       : gain >= +0.005 and all 3 seeds positive (tolerance 1e-9, as the E13 gates);
  "khong_them" : |gain| < 0.005, unless the half-width of the 95 % paired bootstrap CI (valid pairs resampled, the 3
                 seeds pooled per pair, 10,000 draws) exceeds 0.01, then "chua_ro_thieu_do_chinh_xac";
  "chua_ro"    : otherwise.
Pairs: info_depth = depth − const, add_depth = text+rgb+depth − text+rgb, info_dstat = dstat − const, add_dstat =
text+rgb+dstat − text+rgb; rgb+depth − rgb and rgb+dstat − rgb are reported only.
Cells: (d) add_depth "them"; (b) add_dstat "them" and add_depth "khong_them" (if (a) holds too, it is kept as a flag);
(a) info_depth "them", add_depth "khong_them" and ridge R²(rgb -> depth) >= 0.5 ("a_text" when R² < 0.5); without the
dstat table the other cells wait for H2 ("cho_h2"); (c) neither table informative, or both "khong_them"; otherwise
"chua_ro".

  python scripts/e14_summary.py probe experiment_results/e14/mkgy_probe_mlp.json --out experiment_results/e14/mkgy_summary
"""
import argparse
import json
import os
import sys

import numpy as np

THR = 0.005
TOL = 1e-9
CI_HALF_MAX = 0.01
R2_MIN = 0.5
N_BOOT = 10000
BOOT_SEED = 0
BOOT_CHUNK = 500
PAIRS = {"info_depth": ("depth", "const"), "add_depth": ("text+rgb+depth", "text+rgb"),
         "info_dstat": ("dstat", "const"), "add_dstat": ("text+rgb+dstat", "text+rgb")}
REPORT_ONLY = {"rgb_depth": ("rgb+depth", "rgb"), "rgb_dstat": ("rgb+dstat", "rgb")}
LABELS = {"them": "thêm", "khong_them": "không thêm", "chua_ro": "chưa rõ",
          "chua_ro_thieu_do_chinh_xac": "chưa rõ (thiếu độ chính xác)"}
CELL_TEXT = {
    "a": "(a) H1: vector depth mang thông tin quan hệ, nhưng thông tin đó đã có trong RGB và text",
    "a_text": "(a) phần thông tin quan hệ của depth đã có trong text / RGB, dù RGB không đoán được phần lớn vector depth",
    "b": "(b) H2: bảng depth không qua DINO thêm được thông tin, vector DINO(depth) thì không → chạy KGC `img_dstat` "
         "(cổng 8.2)",
    "c": "(c) depth của ảnh một thực thể không mang thông tin quan hệ MMKG ngoài RGB / text → lời giải thích chuyển sang H3",
    "d": "(d) probe đọc được thông tin depth mà KGC không dùng (Δdepth E3 \"bằng\"): cách gộp hoặc chấm điểm không dùng được",
    "cho_h2": "chưa xếp được: cần bảng `dstat` của H2",
    "chua_ro": "chưa rõ",
}


def bootstrap_gain(ca, cb, n_boot=N_BOOT, seed=BOOT_SEED, chunk=BOOT_CHUNK):
    """95 % percentile CI of the gain (A − B) by resampling valid pairs; ca, cb: bool [seeds, pairs]."""
    d = (np.asarray(ca, np.float64) - np.asarray(cb, np.float64)).mean(0)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, n_boot, chunk):
        idx = rng.integers(0, len(d), size=(min(chunk, n_boot - i), len(d)))
        out.append(d[idx].mean(1))
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return float(lo), float(hi)


def gain_verdict(per_seed, ci):
    g = float(np.mean(per_seed))
    if g >= THR - TOL and all(x > 0 for x in per_seed):
        return "them"
    if abs(g) < THR:
        return "khong_them" if (ci[1] - ci[0]) / 2 <= CI_HALF_MAX + TOL else "chua_ro_thieu_do_chinh_xac"
    return "chua_ro"


def classify(v):
    """v: verdicts info_depth, add_depth, info_dstat, add_dstat (None when the dstat table was not probed) and
    r2_rgb_depth (ridge). Returns {"cell", "also_a"}."""
    a_ok = v["info_depth"] == "them" and v["add_depth"] == "khong_them"
    a_cell = None if not a_ok else ("a" if v["r2_rgb_depth"] is not None and v["r2_rgb_depth"] >= R2_MIN else "a_text")
    has_h = v.get("add_dstat") is not None
    if v["add_depth"] == "them":
        return {"cell": "d", "also_a": False}
    if has_h and v["add_dstat"] == "them" and v["add_depth"] == "khong_them":
        return {"cell": "b", "also_a": a_cell == "a"}
    if a_cell:
        return {"cell": a_cell, "also_a": False}
    if not has_h:
        return {"cell": "cho_h2", "also_a": False}
    if (v["info_depth"] != "them" and v["info_dstat"] != "them") or \
            (v["add_depth"] == "khong_them" and v["add_dstat"] == "khong_them"):
        return {"cell": "c", "also_a": False}
    return {"cell": "chua_ro", "also_a": False}


def _pair(res, corr, a, b, n_boot):
    fa, fb = res["feature_sets"][a], res["feature_sets"][b]
    per_seed = [x - y for x, y in zip(fa["per_seed"], fb["per_seed"])]
    ci = bootstrap_gain(corr[a], corr[b], n_boot=n_boot)
    return {"a": a, "b": b, "gain": float(np.mean(per_seed)), "per_seed": per_seed, "ci": list(ci),
            "verdict": gain_verdict(per_seed, ci)}


def summarize_probe(res, corr, n_boot=N_BOOT):
    have = set(res["feature_sets"])
    pairs = {k: _pair(res, corr, a, b, n_boot) for k, (a, b) in {**PAIRS, **REPORT_ONLY}.items()
             if a in have and b in have}
    for need in ("info_depth", "add_depth"):
        if need not in pairs:
            raise ValueError(f"the probe lacks the feature sets of {need}: {PAIRS[need]}")
    r2 = res.get("r2", {}).get("rgb:depth", {}).get("ridge", {}).get("r2")
    v = {k: (pairs[k]["verdict"] if k in pairs else None) for k in PAIRS}
    v["r2_rgb_depth"] = r2
    return {"data": res.get("data"), "n_valid": res.get("n_valid"), "pairs": pairs, "verdicts": v,
            "classification": classify(v), "r2": res.get("r2", {})}


def _md(s, res):
    lines = [f"## E14 probe quan hệ: {s['data']}", "",
             f"Cặp valid: {s['n_valid']}. Độ chính xác top-1, trung bình ± độ lệch chuẩn qua seed {res['args']['seeds']}.", "",
             "| Tập đặc trưng | Độ chính xác |", "|---|---|"]
    for fs, x in res["feature_sets"].items():
        lines.append(f"| {fs} | {x['mean']:.4f} ± {x['std']:.4f} |")
    lines += ["", "### Phép so (luật 8.1)", "", "| Cặp | Gain | Theo seed | KTC 95 % | Phán quyết |", "|---|---|---|---|---|"]
    for k, p in s["pairs"].items():
        tag = "" if k in PAIRS else " (chỉ báo)"
        lines.append(f"| {p['a']} − {p['b']}{tag} | {p['gain']:+.4f} | " + ", ".join(f"{x:+.4f}" for x in p["per_seed"])
                     + f" | [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | {LABELS[p['verdict']]} |")
    if s["r2"]:
        lines += ["", "### R² và CKA (H1)", "", "| Nguồn → đích | R² ridge (λ) | R² MLP | CKA |", "|---|---|---|---|"]
        for k, r in s["r2"].items():
            src, dst = k.split(":")
            lines.append(f"| {src} → {dst} | {r['ridge']['r2']:.4f} ({r['ridge']['lambda']:g}) | {r['mlp']['r2']:.4f} | "
                         f"{r['cka']:.4f} |")
    c = s["classification"]
    lines += ["", f"**Xếp ô:** {CELL_TEXT[c['cell']]}" + (" (đồng thời (a) đúng với vector DINO(depth))" if c["also_a"] else "")]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("json", help="scripts/e14_mmkg_probe.py output (<stem>_mlp.json); reads <stem>_mlp_correct.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = json.load(open(a.json, encoding="utf-8"))
    with np.load(a.json[:-len(".json")] + "_correct.npz") as z:
        corr = {k: z[k] for k in z.files}
    s = summarize_probe(res, corr, n_boot=a.n_boot)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write(_md(s, res))
    print(_md(s, res))


if __name__ == "__main__":
    main()
