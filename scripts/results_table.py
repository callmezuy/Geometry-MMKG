"""
Main comparison table (paper style): test MRR, MR, Hits@1/3/10 of every model on every dataset, mean +- std over the
seeds whose test rank files are on HF (callmezuy/geometry-mmkg-results). Reads only the official result folders:
  <baseline>-e3/<dataset>/<scenario>/ranks_*_seed<k>.csv     NativE, SNAG, MoMoK (chosen config, test once)
  feature-transe-e3/<dataset>/<cell>/ranks_*_test.csv        Feature-TransE
  geometry-e3/<dataset>/<cell>/ranks_*_test[_tiehalf].csv    GeometryMMKG (the half tie rule file when there is one)
  cmr/<dataset>/<run>/eval/ranks_cmr_<dataset>_<knn|noknn>_test.csv
  mkgformer/<dataset>/ranks_mkgformer_<dataset>_seed<k>_test.csv     MKGformer (authors' config, one seed)
Ranks are filtered, head and tail pooled (scripts/compute_metrics.py convention). Cells with no rank file are listed
with the reason (NOTES) instead of a number.
  python scripts/results_table.py --out docs/results-table.md [--cache <dir>]
"""
import argparse
import csv
import datetime
import os
import re

import numpy as np

REPO = "callmezuy/geometry-mmkg-results"
TRANS = ("FB15k-237-IMG", "MKG-Y", "Spatial-VRD-Trans")
IND = ("FB15K-237-ind", "Spatial-VRD")
# On scene graphs the cells `depth` (Feature-TransE) and `fixed` (GeometryMMKG) also get the 9 depth statistics, so
# their rows are labelled +D+Dstat there and +D on the knowledge graphs.
MMKG_TRANS = ("FB15k-237-IMG", "MKG-Y")
MMKG_IND = ("FB15K-237-ind",)
SEEDS = {"FB15k-237-IMG": 3, "MKG-Y": 1, "Spatial-VRD-Trans": 3, "FB15K-237-ind": 3, "Spatial-VRD": 3}

# (row label, folder pattern or None, datasets where the row exists by design)
ROWS_TRANS = [
    ("NativE", "native-e3/{d}/control", TRANS),
    ("NativE+D(mean)", "native-e3/{d}/dmean", TRANS),
    ("NativE+Dstat", "native-e3/{d}/dstat", ("Spatial-VRD-Trans",)),
    ("SNAG", "snag-e3/{d}/control", TRANS),
    ("SNAG+D(mean)", "snag-e3/{d}/dmean", TRANS),
    ("MoMoK", "momok-e3/{d}/control", TRANS),
    ("MoMoK+D(mean)", "momok-e3/{d}/dmean", TRANS),
    ("MKGformer", "mkgformer/{d}", ("FB15k-237-IMG", "MKG-Y", "Spatial-VRD-Trans")),
    ("Feature-TransE", "feature-transe-e3/{d}/no_depth", TRANS),
    ("Feature-TransE+D", "feature-transe-e3/{d}/depth", MMKG_TRANS),
    ("Feature-TransE+D+Dstat", "feature-transe-e3/{d}/depth", ("Spatial-VRD-Trans",)),
    ("Feature-TransE+Dstat", "feature-transe-e3/{d}/depth_stats_only", ("Spatial-VRD-Trans",)),
    ("GeometryMMKG w/o Depth", "geometry-e3/{d}/no_depth", TRANS),
    ("GeometryMMKG+D", "geometry-e3/{d}/fixed", MMKG_TRANS),
    ("GeometryMMKG+D+Dstat", "geometry-e3/{d}/fixed", ("Spatial-VRD-Trans",)),
    ("GeometryMMKG+Dstat", "geometry-e3/{d}/depth_stats_only", ("Spatial-VRD-Trans",)),
    ("GeometryMMKG+Box", "geometry-e3/{d}/box", ("Spatial-VRD-Trans",)),
    ("GeometryMMKG+Box+Dstat", "geometry-e3/{d}/box_grid9", ("Spatial-VRD-Trans",)),
]
ROWS_IND = [
    ("CMR + kNN (bản của bài báo)", "cmr/{d}/*/eval/knn", IND),
    ("CMR không kNN", "cmr/{d}/*/eval/noknn", IND),
    ("NativE / SNAG / MoMoK (nguyên bản, 1 seed)", None, IND),
    ("Feature-TransE", "feature-transe-e3/{d}/no_depth", IND),
    ("Feature-TransE+D", "feature-transe-e3/{d}/depth", MMKG_IND),
    ("Feature-TransE+D+Dstat", "feature-transe-e3/{d}/depth", ("Spatial-VRD",)),
    ("Feature-TransE+Dstat", "feature-transe-e3/{d}/depth_stats_only", ("Spatial-VRD",)),
    ("GeometryMMKG w/o Depth", "geometry-e3/{d}/no_depth", IND),
    ("GeometryMMKG+D", "geometry-e3/{d}/fixed", MMKG_IND),
    ("GeometryMMKG+D+Dstat", "geometry-e3/{d}/fixed", ("Spatial-VRD",)),
    ("GeometryMMKG+Dstat", "geometry-e3/{d}/depth_stats_only", ("Spatial-VRD",)),
    ("GeometryMMKG+Box", "geometry-e3/{d}/box", ("Spatial-VRD",)),
    ("GeometryMMKG+Box+Dstat", "geometry-e3/{d}/box_grid9", ("Spatial-VRD",)),
]

# why a cell has no number (filled by hand; checked against the HF listing on the date in the output)
_FT = "chưa chạy (bể chung, ô 9: Feature-TransE MMKG)"
NOTES = {
    ("MKGformer", "*"): "không chạy: bản giới hạn (19/12/2026) chỉ chạy FB15k-237-IMG, seed 42",
    ("Feature-TransE", "FB15k-237-IMG"): _FT, ("Feature-TransE", "MKG-Y"): _FT, ("Feature-TransE", "FB15K-237-ind"): _FT,
    ("Feature-TransE+D", "FB15k-237-IMG"): _FT, ("Feature-TransE+D", "MKG-Y"): _FT,
    ("NativE / SNAG / MoMoK (nguyên bản, 1 seed)", "*"): "chưa chạy (P4.1b / P4.3: mô hình embedding ID trên thực thể chưa thấy)",
}
RUNNING = {}
# extra remark printed after the number (not a missing value)
REMARKS = {
    ("SNAG", "Spatial-VRD-Trans"): "config gốc, không tune (luật ngân sách epoch không cho B; quyết 13/12/2026)",
    ("SNAG+D(mean)", "Spatial-VRD-Trans"): "config gốc, không tune; epoch tốt nhất trong 10% cuối của trần 8000 (chưa hội tụ)",
    ("GeometryMMKG+D+Dstat", "Spatial-VRD-Trans"): "cận dưới: epoch tốt nhất 200 / 200",
    ("GeometryMMKG+Dstat", "Spatial-VRD-Trans"): "cận dưới: epoch tốt nhất 200 / 200",
    ("CMR + kNN (bản của bài báo)", "*"): "bộ nhớ kNN chứa cả bộ ba test (như code gốc); 1 lần chạy, config gốc",
    ("CMR không kNN", "*"): "1 lần chạy, config gốc",
    ("MKGformer", "FB15k-237-IMG"): "config gốc, 1 seed (bản giới hạn 19/12/2026), không tune; tái lập được số của paper"
                                    " (arXiv v5: H@1 25.6, H@3 36.7, H@10 50.4, MR 221); valid tăng tới epoch cuối"
                                    " (12 / 12, ngân sách của tác giả)",
}


def list_files(api):
    return api.list_repo_files(REPO, repo_type="dataset")


def rank_files(files, pattern, d):
    """{seed: HF path} of the test rank files of one row on one dataset."""
    if pattern.startswith("cmr/"):
        kind = pattern.rsplit("/", 1)[1]
        hits = [f for f in files if f.startswith(f"cmr/{d}/") and f.endswith(f"ranks_cmr_{d}_{kind}_test.csv")]
        return {0: hits[0]} if hits else {}
    folder = pattern.format(d=d) + "/"
    out = {}
    for f in files:
        if not f.startswith(folder) or "/" in f[len(folder):]:
            continue
        b = os.path.basename(f)
        m = re.search(r"_seed(\d+)(_test(_tiehalf)?)?\.csv$", b)
        if not b.startswith("ranks_") or not m:
            continue
        seed, tiehalf = int(m.group(1)), bool(m.group(3))
        if seed not in out or tiehalf:   # the half tie rule file wins
            out[seed] = f
    return out


def metrics(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    r = np.array([float(x["rank_head"]) for x in rows] + [float(x["rank_tail"]) for x in rows])
    return {"MRR": float(np.mean(1 / r)), "MR": float(r.mean()), "H@1": float(np.mean(r <= 1)),
            "H@3": float(np.mean(r <= 3)), "H@10": float(np.mean(r <= 10))}


KEYS = ("MRR", "MR", "H@1", "H@3", "H@10")


def cell(vals, k):
    xs = [v[k] for v in vals]
    if k == "MR":
        s = f"{np.mean(xs):.1f}"
        return s + (f" ± {np.std(xs, ddof=1):.1f}" if len(xs) > 1 else "")
    s = f"{100 * np.mean(xs):.2f}"
    return s + (f" ± {100 * np.std(xs, ddof=1):.2f}" if len(xs) > 1 else "")


def table(api, files, cache, datasets, rows, notes_out):
    out = []
    for d in datasets:
        out += [f"### {d}", "", "| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |", "|---|---|---|---|---|---|---|"]
        filled = []
        for label, pattern, where in rows:
            if d not in where:
                continue
            got = rank_files(files, pattern, d) if pattern else {}
            if not got:
                why = NOTES.get((label, d)) or NOTES.get((label, "*")) or "chưa có file rank test trên HF"
                filled.append((label, 0, "", None))
                notes_out.append(f"- **{label}, {d}:** {why}.")
                continue
            vals = [metrics(api.hf_hub_download(REPO, p, repo_type="dataset", local_dir=cache))
                    for _, p in sorted(got.items())]
            n = len(vals)
            mark = ""
            if not pattern.startswith(("cmr/", "mkgformer/")) and n < SEEDS[d]:   # CMR, MKGformer: one run by design
                mark = "*"
                notes_out.append(f"- **{label}, {d}:** {n} / {SEEDS[d]} seed"
                                 + (f" ({RUNNING[(label, d)]})" if (label, d) in RUNNING else "") + ".")
            rem = REMARKS.get((label, d)) or REMARKS.get((label, "*"))
            if rem:
                mark += "†"
                notes_out.append(f"- † **{label}, {d}:** {rem}.")
            filled.append((label, n, mark, vals))
        means = {k: [np.mean([v[k] for v in vals]) for _, _, _, vals in filled if vals] for k in KEYS}
        best = {k: (min(means[k]) if k == "MR" else max(means[k])) for k in KEYS if means[k]}
        for label, n, mark, vals in filled:
            if vals is None:
                out.append(f"| {label} | – | – | – | – | – | – |")
                continue
            cells = [(f"**{cell(vals, k)}**" if np.mean([v[k] for v in vals]) == best[k] else cell(vals, k)) for k in KEYS]
            out.append(f"| {label} | {n}{mark} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="docs/results-table.md")
    p.add_argument("--cache", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "results_table"))
    a = p.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi()
    files = list_files(api)
    notes_t, notes_i = [], []
    body = table(api, files, a.cache, TRANS, ROWS_TRANS, notes_t)
    body_i = table(api, files, a.cache, IND, ROWS_IND, notes_i)
    text = "\n".join([
        "# Kết quả test: bảng so sánh", "",
        f"Sinh bằng `scripts/results_table.py` lúc {datetime.datetime.now():%d/%m/%Y %H:%M} (giờ máy) từ file rank test trên HF"
        " `callmezuy/geometry-mmkg-results`; chạy lại script khi có kết quả mới. Không chép số nào bằng tay.", "",
        "- Giao thức: link prediction có lọc (filtered), xếp hạng cả head lẫn tail trên toàn bộ thực thể, không ràng buộc"
        " type, luật nửa hạng khi bằng điểm (GeometryMMKG FB15k-237-IMG / MKG-Y: file `_tiehalf`). Checkpoint chọn theo"
        " MRR valid, test chạy một lần. Baseline dùng cấu hình đã tune theo cùng ngân sách (P4.0), trừ ô có †.",
        "- MRR và Hits@k nhân 100; MR giữ nguyên. Số là trung bình ± độ lệch chuẩn (mẫu) qua n seed; seed dự kiến:"
        " FB15k-237-IMG, Spatial-VRD-Trans, FB15K-237-ind, Spatial-VRD 3 seed (42, 43, 44); MKG-Y 1 seed (42).",
        "- **Đậm** = tốt nhất cột trong bộ dữ liệu đó (MR: thấp nhất). `*` = chưa đủ seed; `†` = xem ghi chú; `–` = chưa"
        " có hoặc không chạy (lý do trong ghi chú).",
        "- +D(mean): ô ảnh nhận trung bình đặc trưng RGB và depth. +D: thêm vector depth (DINOv2 trên bản đồ depth)."
        " +Dstat: thêm 9 số độ sâu (lưới 3×3 trong khung bao). +Box: thêm 9 số hình học khung bao 2D, không có depth"
        " trừ khi ghi +Dstat (RESEARCH_PLAN mục 3.2, E2).",
        "", "## Transductive", ""] + body + ["Ghi chú:", ""] + notes_t + ["", "## Inductive", ""] + body_i
        + ["Ghi chú:", ""] + notes_i) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
