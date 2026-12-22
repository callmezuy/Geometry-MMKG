import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import re
    import shutil
    import subprocess
    import marimo as mo

    mo.md(
        """
        # MKGformer trên Molab (FB15k-237-IMG, seed 42)
        RESEARCH_PLAN.md mục P3.4, **bản giới hạn** (người dùng duyệt 19/12/2026): chỉ FB15k-237-IMG, config gốc của
        tác giả (pretrain 15 epoch theo `scripts/pretrain_fb15k-237-image.sh`, rồi 12 epoch theo
        `scripts/fb15k-237-image.sh`), **seed 42**, không tune, không có bản +D. Là mốc so với số công bố, bài ghi rõ
        1 seed.

        **Giữ nguyên của tác giả:** code mô hình (submodule `baselines/MKGformer`), mọi siêu tham số trong hai lệnh,
        chọn checkpoint theo valid (`Eval/hits10`, dừng sớm theo `Eval/mrr`), ảnh thô đọc ngẫu nhiên tối đa 7 ảnh
        (1 chính / 3 phụ / 3 RCNN), tensor 0 khi thực thể không có ảnh, quan hệ dạng văn bản của tác giả.

        **Khác (đều ngoài mô hình):**
        - Dữ liệu v0 (`scripts/prepare_mkgformer_data.py`): split chuẩn (kiểm trùng từng dòng với bản của tác giả),
          tập ứng viên 14.541 thực thể theo `entity2id` (file của tác giả có 14.951, thừa 410 thực thể không nằm
          trong triple nào), bỏ ảnh giữ chỗ (`image_index.tsv`), nên 249 thực thể không có ảnh.
        - Môi trường: Python 3.10 riêng, torch 2.7.1 (CUDA 12.8, cần cho GPU Blackwell), transformers 4.19.0 (đúng
          bản tác giả), Lightning 1.9.5 qua `scripts/mkgformer_main.py` (trả lại 3 thuộc tính Trainer mà
          `num_training_steps` cần, và `--max_steps 1000000000` vì mặc định của Lightning 1.9 làm lr = 0;
          lịch lr y như bản gốc, log in dòng "lr schedule").
        - `--seed 42` (mặc định của tác giả là 7); `--num_workers 16` (gốc 4; chỉ tốc độ nạp ảnh).
        - `scripts/patch_mkgformer.py`: ghi rank theo luật đếm chặt cho `compute_metrics.py`; metric của MKGformer
          vẫn in trong log như cũ.

        `scripts/mkgformer_molab_run.sh` làm lần lượt: dựng môi trường → tải dữ liệu, ảnh (Google Drive, kiểm sha256),
        BERT, CLIP → pha 1 → pha 2 (rank test) → metric → đẩy lên `geometry-mmkg-results/mkgformer/FB15k-237-IMG/`.

        **Thứ tự dùng (trần trong `docs/molab-baseline-tune-split.md` mục 6b: một lần chạy thử, một phiên chạy thật):**
        1. Chọn **Chạy thử**, bấm ▶ (không cần token; khoảng 10–15 phút). Xem ô ước lượng: quá 11 giờ thì dừng, dùng
           số của bài báo.
        2. Chọn **Chạy thật**, dán HF token (quyền write), nhấn Enter, bấm ▶. Pha 1 xong thì checkpoint của nó lên HF:
           sandbox bị khởi động lại thì mở lại notebook, chọn Chạy thật, nhập token, bấm ▶, lần chạy bỏ qua pha 1.
           Pha 2 không chạy tiếp giữa chừng được (bị ngắt thì chạy lại pha 2 từ đầu).
        """
    )
    return json, mo, os, re, shutil, subprocess


@app.cell
def _(os, shutil, subprocess):
    # Mã nguồn Geometry-MMKG (một lần cho cả session)
    WORK_DIR = os.path.abspath(".")
    _marker = os.path.join("scripts", "mkgformer_molab_run.sh")
    if os.path.exists(os.path.join(WORK_DIR, _marker)):
        REPO_ROOT = WORK_DIR
    elif os.path.exists(os.path.join(os.path.dirname(WORK_DIR), _marker)):
        REPO_ROOT = os.path.dirname(WORK_DIR)
    else:
        REPO_ROOT = os.path.join(WORK_DIR, "Geometry-MMKG")
        # Molab chỉ giữ file .py/.md giữa các session (mất .git), nên thiếu .git thì clone lại.
        if not os.path.isdir(os.path.join(REPO_ROOT, ".git")):
            shutil.rmtree(REPO_ROOT, ignore_errors=True)
            subprocess.run(["git", "clone", "https://github.com/callmezuy/Geometry-MMKG.git", REPO_ROOT], check=True)
        else:
            subprocess.run(["git", "-C", REPO_ROOT, "pull"], check=False)
    CODE_COMMIT = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"], text=True, capture_output=True
    ).stdout.strip()
    print(f"Geometry-MMKG code at commit {CODE_COMMIT}")
    return CODE_COMMIT, REPO_ROOT


@app.cell
def _(mo):
    MODES = {"Chạy thử (khoảng 10–15 phút, không đẩy lên HF)": "smoke", "Chạy thật (seed 42)": "full"}
    mode_ui = mo.ui.dropdown(options=list(MODES), value=list(MODES)[0], label="Chế độ")
    hf_token_ui = mo.ui.text(kind="password", label="HF token (quyền write; chỉ cần cho Chạy thật)", full_width=True)
    start_btn = mo.ui.run_button(label="▶ Chạy / chạy tiếp MKGformer")
    mo.vstack([mode_ui, hf_token_ui, start_btn])
    return MODES, hf_token_ui, mode_ui, start_btn


@app.cell
def _(MODES, REPO_ROOT, hf_token_ui, mo, mode_ui, os, start_btn, subprocess):
    # Khởi chạy scripts/mkgformer_molab_run.sh ở nền: không chạy dài trong cell (luồng của cell có thể bị cắt).
    # Token chỉ nằm trong biến môi trường của tiến trình đó.
    mo.stop(not start_btn.value, mo.md("⏸ Chọn chế độ (Chạy thật: nhập token) rồi bấm ▶."))
    _mode = MODES[mode_ui.value]
    _tok = hf_token_ui.value.strip()
    mo.stop(_mode == "full" and not _tok, mo.md("⚠ Chạy thật cần HF token: nhập, nhấn Enter, rồi bấm ▶ lại."))
    _runs = f"/marimo/runs/mkgformer_{_mode}"
    os.makedirs(_runs + "/logs", exist_ok=True)
    _pidf = _runs + "/run.pid"
    _busy = [m for m in MODES.values()
             if os.path.exists(f"/marimo/runs/mkgformer_{m}/run.pid")
             and os.path.exists("/proc/" + open(f"/marimo/runs/mkgformer_{m}/run.pid").read().strip())]
    if _busy:
        _msg = f"MKGformer ({_busy[0]}) đang chạy; xem tiến độ bên dưới. Chờ xong rồi mới chạy chế độ khác."
    else:
        _env = {**os.environ, "REPO_ROOT": REPO_ROOT, "MKG_MODE": _mode}
        if _tok:
            _env["HF_TOKEN"] = _tok
        _p = subprocess.Popen(
            ["bash", os.path.join(REPO_ROOT, "scripts", "mkgformer_molab_run.sh")], env=_env,
            start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=open(_runs + "/logs/run.out", "a"), stderr=subprocess.STDOUT,
        )
        open(_pidf, "w").write(str(_p.pid))
        _msg = f"Đã khởi chạy MKGformer, chế độ {_mode} (pid {_p.pid})."
    mo.md(_msg)
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["1m", "5m"], default_interval="1m", label="Làm mới tiến độ")
    refresh
    return (refresh,)


@app.cell
def _(MODES, json, mo, mode_ui, os, re, refresh):
    # Tiến độ của chế độ đang chọn: các bước, dòng tiến độ của pha đang chạy, ước lượng (chạy thử), metric test
    refresh
    _mode = MODES[mode_ui.value]
    _logs = f"/marimo/runs/mkgformer_{_mode}/logs"
    _out = f"/marimo/runs/mkgformer_{_mode}/out"

    def _read(p):
        return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""

    def _bars(text):
        """tqdm chunks (split on carriage returns) -> list of strings."""
        return [c.strip() for c in re.split(r"[\r\n]", text) if c.strip()]

    def _secs(t):
        s = 0
        for x in t.split(":"):
            s = s * 60 + int(x)
        return s

    _steps = _read(f"{_logs}/progress.txt") or "(chưa chạy)"
    _parts = [f"### Chế độ {_mode}: các bước\n```\n{_steps}\n```"]
    for _ph in ("phase2", "phase1"):
        _b = [c for c in _bars(_read(f"{_logs}/{_ph}.log")) if c.startswith(("Epoch", "Validation", "Testing"))]
        if _b:
            _parts.append(f"**{_ph}, dòng tiến độ cuối:** `{_b[-1][:220]}`")
            break

    # Ước lượng từ lần chạy thử: giây/bước của pha 2 (bước 50 -> 150 của epoch 0) và thời gian một lượt test đầy đủ
    if _mode == "smoke":
        _p2 = _bars(_read(f"{_logs}/phase2.log"))
        _t = {}
        for _c in _p2:
            _m = re.match(r"Epoch 0:.*?\|\s*(\d+)/\d+ \[([\d:]+)<", _c)
            if _m and int(_m.group(1)) in (50, 150) and int(_m.group(1)) not in _t:
                _t[int(_m.group(1))] = _secs(_m.group(2))
        _test = [_secs(_m.group(1)) for _c in _p2
                 for _m in [re.match(r"Testing DataLoader 0: 100%.*?\[([\d:]+)<", _c)] if _m]
        if len(_t) == 2:
            _s = (_t[150] - _t[50]) / 100
            # pha 2: 2 x (số cặp (h, r) + số cặp (t, r) của train) = 299.378 ví dụ, batch 96 -> 3.119 bước / epoch
            _train_h = 12 * 3119 * _s / 3600
            _txt = (f"### Ước lượng (từ lần chạy thử)\n- Pha 2: **{_s:.3f} giây/bước** → 12 epoch × 3.119 bước ≈ "
                    f"**{_train_h:.1f} giờ** chỉ phần train.\n")
            if _test:
                _tt = _test[-1]
                _val_h = 12 * _tt * 35070 / 40932 / 3600   # valid 17.535 triple, test 20.466 triple (x2 ví dụ)
                _p1_h = 15 * (228 * _s + _tt * 14541 / 40932) / 3600   # pha 1: 14.541 ví dụ thực thể, batch 64
                _tot = _train_h + _val_h + _tt / 3600 + _p1_h
                _txt += (f"- Một lượt test đầy đủ: {_tt / 60:.1f} phút → valid 12 lần ≈ {_val_h:.1f} giờ.\n"
                         f"- Pha 1 (15 epoch × 228 bước, cận trên vì pha 1 chỉ train embedding từ) ≈ {_p1_h:.1f} giờ.\n"
                         f"- **Tổng ước ≈ {_tot:.1f} giờ** (chưa tính khoảng 10 phút cài đặt, tải dữ liệu). "
                         + ("Dưới 11 giờ: chạy thật được trong một phiên." if _tot < 11 else
                            "**Quá 11 giờ: theo trần 6b thì không chạy thật, dùng số của bài báo.**"))
            _parts.append(_txt)

    # Metric: rank theo luật đếm chặt (compute_metrics.py) và metric của chính MKGformer (log của pha 2)
    _md = _read(f"{_out}/metrics_mkgformer_test.md")
    if _md:
        _parts.append("### Test (rank theo luật đếm chặt, `compute_metrics.py`)\n\n" + "\n".join(_md.splitlines()[:12]))
    _own = [l for l in _read(f"{_logs}/phase2.log").splitlines() if l.startswith("[{'Test/")]
    if _own:
        _parts.append(f"**Metric của MKGformer (argsort, trong log):** `{_own[-1]}`")
    if _md and _mode == "full":
        _parts.append("So với bài báo (arXiv v5, bản đã sửa lỗi): H@1 0,256 · H@3 0,367 · H@10 0,504 · MR 221, không "
                      "có MRR. Bài báo xếp hạng trên 14.951 thực thể (file của tác giả), ở đây trên 14.541, và rank đếm chặt khi bằng điểm.")
    _cur = _read(f"{_out}/valid_curve.json")
    if _cur:
        _c = json.loads(_cur)
        _rows = [f"| {i} | {h:.4f} | {m:.4f} |" for i, ((_, h), (_, m))
                 in enumerate(zip(_c.get("Eval/hits10", []), _c.get("Eval/mrr", [])))]
        if _rows:
            _parts.append("### Valid theo epoch (pha 2)\n| Epoch | Hits@10 | MRR |\n|---|---|---|\n" + "\n".join(_rows))
    mo.md("\n\n".join(_parts))
    return


if __name__ == "__main__":
    app.run()
