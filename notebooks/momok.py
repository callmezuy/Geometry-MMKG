import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import re
    import shutil
    import subprocess
    import marimo as mo

    mo.md(
        """
        # MoMoK trên Molab: tái lập và lần chạy config gốc
        RESEARCH_PLAN.md mục P3.6 / P4.0. MoMoK (Zhang et al., ICLR 2025) chạy **nguyên bản**: code của tác giả ở
        commit cố định cộng diff của mình (`baselines/patches/MoMoK.diff`: ma trận nhãn dựng trên GPU, chọn
        checkpoint theo valid, rank chặt, chạy tiếp khi bị ngắt; bảng thay đổi trong `baselines/PROVENANCE.md`).

        `scripts/momok_molab_run.sh` chạy lần lượt 7 lần chạy (lệnh README của MKG-Y: lr 5e-4, mu 1e-4, dim 300,
        2000 epoch trừ lần 5 và 7):
        1. MKG-Y, đặc trưng gốc của tác giả, `--select_on original` (như code gốc: lấy giá trị tốt nhất của từng
           metric qua các lần đánh giá trên test). Đối chiếu bài báo: MRR 37,91, H@1 35,09.
        2. Như 1 nhưng `--select_on valid`: đặc trưng gốc, giao thức của mình (chọn trên valid, rank chặt).
        3. FB15k-237-IMG v0, Control, seed 42: lần chạy config gốc để chốt số epoch.
        4. MKG-Y v0 (đặc trưng của mình), Control, seed 42: như 3.
        5. Như 4 nhưng 4000 epoch: ở lần 4, valid của MKG-Y vẫn còn tăng ở epoch 2000.
        6. Spatial-VRD-Trans v0, Control, seed 42: lần chạy config gốc để chốt số epoch cho bộ này (khoảng 8,5 giờ).
        7. Như 6 nhưng chỉ 1300 epoch (khoảng 5 giờ): lần 6 mất dòng valid trước epoch 1300 khi bị ngắt, lần này lấy lại
           đường valid để chốt số epoch.

        Mỗi lần chạy lưu trạng thái lên repo private `callmezuy/momok-resume` sau mỗi lần đánh giá (100 epoch).
        Kết quả (log, rank, metric) lên `geometry-mmkg-results/momok/<dataset>/<run>/`.

        **Thứ tự dùng:** dán HF token (quyền write), nhấn Enter → bấm ▶. Sandbox Molab bị khởi động lại thì mở lại
        notebook, nhập token, bấm ▶: các lần chạy đã xong được bỏ qua, lần đang dở chạy tiếp từ lần đánh giá cuối.
        """
    )
    return mo, os, re, shutil, subprocess


@app.cell
def _(os, shutil, subprocess):
    # Mã nguồn Geometry-MMKG (một lần cho cả session)
    WORK_DIR = os.path.abspath(".")
    if os.path.exists(os.path.join(WORK_DIR, "baselines", "patches", "MoMoK.diff")):
        REPO_ROOT = WORK_DIR
    elif os.path.exists(os.path.join(os.path.dirname(WORK_DIR), "baselines", "patches", "MoMoK.diff")):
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
    hf_token_ui = mo.ui.text(kind="password", label="HF token (quyền write)", full_width=True)
    start_btn = mo.ui.run_button(label="▶ Chạy / chạy tiếp MoMoK")
    mo.vstack([hf_token_ui, start_btn])
    return hf_token_ui, start_btn


@app.cell
def _(REPO_ROOT, hf_token_ui, mo, os, start_btn, subprocess):
    # Khởi chạy scripts/momok_molab_run.sh ở nền: không chạy dài trong cell (luồng của cell có thể bị cắt).
    # Token chỉ nằm trong biến môi trường của tiến trình đó.
    mo.stop(not start_btn.value, mo.md("⏸ Nhập token rồi bấm ▶."))
    _tok = hf_token_ui.value.strip()
    mo.stop(not _tok, mo.md("⚠ Chưa nhập HF token: nhập, nhấn Enter, rồi bấm ▶ lại."))
    _runs = "/marimo/runs/momok"
    os.makedirs(_runs, exist_ok=True)
    _pidf = _runs + "/run_momok.pid"
    if os.path.exists(_pidf) and os.path.exists("/proc/" + open(_pidf).read().strip()):
        _msg = "MoMoK đang chạy; xem tiến độ bên dưới."
    else:
        _p = subprocess.Popen(
            ["bash", os.path.join(REPO_ROOT, "scripts", "momok_molab_run.sh")],
            env={**os.environ, "HF_TOKEN": _tok, "REPO_ROOT": REPO_ROOT},
            start_new_session=True, stdout=open(_runs + "/run_momok.out", "a"), stderr=subprocess.STDOUT,
        )
        open(_pidf, "w").write(str(_p.pid))
        _msg = f"Đã khởi chạy MoMoK (pid {_p.pid})."
    mo.md(_msg)
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["1m", "5m"], default_interval="1m", label="Làm mới tiến độ")
    refresh
    return (refresh,)


@app.cell
def _(mo, os, re, refresh):
    # Tiến độ: các bước của script; mỗi lần chạy: epoch hiện tại, các lần đánh giá, kết quả test; sao lưu
    refresh
    _root = "/marimo/runs/momok"
    _steps = open(f"{_root}/progress.txt").read() if os.path.exists(f"{_root}/progress.txt") else "(chưa chạy)"
    _parts = []
    for _run in sorted(d for d in os.listdir(_root) if os.path.isdir(os.path.join(_root, d))) if os.path.isdir(_root) else []:
        _f = os.path.join(_root, _run, "train.log")
        if not os.path.exists(_f):
            continue
        _txt = open(_f, encoding="utf-8", errors="replace").read()
        _ep = re.findall(r"(\d+)/(\d+) \[", _txt)
        _evals = re.findall(r"Epoch: (\d+)\n((?:val|test)_[^\n]*)", _txt)
        _lines = [f"epoch {e}: {m[:160]}" for e, m in _evals[-4:]]
        _res = _txt[_txt.rfind("Test set results:"):].splitlines()[:2] if "Test set results:" in _txt else []
        _parts.append(f"**{_run}** (epoch {'%s / %s' % _ep[-1] if _ep else '?'})\n```\n" + "\n".join(_lines + _res) + "\n```")
    _backup = open(f"{_root}/backup.log").read().splitlines()[-3:] if os.path.exists(f"{_root}/backup.log") else []
    mo.md(
        "### Các bước\n```\n" + _steps + "\n```\n### Các lần chạy\n" + "\n\n".join(_parts)
        + ("\n### Sao lưu\n```\n" + "\n".join(_backup) + "\n```\n" if _backup else "")
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Tune baseline (MoMoK): lưới lr x mu, chọn theo valid, test một lần

        Chạy `scripts/baseline_molab_run.py momok` ở nền (tự dựng thư viện, tải dữ liệu, đẩy record lên
        `geometry-mmkg-results/momok-tune/`). Chế độ: `author` = lệnh gốc của tác giả, `base` / `edge` = lưới chính /
        mở rộng biên, `converge` = chạy lại gấp đôi epoch khi chưa hội tụ, `test` = test một lần cho cấu hình đã
        chọn, `formal` = seed chính thức, `smoke` = chạy thử ngắn. Ô đã có record trên HF thì được bỏ qua.
        """
    )
    return


@app.cell
def _(REPO_ROOT, mo, os):
    import sys as _sys
    _sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import baseline_notebook as bnb
    import baseline_runs as brn
    import baseline_tune as btn
    _cells = btn.CELLS["momok"]
    tune_datasets = mo.ui.multiselect(options=list(_cells), value=list(_cells)[:1], label="Dataset")
    tune_scenarios = mo.ui.multiselect(
        options=sorted({s for v in _cells.values() for s in v}), value=["control"], label="Kịch bản")
    tune_mode = mo.ui.dropdown(options=list(brn.MODES), value="base", label="Chế độ")
    tune_epochs = mo.ui.number(start=0, stop=100000, value=0, label="Epoch (chỉ chế độ author; 0 = của tác giả)")
    tune_dry = mo.ui.checkbox(label="Chỉ liệt kê lệnh (--dry-run)")
    tune_token = mo.ui.text(kind="password", label="HF token (quyền write)", full_width=True)
    tune_btn = mo.ui.run_button(label="▶ Chạy / chạy tiếp tune MoMoK")
    mo.vstack([mo.hstack([tune_datasets, tune_scenarios, tune_mode]), mo.hstack([tune_epochs, tune_dry]),
               tune_token, tune_btn])
    return (bnb, brn, btn, tune_btn, tune_datasets, tune_dry, tune_epochs, tune_mode, tune_scenarios, tune_token)


@app.cell
def _(REPO_ROOT, bnb, brn, btn, mo, os, tune_btn, tune_datasets, tune_dry, tune_epochs, tune_mode,
      tune_scenarios, tune_token):
    # Launch detached (never inside the cell); the token only lives in the child's environment.
    mo.stop(not tune_btn.value, mo.md("⏸ Chọn ô, nhập token rồi bấm ▶."))
    _tok = tune_token.value.strip()
    mo.stop(not _tok, mo.md("⚠ Chưa nhập HF token: nhập, nhấn Enter, rồi bấm ▶ lại."))
    _ds, _sc = list(tune_datasets.value), list(tune_scenarios.value)
    mo.stop(not _ds or not _sc, mo.md("⚠ Chọn ít nhất một dataset và một kịch bản."))
    _bad = [(d, s) for d in _ds for s in _sc if s not in btn.CELLS["momok"][d]]
    mo.stop(bool(_bad), mo.md(f"⚠ Ô không tồn tại (dataset, kịch bản): {_bad}"))
    _argv = brn.runner_command("momok", _ds, _sc, tune_mode.value)
    import sys as _s
    _argv[0] = _s.executable
    if tune_mode.value == "author" and tune_epochs.value:
        _argv += ["--epochs", str(int(tune_epochs.value))]
    if tune_dry.value:
        _argv.append("--dry-run")
    TUNE_RUNS = "/marimo/runs/momok"
    _msg = bnb.launch(_argv, TUNE_RUNS, {**os.environ, "HF_TOKEN": _tok, "REPO_ROOT": REPO_ROOT},
                      baseline="momok", cwd=REPO_ROOT)
    mo.md(_msg)
    return (TUNE_RUNS,)


@app.cell
def _(mo):
    tune_refresh = mo.ui.refresh(options=["1m", "5m"], default_interval="1m", label="Làm mới tiến độ tune")
    tune_refresh
    return (tune_refresh,)


@app.cell
def _(bnb, mo, tune_refresh):
    tune_refresh
    mo.md("### Tiến độ tune (progress.txt)\n```\n" + bnb.progress("/marimo/runs/momok") + "\n```")
    return


@app.cell
def _(mo):
    tune_summary_btn = mo.ui.run_button(label="Tóm tắt kết quả tune MoMoK trên HF")
    tune_summary_btn
    return (tune_summary_btn,)


@app.cell
def _(bnb, mo, tune_datasets, tune_scenarios, tune_summary_btn, tune_token):
    # Summary of the records already on HF (read-only; needs a token that can read the results repo).
    mo.stop(not tune_summary_btn.value, mo.md("⏸ Bấm nút để tóm tắt."))
    mo.stop(not tune_token.value.strip(), mo.md("⚠ Nhập HF token trước."))
    mo.md(bnb.summary_md("momok", list(tune_datasets.value), list(tune_scenarios.value), tune_token.value.strip()))
    return


if __name__ == "__main__":
    app.run()
