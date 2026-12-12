import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import marimo as mo

    mo.md(
        """
        # SNAG: tune baseline trên dữ liệu v0 (Molab)
        SNAG chạy **nguyên bản** (`run_mmkgc.py`); lệnh gốc của tác giả cho MKG-Y là điểm xuất phát, lưới lr x margin
        và các chế độ nằm ở `scripts/baseline_molab_run.py snag`. Script tự dựng thư viện, cài `unidecode`, tải dữ
        liệu và đẩy record lên `geometry-mmkg-results/snag-tune/`.

        **Thứ tự dùng:** chạy cell clone → chọn ô → dán HF token (quyền write), nhấn Enter → bấm ▶. Sandbox bị khởi
        động lại thì mở lại notebook và bấm ▶: ô đã có record trên HF được bỏ qua.
        """
    )
    return mo, os, shutil, subprocess


@app.cell
def _(os, shutil, subprocess):
    # Mã nguồn Geometry-MMKG (một lần cho cả session)
    WORK_DIR = os.path.abspath(".")
    if os.path.exists(os.path.join(WORK_DIR, "baselines", "SNAG")):
        REPO_ROOT = WORK_DIR
    elif os.path.exists(os.path.join(os.path.dirname(WORK_DIR), "baselines", "SNAG")):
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
    mo.md(
        """
        ## Tune baseline (SNAG): lưới lr x margin, chọn theo valid, test một lần

        Chạy `scripts/baseline_molab_run.py snag` ở nền (tự dựng thư viện, tải dữ liệu, đẩy record lên
        `geometry-mmkg-results/snag-tune/`). Chế độ: `author` = lệnh gốc của tác giả, `base` / `edge` = lưới chính /
        mở rộng biên, `converge` = chạy lại gấp đôi epoch khi chưa hội tụ, `test` = test một lần cho cấu hình đã
        chọn, `formal` = seed chính thức, `smoke` = chạy thử ngắn. Ô đã có record trên HF thì được bỏ qua.

        Bị ngắt (phiên Molab dài nhất 12 giờ) thì mở lại và bấm ▶ đúng lựa chọn cũ: lần đang dở chạy tiếp từ lần valid
        cuối đã lưu ở repo riêng `callmezuy/snag-resume`. Spatial-VRD-Trans chỉ chạy config gốc, không tune: bấm `base`,
        rồi `test`, rồi `formal`.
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
    _cells = btn.CELLS["snag"]
    tune_datasets = mo.ui.multiselect(options=list(_cells), value=list(_cells)[:1], label="Dataset")
    tune_scenarios = mo.ui.multiselect(
        options=sorted({s for v in _cells.values() for s in v}), value=["control"], label="Kịch bản")
    tune_mode = mo.ui.dropdown(options=list(brn.MODES), value="base", label="Chế độ")
    tune_epochs = mo.ui.number(start=0, stop=100000, value=0,
                               label="Epoch (chế độ author: bắt buộc, chọn theo giây/epoch ở RESEARCH_PLAN P4.0)")
    tune_dry = mo.ui.checkbox(label="Chỉ liệt kê lệnh (--dry-run)")
    tune_token = mo.ui.text(kind="password", label="HF token (quyền write)", full_width=True)
    tune_btn = mo.ui.run_button(label="▶ Chạy / chạy tiếp tune SNAG")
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
    _bad = [(d, s) for d in _ds for s in _sc if s not in btn.CELLS["snag"][d]]
    mo.stop(bool(_bad), mo.md(f"⚠ Ô không tồn tại (dataset, kịch bản): {_bad}"))
    _argv = brn.runner_command("snag", _ds, _sc, tune_mode.value)
    import sys as _s
    _argv[0] = _s.executable
    if tune_mode.value == "author" and tune_epochs.value:
        _argv += ["--epochs", str(int(tune_epochs.value))]
    if tune_dry.value:
        _argv.append("--dry-run")
    TUNE_RUNS = "/marimo/runs/snag"
    _msg = bnb.launch(_argv, TUNE_RUNS, {**os.environ, "HF_TOKEN": _tok, "REPO_ROOT": REPO_ROOT},
                      baseline="snag", cwd=REPO_ROOT)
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
    mo.md("### Tiến độ tune (progress.txt)\n```\n" + bnb.progress("/marimo/runs/snag") + "\n```")
    return


@app.cell
def _(mo):
    tune_summary_btn = mo.ui.run_button(label="Tóm tắt kết quả tune SNAG trên HF")
    tune_summary_btn
    return (tune_summary_btn,)


@app.cell
def _(bnb, mo, tune_datasets, tune_scenarios, tune_summary_btn, tune_token):
    # Summary of the records already on HF (read-only; needs a token that can read the results repo).
    mo.stop(not tune_summary_btn.value, mo.md("⏸ Bấm nút để tóm tắt."))
    mo.stop(not tune_token.value.strip(), mo.md("⚠ Nhập HF token trước."))
    mo.md(bnb.summary_md("snag", list(tune_datasets.value), list(tune_scenarios.value), tune_token.value.strip()))
    return


if __name__ == "__main__":
    app.run()
