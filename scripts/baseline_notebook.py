"""
Shared logic of the baseline tune sections in notebooks/{native,snag,momok}.py: detached launch of
scripts/baseline_molab_run.py, progress tail, summary of the records on HF.
"""
import importlib
import os
import subprocess
import sys

RESULTS_REPO = "callmezuy/geometry-mmkg-results"


def _read_stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        return f.read()


def _proc_alive(pid, read_stat=_read_stat, waitpid=getattr(os, "waitpid", None) or (lambda p, f: None)):
    """Alive = /proc entry exists and is not a zombie (a finished child of this kernel stays a zombie)."""
    try:
        waitpid(int(pid), getattr(os, "WNOHANG", 1))  # reaps our own finished child; ChildProcessError for non-children
    except (ChildProcessError, OSError, ValueError):
        pass
    try:
        stat = read_stat(pid)
    except OSError:
        return False
    # state is the first field after the ")" that closes the command name
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def launch(argv, runs_dir, env, baseline=None, alive=_proc_alive, popen=subprocess.Popen, cwd=None):
    """Start argv detached (own session, output to run_<b>.out). Refuse when the pid file names a live process."""
    b = baseline or os.path.basename(os.path.normpath(runs_dir))
    os.makedirs(runs_dir, exist_ok=True)
    pidf = os.path.join(runs_dir, f"run_{b}.pid")
    if os.path.exists(pidf):
        with open(pidf) as f:
            pid = f.read().strip()
        if pid and alive(pid):
            return f"{b} đang chạy (pid {pid}); xem tiến độ bên dưới, không khởi chạy thêm."
    with open(os.path.join(runs_dir, f"run_{b}.out"), "a") as out:
        p = popen(list(argv), env=env, cwd=cwd, start_new_session=True, stdout=out, stderr=subprocess.STDOUT)
    with open(pidf, "w") as f:
        f.write(str(p.pid))
    return f"Đã khởi chạy {b} (pid {p.pid}): {' '.join(argv)}"


def _tail(path, n):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:]) if n > 0 else ""


def progress(runs_dir, lines=40, out_lines=15):
    """Last lines of progress.txt, then the last out_lines lines of run_<b>.out (the runner's own output: argparse
    errors and tracebacks that never reach progress.txt)."""
    path = os.path.join(runs_dir, "progress.txt")
    text = _tail(path, lines) if os.path.exists(path) else "(chưa chạy)\n"
    b = os.path.basename(os.path.normpath(runs_dir))
    out = os.path.join(runs_dir, f"run_{b}.out")
    tail = _tail(out, out_lines) if out_lines > 0 and os.path.exists(out) else ""
    if tail.strip():
        text += f"\n--- run_{b}.out ({out_lines} dòng cuối) ---\n" + tail
    return text


def _hf_files(token, prefix):
    from huggingface_hub import HfApi
    return [p for p in HfApi(token=token).list_repo_files(RESULTS_REPO, repo_type="dataset") if p.startswith(prefix)]


def _hf_download(token, path, dest):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(RESULTS_REPO, path, repo_type="dataset", token=token, local_dir=dest)


def summary_md(baseline, datasets, scenarios, token, root=None, list_files=_hf_files, download=_hf_download):
    """Markdown summary of <baseline>-tune/ on HF: baseline_tune_summary.summarize when importable, else the record list."""
    try:
        bts = importlib.import_module("baseline_tune_summary")
    except ImportError:
        bts = None
    try:
        files = list_files(token, f"{baseline}-tune/")
    except Exception as e:  # network, auth
        return f"Không đọc được HF: {e!r}"
    recs = [p for p in files if os.path.basename(p).startswith("record_") and p.endswith(".json")
            and any(f"/{d}/" in p for d in datasets)]
    if bts is None:
        return (f"Chưa có `baseline_tune_summary`; {len(recs)} record của {baseline}-tune/:\n\n"
                + "\n".join(f"- `{p}`" for p in sorted(recs)))
    root = root or os.path.join("/marimo/runs", baseline, "_summary")
    for p in recs:
        download(token, p, root)
    parts = [bts.summarize(os.path.join(root, f"{baseline}-tune"), baseline, d, s)["markdown"]
             for d in datasets for s in scenarios if s in _cells(baseline, d)]
    return "\n\n".join(parts) or "(không có ô nào để tóm tắt)"


def _cells(baseline, dataset):
    import baseline_tune as bt
    return bt.CELLS[baseline].get(dataset, ())


def ensure_scripts_on_path(repo_root):
    p = os.path.join(repo_root, "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
