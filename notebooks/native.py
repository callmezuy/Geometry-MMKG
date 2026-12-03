import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import sys
    import shutil
    import subprocess
    import marimo as mo
    import torch
    from huggingface_hub import HfApi, snapshot_download

    mo.md(
        """
        # NativE trên dữ liệu v0: Control / +D mean / +Dstat (Molab)
        RESEARCH_PLAN.md mục 3.2 và P3.0c. NativE chạy **nguyên bản** (`run_adv_wgan_gp.py`, model `AdvRelRotatE`,
        tự lấy số chiều đặc trưng từ dữ liệu). Depth chỉ vào ở **tầng dữ liệu**, qua ô ảnh có sẵn:

        | Kịch bản | Ô ảnh (`-visual.pth`) | Ô text |
        |---|---|---|
        | `control` = NativE | `ent_rgb_emb.pt` (768) | `ent_text_emb.pt` |
        | `dmean` = NativE+D(mean) | `ent_rgb_depth_mean_emb.pt` (768) | như trên |
        | `dstat` = NativE+Dstat | `ent_rgb_dstat_emb.pt` (777), dựng và kiểm tra ngay trong notebook, chỉ Spatial-VRD-Trans | như trên |

        Thực thể thiếu ảnh mang một vector hằng (P0.7). Giao thức (mục 4): chọn checkpoint theo MRR valid,
        test một lần, ghi rank từng bộ ba cho `scripts/compute_metrics.py`. Diff của NativE so với mã gốc:
        `baselines/PROVENANCE.md`.

        **Thứ tự dùng:** chọn dataset (cell setup tự tải dữ liệu) → dán HF token, nhấn Enter → chỉnh tham số →
        bấm ▶. Mỗi kịch bản xong là đẩy log, rank và checkpoint lên repo kết quả; kịch bản đã có rank trên HF
        thì được bỏ qua, nên session tắt giữa chừng thì chỉ cần bấm lại.
        """
    )
    return HfApi, json, mo, os, shutil, snapshot_download, subprocess, sys, torch


@app.cell
def _(mo):
    DATA_REVISION = "v0"
    RESULTS_REPO = "callmezuy/geometry-mmkg-results"  # dataset repo private, tự tạo nếu chưa có
    # tên -> (repo HF, chế độ, số seed theo kế hoạch: 3 ở các ô chính, 1 ở MKG-Y và ô inductive của baseline)
    DATASETS = {
        "FB15k-237-IMG": ("callmezuy/fb15k237-img", "transductive", 3),
        "MKG-Y": ("callmezuy/mkg-y", "transductive", 1),
        "Spatial-VRD-Trans": ("callmezuy/spatial-vrd-trans", "transductive", 3),
        "FB15K-237-ind": ("callmezuy/fb15k237-ind", "inductive", 1),
        "Spatial-VRD": ("callmezuy/spatial-vrd", "inductive", 1),
    }
    SCENARIOS = {  # tag -> bảng đặc trưng cho ô ảnh
        "control": "ent_rgb_emb.pt",
        "dmean": "ent_rgb_depth_mean_emb.pt",
    }
    RECORD_FILE = "dstat_table.json"  # bản ghi bảng dstat (= native_dstat.RECORD_FILE)
    DSTAT_DATASETS = ("Spatial-VRD-Trans",)  # dataset có kịch bản dstat (bảng dựng từ ent_depth_stats.pt)
    dataset_ui = mo.ui.dropdown(options=list(DATASETS), value="FB15k-237-IMG", label="Dataset")
    dataset_ui
    return DATASETS, DATA_REVISION, DSTAT_DATASETS, RECORD_FILE, RESULTS_REPO, SCENARIOS, dataset_ui


@app.cell
def _(os, shutil, subprocess):
    # Mã nguồn Geometry-MMKG + thư viện C++ của NativE (một lần cho cả session)
    WORK_DIR = os.path.abspath(".")
    if os.path.exists(os.path.join(WORK_DIR, "baselines", "NativE")):
        REPO_ROOT = WORK_DIR
    elif os.path.exists(os.path.join(os.path.dirname(WORK_DIR), "baselines", "NativE")):
        REPO_ROOT = os.path.dirname(WORK_DIR)
    else:
        REPO_ROOT = os.path.join(WORK_DIR, "Geometry-MMKG")
        # Molab giữ lại thư mục làm việc giữa các session nhưng chỉ còn file .py/.md (mất .git, make.sh, mã C++),
        # nên thiếu .git thì xoá và clone lại.
        if not os.path.isdir(os.path.join(REPO_ROOT, ".git")):
            shutil.rmtree(REPO_ROOT, ignore_errors=True)
            subprocess.run(["git", "clone", "https://github.com/callmezuy/Geometry-MMKG.git", REPO_ROOT], check=True)
        else:
            subprocess.run(["git", "-C", REPO_ROOT, "pull"], check=False)
    CODE_COMMIT = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"], text=True, capture_output=True
    ).stdout.strip()
    print(f"Geometry-MMKG code at commit {CODE_COMMIT}")
    NATIVE_DIR = os.path.join(REPO_ROOT, "baselines", "NativE")
    for _d in ("checkpoint", "embeddings", "benchmarks"):
        os.makedirs(os.path.join(NATIVE_DIR, _d), exist_ok=True)

    _mmkgc_dir = os.path.join(NATIVE_DIR, "mmkgc")
    _make_sh = os.path.join(_mmkgc_dir, "make.sh")
    with open(_make_sh, "r", encoding="utf-8") as _f:
        _sh = _f.read().replace("\r\n", "\n").replace("mkdir release", "mkdir -p release")
    with open(_make_sh, "w", encoding="utf-8") as _f:
        _f.write(_sh)
    subprocess.run(["bash", "make.sh"], cwd=_mmkgc_dir, check=True)
    print("Base.so built")
    return CODE_COMMIT, NATIVE_DIR, REPO_ROOT, WORK_DIR


@app.cell
def _(
    DATASETS,
    DATA_REVISION,
    DSTAT_DATASETS,
    NATIVE_DIR,
    RECORD_FILE,
    REPO_ROOT,
    SCENARIOS,
    WORK_DIR,
    dataset_ui,
    json,
    mo,
    os,
    shutil,
    snapshot_download,
    sys,
    torch,
):
    # Dữ liệu của dataset đang chọn: tải từ HF (tag v0), dựng benchmarks/ và embeddings/ cho NativE.
    DATASET = dataset_ui.value
    _repo, SETTING, PLANNED_SEEDS = DATASETS[DATASET]
    DATA_DIR = os.path.join(WORK_DIR, "data", DATASET)
    _openke = ["entity2id.txt", "relation2id.txt", "train2id.txt", "valid2id.txt", "test2id.txt"]
    _has_dstat = DATASET in DSTAT_DATASETS
    snapshot_download(
        repo_id=_repo, repo_type="dataset", revision=DATA_REVISION, local_dir=DATA_DIR,
        allow_patterns=_openke + list(SCENARIOS.values()) + [
            "ent_text_emb.pt", "ent_img_mask.pt", "ent_fill.pt", "relation_category.tsv", "feature_stats.json"]
        + (["ent_depth_stats.pt"] if _has_dstat else []),
    )

    # Kiểm tra bảng đặc trưng: đúng số thực thể, hữu hạn; dòng thiếu ảnh = vector hằng (P0.7)
    with open(os.path.join(DATA_DIR, "entity2id.txt"), encoding="utf-8") as _f:
        N_ENT = int(_f.readline())
    _load = lambda _fn: torch.load(os.path.join(DATA_DIR, _fn), map_location="cpu", weights_only=True)
    _mask, _fill = _load("ent_img_mask.pt"), _load("ent_fill.pt")
    _miss = ~_mask
    _const = {
        "control": _fill["rgb"],
        "dmean": (_fill["rgb"] + _fill["depth"]) / 2,
    }
    _rows = []
    for _tag, _fn in list(SCENARIOS.items()) + [("text", "ent_text_emb.pt")]:
        _x = _load(_fn)
        assert _x.dim() == 2 and _x.shape[0] == N_ENT and _x.dtype == torch.float32, (_fn, tuple(_x.shape))
        assert torch.isfinite(_x).all(), f"{_fn}: non-finite values"
        if _tag in _const and _miss.any():
            assert torch.allclose(_x[_miss], _const[_tag].expand(int(_miss.sum()), -1), atol=1e-5), \
                f"{_fn}: missing-image rows are not the constant fill"
        _rows.append(f"| `{_fn}` | {tuple(_x.shape)} |")
        del _x

    # benchmarks/<DATASET>/ = file OpenKE; mỗi kịch bản là một "-dataset" riêng <DATASET>__<tag>, trỏ (symlink)
    # về cùng benchmark, với -visual.pth / -textual.pth là symlink tới bảng đặc trưng tương ứng.
    _bench = os.path.join(NATIVE_DIR, "benchmarks", DATASET)
    os.makedirs(_bench, exist_ok=True)
    for _fn in _openke:
        shutil.copyfile(os.path.join(DATA_DIR, _fn), os.path.join(_bench, _fn))

    def _link(src, dst):
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)

    # +Dstat: dựng bảng RGB + 9 thống kê depth, kiểm tra theo EXPECTED; hỏng thì chỉ bỏ dstat (control, dmean vẫn chạy).
    _scenarios = dict(SCENARIOS)
    _dstat_msg = ""
    if _has_dstat:
        _scripts = os.path.join(REPO_ROOT, "scripts")
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        import native_dstat as _nd
        try:
            assert RECORD_FILE == _nd.RECORD_FILE
            _table, _info = _nd.build_dstat_table(DATA_DIR)
            _record = _nd.check_dstat_table(_table, _info, DATA_DIR, _nd.EXPECTED[DATASET])
            torch.save(_table, os.path.join(DATA_DIR, _nd.DSTAT_FILE))
            with open(os.path.join(DATA_DIR, RECORD_FILE), "w", encoding="utf-8") as _f:
                json.dump(_record, _f, indent=2)
            _scenarios["dstat"] = _nd.DSTAT_FILE
            _rows.append(f"| `{_nd.DSTAT_FILE}` | {tuple(_table.shape)} |")
            _dstat_msg = "\n\n✅ Bảng `dstat` đã dựng và qua mọi kiểm tra."
            del _table
        except Exception as _e:
            _dstat_msg = (f"\n\n⚠ **`dstat` bị tắt** vì kiểm tra bảng thất bại (control, dmean vẫn chạy):"
                          f"\n\n```\n{_e}\n```")

    RUN_NAMES = {}
    for _tag, _fn in _scenarios.items():
        _run = f"{DATASET}__{_tag}"
        _link(_bench, os.path.join(NATIVE_DIR, "benchmarks", _run))
        _link(os.path.join(DATA_DIR, _fn), os.path.join(NATIVE_DIR, "embeddings", f"{_run}-visual.pth"))
        _link(os.path.join(DATA_DIR, "ent_text_emb.pt"), os.path.join(NATIVE_DIR, "embeddings", f"{_run}-textual.pth"))
        RUN_NAMES[_tag] = _run

    mo.md("\n".join([
        f"### Dữ liệu `{DATASET}` ({SETTING}, `{_repo}@{DATA_REVISION}`)",
        f"{N_ENT:,} thực thể, {int(_miss.sum()):,} thiếu ảnh (vector hằng đã kiểm tra). "
        f"Kế hoạch: **{PLANNED_SEEDS} seed** ({'42, 43, 44' if PLANNED_SEEDS == 3 else '42'}).",
        "",
        "| Bảng | Kích thước |",
        "|---|---|",
        *_rows,
        _dstat_msg,
    ]))
    return DATASET, DATA_DIR, N_ENT, PLANNED_SEEDS, RUN_NAMES, SETTING


@app.cell(hide_code=False)
def _(mo):
    hf_token_ui = mo.ui.text(kind="password", label="HF token (quyền write)", full_width=True)
    mo.vstack([
        mo.md("Dán HF token có quyền **write**, nhấn **Enter**, rồi mới bấm nút chạy. Token chỉ nằm trong bộ nhớ "
              "kernel, không ghi vào file notebook. Ô này chỉ phụ thuộc `mo`, nên chạy lại các cell khác không xoá token."),
        hf_token_ui,
    ])
    return (hf_token_ui,)


@app.cell
def _(HfApi, RESULTS_REPO, os, subprocess, sys):
    def run_parallel(jobs, cwd, on_done):
        """Chạy cùng lúc các lệnh trong jobs = {tag: (cmd, log_path)}. Log của từng lệnh vừa ghi vào log_path
        vừa in ra với tiền tố [tag]; mỗi lệnh xong thì gọi on_done(tag, exit_code) ngay, không chờ lệnh khác."""
        import selectors

        _env = {**os.environ, "PYTHONUNBUFFERED": "1",
                # chia CPU cho các tiến trình chạy cùng lúc (mỗi tiến trình còn 8 luồng C++ lấy mẫu âm)
                "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 1) // max(1, len(jobs))))}
        _sel = selectors.DefaultSelector()
        _procs, _logs = {}, {}
        try:
            for _tag, (_cmd, _log_path) in jobs.items():
                print(f"[{_tag}] $ " + " ".join(_cmd), flush=True)
                _logs[_tag] = open(_log_path, "w", encoding="utf-8")
                _procs[_tag] = subprocess.Popen(
                    [sys.executable if _cmd[0] == "python" else _cmd[0]] + _cmd[1:],
                    cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=_env,
                )
                _sel.register(_procs[_tag].stdout, selectors.EVENT_READ, _tag)
            _running = len(_procs)
            while _running:
                for _key, _ in _sel.select():
                    _tag = _key.data
                    _line = _key.fileobj.readline()
                    if _line:
                        print(f"[{_tag}] {_line}", end="", flush=True)
                        _logs[_tag].write(_line)
                        _logs[_tag].flush()
                        continue
                    _sel.unregister(_key.fileobj)
                    _running -= 1
                    _rc = _procs[_tag].wait()
                    _logs[_tag].close()
                    on_done(_tag, _rc)
        except BaseException:  # interrupt/stop: kill training so it does not keep running unattended
            for _p in _procs.values():
                if _p.poll() is None:
                    _p.kill()
            for _p in _procs.values():
                _p.wait()
            raise
        finally:
            for _f in _logs.values():
                _f.close()

    def push_results(folder, subdir, token, patterns=None):
        """Đẩy folder (chỉ các file khớp patterns, nếu có) lên RESULTS_REPO/subdir.
        Lỗi upload không làm hỏng kết quả local."""
        try:
            _api = HfApi(token=token)
            _api.create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
            _api.upload_folder(repo_id=RESULTS_REPO, repo_type="dataset", folder_path=folder,
                               path_in_repo=subdir, allow_patterns=patterns,
                               commit_message=f"Add {subdir} results")
            print(f"Uploaded {folder} -> {RESULTS_REPO}/{subdir}")
            return True
        except Exception as _e:
            print(f"Upload lên HF thất bại ({_e}). Hãy tải thủ công thư mục {folder} trước khi tắt session.")
            return False

    def remote_files(subdir, token):
        """Tên file đã có trên RESULTS_REPO/subdir (rỗng nếu repo chưa có)."""
        try:
            _fs = HfApi(token=token).list_repo_files(RESULTS_REPO, repo_type="dataset")
        except Exception:
            return set()
        return {os.path.basename(_p) for _p in _fs if _p.startswith(subdir + "/")}

    return push_results, remote_files, run_parallel


@app.cell
def _(PLANNED_SEEDS, RUN_NAMES, mo):
    # Mặc định = config gốc của NativE cho MKG-Y / MKG-W (baselines/NativE/scripts/run_mkgy.sh).
    # Tuning cùng ngân sách cho mọi model là tiêu chí 5 của P3.0 (làm sau).
    seed_ui = mo.ui.dropdown(options=["42", "43", "44"], value="42", label="Seed")
    scen_ui = mo.ui.multiselect(options=list(RUN_NAMES), value=list(RUN_NAMES), label="Kịch bản")
    epochs_ui = mo.ui.number(start=10, stop=5000, step=10, value=1000, label="Epochs")
    dim_ui = mo.ui.number(start=50, stop=1000, step=50, value=250, label="Dim")
    margin_ui = mo.ui.number(start=1, stop=24, step=1, value=4, label="Margin")
    batch_ui = mo.ui.dropdown(options=["512", "1024", "2048"], value="1024", label="Batch")
    neg_ui = mo.ui.dropdown(options=["32", "64", "128", "256"], value="128", label="Neg")
    lr_ui = mo.ui.text(value="1e-4", label="LR")
    lrg_ui = mo.ui.text(value="1e-4", label="LR generator")
    mu_ui = mo.ui.text(value="0.0001", label="mu")
    valid_steps_ui = mo.ui.number(start=1, stop=500, step=1, value=50, label="Đánh giá valid mỗi N epoch")
    valid_max_ui = mo.ui.number(start=0, stop=100000, step=500, value=0, label="Số bộ valid (0 = tất cả)")
    save_ckpt_ui = mo.ui.checkbox(value=True, label="Lưu checkpoint lên HF")
    parallel_ui = mo.ui.checkbox(value=False, label="Chạy các kịch bản song song trên cùng GPU")
    train_btn = mo.ui.run_button(label="▶ Train các kịch bản đã chọn")
    mo.vstack([
        mo.md(f"Kế hoạch cho dataset này: **{PLANNED_SEEDS} seed**. Mỗi lần bấm chạy một seed; đổi tham số "
              "**không** tự chạy lại training. Dùng cùng tham số cho mọi kịch bản (Δdepth so trong cùng config).\n\n"
              "**Session Molab tự tắt sau 12 giờ** và kịch bản đang chạy dở bị mất (NativE không chạy tiếp "
              "từ giữa chừng). Mỗi kịch bản trên FB15k-237-IMG mất khoảng 7,7 giờ (khoảng 0,1 giây/bước, bước = "
              "số bộ ba train / batch), nên với FB15k-237 chỉ chọn **một kịch bản mỗi session**. Chạy song song "
              "không nhanh hơn (đo 19/11: mỗi kịch bản chậm gần gấp đôi), nên để tắt."),
        mo.hstack([seed_ui, scen_ui]),
        mo.hstack([epochs_ui, dim_ui, margin_ui, batch_ui, neg_ui]),
        mo.hstack([lr_ui, lrg_ui, mu_ui, valid_steps_ui, valid_max_ui]),
        mo.hstack([save_ckpt_ui, parallel_ui]),
        train_btn,
    ])
    return (
        batch_ui,
        dim_ui,
        epochs_ui,
        lr_ui,
        lrg_ui,
        margin_ui,
        mu_ui,
        neg_ui,
        parallel_ui,
        save_ckpt_ui,
        scen_ui,
        seed_ui,
        train_btn,
        valid_max_ui,
        valid_steps_ui,
    )


@app.cell
def _(
    CODE_COMMIT,
    DATASET,
    DATA_DIR,
    NATIVE_DIR,
    RECORD_FILE,
    RUN_NAMES,
    WORK_DIR,
    batch_ui,
    dim_ui,
    epochs_ui,
    hf_token_ui,
    json,
    lr_ui,
    lrg_ui,
    margin_ui,
    mo,
    mu_ui,
    neg_ui,
    os,
    parallel_ui,
    push_results,
    remote_files,
    run_parallel,
    save_ckpt_ui,
    scen_ui,
    seed_ui,
    shutil,
    train_btn,
    valid_max_ui,
    valid_steps_ui,
):
    mo.stop(not train_btn.value, mo.md("⏸ Bấm nút ▶ ở trên để bắt đầu."))
    _token = hf_token_ui.value.strip()
    mo.stop(not _token, mo.md("⚠ Chưa nhập HF token ở ô phía trên: nhập, nhấn Enter, rồi bấm chạy lại."))
    _seed = int(seed_ui.value)
    _subdir = f"native/{DATASET}"
    RESULTS_DIR = os.path.join(WORK_DIR, "results", "native", DATASET)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    _done_remote = remote_files(_subdir, _token)
    train_status = {}
    _jobs = {}  # tag -> (stem, checkpoint, lệnh)
    for _tag in scen_ui.value:
        _run = RUN_NAMES[_tag]
        _stem = f"native_{DATASET}_{_tag}_seed{_seed}"
        _rank = f"ranks_{_stem}_test.csv"
        if os.path.basename(_rank) in _done_remote or os.path.exists(os.path.join(RESULTS_DIR, _rank)):
            print(f"=== {_tag}: đã có {_rank}, bỏ qua ===")
            train_status[_tag] = "đã có"
            continue
        _ckpt = os.path.join(NATIVE_DIR, "checkpoint", f"{_stem}.ckpt")
        if os.path.exists(_ckpt):
            os.remove(_ckpt)
        _cmd = [  # = scripts/run_mkgy.sh, cộng chọn checkpoint theo valid và ghi rank
            "python", "run_adv_wgan_gp.py",
            f"-dataset={_run}",
            f"-batch_size={int(batch_ui.value)}",
            f"-margin={int(margin_ui.value)}",
            f"-epoch={int(epochs_ui.value)}",
            f"-dim={int(dim_ui.value)}",
            f"-save={_ckpt}",
            f"-neg_num={int(neg_ui.value)}",
            f"-mu={float(mu_ui.value)}",
            f"-learning_rate={float(lr_ui.value)}",
            f"-lrg={float(lrg_ui.value)}",
            f"-seed={_seed}",
            "-select_on=valid",
            f"-valid_steps={int(valid_steps_ui.value)}",
            f"-valid_max={int(valid_max_ui.value)}",
            f"-rank_file={os.path.join(RESULTS_DIR, _rank)}",
        ]
        if _tag == "dstat" and RECORD_FILE not in _done_remote and not os.path.exists(os.path.join(RESULTS_DIR, RECORD_FILE)):
            # bản ghi bảng chỉ đi cùng lần chạy dstat đầu tiên; bản đã có trên HF hay đã có ở máy thì không ghi đè
            shutil.copyfile(os.path.join(DATA_DIR, RECORD_FILE), os.path.join(RESULTS_DIR, RECORD_FILE))
        elif _tag == "dstat":
            _local = os.path.join(RESULTS_DIR, RECORD_FILE)
            if RECORD_FILE in _done_remote and os.path.exists(_local):
                with open(_local, encoding="utf-8") as _f1, open(os.path.join(DATA_DIR, RECORD_FILE), encoding="utf-8") as _f2:
                    _same = json.load(_f1).get("sha256") == json.load(_f2).get("sha256")
                print(f"{RECORD_FILE}: giữ bản đã có (sha256 của bảng lần này {'khớp' if _same else 'KHÁC'} bản đó)")
            else:
                print(f"{RECORD_FILE}: giữ bản đã có")
        _jobs[_tag] = (_stem, _ckpt, _cmd)

    def _finish(tag, rc):
        # Kịch bản nào xong thì lưu checkpoint và đẩy ngay file của riêng nó (các kịch bản khác còn đang ghi).
        _stem, _ckpt, _ = _jobs[tag]
        if rc == 0 and save_ckpt_ui.value and os.path.exists(_ckpt):
            shutil.copy2(_ckpt, os.path.join(RESULTS_DIR, os.path.basename(_ckpt)))
        train_status[tag] = "xong" if rc == 0 else f"lỗi (exit {rc})"
        print(f"=== {tag}: {train_status[tag]} ===", flush=True)
        # dstat: đẩy kèm bản ghi bảng dstat_table.json chỉ khi HF chưa có (lần dstat đầu tiên, không ghi đè)
        _with_record = tag == "dstat" and RECORD_FILE not in _done_remote and os.path.exists(os.path.join(RESULTS_DIR, RECORD_FILE))
        push_results(RESULTS_DIR, _subdir, _token,
                     patterns=[f"*{_stem}*", RECORD_FILE] if _with_record else [f"*{_stem}*"])

    _mode = "song song" if parallel_ui.value else "lần lượt"
    print(f"=== seed {_seed}, code {CODE_COMMIT}, {_mode}: {', '.join(_jobs) or 'không còn gì để chạy'} ===",
          flush=True)
    for _group in ([list(_jobs)] if parallel_ui.value else [[_t] for _t in _jobs]):
        if _group:
            run_parallel({_t: (_jobs[_t][2], os.path.join(RESULTS_DIR, f"{_jobs[_t][0]}.log")) for _t in _group},
                         NATIVE_DIR, _finish)
    mo.md("### Kết quả train, seed {}\n\n".format(_seed)
          + "\n".join(f"- `{_k}`: {_v}" for _k, _v in train_status.items())
          + "\n\nSo dòng `Rank check ... C++: ... | Python: ...` trong log: hai bộ số phải khớp.")
    return RESULTS_DIR, train_status


@app.cell
def _(DATASET, DATA_DIR, REPO_ROOT, RESULTS_DIR, mo, os, seed_ui, subprocess, sys, train_status):
    # Metric từ rank CSV của seed này (một nguồn duy nhất: scripts/compute_metrics.py), so với control.
    _ = train_status
    _seed = int(seed_ui.value)
    _ranks = []
    for _tag in ("control", "dmean", "dstat"):
        _p = os.path.join(RESULTS_DIR, f"ranks_native_{DATASET}_{_tag}_seed{_seed}_test.csv")
        if os.path.exists(_p):
            _ranks.append(f"{_tag}={_p}")
    mo.stop(not _ranks, mo.md("Chưa có rank CSV nào trên máy cho seed này."))
    _out = os.path.join(RESULTS_DIR, f"metrics_native_{DATASET}_seed{_seed}.md")
    _cmd = [sys.executable, os.path.join(REPO_ROOT, "scripts", "compute_metrics.py"), "--data", DATA_DIR,
            "--ranks", *_ranks, "--out", _out]
    if any(_r.startswith("control=") for _r in _ranks) and len(_ranks) > 1:
        _cmd += ["--reference", "control"]
    _res = subprocess.run(_cmd, text=True, capture_output=True)
    print(_res.stderr[-2000:])
    mo.md(open(_out, encoding="utf-8").read() if _res.returncode == 0 and os.path.exists(_out)
          else f"compute_metrics lỗi (exit {_res.returncode}), xem stderr ở trên.")
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Tune baseline (NativE): lưới lr x margin, chọn theo valid, test một lần

        Chạy `scripts/baseline_molab_run.py native` ở nền (tự dựng thư viện, tải dữ liệu, đẩy record lên
        `geometry-mmkg-results/native-tune/`). Chế độ: `author` = lệnh gốc của tác giả, `base` / `edge` = lưới chính /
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
    _cells = btn.CELLS["native"]
    tune_datasets = mo.ui.multiselect(options=list(_cells), value=list(_cells)[:1], label="Dataset")
    tune_scenarios = mo.ui.multiselect(
        options=sorted({s for v in _cells.values() for s in v}), value=["control"], label="Kịch bản")
    tune_mode = mo.ui.dropdown(options=list(brn.MODES) + ["reuse-check"], value="base", label="Chế độ")
    tune_epochs = mo.ui.number(start=0, stop=100000, value=0, label="Epoch (chỉ chế độ author; 0 = của tác giả)")
    tune_dry = mo.ui.checkbox(label="Chỉ liệt kê lệnh (--dry-run)")
    tune_token = mo.ui.text(kind="password", label="HF token (quyền write)", full_width=True)
    tune_btn = mo.ui.run_button(label="▶ Chạy / chạy tiếp tune NativE")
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
    _bad = [(d, s) for d in _ds for s in _sc if s not in btn.CELLS["native"][d]]
    mo.stop(bool(_bad), mo.md(f"⚠ Ô không tồn tại (dataset, kịch bản): {_bad}"))
    _argv = brn.runner_command("native", _ds, _sc, tune_mode.value)
    import sys as _s
    _argv[0] = _s.executable
    if tune_mode.value == "author" and tune_epochs.value:
        _argv += ["--epochs", str(int(tune_epochs.value))]
    if tune_dry.value:
        _argv.append("--dry-run")
    TUNE_RUNS = "/marimo/runs/native"
    _msg = bnb.launch(_argv, TUNE_RUNS, {**os.environ, "HF_TOKEN": _tok, "REPO_ROOT": REPO_ROOT},
                      baseline="native", cwd=REPO_ROOT)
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
    mo.md("### Tiến độ tune (progress.txt)\n```\n" + bnb.progress("/marimo/runs/native") + "\n```")
    return


@app.cell
def _(mo):
    tune_summary_btn = mo.ui.run_button(label="Tóm tắt kết quả tune NativE trên HF")
    tune_summary_btn
    return (tune_summary_btn,)


@app.cell
def _(bnb, mo, tune_datasets, tune_scenarios, tune_summary_btn, tune_token):
    # Summary of the records already on HF (read-only; needs a token that can read the results repo).
    mo.stop(not tune_summary_btn.value, mo.md("⏸ Bấm nút để tóm tắt."))
    mo.stop(not tune_token.value.strip(), mo.md("⚠ Nhập HF token trước."))
    mo.md(bnb.summary_md("native", list(tune_datasets.value), list(tune_scenarios.value), tune_token.value.strip()))
    return


if __name__ == "__main__":
    app.run()
