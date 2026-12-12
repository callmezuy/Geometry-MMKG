"""
Queue runner of NativE / SNAG / MoMoK on Molab (scripts/baseline_molab_run.py): fake HF api and fake execute, no
network, no training. Run from Code/:  python tests/test_baseline_runner.py
"""
import contextlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import baseline_molab_run as mr  # noqa: E402
import baseline_runs as br  # noqa: E402
import baseline_tune as bt  # noqa: E402


@contextlib.contextmanager
def unknown_budgets(*keys):
    """Run a block as if these (baseline, dataset) budgets were not set yet (BUDGETS grows as author runs finish)."""
    old = {k: bt.BUDGETS.pop(k) for k in keys if k in bt.BUDGETS}
    try:
        yield
    finally:
        bt.BUDGETS.update(old)

DS = "FB15k-237-IMG"


class FakeApi:
    def __init__(self, files=()):
        self.files = set(files)
        self.content = {}
        self.calls = []
        self._ever = []

    def list_repo_files(self, repo_id, repo_type=None):
        return sorted(self.files)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message=None):
        if isinstance(path_or_fileobj, (bytes, bytearray)):
            data = bytes(path_or_fileobj)
        else:
            with open(path_or_fileobj, "rb") as f:
                data = f.read()
        self.calls.append(("upload", path_in_repo))
        self.content[path_in_repo] = data
        self.files.add(path_in_repo)

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw.get("path_in_repo")))

    def delete_file(self, path_in_repo, repo_id, repo_type=None):
        self.calls.append(("delete", path_in_repo))
        self.files.discard(path_in_repo)

    def dataset_info(self, repo_id, files_metadata=False):
        sib = [SimpleNamespace(rfilename=f, lfs=SimpleNamespace(sha256="sha:" + f) if "ckpt_" in f else None)
               for f in sorted(self.files)]
        return SimpleNamespace(siblings=sib)

    def list_lfs_files(self, repo_id, repo_type=None):
        return [SimpleNamespace(file_oid="sha:" + f, filename=f) for f in self._ever if "ckpt_" in f]

    def permanently_delete_lfs_files(self, repo_id, files, repo_type=None, rewrite_history=False):
        self.calls.append(("purge", sorted(f.filename for f in files)))

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        p = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(self.content.get(filename, b"{}"))
        return p

    def uploads(self):
        return [p for k, p in self.calls if k == "upload"]


def fake_execute(rcs, log=None):
    """rcs: exit codes in order of calls. A run that exits 0 writes the files its kind produces."""
    calls = []

    def execute(argv, cwd, log_path):
        i = len(calls)
        calls.append(argv)
        rc = rcs[i] if i < len(rcs) else 0
        if log is not None:
            log.append((argv, cwd, log_path))
        d = os.path.dirname(log_path)
        open(log_path, "w").write("training log\n")
        if rc == 0:
            for i, a in enumerate(argv):
                flag = next((f for f in ("record", "best_ckpt", "rank_file") if a in (f"-{f}", f"--{f}")), None)
                if flag:
                    path = argv[i + 1]
                elif a.split("=")[0] in ("-record", "-best_ckpt", "-rank_file"):
                    flag, path = a.split("=")[0][1:], a.split("=", 1)[1]
                else:
                    continue
                with open(path, "w") as f:
                    f.write(json.dumps({"every": 50, "history": [[50, 0.3]], "best_epoch": 400,
                                        "best_valid_mrr": 0.3, "stopped_early": False, "epochs": 500,
                                        "seconds": 100.0, "tested": False, "args": {}}) if flag == "record" else "x")
        del d
        return rc
    return execute


def _specs(kind="tune"):
    B = bt.BUDGETS[("native", DS)]
    return [br.RunSpec("native", DS, "control", lr, 4, B, 42, kind) for lr in (3e-5, 1e-4, 3e-4)]


def _queue(specs, api, rcs, log=None, **kw):
    runs = tempfile.mkdtemp()
    res = mr.run_queue(specs, api, fake_execute(rcs, log), runs_dir=runs, repo_root="/nonexistent", **kw)
    return res, runs


def test_exit0_uploads_everything_record_last():
    api = FakeApi()
    log = []
    spec = _specs()[0]
    res, runs = _queue([spec], api, [0], log)
    d = br.hf_dir(spec)
    st = br.stem(spec)
    ups = api.uploads()
    assert ups[-1] == f"{d}/record_{st}.json", ups
    assert f"{d}/ckpt_{st}.pt" in ups and f"{d}/train_{st}.log" in ups
    assert not any("ranks_" in u for u in ups)   # a tune run never produces a rank file upload
    rec = json.loads(api.content[f"{d}/record_{st}.json"])
    assert rec["config_tag"] == "lr3e-05-m4" and rec["lr"] == 3e-05 and rec["axis2"] == 4
    assert rec["baseline"] == "native" and rec["dataset"] == DS and rec["scenario"] == "control"
    assert rec["kind"] == "tune" and rec["seed"] == 42
    assert rec["command"] == " ".join(log[0][0]) and rec["commit"] == "unknown"
    assert res[0]["status"] == "done"
    assert log[0][0][:2] == ["python", "run_adv_wgan_gp.py"] and log[0][1].endswith(os.path.join("baselines", "NativE")) \
        or "NativE" in log[0][1]


def test_exit1_uploads_nothing_and_continues():
    api = FakeApi()
    specs = _specs()
    res, runs = _queue(specs, api, [1, 0, 0])
    assert [r["status"] for r in res] == ["failed", "done", "done"]
    bad = br.hf_dir(specs[0])
    assert not any(u.startswith(bad + "/") for u in api.uploads())
    assert any(u.startswith(br.hf_dir(specs[1]) + "/") for u in api.uploads())


def test_exit4_stops_queue():
    api = FakeApi()
    res, runs = _queue(_specs(), api, [0, 4, 0])
    assert [r["status"] for r in res] == ["done", "stopped"]
    assert len(res) == 2 and not any(u.startswith(br.hf_dir(_specs()[1]) + "/") for u in api.uploads())
    prog = open(os.path.join(runs, "progress.txt")).read()
    assert "rank mismatch" in prog and "exit 4" in prog


def test_done_remote_is_skipped():
    specs = _specs()
    api = FakeApi([f"{br.hf_dir(specs[0])}/record_{br.stem(specs[0])}.json"])
    log = []
    res, runs = _queue(specs, api, [0, 0], log)
    assert len(log) == 2 and [r["stem"] for r in res] == [br.stem(s) for s in specs[1:]]


def test_missing_output_is_not_done():
    api = FakeApi()
    runs = tempfile.mkdtemp()

    def empty(argv, cwd, log_path):
        open(log_path, "w").write("x")
        return 0
    res = mr.run_queue(_specs()[:1], api, empty, runs_dir=runs, repo_root="/nonexistent")
    assert res[0]["status"] == "failed" and api.uploads() == []


def test_test_run_downloads_checkpoint_uploads_ranks_last():
    tune = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "tune")
    test = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "test")
    ck = f"{br.hf_dir(tune)}/ckpt_{br.stem(tune)}.pt"
    api = FakeApi([ck])
    api.content[ck] = b"weights"
    log = []
    res, runs = _queue([test], api, [0], log)
    assert res[0]["status"] == "done"
    argv = log[0][0]
    assert any(a.startswith("-test_only=") and a.endswith(f"ckpt_{br.stem(test)}.pt") for a in argv)
    assert api.uploads()[-1] == f"{br.hf_dir(test)}/ranks_{br.stem(test)}.csv"
    assert br.hf_dir(test).startswith("native-e3/")


def test_writes_only_allowed_prefixes():
    api = FakeApi()
    for bad in ("native/x.json", "momok/FB/a", "geometry-x/a", "feature-transe-a/b", "native-tuned/x"):
        try:
            mr.upload(api, "/dev/null", bad, "m")
        except AssertionError:
            continue
        raise AssertionError(f"{bad} was accepted")
    try:
        mr.remove(api, "snag/x")
    except AssertionError:
        pass
    else:
        raise AssertionError("delete outside allowed prefixes")
    assert api.calls == []
    mr.upload(api, os.devnull, "snag-smoke/a.json", "m")


def _ck(api, tag, ever):
    for n in (f"ckpt_native_{DS}_control_{tag}_seed42.pt", f"record_native_{DS}_control_{tag}_seed42.json"):
        p = f"native-tune/{DS}/control/{tag}/{n}"
        api.files.add(p)
        ever.append(p)


def test_prune_cell_only_non_chosen_ckpts_of_that_cell():
    api = FakeApi()
    ever = []
    for tag in ("lr1e-04-m4", "lr3e-05-m4", "lr3e-04-m8"):
        _ck(api, tag, ever)
    other = f"native-tune/{DS}/dmean/lr1e-04-m4/ckpt_x.pt"
    other2 = f"native-tune/MKG-Y/control/lr3e-05-m4/ckpt_y.pt"
    e3 = f"native-e3/{DS}/control/ranks_a.csv"
    api.files.update([other, other2, e3])
    ever += [other, other2]
    api._ever = ever
    mr.prune_cell(api, "native", DS, "control", "lr1e-04-m4")
    deleted = sorted(p for k, p in api.calls if k == "delete")
    assert deleted == [f"native-tune/{DS}/control/lr3e-04-m8/ckpt_native_{DS}_control_lr3e-04-m8_seed42.pt",
                       f"native-tune/{DS}/control/lr3e-05-m4/ckpt_native_{DS}_control_lr3e-05-m4_seed42.pt"], deleted
    assert {other, other2, e3} <= api.files
    assert f"native-tune/{DS}/control/lr1e-04-m4/ckpt_native_{DS}_control_lr1e-04-m4_seed42.pt" in api.files
    assert any(p.endswith("record_native_%s_control_lr3e-05-m4_seed42.json" % DS) for p in api.files)
    purge = [p for k, p in api.calls if k == "purge"]
    assert len(purge) == 1 and len(purge[0]) == 2 and all("lr1e-04-m4" not in f for f in purge[0])


def _rec(lr, a2, epochs, best_epoch, mrr, tag, seed=42, **kw):
    r = {"baseline": "native", "dataset": DS, "scenario": "control", "lr": lr, "axis2": a2, "epochs": epochs,
         "best_epoch": best_epoch, "best_valid_mrr": mrr, "stopped_early": False, "seed": seed, "config_tag": tag,
         "kind": "tune", "seconds": 1000.0}
    r.update(kw)
    return r


def test_finalize_cell_writes_cell_json_and_prunes():
    api = FakeApi()
    ever = []
    for tag in ("lr1e-04-m4", "lr3e-05-m4"):
        _ck(api, tag, ever)
    api._ever = ever
    recs = [_rec(1e-4, 4, 500, 400, 0.30, "lr1e-04-m4"), _rec(3e-5, 4, 500, 400, 0.28, "lr3e-05-m4")]
    cell = mr.finalize_cell(api, "native", DS, "control", recs)
    assert cell["config_tag"] == "lr1e-04-m4" and cell["epochs"] == 500 and cell["budget"] == 500
    assert cell["tune_runs"] == ["lr1e-04-m4", "lr3e-05-m4"]
    path = f"native-e3/{DS}/control/cell.json"
    assert json.loads(api.content[path])["config_tag"] == "lr1e-04-m4"
    assert [p for k, p in api.calls if k == "delete"] == [
        f"native-tune/{DS}/control/lr3e-05-m4/ckpt_native_{DS}_control_lr3e-05-m4_seed42.pt"]


def test_finalize_cell_reused_choice_keeps_author_checkpoint():
    api = FakeApi()
    ever = []
    for tag in ("lr0.0001-m4-ep1000", "lr3e-05-m4"):
        _ck(api, tag, ever)
    api._ever = ever
    recs = [_rec(1e-4, 4, 1000, 300, 0.31, "lr0.0001-m4-ep1000", kind="author", reused=True,
                 test_ranks="native-e3/x.csv"), _rec(3e-5, 4, 500, 400, 0.28, "lr3e-05-m4")]
    cell = mr.finalize_cell(api, "native", DS, "control", recs)
    assert cell["config_tag"] == "lr0.0001-m4-ep1000" and cell["reused"] is True
    assert f"native-e3/{DS}/control/cell.json" in api.files
    deleted = [p for k, p in api.calls if k == "delete"]
    assert all("lr3e-05-m4" in p and p.startswith("native-tune/") for p in deleted) and len(deleted) == 1


def test_dry_run_estimates_warns_and_runs_nothing():
    spec = br.RunSpec("snag", "MKG-Y", "control", 1e-4, 12, 8000, 42, "author")
    other = br.RunSpec("snag", "MKG-Y", "dmean", 1e-4, 12, 500, 42, "tune")
    recs = [{"baseline": "snag", "dataset": "MKG-Y", "epochs": 8000, "seconds": 7.6 * 8000}]
    out = []
    n = mr.dry_run([spec, other], recs, set(), runs_dir="/runs", out=out.append)
    text = "\n".join(out)
    assert n == 2
    assert "run_mmkgc.py" in text and "-dataset=MKG-Y-v0 " in text
    assert text.count("WARN > 11 h") == 1 and "16.9 h" in text   # only the 8000-epoch run
    out2 = []
    mr.dry_run([spec], [], set(), runs_dir="/runs", out=out2.append)
    assert "unknown" in "\n".join(out2) and "WARN" not in "\n".join(out2)


def test_dry_run_skips_done_specs():
    spec = _specs()[0]
    done = {f"{br.hf_dir(spec)}/record_{br.stem(spec)}.json"}
    out = []
    assert mr.dry_run([spec], [], done, runs_dir="/runs", out=out.append) == 0


def test_commit_unknown_when_git_fails():
    assert mr.commit_of("/nonexistent/dir") == "unknown"


def test_resume_hooks_order():
    for b, lr, a2, flag in (("momok", 5e-4, 1e-4, "--resume"), ("snag", 1e-4, 12, "-resume=")):
        _resume_hooks_order(br.RunSpec(b, DS, "control", lr, a2, 1000, 42, "tune"), flag)


def _resume_hooks_order(spec, flag):
    events = []

    class Res:
        def status(self, run):
            events.append("status")
            return "resume"

        def restore(self, run, d):
            events.append("restore")

        def start(self, run, d):
            events.append("start")

        def stop(self):
            events.append("stop")

        def finished(self, run, d):
            events.append("finished")

    api = FakeApi()
    log = []
    res, runs = _queue([spec], api, [0], log, resume=Res())
    assert events == ["status", "restore", "start", "stop", "finished"], events
    argv = log[0][0]
    if flag == "--resume":
        assert argv[argv.index(flag) + 1].endswith("resume.pt")
    else:
        assert [a.endswith("resume.pt") for a in argv if a.startswith(flag)] == [True], argv


def test_prune_of_the_resume_repo_keeps_young_files():
    """Another sandbox may have stored a file whose commit is not there yet: only old unused files are deleted."""
    import datetime
    import importlib
    os.environ.setdefault("HF_TOKEN", "x")
    hf = importlib.import_module("momok_hf")
    now = datetime.datetime.now(datetime.timezone.utc)
    ago = lambda m: now - datetime.timedelta(minutes=m)  # noqa: E731
    stored = [SimpleNamespace(file_oid=o, pushed_at=t) for o, t in
              (("live", ago(200)), ("old", ago(90)), ("uploading", ago(1)))]
    gone = []
    old_api, hf.api = hf.api, SimpleNamespace(
        list_repo_commits=lambda *a, **k: [SimpleNamespace(created_at=now)],
        dataset_info=lambda *a, **k: SimpleNamespace(siblings=[SimpleNamespace(lfs=SimpleNamespace(sha256="live"))]),
        list_lfs_files=lambda *a, **k: stored,
        permanently_delete_lfs_files=lambda repo, files, **k: gone.extend(f.file_oid for f in files))
    try:
        hf.prune()
    finally:
        hf.api = old_api
    assert gone == ["old"], gone


def test_author_only_cell_from_author_run_to_cell_json():
    """SNAG Spatial-VRD-Trans (baseline_tune.AUTHOR_ONLY): test takes the author checkpoint, cell.json says not tuned."""
    b, ds = "snag", "Spatial-VRD-Trans"
    author = br.RunSpec(b, ds, "control", 1e-4, 12, 8000, 42, "author")
    recs = [{"baseline": b, "dataset": ds, "scenario": "control", "kind": "author", "lr": 1e-4, "axis2": 12,
             "epochs": 8000, "best_epoch": 5900, "best_valid_mrr": 0.3759, "seed": 42, "stopped_early": True,
             "config_tag": "lr0.0001-m12-ep8000"}]
    ck = f"{br.hf_dir(author)}/ckpt_{br.stem(author)}.pt"
    remote = {f"{br.hf_dir(author)}/record_{br.stem(author)}.json", ck}
    specs = mr.plan_cell(b, ds, "control", "test", recs, None, remote)
    assert [s.kind for s in specs] == ["test"]
    assert ck in {f"{br.hf_dir(s)}/ckpt_{br.stem(s)}.pt" for s in mr._source_specs(specs[0])}
    try:
        mr.plan_cell(b, ds, "control", "formal", recs, None, remote)
    except ValueError as e:
        assert "cell.json" in str(e)
    else:
        raise AssertionError("formal before test must be refused")
    api = FakeApi({ck})
    cell = mr.finalize_cell(api, b, ds, "control", recs)
    assert cell["tuned"] is False and cell["epochs"] == cell["formal_epochs"] == cell["budget"] == 8000
    assert cell["config_tag"] == "lr0.0001-m12-ep8000" and ck in set(api.list_repo_files("r", repo_type="dataset"))
    remote.add(mr.cell_json_path(b, ds, "control"))
    specs = mr.plan_cell(b, ds, "control", "formal", recs, None, remote)
    assert [(s.seed, s.epochs) for s in specs] == [(43, 8000), (44, 8000)]


def test_native_save_directory_exists_before_execute():
    seen = []

    def execute(argv, cwd, log_path):
        save = next(a for a in argv if a.startswith("-save="))[len("-save="):]
        seen.append(os.path.isdir(os.path.dirname(save)))
        return 1
    spec = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 43, "formal")
    mr.run_queue([spec], FakeApi(), execute, runs_dir=tempfile.mkdtemp(), repo_root="/nonexistent")
    assert seen == [True]


def _grid_recs(best=(3e-5, 4)):
    recs = []
    for lr in (3e-5, 1e-4, 3e-4):
        for m in (4, 8):
            tag = bt.config_tag("native", lr, m)
            recs.append(_rec(lr, m, 500, 400, 0.30 if (lr, m) == best else 0.2, tag))
    return recs


def _remote(recs, extra=()):
    """HF file set holding the done file (record) of every tune record, plus extra paths."""
    out = {br._done_file(br.RunSpec("native", DS, "control", r["lr"], r["axis2"], r["epochs"], 42, "tune")) for r in recs}
    return out | set(extra)


def test_mode_test_refuses_while_edge_pending():
    recs = _grid_recs()
    try:
        mr.plan_cell("native", DS, "control", "test", recs, None, _remote(recs))
    except ValueError as e:
        assert "not final" in str(e) and "edge" in str(e)
    else:
        raise AssertionError("mode test must refuse")
    for lr, m in ((1e-5, 4), (3e-5, 2)):   # both edge points tested, worse
        recs.append(_rec(lr, m, 500, 400, 0.25, bt.config_tag("native", lr, m)))
    specs = mr.plan_cell("native", DS, "control", "test", recs, None, _remote(recs))
    assert [(s.kind, s.lr) for s in specs] == [("test", 3e-5)]


def test_upload_error_stops_queue_and_is_logged():
    class Boom(FakeApi):
        def upload_file(self, *a, **k):
            raise OSError("network down")
    api = Boom()
    log = []
    res, runs = _queue(_specs(), api, [0, 0, 0], log)
    assert [r["status"] for r in res] == ["upload_failed"] and len(log) == 1
    prog = open(os.path.join(runs, "progress.txt")).read()
    assert "network down" in prog and prog.strip().splitlines()[-1].startswith("STOPPED")


def test_run_cell_prepare_failure_skips_cell():
    runs = tempfile.mkdtemp()
    calls = []

    def bad(ds, sc):
        raise RuntimeError("no disk")
    st = mr.run_cell(FakeApi(), lambda *a: calls.append(a) or 0, "native", DS, "control", "base", [], _specs(),
                     runs, "/nonexistent", prepare_fn=bad)
    assert st == "failed" and calls == []
    assert "FAIL native/%s/control" % DS in open(os.path.join(runs, "progress.txt")).read()


def test_rerun_of_test_with_ranks_on_hf_still_finalizes():
    test = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "test")
    api = FakeApi([f"{br.hf_dir(test)}/ranks_{br.stem(test)}.csv"])
    ever = []
    for tag in ("lr0.0001-m4", "lr3e-05-m4"):
        _ck(api, tag, ever)
    api._ever = ever
    recs = [_rec(1e-4, 4, 500, 400, 0.30, "lr0.0001-m4"), _rec(3e-5, 4, 500, 400, 0.28, "lr3e-05-m4")]
    for _ in range(2):   # idempotent
        st = mr.run_cell(api, lambda *a: 1 / 0, "native", DS, "control", "test", recs, [test], tempfile.mkdtemp(),
                         "/nonexistent")
        assert st == "ok"
    assert f"native-e3/{DS}/control/cell.json" in api.files
    assert [p for k, p in api.calls if k == "delete"] == [
        f"native-tune/{DS}/control/lr3e-05-m4/ckpt_native_{DS}_control_lr3e-05-m4_seed42.pt"]


def test_test_run_finds_author_checkpoint_with_ep_suffix():
    author = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "author")
    test = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "test")
    ck = f"{br.hf_dir(author)}/ckpt_{br.stem(author)}.pt"
    assert br.stem(author) != br.stem(test)
    api = FakeApi([ck])
    api.content[ck] = b"w"
    res, runs = _queue([test], api, [0])
    assert res[0]["status"] == "done", res


def test_prune_cell_tag_prefix_is_not_a_match():
    api = FakeApi()
    ever = []
    for tag in ("lr0.0001-m4", "lr0.0001-m48"):
        _ck(api, tag, ever)
    api._ever = ever
    mr.prune_cell(api, "native", DS, "control", "lr0.0001-m4")
    assert [p for k, p in api.calls if k == "delete"] == [
        f"native-tune/{DS}/control/lr0.0001-m48/ckpt_native_{DS}_control_lr0.0001-m48_seed42.pt"]


def test_planning_errors_leave_a_trace():
    class Down(FakeApi):
        def list_repo_files(self, repo_id, repo_type=None):
            raise ConnectionError("offline")
    runs = tempfile.mkdtemp()
    assert mr.plan_cells(Down(), "native", [DS], ["control"], "base", None, runs) is None
    lines = open(os.path.join(runs, "progress.txt")).read().strip().splitlines()
    assert "FAIL planning" in lines[0] and "offline" in lines[0]
    runs = tempfile.mkdtemp()
    assert _main(["native", "--datasets", DS, "--scenarios", "control", "--mode", "base"], runs, Down()) == 1
    lines = open(os.path.join(runs, "progress.txt")).read().strip().splitlines()
    assert "FAIL planning" in lines[0] and lines[-1].startswith("STOPPED")

    class NoDownload(FakeApi):
        def hf_hub_download(self, *a, **k):
            raise ConnectionError("reset")
    api = NoDownload([f"native-tune/{DS}/control/t/record_a.json", f"native-tune/{DS}/dmean/t/record_b.json"])
    runs = tempfile.mkdtemp()
    cells, remote, refused = mr.plan_cells(api, "native", [DS], ["control", "dmean"], "author", None, runs)
    assert cells == [] and len(remote) == 2 and refused == 2
    text = open(os.path.join(runs, "progress.txt")).read()
    assert f"FAIL native/{DS}/control" in text and f"FAIL native/{DS}/dmean" in text and "reset" in text


def _reuse_fetch(api, path, dest):
    """Stands in for the HF download of the old NativE log (the real log lines of the first and last evaluations)."""
    os.makedirs(dest, exist_ok=True)
    local = os.path.join(dest, os.path.basename(path))
    mrr = [0.3313, 0.3369, 0.34, 0.3393, 0.3396, 0.3379, 0.3385, 0.3378, 0.3388, 0.34, 0.3387, 0.3384, 0.3394, 0.3381,
           0.3389, 0.3362, 0.3383, 0.3397, 0.3379, 0.337]
    with open(local, "w", encoding="utf-8") as f:
        for i, m in enumerate(mrr):
            e = 50 * (i + 1) - 1
            f.write(f"[ValidSelector] epoch {e}: valid MRR {m:.4f} | MR 1.0 | H@1 0.1 | H@10 0.2  "
                    f"(best 0.3400 @ epoch {499 if e >= 499 else 149})\r")
    return local


def test_reuse_check_uploads_record_only_with_zero_ties():
    runs, api, calls = tempfile.mkdtemp(), FakeApi(), []

    def zero(entry, d):
        calls.append(entry["name"])
        return 0, 0
    assert mr.reuse_check(api, DS, "control", runs, zero, _reuse_fetch, log=lambda m: None) is True
    ups = [p for k, p in api.calls if k == "upload"]
    assert len(ups) == 1 and ups[0].startswith("native-tune/FB15k-237-IMG/control/lr0.0001-m4-ep1000/record_")
    rec = json.loads(api.content[ups[0]])
    assert rec["ties_valid"] == 0 and rec["ties_test"] == 0 and rec["reused"] is True and rec["kind"] == "author"
    assert rec["best_epoch"] == 500 and rec["test_ranks"].startswith("native/FB15k-237-IMG/ranks_native_")
    assert calls == ["native_FB15k-237-IMG_control_seed42"]
    # the record is the done file of the author spec, and mode author plans nothing for the cell
    spec = br.RunSpec("native", DS, "control", 1e-4, 4, 1000, 42, "author")
    assert br.pending([spec], api.files) == [] and br.plan_runs("native", DS, "control", "author", [rec]) == []
    # a second call finds the record and does not check again
    assert mr.reuse_check(api, DS, "control", runs, zero, _reuse_fetch, log=lambda m: None) is True
    assert calls == ["native_FB15k-237-IMG_control_seed42"] and len([1 for k, _ in api.calls if k == "upload"]) == 1


def test_reuse_check_with_any_tie_uploads_nothing_and_says_so():
    for tv, tt in ((3, 0), (0, 2)):
        runs, api = tempfile.mkdtemp(), FakeApi()
        assert mr.reuse_check(api, DS, "control", runs, lambda e, d: (tv, tt), _reuse_fetch, log=lambda m: None) is False
        assert api.calls == [] and api.files == set()
        text = open(os.path.join(runs, "progress.txt"), encoding="utf-8").read()
        assert (f"FAIL reuse-check control: {tv + tt} ties — not reusable; mode base will run the author point at "
                f"500 epochs") in text
    runs, api = tempfile.mkdtemp(), FakeApi()
    mr.reuse_check(api, DS, "dmean", runs, lambda e, d: (1, 0), _reuse_fetch, log=lambda m: None)
    assert "FAIL reuse-check dmean: 1 ties" in open(os.path.join(runs, "progress.txt"), encoding="utf-8").read()
    assert api.calls == []


def test_reuse_check_mode_is_a_cli_mode_and_guarded_path():
    import inspect
    assert "reuse-check" in inspect.getsource(mr.main)
    assert all(p.startswith(mr.PREFIXES) for p in ("native-tune/x",))
    try:
        mr.upload(FakeApi(), "x", "native/FB15k-237-IMG/record.json", "m")
    except AssertionError:
        pass
    else:
        raise AssertionError("native/ must stay write-protected")


# ---- final review fixes -----------------------------------------------------------------------------------------

def _main(argv, runs, api):
    """baseline_molab_run.main with a fake api; setup / prepare / training never reached in these tests."""
    old = os.environ.get("RUNS_DIR")
    os.environ["RUNS_DIR"] = runs
    try:
        return mr.main(argv, make_api=lambda: api)
    finally:
        if old is None:
            del os.environ["RUNS_DIR"]
        else:
            os.environ["RUNS_DIR"] = old


def _progress(runs):
    return open(os.path.join(runs, "progress.txt"), encoding="utf-8").read().strip().splitlines()


def test_finalize_cell_probe_ignores_non_reusable_author_2b_run():
    """NativE MKG-Y with B = 500: the author run (1000 epochs, best epoch 700, highest valid MRR) is not reusable and
    is not the convergence rerun of the grid choice, so cell.json names the grid choice and prune keeps its checkpoint."""
    key = ("native", "MKG-Y")
    bt.BUDGETS[key] = 500
    try:
        api = FakeApi()
        ever = []
        tags = []
        for lr in (3e-5, 1e-4, 3e-4):
            for m in (4, 8):
                tags.append(bt.config_tag("native", lr, m))
        tags.append("lr0.0001-m4-ep1000")
        for tag in tags:
            for n in (f"ckpt_native_MKG-Y_control_{tag}_seed42.pt",):
                p = f"native-tune/MKG-Y/control/{tag}/{n}"
                api.files.add(p)
                ever.append(p)
        api._ever = ever
        recs = [dict(_rec(lr, m, 500, 300, 0.30 if (lr, m) == (3e-4, 8) else 0.2, bt.config_tag("native", lr, m)),
                     dataset="MKG-Y") for lr in (3e-5, 1e-4, 3e-4) for m in (4, 8)]
        recs.append(dict(_rec(1e-4, 4, 1000, 700, 0.99, "lr0.0001-m4-ep1000", kind="author"), dataset="MKG-Y"))
        cell = mr.finalize_cell(api, "native", "MKG-Y", "control", recs)
        assert cell["config_tag"] == "lr0.0003-m8" and cell["epochs"] == 500 and cell["formal_epochs"] == 500
        kept = [f for f in api.files if "/ckpt_" in f]
        assert kept == ["native-tune/MKG-Y/control/lr0.0003-m8/ckpt_native_MKG-Y_control_lr0.0003-m8_seed42.pt"], kept
    finally:
        del bt.BUDGETS[key]


def test_finalize_cell_reused_author_rerun_formal_epochs():
    # reused author run of 2B (best 500 > 0.9 B): it is the author point and its own convergence rerun -> formal 2B
    api = FakeApi()
    recs = [_rec(1e-4, 4, 1000, 500, 0.31, "lr0.0001-m4-ep1000", kind="author", reused=True, test_ranks="x.csv"),
            _rec(3e-5, 4, 500, 400, 0.28, "lr3e-05-m4")]
    cell = mr.finalize_cell(api, "native", DS, "control", recs)
    assert cell["config_tag"] == "lr0.0001-m4-ep1000" and cell["epochs"] == 1000 and cell["formal_epochs"] == 1000


def test_order_gates():
    recs = _grid_recs()
    cell_json = f"native-e3/{DS}/control/cell.json"
    remote = _remote(recs)

    def refused(mode, rem, recs=recs):
        try:
            mr.plan_cell("native", DS, "control", mode, recs, None, rem)
        except ValueError as e:
            return str(e)
        return None
    # base runs pending: edge / converge / test / formal refuse
    half = _remote(recs[:3])
    for mode in ("edge", "converge", "test", "formal"):
        msg = refused(mode, half)
        assert msg and "base" in msg and "pending" in msg, (mode, msg)
    msg = refused("formal", half | {cell_json})
    assert msg and "base" in msg and "pending" in msg, msg
    # formal needs cell.json (choice final)
    msg = refused("formal", remote)
    assert msg and "cell.json" in msg, msg
    # once cell.json is on HF: base / edge / converge refuse; test and formal go on
    for mode in ("base", "edge", "converge"):
        msg = refused(mode, remote | {cell_json})
        assert msg and "cell.json" in msg and "final" in msg, (mode, msg)
    assert refused("formal", remote | {cell_json}) is None
    assert refused("base", remote) is None and refused("edge", remote) is None


def test_refusals_go_to_progress_and_end_with_alldone():
    runs = tempfile.mkdtemp()
    api = FakeApi([f"native-e3/{DS}/control/cell.json"])
    rc = _main(["native", "--datasets", DS, "--scenarios", "control", "--mode", "base"], runs, api)
    lines = _progress(runs)
    assert any(l.startswith(f"FAIL native/{DS}/control") and "cell.json" in l and "skipped" in l for l in lines), lines
    assert lines[-1].startswith("ALLDONE") and rc == 1
    assert api.uploads() == []
    # SNAG author without --epochs: refusal line, nothing run
    runs = tempfile.mkdtemp()
    with unknown_budgets(("snag", "MKG-Y")):
        rc = _main(["snag", "--datasets", "MKG-Y", "--scenarios", "control", "--mode", "author"], runs, FakeApi())
    text = "\n".join(_progress(runs))
    assert "FAIL snag/MKG-Y/control" in text and "--epochs" in text and "P4.0" in text
    assert _progress(runs)[-1].startswith("ALLDONE")


def test_dry_run_writes_progress_lines():
    runs = tempfile.mkdtemp()
    rc = _main(["native", "--datasets", DS, "--scenarios", "control", "--mode", "base", "--dry-run"], runs, FakeApi())
    lines = _progress(runs)
    assert rc == 0 and lines[-1].startswith("ALLDONE")
    dry = [l for l in lines if l.startswith("DRY")]
    assert sum("[tune]" in l for l in dry) == 6 and any("run_adv_wgan_gp.py" in l for l in dry)
    assert any("6 pending runs" in l and "nothing was run or uploaded" in l for l in dry)
    # a refusal in a dry run is a line too (no SystemExit), and the run still ends
    runs = tempfile.mkdtemp()
    rc = _main(["native", "--datasets", DS, "--scenarios", "control", "--mode", "formal", "--dry-run"], runs, FakeApi())
    lines = _progress(runs)
    assert any(l.startswith(f"FAIL native/{DS}/control") for l in lines) and lines[-1].startswith("ALLDONE")
    # reuse-check outside NativE FB15k-237-IMG: a line, not a bare exit
    runs = tempfile.mkdtemp()
    _main(["snag", "--datasets", DS, "--scenarios", "control", "--mode", "reuse-check"], runs, FakeApi())
    lines = _progress(runs)
    assert "reuse-check" in lines[0] and lines[-1].startswith("STOPPED")


def test_missing_token_is_a_progress_line():
    runs = tempfile.mkdtemp()
    old = os.environ.pop("HF_TOKEN", None)
    os.environ["RUNS_DIR"] = runs
    try:
        assert mr.main(["native", "--datasets", DS, "--scenarios", "control", "--mode", "base"]) == 1
    finally:
        del os.environ["RUNS_DIR"]
        if old is not None:
            os.environ["HF_TOKEN"] = old
    lines = _progress(runs)
    assert "HF_TOKEN" in lines[0] and lines[-1].startswith("STOPPED")


def test_estimate_ignores_smoke_records():
    spec = br.RunSpec("snag", "MKG-Y", "control", 1e-4, 12, 4000, 42, "author")
    smoke = {"baseline": "snag", "dataset": "MKG-Y", "epochs": 2, "seconds": 600.0, "kind": "smoke"}
    assert mr.estimate_seconds(spec, [smoke]) is None
    out = []
    mr.dry_run([spec], [smoke], set(), "/runs", out=out.append)
    assert "unknown" in "\n".join(out)
    tune = {"baseline": "snag", "dataset": "MKG-Y", "epochs": 100, "seconds": 760.0, "kind": "tune"}
    assert abs(mr.estimate_seconds(spec, [smoke, tune]) - 4000 * 7.6) < 1e-6


def test_test_and_formal_runs_have_their_own_folder():
    tune = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "tune")
    test = br.RunSpec("native", DS, "control", 1e-4, 4, 500, 42, "test")
    assert br.stem(tune) == br.stem(test)
    assert mr.run_dir("/r", tune) != mr.run_dir("/r", test)
    ck = f"{br.hf_dir(tune)}/ckpt_{br.stem(tune)}.pt"
    api = FakeApi([ck])
    api.content[ck] = b"w"
    runs = tempfile.mkdtemp()
    os.makedirs(os.path.join(runs, br.stem(tune)))
    tune_log = os.path.join(runs, br.stem(tune), "train.log")
    open(tune_log, "w").write("tune log\n")
    log = []
    mr.run_queue([test], api, fake_execute([0], log), runs_dir=runs, repo_root="/nonexistent")
    assert os.path.dirname(log[0][2]) == mr.run_dir(runs, test) and open(tune_log).read() == "tune log\n"


def test_run_process_truncates_log_and_keeps_previous_attempt():
    d = tempfile.mkdtemp()
    log = os.path.join(d, "train.log")
    script = os.path.join(d, "p.py")
    open(script, "w").write("print('attempt')\n")
    assert mr.run_process(["python", script], d, log) == 0
    assert open(log).read() == "attempt\n"
    assert mr.run_process(["python", script], d, log) == 0
    assert open(log).read() == "attempt\n" and open(os.path.join(d, "train.prev.log")).read() == "attempt\n"


class _Proc:
    def __init__(self, rc, out=""):
        self.returncode, self.stdout = rc, out


def test_momok_resume_failing_hf_calls_fail_the_spec():
    spec = br.RunSpec("momok", DS, "control", 5e-4, 1e-4, 1000, 42, "tune")
    for codes in ({"status": 1}, {"status": 0, "restore": 2}):
        calls, popens = [], []

        def run(argv, **kw):
            cmd = argv[2]
            calls.append(cmd)
            return _Proc(codes.get(cmd, 0), "resume\n" if cmd == "status" else "")
        runs = tempfile.mkdtemp()
        res_hooks = mr.HFResume("/repo", runs, "me/repo", run=run, popen=lambda *a, **k: popens.append(a))
        log = []
        res = mr.run_queue([spec], FakeApi(), fake_execute([0], log), runs_dir=runs, repo_root="/nonexistent",
                           resume=res_hooks)
        assert [r["status"] for r in res] == ["failed"] and log == [] and popens == [], (codes, res, popens)
        text = "\n".join(_progress(runs))
        assert f"FAIL {br.stem(spec)}" in text and "momok_hf" in text, text
    # exit 0 everywhere: status, restore, backup, run
    calls, popens = [], []

    class P:
        def wait(self):
            return 0

    def run(argv, **kw):
        calls.append(argv[2])
        assert kw["env"]["RESUME_REPO"] == "me/repo"
        return _Proc(0, "resume\n" if argv[2] == "status" else "")
    runs = tempfile.mkdtemp()
    res = mr.run_queue([spec], FakeApi(), fake_execute([0]), runs_dir=runs, repo_root="/nonexistent",
                       resume=mr.HFResume("/repo", runs, "me/repo", run=run, popen=lambda *a, **k: popens.append(a) or P()))
    assert [r["status"] for r in res] == ["done"] and calls == ["status", "restore", "finished"] and len(popens) == 1


def _valid_execute(mrr_valid=0.3, rc_valid=0):
    """Smoke run (writes record with best_valid_mrr 0.3 / ckpt / ranks), then the -valid_only run (writes the JSON
    given by -record with MRR mrr_valid)."""
    calls = []

    def execute(argv, cwd, log_path):
        calls.append(argv)
        open(log_path, "w").write("log\n")
        vo = [a for a in argv if a.startswith("-valid_only=")]
        if vo:
            if rc_valid:
                return rc_valid
            path = next(a for a in argv if a.startswith("-record="))[len("-record="):]
            assert vo[0][len("-valid_only="):].endswith(".pt")
            json.dump({"mrr": mrr_valid, "ranks_sha256": "h", "batch": 1}, open(path, "w"))
            return 0
        return fake_execute([0])(argv, cwd, log_path)
    return execute, calls


def test_smoke_runs_saved_checkpoint_valid_check():
    spec = br.RunSpec("native", "MKG-Y", "control", 1e-4, 4, 2, 42, "smoke")
    st = br.stem(spec)
    api = FakeApi()
    runs = tempfile.mkdtemp()
    execute, calls = _valid_execute()
    res = mr.run_queue([spec], api, execute, runs_dir=runs, repo_root="/nonexistent")
    assert [r["status"] for r in res] == ["done"] and len(calls) == 2
    argv = calls[1]
    assert "-valid_batch=1" in argv and any(a.startswith("-valid_only=") for a in argv)
    assert not any(a.startswith(("-best_ckpt", "-rank_file", "-skip_test")) for a in argv)
    ups = api.uploads()
    d = br.hf_dir(spec)
    assert f"{d}/valid_b1_{st}.json" in ups and not any("valid_b16" in u for u in ups)
    assert ups[-1] == f"{d}/record_{st}.json" and d.startswith("native-smoke/")
    assert not any(l.startswith("FAIL") for l in _progress(runs))
    assert any(l.startswith("smoke: saved checkpoint valid MRR equals the record") for l in _progress(runs))
    # the reloaded checkpoint gives another valid MRR than the record: FAIL smoke line (files still uploaded)
    api, runs = FakeApi(), tempfile.mkdtemp()
    execute, calls = _valid_execute(mrr_valid=0.3000001)
    mr.run_queue([spec], api, execute, runs_dir=runs, repo_root="/nonexistent")
    assert any(l.startswith("FAIL smoke: saved checkpoint valid differs") for l in _progress(runs))
    assert f"{d}/valid_b1_{st}.json" in api.uploads()
    # the check itself fails: nothing uploaded, the smoke run is not done
    api, runs = FakeApi(), tempfile.mkdtemp()
    execute, calls = _valid_execute(rc_valid=1)
    res = mr.run_queue([spec], api, execute, runs_dir=runs, repo_root="/nonexistent")
    assert [r["status"] for r in res] == ["failed"] and api.uploads() == []
    assert any(l.startswith("FAIL smoke") for l in _progress(runs))
    # MoMoK smoke: no such check (no -valid_only flag)
    m = br.RunSpec("momok", "MKG-Y", "control", 5e-4, 1e-4, 2, 42, "smoke")
    execute, calls = _valid_execute()
    mr.run_queue([m], FakeApi(), execute, runs_dir=tempfile.mkdtemp(), repo_root="/nonexistent")
    assert len(calls) == 1


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
