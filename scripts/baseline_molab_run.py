"""
Restartable background queue of the baselines NativE, SNAG and MoMoK on Molab (RESEARCH_PLAN.md P3, spec 5.3 / 5.9).
  python scripts/baseline_molab_run.py <native|snag|momok> --datasets FB15k-237-IMG ... --scenarios control dmean ...
      --mode <author|base|edge|converge|test|formal|smoke> [--epochs N] [--dry-run]
  python scripts/baseline_molab_run.py native --datasets FB15k-237-IMG --scenarios control dmean --mode reuse-check
      the old NativE author runs: with no tied candidate on valid and test for the old checkpoint the run is reused and
      its record goes to native-tune/ (spec 5.8); with any tie nothing is uploaded and the author point is run again.
Env: HF_TOKEN, REPO_ROOT (default /marimo/Geometry-MMKG), RUNS_DIR (default /marimo/runs/<baseline>),
MOMOK_DIR (default /marimo/baselines/MoMoK), DATA_ROOT (default /marimo/data).
The plan comes from scripts/baseline_runs.plan_runs on the run records of the cell on HF; a spec is done when its result
file is on HF (record JSON; rank file for test / formal). Results are uploaded only after exit code 0 and the done file
last, so a run killed by the session limit is never counted. Exit code 4 (Python / C++ rank mismatch) stops the queue;
any other failure uploads nothing for that spec and goes on. MoMoK and SNAG runs keep a resume state through
scripts/momok_hf.py (private repos RESUME_REPOS): a run cut off by the session limit goes on from its last validation.
Writes to HF only under <b>-tune/, <b>-e3/, <b>-smoke/. Progress: <RUNS_DIR>/progress.txt (refusals, dry-run lines
prefixed DRY, and always a last line ALLDONE or STOPPED), one folder per run (run_dir). Mode order is enforced per cell
(plan_cell): nothing after base while a base run is pending, formal only after cell.json, no base / edge / converge once
cell.json exists. The NativE / SNAG smoke run also runs one validation pass of its saved checkpoint (-valid_only,
-valid_batch 1) and writes "FAIL smoke: saved checkpoint valid differs" when its MRR is not the record's best valid MRR.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_records as rr  # noqa: E402
import baseline_runs as br  # noqa: E402
import baseline_tune as bt  # noqa: E402

RESULTS_REPO = "callmezuy/geometry-mmkg-results"
BASELINES = ("native", "snag", "momok")
PREFIXES = tuple(f"{b}-{k}/" for b in BASELINES for k in ("tune", "e3", "smoke"))
WARN_SECONDS = 11 * 3600
STOP_RC = 4
RESUME_REPOS = {"momok": "callmezuy/momok-resume", "snag": "callmezuy/snag-resume"}


def note(runs_dir, msg, log=print):
    line = f"{msg} {time.strftime('%H:%M:%S')}"
    os.makedirs(runs_dir, exist_ok=True)
    with open(os.path.join(runs_dir, "progress.txt"), "a", encoding="utf-8") as f:
        f.write(line + chr(10))
    log(line)


def _check(path):
    assert path.startswith(PREFIXES), f"refusing to write outside {PREFIXES}: {path}"


def upload(api, local, path, message):
    _check(path)
    api.upload_file(path_or_fileobj=local, path_in_repo=path, repo_id=RESULTS_REPO, repo_type="dataset",
                    commit_message=message)


def remove(api, path):
    _check(path)
    api.delete_file(path_in_repo=path, repo_id=RESULTS_REPO, repo_type="dataset")


def commit_of(repo_root):
    try:
        r = subprocess.run(["git", "-C", repo_root, "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"
    except OSError:
        return "unknown"


def cwd_of(baseline, repo_root, momok_dir):
    return {"native": os.path.join(repo_root, "baselines", "NativE"),
            "snag": os.path.join(repo_root, "baselines", "SNAG", "SNAG_MKGC"), "momok": momok_dir}[baseline]


# ---- HF reads -------------------------------------------------------------------------------------------------

def fetch(api, path, dest):
    return api.hf_hub_download(repo_id=RESULTS_REPO, filename=path, repo_type="dataset", local_dir=dest)


def fetch_records(api, baseline, dataset, scenario=None, dest=None):
    """The run records under <b>-tune/<dataset>/[<scenario>/]**/record_*.json on HF."""
    dest = dest or os.path.join(os.environ.get("TMPDIR", "/tmp"), "baseline_records")
    prefix = f"{baseline}-tune/{dataset}/" + (f"{scenario}/" if scenario else "")
    out = []
    for f in api.list_repo_files(RESULTS_REPO, repo_type="dataset"):
        base = os.path.basename(f)
        if f.startswith(prefix) and base.startswith("record_") and base.endswith(".json"):
            with open(fetch(api, f, dest), encoding="utf-8") as fh:
                out.append(json.load(fh))
    return out


# ---- one run ---------------------------------------------------------------------------------------------------

def _outputs(spec, d):
    """(local file, HF name) a finished run must have produced, the done file last."""
    st = br.stem(spec)
    k = spec.kind
    files = [(os.path.join(d, "train.log"), f"train_{st}.log")]
    if k in ("author", "tune", "smoke"):
        files.append((os.path.join(d, f"ckpt_{st}.pt"), f"ckpt_{st}.pt"))
    if k in ("test", "formal", "smoke"):
        files.append((os.path.join(d, f"ranks_{st}.csv"), f"ranks_{st}.csv"))
    if k != "test":
        files.append((os.path.join(d, f"record_{st}.json"), f"record_{st}.json"))
    done = os.path.basename(br._done_file(spec))
    return sorted(files, key=lambda f: f[1] == done)


def _finish_record(spec, path, argv, commit):
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    rec.update(baseline=spec.baseline, dataset=spec.dataset, scenario=spec.scenario, kind=spec.kind, lr=spec.lr,
               axis2=spec.axis2, seed=spec.seed, config_tag=br._tag(spec), command=" ".join(argv), commit=commit)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)


def run_dir(runs_dir, spec):
    """Local folder of a run: <runs_dir>/<stem> for author / tune / smoke runs, <runs_dir>/<kind>_<stem> for test and
    formal runs (a test run has the stem of its tune run and must not append to that run's log)."""
    st = br.stem(spec)
    return os.path.join(runs_dir, f"{spec.kind}_{st}" if spec.kind in ("test", "formal") else st)


def upload_run(api, spec, d, argv, commit, extra=()):
    """Upload the files of a run that exited 0 (plus extra (local, HF name) files, before the done file). False
    (nothing uploaded) when an expected file is missing."""
    files = _outputs(spec, d)
    if not all(os.path.exists(p) for p, _ in files):
        return False
    files = sorted(files + list(extra), key=lambda f: f[1] == os.path.basename(br._done_file(spec)))
    for p, name in files:
        if name.startswith("record_"):
            _finish_record(spec, p, argv, commit)
    for p, name in files:
        upload(api, p, f"{br.hf_dir(spec)}/{name}", f"{spec.baseline} {br.stem(spec)}")
    return True


def _source_specs(spec):
    """The runs whose checkpoint a test run may evaluate: the seed-42 tune run, or the author run (its tag carries
    -ep<epochs> even when the epochs equal the budget)."""
    return [br.RunSpec(spec.baseline, spec.dataset, spec.scenario, spec.lr, spec.axis2, spec.epochs, 42, k)
            for k in ("tune", "author")]


def smoke_valid_check(spec, d, execute, cwd, note_):
    """NativE / SNAG smoke: one validation pass (-valid_only, -valid_batch 1) of the checkpoint the smoke run saved.
    Returns the (local JSON, HF name) pairs to upload, or None when the pass failed (the smoke run is then not done).
    A FAIL smoke line is written unless its MRR is exactly the best valid MRR of the run record (save / load check)."""
    st = br.stem(spec)
    js = os.path.join(d, f"valid_b1_{st}.json")
    argv = br.valid_only_command(spec, {"out_dir": d, "native_dir": d}, 1, js)
    rc = execute(argv, cwd, os.path.join(d, "valid_b1.log"))
    if rc != 0 or not os.path.exists(js):
        note_(f"FAIL smoke: saved checkpoint valid check, -valid_only exit code {rc} in {st}; nothing uploaded")
        return None
    with open(js, encoding="utf-8") as f:
        got = json.load(f)["mrr"]
    with open(os.path.join(d, f"record_{st}.json"), encoding="utf-8") as f:
        best = json.load(f)["best_valid_mrr"]
    if got != best:
        note_(f"FAIL smoke: saved checkpoint valid differs (reloaded MRR {got!r}, record best {best!r}) in {st}; "
              "report it, do not go on")
    else:
        note_(f"smoke: saved checkpoint valid MRR equals the record ({got!r}) in {st}")
    return [(js, os.path.basename(js))]


def run_queue(specs, api, execute, runs_dir, repo_root, cwd=None, resume=None, log=print):
    """Run the pending specs one after the other. execute(argv, cwd, log_path) -> exit code (the process log goes to
    log_path = run_dir(runs_dir, spec)/train.log). resume: MoMoK / SNAG resume hooks (status / restore / start / stop / finished).
    Returns [{"stem", "status": done | failed | stopped, "rc"}]; the queue ends after exit code 4."""
    os.makedirs(runs_dir, exist_ok=True)

    def note_(msg):
        note(runs_dir, msg, log)

    remote = set(api.list_repo_files(RESULTS_REPO, repo_type="dataset"))
    commit = commit_of(repo_root)
    if cwd is None and specs:
        cwd = cwd_of(specs[0].baseline, repo_root, os.environ.get("MOMOK_DIR", "/marimo/baselines/MoMoK"))
    results = []
    for spec in br.pending(specs, remote):
        st = br.stem(spec)
        d = run_dir(runs_dir, spec)
        os.makedirs(d, exist_ok=True)
        paths = {"out_dir": d, "native_dir": d}
        os.makedirs(os.path.join(d, "checkpoint"), exist_ok=True)   # NativE -save target
        if spec.kind == "test":   # the checkpoint of the seed-42 tune run (or author run) of this configuration
            src = next((f"{br.hf_dir(t)}/ckpt_{br.stem(t)}.pt" for t in _source_specs(spec)
                        if f"{br.hf_dir(t)}/ckpt_{br.stem(t)}.pt" in remote), None)
            if src is None:
                note_(f"FAIL {st}: no tune / author checkpoint on HF for this configuration")
                results.append({"stem": st, "status": "failed", "rc": None})
                continue
            paths["ckpt_in"] = os.path.join(d, f"ckpt_{st}.pt")
            try:
                shutil.copyfile(fetch(api, src, os.path.join(d, "_dl")), paths["ckpt_in"])
            except Exception as e:
                note_(f"FAIL {st}: download of {src}: {e!r}")
                results.append({"stem": st, "status": "failed", "rc": None})
                continue
        use_resume = resume is not None and spec.baseline in RESUME_REPOS and spec.kind != "test"
        if use_resume:
            try:   # a failed momok_hf call: do not train (a restore may be half done), no backup loop
                state = resume.status(st)
                note_(f"{st}: resume state {state}")
                if state == "resume":
                    resume.restore(st, d)
            except Exception as e:
                note_(f"FAIL {st}: momok_hf status / restore: {e!r}; not run, nothing uploaded")
                results.append({"stem": st, "status": "failed", "rc": None})
                continue
            paths["resume"] = os.path.join(d, "resume.pt")
        argv = br.command(spec, paths)
        note_(f"START {st}")
        if use_resume:
            resume.start(st, d)
        try:
            rc = execute(argv, cwd, os.path.join(d, "train.log"))
        finally:
            if use_resume:
                resume.stop()
        note_(f"END {st} rc={rc}")
        if rc == STOP_RC:
            note_(f"STOPPED queue: Python / C++ rank mismatch (exit 4) in {st}; nothing uploaded, fix before going on")
            results.append({"stem": st, "status": "stopped", "rc": rc})
            break
        extra = []
        if rc == 0 and spec.kind == "smoke" and spec.baseline in ("native", "snag") \
                and all(os.path.exists(p) for p, _ in _outputs(spec, d)):
            extra = smoke_valid_check(spec, d, execute, cwd, note_)
            if extra is None:
                results.append({"stem": st, "status": "failed", "rc": rc})
                continue
        try:
            ok = rc == 0 and upload_run(api, spec, d, argv, commit, extra)
        except Exception as e:   # network down: stop, the done file is uploaded last so nothing looks done
            note_(f"FAIL {st}: upload error {e!r}")
            note_(f"STOPPED queue after an upload error in {st}")
            results.append({"stem": st, "status": "upload_failed", "rc": rc})
            break
        if not ok:
            note_(f"FAIL {st}: " + (f"exit code {rc}" if rc != 0 else "expected output files missing")
                  + ", nothing uploaded")
            results.append({"stem": st, "status": "failed", "rc": rc})
            continue
        if use_resume:
            try:
                resume.finished(st, d)
            except Exception as e:
                note_(f"{st}: momok_hf finished failed: {e!r}")
        note_(f"{st}: uploaded")
        results.append({"stem": st, "status": "done", "rc": 0})
    return results


# ---- end of a cell: cell.json and pruning ------------------------------------------------------------------------

def prune_cell(api, baseline, dataset, scenario, chosen_tag):
    """Delete the ckpt_* files of <b>-tune/<dataset>/<scenario>/<tag>/ for every tag but the chosen one (nothing else),
    then free their LFS objects for good (as scripts/cmr_hf.prune)."""
    base = f"{baseline}-tune/{dataset}/{scenario}/"
    files = api.list_repo_files(RESULTS_REPO, repo_type="dataset")
    doomed = [f for f in files if f.startswith(base) and os.path.basename(f).startswith("ckpt_")
              and f[len(base):].split("/")[0] != chosen_tag]
    if not doomed:
        return []
    siblings = api.dataset_info(RESULTS_REPO, files_metadata=True).siblings
    oids = {s.lfs.sha256 for s in siblings if s.lfs and s.rfilename in doomed}
    for f in doomed:
        remove(api, f)
    live = {s.lfs.sha256 for s in siblings if s.lfs and s.rfilename not in doomed}
    gone = [x for x in api.list_lfs_files(RESULTS_REPO, repo_type="dataset") if x.file_oid in oids - live]
    if gone:
        api.permanently_delete_lfs_files(RESULTS_REPO, gone, repo_type="dataset", rewrite_history=False)
    return doomed


def finalize_cell(api, baseline, dataset, scenario, records):
    """After mode test of a cell: cell.json (chosen config, its epochs, the epochs of the official seeds, the budget,
    the tune runs considered; choice = baseline_tune.final_choice) in
    <b>-e3/<dataset>/<scenario>/, then prune the other checkpoints of the cell."""
    recs = [r for r in records if r["seed"] == br.SEED]
    only = bt.AUTHOR_ONLY.get((baseline, dataset))
    if only is not None:   # not tuned: the authors' configuration at its epoch ceiling
        B = formal_epochs = only
        chosen = bt.author_run(baseline, recs, only)
    else:
        B = bt.BUDGETS[(baseline, dataset)]
        chosen, formal_epochs = bt.final_choice(baseline, recs, B)
    if chosen is None:
        raise ValueError(f"{baseline}/{dataset}/{scenario}: no tune record to choose from")
    cell = {"baseline": baseline, "dataset": dataset, "scenario": scenario, "config_tag": chosen["config_tag"],
            "lr": chosen["lr"], "axis2": chosen["axis2"], "epochs": chosen["epochs"], "formal_epochs": formal_epochs,
            "budget": B, "reused": bool(chosen.get("reused")), "tune_runs": sorted({r["config_tag"] for r in recs}), "tuned": only is None}
    upload(api, json.dumps(cell, indent=1).encode(), f"{baseline}-e3/{dataset}/{scenario}/cell.json",
           f"{baseline} {dataset} {scenario}: chosen configuration")
    prune_cell(api, baseline, dataset, scenario, chosen["config_tag"])
    return cell


def cell_json_path(b, ds, sc):
    return f"{b}-e3/{ds}/{sc}/cell.json"


def plan_cell(b, ds, sc, mode, recs, epochs, remote):
    """plan_runs of the cell, with the order of the modes enforced (ValueError = refusal, the cell is skipped):
    base / edge / converge refuse once cell.json is on HF (the choice is final); edge / converge / test / formal refuse
    while a base run is pending; test refuses while an edge or convergence run is pending; formal needs cell.json."""
    final = cell_json_path(b, ds, sc) in remote
    if mode in ("base", "edge", "converge") and final:
        raise ValueError(f"the choice of the cell is final ({cell_json_path(b, ds, sc)} is on HF): mode {mode} would "
                         "change it; nothing run")
    if mode in ("edge", "converge", "test", "formal"):
        open_ = br.pending(br.plan_runs(b, ds, sc, "base", recs), remote)
        if open_:
            raise ValueError(f"{len(open_)} base run(s) pending (first {br.stem(open_[0])}); run mode base first")
    if mode == "test":
        for m in ("edge", "converge"):
            open_ = br.pending(br.plan_runs(b, ds, sc, m, recs), remote)
            if open_:
                raise ValueError(f"choice is not final: {len(open_)} {m} run(s) pending (first {br.stem(open_[0])}); "
                                 f"run mode {m} first")
    if mode == "formal" and not final:
        raise ValueError(f"choice is not final: {cell_json_path(b, ds, sc)} is not on HF; run mode test first")
    return br.plan_runs(b, ds, sc, mode, recs, epochs)


def plan_cells(api, b, datasets, scenarios, mode, epochs, runs_dir, log=print):
    """([(dataset, scenario, records, specs)], remote file set, number of cells refused or failed). An HF error in the
    initial listing writes FAIL planning and returns None; a planning refusal (ValueError) or an error in one cell
    writes a FAIL line to progress.txt and skips that cell (never an exit)."""
    try:
        remote = set(api.list_repo_files(RESULTS_REPO, repo_type="dataset"))
    except Exception as e:
        note(runs_dir, f"FAIL planning: {e!r}", log)
        return None
    cells, refused = [], 0
    for ds in datasets:
        for sc in scenarios:
            if sc not in bt.CELLS[b][ds]:
                note(runs_dir, f"skip {b}/{ds}/{sc}: not a cell of the plan", log)
                continue
            try:
                recs = fetch_records(api, b, ds, sc, os.path.join(runs_dir, "_records"))
                cells.append((ds, sc, recs, plan_cell(b, ds, sc, mode, recs, epochs, remote)))
            except ValueError as e:
                refused += 1
                note(runs_dir, f"FAIL {b}/{ds}/{sc}: mode {mode} refused: {e}; cell skipped, nothing run, uploaded "
                     "or pruned", log)
            except Exception as e:
                refused += 1
                note(runs_dir, f"FAIL {b}/{ds}/{sc}: planning: {e!r}; cell skipped", log)
    return cells, remote, refused


def run_cell(api, execute, b, ds, sc, mode, recs, specs, runs_dir, repo_root, cwd=None, resume=None, prepare_fn=None,
             log=print):
    """One cell: prepare the data (only if something is pending), run the queue, finish a test cell. Returns "ok",
    "failed" (cell skipped, go on) or "stop" (end the whole queue)."""
    cell = f"{b}/{ds}/{sc}"
    remote = set(api.list_repo_files(RESULTS_REPO, repo_type="dataset"))
    try:
        if prepare_fn and br.pending(specs, remote):
            prepare_fn(ds, sc)
    except Exception as e:
        note(runs_dir, f"FAIL {cell}: data preparation: {e!r}", log)
        return "failed"
    res = run_queue(specs, api, execute, runs_dir, repo_root, cwd, resume, log)
    if any(r["status"] in ("stopped", "upload_failed") for r in res):
        return "stop"
    if mode == "test" and all(r["status"] == "done" for r in res):
        try:
            finalize_cell(api, b, ds, sc, recs)
            note(runs_dir, f"{cell}: cell.json written, other checkpoints pruned", log)
        except Exception as e:
            note(runs_dir, f"FAIL {cell}: finalize: {e!r}", log)
            return "failed"
    return "ok"


# ---- reuse-check (the old NativE author runs) ------------------------------------------------------------------------

def reuse_check(api, dataset, scenario, runs_dir, ties_fn, fetch_fn=fetch, log=print):
    """Decide whether the old author run of a NativE cell (baseline_records.REUSED) can be the author point of the tune.
    ties_fn(entry, work_dir) -> (ties_valid, ties_test): tied candidates of its checkpoint on valid and test. The record
    (log of the old run, ties) is uploaded through the path guard to native-tune/ ONLY when both are 0; otherwise nothing
    is uploaded and the cell is planned as a normal run. Returns True when the record was uploaded (or already there)."""
    b = "native"
    entry = rr.REUSED[(b, dataset, scenario)]
    d = os.path.join(runs_dir, f"reuse-check_{dataset}_{scenario}")
    os.makedirs(d, exist_ok=True)
    spec, rec = rr.make_record(b, dataset, scenario, fetch_fn(api, entry["log"], os.path.join(d, "_dl")), entry)
    path = f"{br.hf_dir(spec)}/record_{br.stem(spec)}.json"
    if path in set(api.list_repo_files(RESULTS_REPO, repo_type="dataset")):
        note(runs_dir, f"reuse-check {scenario}: record already on HF, nothing to do", log)
        return True
    tv, tt = ties_fn(entry, d)
    rec.update(ties_valid=int(tv), ties_test=int(tt))
    if tv or tt:
        B = bt.BUDGETS.get((b, dataset))
        rerun = (f"mode base will run the author point at {B} epochs" if B is not None
                 else "mode author will rerun it")
        note(runs_dir, f"FAIL reuse-check {scenario}: {tv + tt} ties — not reusable; {rerun}", log)
        return False
    local = os.path.join(d, os.path.basename(path))
    with open(local, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    upload(api, local, path, f"native {br.stem(spec)}: reused run, 0 ties")
    note(runs_dir, f"reuse-check {scenario}: 0 ties on valid and test, record uploaded", log)
    return True


def native_ties_fn(api, repo_root, data_name_of):
    """Real ties_fn (Molab, needs the C++ library and the prepared data): downloads the old full checkpoint (read only)
    and counts the ties with baseline_records.native_ties."""
    def ties(entry, d):
        ckpt = fetch(api, entry["checkpoint"], os.path.join(d, "_dl"))
        lr, margin = bt.SPECS["native"]["author"]
        return rr.native_ties(cwd_of("native", repo_root, ""), data_name_of(entry), ckpt, dim=250, margin=float(margin))
    return ties


# ---- dry run -----------------------------------------------------------------------------------------------------

def estimate_seconds(spec, records):
    """seconds per epoch of the author / tune records (<b>-tune/) of the same baseline and dataset, times the epochs
    of the spec; None (unknown) without such a record. Smoke records (2 epochs, valid every epoch) never count."""
    rates = [r["seconds"] / r["epochs"] for r in records if r.get("baseline") == spec.baseline
             and r.get("dataset") == spec.dataset and r.get("kind", "tune") in ("author", "tune")
             and r.get("seconds") and r.get("epochs")]
    return spec.epochs * sum(rates) / len(rates) if rates else None


def dry_run(specs, records, remote_files, runs_dir, out=print):
    """Write every pending command with its estimated duration (two lines prefixed DRY per run, through out = note
    in main, so they reach progress.txt); run and upload nothing. Returns the count."""
    todo = br.pending(specs, remote_files)
    for spec in todo:
        d = run_dir(runs_dir, spec)
        argv = br.command(spec, {"out_dir": d, "native_dir": d, "ckpt_in": os.path.join(d, f"ckpt_{br.stem(spec)}.pt")})
        if spec.kind == "test":
            est = "evaluation only"
        else:
            s = estimate_seconds(spec, records)
            est = "unknown" if s is None else f"{s / 3600:.1f} h" + (
                "" if s <= WARN_SECONDS else "  WARN > 11 h" + (", goes on in the next session"
                                                               if spec.baseline in RESUME_REPOS else ""))
        out(f"DRY {br.stem(spec)} [{spec.kind}]  estimate: {est}")
        out(f"DRY   {' '.join(argv)}")
    return len(todo)


# ---- Molab environment ---------------------------------------------------------------------------------------------

def run_process(argv, cwd, log_path):
    """Run argv with its output in log_path, a fresh file per attempt (the previous attempt's log, if any, is kept as
    <name>.prev.log), so an upload never carries the log of an earlier failed attempt."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_XET": "1"}
    argv = [sys.executable if argv[0] == "python" else argv[0]] + list(argv[1:])
    if os.path.exists(log_path):
        os.replace(log_path, os.path.splitext(log_path)[0] + ".prev.log")
    with open(log_path, "w", encoding="utf-8") as f:
        return subprocess.run(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


class HFResume:
    """The resume protocol of scripts/momok_hf.py on one private repo (RESUME_REPOS), run name = stem."""

    def __init__(self, repo_root, runs_dir, repo, run=subprocess.run, popen=subprocess.Popen):
        self.env = {**os.environ, "RESUME_REPO": repo}
        self.script = os.path.join(repo_root, "scripts", "momok_hf.py")
        self.runs_dir = runs_dir
        self.proc = None
        self.stop_file = None
        self.run, self.popen = run, popen

    def _hf(self, *args):
        """momok_hf.py <args>; RuntimeError on a non-zero exit code (its stderr is in <runs_dir>/hf.log)."""
        os.makedirs(self.runs_dir, exist_ok=True)
        with open(os.path.join(self.runs_dir, "hf.log"), "a") as lg:
            r = self.run([sys.executable, self.script, *args], stdout=subprocess.PIPE, stderr=lg, text=True,
                         env=self.env)
        if r.returncode != 0:
            raise RuntimeError(f"momok_hf.py {args[0]} exited with code {r.returncode} (see hf.log)")
        return r

    def status(self, run):
        out = self._hf("status", run).stdout.strip().splitlines()
        state = out[-1] if out else "none"
        return "none" if state == "finished" else state   # finished but results missing: train again from scratch

    def restore(self, run, d):
        self._hf("restore", run, d)

    def start(self, run, d):
        self.stop_file = os.path.join(d, "stop_backup")
        if os.path.exists(self.stop_file):
            os.remove(self.stop_file)
        lg = open(os.path.join(self.runs_dir, "hf.log"), "a")
        self.proc = self.popen([sys.executable, self.script, "backup", run, d, self.stop_file], stdout=lg, stderr=lg,
                               env=self.env)

    def stop(self):
        if self.proc is not None:
            open(self.stop_file, "w").close()
            self.proc.wait()
            self.proc = None

    def finished(self, run, d):
        self._hf("finished", run, d)


def _pip(*pkgs):
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs]).returncode != 0:
        subprocess.run(["uv", "pip", "install", "--python", sys.executable, *pkgs], check=True)


def _build_lib(mmkgc_dir):
    sh = os.path.join(mmkgc_dir, "make.sh")
    with open(sh, encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n").replace("mkdir release", "mkdir -p release")
    with open(sh, "w", encoding="utf-8") as f:
        f.write(text)
    subprocess.run(["bash", "make.sh"], cwd=mmkgc_dir, check=True)


def setup(baseline, repo_root, momok_dir):
    """Once per session: the C++ library (NativE, SNAG; unidecode for SNAG), the patched MoMoK checkout."""
    if baseline in ("native", "snag"):
        cwd = cwd_of(baseline, repo_root, momok_dir)
        if baseline == "snag":
            _pip("unidecode")
        else:
            for d in ("checkpoint", "embeddings", "benchmarks"):
                os.makedirs(os.path.join(cwd, d), exist_ok=True)
        _build_lib(os.path.join(cwd, "mmkgc"))
    else:
        _pip("gdown", "scikit-learn", "tqdm")
        if os.path.isdir(os.path.join(momok_dir, ".git")):   # carries the old patch: back to the pinned commit
            subprocess.run(["git", "-C", momok_dir, "-c", "core.autocrlf=false", "checkout", "-q", "--", "."], check=True)
        else:   # Molab keeps only .py / .md between sessions: a folder without .git is a leftover
            shutil.rmtree(momok_dir, ignore_errors=True)
        subprocess.run([sys.executable, os.path.join(repo_root, "scripts", "setup_baseline.py"), "momok", "--dest",
                        momok_dir], check=True)


_PREPARED = {}


def prepare(baseline, dataset, scenario, repo_root, data_root, momok_dir):
    """Data of one cell in the layout of the baseline (downloads the dataset once per session)."""
    import native_data as nd
    data_dir = os.path.join(data_root, dataset)
    name = br.dataset_name(baseline, dataset, scenario)
    if baseline == "native":
        if dataset not in _PREPARED:
            _PREPARED[dataset] = nd.prepare(dataset, data_dir, cwd_of("native", repo_root, momok_dir), repo_root)
        if name not in _PREPARED[dataset].values():
            raise RuntimeError(f"{name} was not prepared (dstat check failed?)")
        return
    if dataset not in _PREPARED:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=nd.REPOS[dataset], repo_type="dataset", revision=nd.DATA_REVISION, local_dir=data_dir,
                          allow_patterns=nd.OPENKE + ["ent_rgb_emb.pt", "ent_rgb_depth_mean_emb.pt", "ent_text_emb.pt",
                                                      "ent_img_mask.pt", "entity2text.txt", "entity2textlong.txt",
                                                      "relation_category.tsv"])
        _PREPARED[dataset] = True
    visual = "rgb" if scenario == "control" else "rgb_depth_mean"
    script = os.path.join(repo_root, "scripts", f"prepare_{baseline}_data.py")
    target = ["--snag", cwd_of("snag", repo_root, momok_dir), "--name", name] if baseline == "snag" \
        else ["--momok", momok_dir]
    subprocess.run([sys.executable, script, "--data", data_dir, *target, "--visual", visual], check=True)


def main_reuse_check(api, a, b, repo_root, runs_dir, momok_dir, data_root):
    """Returns the exit code; main writes the last line (ALLDONE / STOPPED)."""
    rc = 0
    try:
        setup(b, repo_root, momok_dir)
        for ds in a.datasets:
            for sc in a.scenarios:
                if (b, ds, sc) not in rr.REUSED:
                    note(runs_dir, f"skip reuse-check {ds}/{sc}: no old run")
                    continue
                try:
                    prepare(b, ds, sc, repo_root, data_root, momok_dir)
                    reuse_check(api, ds, sc, runs_dir, native_ties_fn(api, repo_root, lambda e, ds=ds, sc=sc:
                                                                       br.dataset_name(b, ds, sc)))
                except Exception as e:
                    note(runs_dir, f"FAIL reuse-check {sc}: {e!r}; nothing uploaded")
                    rc = 1
    except Exception as e:
        note(runs_dir, f"FAIL setup / reuse-check: {e!r}")
        rc = 1
    return rc


def _hf_api():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set: enter the token in the notebook and launch again")
    from huggingface_hub import HfApi
    return HfApi(token=token)


def _run(a, b, repo_root, runs_dir, momok_dir, data_root, make_api):
    """The work of main. Returns (exit code, last line): ALLDONE when the queue went through (refused / failed
    cells have their FAIL lines and give exit code 1), STOPPED when it ended early."""
    if a.mode == "reuse-check":
        if b != "native" or any(ds != "FB15k-237-IMG" for ds in a.datasets):
            note(runs_dir, "FAIL reuse-check: only NativE on FB15k-237-IMG has old runs to check; nothing run")
            return 2, "STOPPED"
        if a.dry_run:
            for ds in a.datasets:
                for sc in a.scenarios:
                    if (b, ds, sc) in rr.REUSED:
                        note(runs_dir, f"DRY would check {rr.REUSED[(b, ds, sc)]['name']} (ties on valid and test of "
                             "the old checkpoint)")
                    else:
                        note(runs_dir, f"DRY skip reuse-check {ds}/{sc}: no old run")
            return 0, "ALLDONE"
    api = make_api()
    if a.mode == "reuse-check":
        rc = main_reuse_check(api, a, b, repo_root, runs_dir, momok_dir, data_root)
        return rc, "ALLDONE" if rc == 0 else "STOPPED"
    planned = plan_cells(api, b, a.datasets, a.scenarios, a.mode, a.epochs, runs_dir)
    if planned is None:
        return 1, "STOPPED"
    cells, remote, refused = planned
    if a.dry_run:
        known = [r for ds in a.datasets for r in fetch_records(api, b, ds, None, os.path.join(runs_dir, "_records"))]
        out = lambda m: note(runs_dir, m)  # noqa: E731
        n = sum(dry_run(specs, known, remote, runs_dir, out=out) for _, _, _, specs in cells)
        note(runs_dir, f"DRY {n} pending runs; nothing was run or uploaded")
        return (1 if refused else 0), "ALLDONE"
    rc = 1 if refused else 0
    if any(br.pending(specs, remote) for _, _, _, specs in cells):   # nothing pending: no build, no download
        setup(b, repo_root, momok_dir)
    resume = HFResume(repo_root, runs_dir, RESUME_REPOS[b]) if b in RESUME_REPOS else None
    prep = lambda ds, sc: prepare(b, ds, sc, repo_root, data_root, momok_dir)  # noqa: E731
    for ds, sc, recs, specs in cells:
        st = run_cell(api, run_process, b, ds, sc, a.mode, recs, specs, runs_dir, repo_root,
                      cwd_of(b, repo_root, momok_dir), resume, prep)
        if st == "stop":
            return STOP_RC, "STOPPED"
    return rc, "ALLDONE"


def main(argv=None, make_api=_hf_api):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", choices=BASELINES)
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(bt.CELLS["native"]))
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--mode", required=True, choices=br.MODES + ("reuse-check",))
    ap.add_argument("--epochs", type=int, default=None,
                    help="author mode: override the authors' epochs (required for SNAG, see RESEARCH_PLAN P4.0)")
    ap.add_argument("--dry-run", action="store_true", help="list the pending commands and estimates, run nothing")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")   # every subprocess and our own HF uploads
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    b = a.baseline
    repo_root = os.environ.get("REPO_ROOT", "/marimo/Geometry-MMKG")
    runs_dir = os.environ.get("RUNS_DIR", f"/marimo/runs/{b}")
    momok_dir = os.environ.get("MOMOK_DIR", "/marimo/baselines/MoMoK")
    data_root = os.environ.get("DATA_ROOT", "/marimo/data")
    try:
        rc, final = _run(a, b, repo_root, runs_dir, momok_dir, data_root, make_api)
    except Exception as e:
        note(runs_dir, f"FAIL setup / queue: {e!r}")
        rc, final = 1, "STOPPED"
    note(runs_dir, final)
    return rc


if __name__ == "__main__":
    sys.exit(main())
