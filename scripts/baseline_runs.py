"""
Run specs of the baselines NativE, SNAG and MoMoK: names, Hugging Face paths, the training command, the queue plan
of each mode and the pending filter. Pure Python (no torch); the tuning rules live in scripts/baseline_tune.py.

A run is a RunSpec (baseline, dataset, scenario, lr, axis2, epochs, seed, kind):
  author  the authors' configuration, seed 42, epochs = author_epochs (or an override; SNAG: override required);
          control scenario only, and only while the budget is unknown and no author record of the cell exists;
          in the cells of baseline_tune.AUTHOR_ONLY (not tuned) it is the base run of every scenario
  tune    one grid / edge / convergence point, seed 42, skip_test 1 (no test metric, no rank file)
  test    the chosen configuration, no training: -test_only on the checkpoint of its seed-42 tune run
  formal  the chosen configuration at the official seeds 43 / 44 (valid selection, test once, rank file)
  smoke   2 epochs, valid every epoch, every file kind produced (record, checkpoint, rank file)
"""
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_tune as bt  # noqa: E402
import prepare_momok_data as pmd  # noqa: E402

KINDS = ("author", "tune", "test", "formal", "smoke")
MODES = ("author", "base", "edge", "converge", "test", "formal", "smoke")
SEED = 42


@dataclass(frozen=True)
class RunSpec:
    baseline: str
    dataset: str
    scenario: str
    lr: float
    axis2: float
    epochs: int
    seed: int
    kind: str


def dataset_name(baseline, dataset, scenario):
    """The name the training script of the baseline gets as its dataset."""
    if baseline == "native":
        return f"{dataset}__{scenario}"
    if baseline == "snag":   # scripts/prepare_snag_data.py convention; "MKG" in the name changes SNAG's behaviour
        return f"{dataset}-v0" if scenario == "control" else f"{dataset}-v0-Dmean"
    if baseline == "momok":
        return pmd.default_name(dataset, "rgb" if scenario == "control" else "rgb_depth_mean")
    raise ValueError(baseline)


def _tag(spec):
    budget = None if spec.kind == "author" else bt.BUDGETS.get((spec.baseline, spec.dataset))
    return bt.config_tag(spec.baseline, spec.lr, spec.axis2, spec.epochs, budget)


def stem(spec):
    return f"{spec.baseline}_{spec.dataset}_{spec.scenario}_{_tag(spec)}_seed{spec.seed}"


def hf_dir(spec):
    b = spec.baseline
    if spec.kind in ("author", "tune"):
        return f"{b}-tune/{spec.dataset}/{spec.scenario}/{_tag(spec)}"
    if spec.kind in ("test", "formal"):
        return f"{b}-e3/{spec.dataset}/{spec.scenario}"
    return f"{b}-smoke/{spec.dataset}/{spec.scenario}"


def _valid_every(spec):
    return 1 if spec.kind == "smoke" else bt.SPECS[spec.baseline]["valid_every"]


def command(spec, paths):
    """argv of the run: "python", the script (relative to the baseline folder, the runner sets the cwd), the flags.
    paths: out_dir (record_{stem}.json, ckpt_{stem}.pt, ranks_{stem}.csv of this run go here; required);
    ckpt_in (test only: the checkpoint to test, default out_dir/ckpt_{stem}.pt); resume (SNAG and MoMoK, optional);
    native_dir (NativE only: -save goes to <native_dir>/checkpoint/<stem>.ckpt, default out_dir).
    The other keys of the runner (snag_dir, momok_dir, data_dir) are not read here."""
    st = stem(spec)
    out = paths["out_dir"]
    record = os.path.join(out, f"record_{st}.json")
    ckpt = os.path.join(out, f"ckpt_{st}.pt")
    ranks = os.path.join(out, f"ranks_{st}.csv")
    name = dataset_name(spec.baseline, spec.dataset, spec.scenario)
    every = _valid_every(spec)
    if spec.kind in ("author", "tune"):
        proto = ("skip", record, ckpt, None)
    elif spec.kind == "test":
        proto = ("test", None, paths.get("ckpt_in", ckpt), ranks)
    elif spec.kind == "formal":
        proto = ("formal", record, None, ranks)
    elif spec.kind == "smoke":
        proto = ("smoke", record, ckpt, ranks)
    else:
        raise ValueError(spec.kind)
    mode, rec, ck, rk = proto
    b = spec.baseline
    if b in ("native", "snag"):
        script = "run_adv_wgan_gp.py" if b == "native" else "run_mmkgc.py"
        if b == "native":
            save = os.path.join(paths.get("native_dir", out), "checkpoint", f"{st}.ckpt")
            cmd = ["python", script, f"-dataset={name}", "-batch_size=1024", f"-margin={spec.axis2:g}",
                   f"-epoch={spec.epochs}", "-dim=250", f"-save={save}", "-neg_num=128", "-mu=0.0001",
                   f"-learning_rate={spec.lr:g}", "-lrg=0.0001", f"-seed={spec.seed}"]
        else:
            pool = 1 if "MKG" in name else 0
            cmd = ["python", script, f"-dataset={name}", "-num_proj=1", "-use_intermediate=0",
                   "-joint_way=Mformer_hd_mean", "-batch_size=1024", f"-margin={spec.axis2:g}",
                   f"-epoch={spec.epochs}", "-dim=128", f"-save={st}", "-neg_num=32", "-noise_update=epoch",
                   "-noise_ratio=0.2", "-mask_ratio=0.7", f"-use_pool={pool}", "-add_noise=1",
                   f"-learning_rate={spec.lr:g}", "-num_hidden_layers=1", "-num_attention_heads=2",
                   f"-exp_id={st}", f"-seed={spec.seed}", "-patience=10"]
            if paths.get("resume"):
                cmd.append(f"-resume={paths['resume']}")
        cmd += ["-select_on=valid", f"-valid_steps={every}"]
        if mode == "skip":
            cmd.append("-skip_test=1")
        if rec:
            cmd.append(f"-record={rec}")
        if mode == "test":
            cmd.append(f"-test_only={ck}")
        elif ck:
            cmd.append(f"-best_ckpt={ck}")
        if rk:
            cmd.append(f"-rank_file={rk}")
        return cmd
    # momok
    cmd = ["python", "train.py", "--cuda", "0", "--dataset", name, "--lr", f"{spec.lr:g}", "--mu", f"{spec.axis2:g}",
           "--dim", "300", "--batch_size", "1024", "--epochs", str(spec.epochs), "--seed", str(spec.seed),
           "--save", "0", "--select_on", "valid", "--eval_freq", str(every)]
    if paths.get("resume"):
        cmd += ["--resume", paths["resume"]]
    if mode == "skip":
        cmd += ["--skip_test", "1"]
    if rec:
        cmd += ["--record", rec]
    if mode == "test":
        cmd += ["--test_only", ck]
    elif ck:
        cmd += ["--best_ckpt", ck]
    if rk:
        cmd += ["--rank_file", rk]
    return cmd


def valid_only_command(spec, paths, batch, out_json):
    """NativE / SNAG: argv of one validation pass (-valid_only: no training, no test) of the checkpoint the run saved
    (<out_dir>/ckpt_<stem>.pt) at -valid_batch batch; the JSON {"mrr", "ranks_sha256", ...} goes to out_json. The
    smoke run checks at batch 1 that the saved checkpoint gives the record's best valid MRR."""
    if spec.baseline not in ("native", "snag"):
        raise ValueError(f"{spec.baseline}: no -valid_only flag")
    st = stem(spec)
    drop = ("-skip_test=", "-best_ckpt=", "-rank_file=", "-record=", "-test_only=", "-exp_id=", "-resume=")
    cmd = [a for a in command(spec, paths) if not a.startswith(drop)]
    if spec.baseline == "snag":
        cmd.append(f"-exp_id={st}-valid_b{batch}")
    return cmd + [f"-valid_only={os.path.join(paths['out_dir'], f'ckpt_{st}.pt')}", f"-valid_batch={batch}",
                  f"-record={out_json}"]


def _budget(baseline, dataset):
    B = bt.BUDGETS.get((baseline, dataset))
    if B is None:
        raise ValueError(f"no epoch budget for {baseline}/{dataset}: run mode author first")
    return B


def _spec(b, dataset, scenario, lr, a2, epochs, kind, seed=SEED):
    return RunSpec(b, dataset, scenario, lr, a2, epochs, seed, kind)


SNAG_AUTHOR_EPOCHS = ("SNAG author mode needs an explicit --epochs N (the notebook's 0 does not mean 8000): take the "
                      "seconds per epoch measured in RESEARCH_PLAN P4.0 plus the valid time; N = 8000 if the run fits "
                      "under 11 h, else the largest of 500, 1000, 2000, 4000 that fits under 11 h")


def _plan_author_only(baseline, dataset, scenario, mode, records, epochs):
    lr, a2 = bt.SPECS[baseline]["author"]
    done = bt.author_run(baseline, records, epochs) is not None
    if mode == "base":
        return [] if done else [_spec(baseline, dataset, scenario, lr, a2, epochs, "author")]
    if mode in ("edge", "converge") or not done:
        return []
    if mode == "test":
        return [_spec(baseline, dataset, scenario, lr, a2, epochs, "test")]
    return [_spec(baseline, dataset, scenario, lr, a2, epochs, "formal", s) for s in bt.OFFICIAL_SEEDS[dataset]]


def plan_runs(baseline, dataset, scenario, mode, records, epochs=None):
    """Runs of one cell for one mode. records: the run records of the cell (dicts with baseline, lr, axis2, epochs,
    seed, best_epoch, best_valid_mrr, stopped_early and optionally kind, reused). author: the author point, only
    while the budget of (baseline, dataset) is unknown and no seed-42 author-configuration record exists (any epochs);
    SNAG needs an explicit epochs. base: the lr x axis-2 grid at the budget (the author point is skipped when a
    reusable author record exists); edge: edge-rule points; converge: the doubled-budget rerun of the grid choice;
    test: the final choice (baseline_tune.final_choice) tested once from its seed-42 checkpoint ([] when the choice
    is a reused run: its rank file already exists); formal: the final choice at the official seeds, epochs B (2B when
    the choice is the convergence rerun). A cell of baseline_tune.AUTHOR_ONLY is not tuned: base is the author run at
    its epoch ceiling (seed 42), edge and converge are empty, test and formal use that configuration."""
    spec = bt.SPECS[baseline]
    if mode == "author":
        if scenario != "control":
            return []
        lr, a2 = spec["author"]
        if (baseline, dataset) in bt.BUDGETS or any(
                r["seed"] == SEED and bt._same(r["lr"], lr) and bt._same(r["axis2"], a2) for r in records):
            return []
        if baseline == "snag" and not epochs:
            raise ValueError(SNAG_AUTHOR_EPOCHS)
        return [_spec(baseline, dataset, scenario, lr, a2, epochs or spec["author_epochs"], "author")]
    if mode == "smoke":
        lr, a2 = spec["author"]
        return [_spec(baseline, dataset, scenario, lr, a2, 2, "smoke")]
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if (baseline, dataset) in bt.AUTHOR_ONLY:
        return _plan_author_only(baseline, dataset, scenario, mode, records, bt.AUTHOR_ONLY[(baseline, dataset)])
    B = _budget(baseline, dataset)
    records = [r for r in records if r["seed"] == SEED]   # tune records only: formal seeds are never chosen
    grid = bt.grid_records(records, B)
    if mode == "base":
        skip_author = any(bt.reusable(r, B) for r in records)
        out = []
        for lr in spec["lr_grid"]:
            for a2 in spec["axis2_grid"]:
                if skip_author and bt._same(lr, spec["author"][0]) and bt._same(a2, spec["author"][1]):
                    continue
                out.append(_spec(baseline, dataset, scenario, lr, a2, B, "tune"))
        return out
    if mode == "edge":
        chosen = bt.choose(grid)
        if chosen is None:
            return []
        tested = [(r["lr"], r["axis2"]) for r in grid]
        pts = bt.edge_points(baseline, tested, (chosen["lr"], chosen["axis2"]))
        return [_spec(baseline, dataset, scenario, p["lr"], p["axis2"], B, "tune") for p in pts]
    if mode == "converge":
        chosen = bt.choose(grid)
        if chosen is None:
            return []
        n = bt.convergence_rerun(chosen, records, B)
        return [] if n is None else [_spec(baseline, dataset, scenario, chosen["lr"], chosen["axis2"], n, "tune")]
    # test / formal: the final choice (grid points, reusable author runs and the convergence rerun of the grid choice)
    chosen, ep = bt.final_choice(baseline, records, B)
    if chosen is None:
        return []
    if mode == "test":
        return [] if chosen.get("reused") else [_spec(baseline, dataset, scenario, chosen["lr"], chosen["axis2"],
                                                      chosen["epochs"], "test")]
    return [_spec(baseline, dataset, scenario, chosen["lr"], chosen["axis2"], ep, "formal", seed)
            for seed in bt.OFFICIAL_SEEDS[dataset]]


def _done_file(spec):
    kind = "ranks" if spec.kind in ("test", "formal") else "record"
    ext = "csv" if kind == "ranks" else "json"
    return f"{hf_dir(spec)}/{kind}_{stem(spec)}.{ext}"


def pending(specs, remote_files):
    """Specs whose result file is not on HF yet (record JSON; rank file for test / formal)."""
    return [s for s in specs if _done_file(s) not in remote_files]


def runner_command(baseline, datasets, scenarios, mode):
    return ["python", "scripts/baseline_molab_run.py", baseline, "--datasets", *datasets,
            "--scenarios", *scenarios, "--mode", mode]
