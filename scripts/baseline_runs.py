"""
Run specs of the baselines NativE, SNAG and MoMoK: names, Hugging Face paths, the training command, the queue plan
of each mode and the pending filter. Pure Python (no torch); the tuning rules live in scripts/baseline_tune.py.

A run is a RunSpec (baseline, dataset, scenario, lr, axis2, epochs, seed, kind):
  author  the authors' configuration, seed 42, epochs = author_epochs (or an override); control scenario only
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
    ckpt_in (test only: the checkpoint to test, default out_dir/ckpt_{stem}.pt); resume (MoMoK only, optional);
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


def _budget(baseline, dataset):
    B = bt.BUDGETS.get((baseline, dataset))
    if B is None:
        raise ValueError(f"no epoch budget for {baseline}/{dataset}: run mode author first")
    return B


def _grid_records(records, B):
    """Records that belong to the grid at budget B: trained for B epochs, or a reusable author run."""
    return [r for r in records if r["epochs"] == B or bt.reusable(r, B)]


def _spec(b, dataset, scenario, lr, a2, epochs, kind, seed=SEED):
    return RunSpec(b, dataset, scenario, lr, a2, epochs, seed, kind)


def plan_runs(baseline, dataset, scenario, mode, records, epochs=None):
    """Runs of one cell for one mode. records: the run records of the cell (dicts with baseline, lr, axis2, epochs,
    seed, best_epoch, best_valid_mrr, stopped_early and optionally reused). base: the lr x axis-2 grid at the budget
    (the author point is skipped when a reusable author record exists); edge: edge-rule points; converge: the
    doubled-budget rerun of the chosen point; test: the chosen configuration tested once from its seed-42
    checkpoint ([] when the choice is a reused run: its rank file already exists); formal: the chosen configuration
    at the official seeds."""
    spec = bt.SPECS[baseline]
    if mode == "author":
        if scenario != "control":
            return []
        lr, a2 = spec["author"]
        return [_spec(baseline, dataset, scenario, lr, a2, epochs or spec["author_epochs"], "author")]
    if mode == "smoke":
        lr, a2 = spec["author"]
        return [_spec(baseline, dataset, scenario, lr, a2, 2, "smoke")]
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    B = _budget(baseline, dataset)
    records = [r for r in records if r["seed"] == SEED]   # tune records only: formal seeds are never chosen
    grid = _grid_records(records, B)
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
    # test / formal: the final choice over the budget runs, the doubled reruns and the reused run
    final = [r for r in records if r["epochs"] in (B, 2 * B) or bt.reusable(r, B)]
    chosen = bt.choose(final)
    if chosen is None:
        return []
    reused = bool(chosen.get("reused"))
    # official seeds use B (or 2B after a convergence rerun); an author run of any other length counts as B
    ep = chosen["epochs"] if chosen["epochs"] in (B, 2 * B) and not reused else B
    if mode == "test":
        return [] if reused else [_spec(baseline, dataset, scenario, chosen["lr"], chosen["axis2"],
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
