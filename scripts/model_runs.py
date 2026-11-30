"""
Per-model result folders, options tag and tune points (docs/superpowers/specs/2026-11-28-baseline-dstat-design.md 5.2).

The notebook builds every tune run (stem, output folder, train.py arguments, HF subfolder) through tune_point(), so
GeometryMMKG and Feature-TransE share one tested construction. Names come from train.run_stem / train.MODEL_PREFIX;
`train` is imported lazily to keep importing this module light.
"""
import os

MODELS = ("geometry", "feature_transe")
SEED = 42


def results_dir(model, kind):
    """Folder name under results/: <prefix>-<kind>, kind in {'tune', 'e3'} (geometry-tune, feature-transe-e3, ...)."""
    import train
    if kind not in ("tune", "e3"):
        raise ValueError(f"kind must be 'tune' or 'e3', got {kind!r}")
    return f"{train.MODEL_PREFIX[model]}-{kind}"


def predicted_options_tag(args_list):
    """The options tag (file / stem tag) train.py will give a run started with args_list."""
    import train
    a = train.parse_args(args_list)
    dataset = os.path.basename(os.path.normpath(a.data))
    a.depth_stats = train.resolve_depth_stats(a.depth_stats, a.data, dataset)
    return train.options_tag(a)


def tune_point(model, dataset, data_dir, variant, lr, dropout, work_dir, epochs=None):
    """One tune run: cfg, out (local folder), args (train.py arguments after the script path), stem, hf_subdir.

    epochs: only for the convergence rerun (twice the budget); same '-ep' suffix as train.py config_tag().
    """
    import train
    cfg = f"lr{lr:g}-do{dropout:g}" + (f"-ep{epochs}" if epochs else "")
    sub = results_dir(model, "tune")
    out = os.path.join(work_dir, "results", sub, dataset, variant, cfg)
    args = ["--data", data_dir, "--variant", variant, "--seed", str(SEED), "--tune", "--lr", str(lr),
            "--dropout", str(dropout), "--out", out]
    if epochs:
        args += ["--epochs", str(epochs)]
    if model != "geometry":
        args += ["--model", model]
    return {"cfg": cfg, "out": out, "args": args,
            "stem": train.run_stem(model, dataset, variant, predicted_options_tag(args), SEED, cfg),
            "hf_subdir": f"{sub}/{dataset}/{variant}/{cfg}"}
