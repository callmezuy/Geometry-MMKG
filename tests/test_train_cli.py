"""
scripts/train.py defaults = the frozen design (RESEARCH_PLAN.md P2.9, 19/11/2026), and the ablation switches.
Run from Code/:  python tests/test_train_cli.py      (pytest also works)
"""
import os
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, CODE)
import train  # noqa: E402


def test_defaults_are_the_frozen_design():
    a = train.parse_args(["--data", "x"])
    assert a.input_norm is True and a.text_proj is True and a.depth_dropout == 0.3
    assert a.depth_stats == "auto" and a.rel_gate is False


def test_ablation_switches():
    a = train.parse_args(["--data", "x", "--no-input-norm", "--no-text-proj", "--depth-dropout", "0",
                          "--depth-stats", "none"])
    assert a.input_norm is False and a.text_proj is False and a.depth_dropout == 0.0
    assert train.resolve_depth_stats(a.depth_stats, "x", "Spatial-VRD") is None
    a.depth_stats = None
    assert train.options_tag(a) == "base"


def test_auto_depth_stats_only_on_scene_graphs():
    with tempfile.TemporaryDirectory() as d:
        assert train.resolve_depth_stats("auto", d, "FB15k-237-IMG") is None   # knowledge graph: off
        try:
            train.resolve_depth_stats("auto", d, "Spatial-VRD")                # scene graph without the table
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a scene graph without ent_depth_stats.pt must fail under auto")
        open(os.path.join(d, "ent_depth_stats.pt"), "wb").close()
        assert train.resolve_depth_stats("auto", d, "Spatial-VG") == "data"
        assert train.resolve_depth_stats("auto", d, "MKG-Y") is None


def test_tags():
    a = train.parse_args(["--data", "x"])
    a.depth_stats = "data"
    assert train.options_tag(a) == "inorm-ddrop0.3-tproj-dstat"
    a.depth_stats = None
    assert train.options_tag(a) == "inorm-ddrop0.3-tproj"


def test_run_stem():
    assert (
        train.run_stem("feature_transe", "Spatial-VRD", "no_depth", "base", 42)
        == "feature-transe_Spatial-VRD_no_depth_seed42"
    )
    assert (
        train.run_stem("feature_transe", "Spatial-VRD", "depth", "dstat", 43, "lr0.001-do0.1")
        == "feature-transe_Spatial-VRD_depth_dstat_lr0.001-do0.1_seed43"
    )
    assert (
        train.run_stem("geometry", "Spatial-VRD", "fixed", "inorm-ddrop0.3-tproj-dstat", 43)
        == "geometry_Spatial-VRD_fixed_inorm-ddrop0.3-tproj-dstat_seed43"
    )


def test_budget_and_tune_names():
    assert train.EPOCH_BUDGET["MKG-Y"] == (1000, 50) and train.EPOCH_BUDGET["FB15k-237-IMG"] == (200, 10)
    a = train.parse_args(["--data", "x", "--tune", "--lr", "3e-4", "--dropout", "0.3"])
    assert a.epochs is None and a.valid_every is None                  # filled from the budget in main()
    assert train.config_tag(a) == "lr0.0003-do0.3"


def test_tune_summary_choice_and_convergence_rule():
    sys.path.insert(0, os.path.join(CODE, "scripts"))
    import tune_summary

    def run(v, lr, do, mrr, best, epochs=100):
        return {"variant": v, "config": {"lr": lr, "dropout": do}, "valid_mrr": mrr, "best_epoch": best,
                "epochs": epochs, "options_tag": "t", "file": f"{v}/{lr}-{do}"}
    runs = [run("full", 1e-4, 0.1, 0.20, 30), run("full", 3e-4, 0.1, 0.25, 95), run("full", 1e-3, 0.3, 0.25, 40),
            run("no_depth", 1e-4, 0.1, 0.30, 50)]
    c = tune_summary.choose(runs)
    assert c["full"]["config"] == {"lr": 3e-4, "dropout": 0.1}          # tie on MRR -> lower lr
    assert c["full"]["late_best_epoch"] and c["full"]["action"] == "rerun with --epochs 200"
    assert c["no_depth"]["action"] == "converged" and c["full"]["n_configs"] == 3



def test_edge_rule_points():
    sys.path.insert(0, os.path.join(CODE, "scripts"))
    from tune_summary import edge_points
    base = [(lr, do) for lr in (1e-4, 3e-4, 1e-3) for do in (0.1, 0.3)]
    pts = lambda tested, chosen: sorted((p["lr"], p["dropout"]) for p in edge_points(tested, chosen))  # noqa: E731
    assert pts(base, (3e-4, 0.3)) == [(3e-4, 0.5)]                       # inside on lr, high edge on dropout
    assert pts(base, (1e-3, 0.1)) == [(1e-3, 0.0), (3e-3, 0.1)]           # two edges -> one point per axis
    assert pts(base + [(1e-4, 0.0)], (1e-4, 0.0)) == [(3e-5, 0.0)]        # dropout 0 is a natural bound
    deep = base + [(3e-5, 0.1), (1e-5, 0.1)]
    assert pts(deep, (1e-5, 0.1)) == [(1e-5, 0.0)]                         # lr already 2 steps below the grid
    assert pts(base + [(3e-3, 0.1), (1e-3, 0.0)], (1e-3, 0.1)) == []       # chosen inside -> final



def test_convergence_rerun_names_and_once():
    a = train.parse_args(["--data", "x", "--tune", "--lr", "1e-4", "--dropout", "0.1", "--epochs", "400"])
    assert train.config_tag(a, 200) == "lr0.0001-do0.1-ep400"            # rerun never collides with the budget run
    a.epochs = 200
    assert train.config_tag(a, 200) == "lr0.0001-do0.1"
    sys.path.insert(0, os.path.join(CODE, "scripts"))
    import tune_summary

    def run(mrr, best, epochs, lr=1e-4):
        return {"variant": "full", "config": {"lr": lr, "dropout": 0.1}, "valid_mrr": mrr, "best_epoch": best,
                "epochs": epochs, "options_tag": "t", "file": f"{lr}-{epochs}"}
    c = tune_summary.choose([run(0.32, 190, 200), run(0.30, 50, 200, lr=3e-4)])["full"]
    assert c["rerun"] == {"lr": 1e-4, "dropout": 0.1, "epochs": 400} and not c["final"]
    c = tune_summary.choose([run(0.32, 190, 200), run(0.33, 390, 400), run(0.30, 50, 200, lr=3e-4)])["full"]
    assert c["epochs"] == 400 and c["rerun"] is None                      # doubled once: the rule is not repeated
    assert c["late_best_epoch"] and c["action"].startswith("late best epoch after the doubled budget")
    c = tune_summary.choose([run(0.32, 190, 200), run(0.32, 190, 400), run(0.30, 50, 200, lr=3e-4)])["full"]
    assert c["epochs"] == 200 and not c["late_best_epoch"] and c["rerun"] is None   # the doubled run settled it
    assert c["action"].startswith("converged (doubled budget: best epoch 190 / 400")


def test_resume_state_must_match_the_training_arguments():
    a = train.parse_args(["--data", "/a/Spatial-VRD", "--tune", "--lr", "1e-4", "--out", "/x"])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "resume_s.pt")
        assert train.load_resume(path, a) is None                        # nothing to resume
        train.save_resume(path, {"epoch": 3, "resume_key": train.resume_key(a)})
        assert not os.path.exists(path + ".tmp")
        moved = train.parse_args(["--data", "/b/Spatial-VRD", "--tune", "--lr", "1e-4", "--out", "/y",
                                  "--eval-batch-size", "64"])
        assert train.load_resume(path, moved)["epoch"] == 3               # other machine / folders: same run
        other = train.parse_args(["--data", "/a/Spatial-VRD", "--tune", "--lr", "3e-4", "--out", "/x"])
        try:
            train.load_resume(path, other)
        except SystemExit as e:
            assert "lr" in str(e)
        else:
            raise AssertionError("a resume state of another configuration must be refused")
        other = train.parse_args(["--data", "/a/MKG-Y", "--tune", "--lr", "1e-4", "--out", "/x"])
        try:
            train.load_resume(path, other)
        except SystemExit as e:
            assert "dataset" in str(e)
        else:
            raise AssertionError("a resume state of another dataset must be refused")
        a.no_resume = True
        assert train.load_resume(path, a) is None


def test_aux_entity_image():
    class _Model:
        relation_conditioned = False

    class _RelModel:
        relation_conditioned = True

    with tempfile.TemporaryDirectory() as root:
        dirs = {}
        for name in ("Spatial-VRD", "FB15k-237-IMG"):
            dirs[name] = os.path.join(root, name)
            os.makedirs(dirs[name])
            with open(os.path.join(dirs[name], "entity2id.txt"), "w", encoding="utf-8") as f:
                f.write("3\n11_0\t0\n11_1\t1\n12_0\t2\n")
        assert train.aux_entity_image(dirs["Spatial-VRD"], _Model()).tolist() == [0, 0, 1]
        assert train.aux_entity_image(dirs["Spatial-VRD"], _RelModel()) is None
        assert train.aux_entity_image(dirs["FB15k-237-IMG"], _Model()) is None


def test_format_aux_metrics():
    from core.models.evaluation import format_aux_metrics
    m = {"in_image": {"mrr": 2 / 3, "hits@1": 0.375, "hits@3": 1.0, "image_first": 0.625, "n_cand": 3.5,
                      "n_cand_filtered": 3.375, "mrr_random": 0.5773, "known_beats_truth": 0.5,
                      "excl_known": {"mrr": 0.875, "hits@1": 0.75}},
         "relation": {"mrr": 0.875, "hits@1": 0.75, "hits@5": 1.0}}
    s = format_aux_metrics(m)
    assert "in-image MRR 0.6667" in s and "relation MRR 0.8750" in s and "image-first 0.625" in s, s
    assert "without the known entity: MRR 0.8750" in s and "beats the truth in 0.500" in s, s
    assert format_aux_metrics({}) == ""


def test_parse_expect_valid():
    import argparse
    assert train.parse_expect_valid("0.3:7") == (0.3, 7)
    assert train.parse_expect_valid("0.33021234:170") == (0.33021234, 170)
    for bad in ("0.3", "x:1", "0.3:x", ""):
        try:
            train.parse_expect_valid(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except argparse.ArgumentTypeError:
            pass
    assert "expect_valid" in train.RESUME_IGNORED_ARGS   # it does not change training: a resumed run keeps it
    for mode in ("--dev", "--tune"):
        try:
            train.parse_args(["--data", "x", mode, "--expect-valid", "0.3:7"])
            raise AssertionError(f"--expect-valid with {mode} must be refused")
        except SystemExit as e:
            assert e.code == 2


def test_expect_valid_gates_the_test_evaluation():
    import json
    from test_feature_transe import _tiny_dataset
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data)
        base = ["--data", data, "--variant", "fixed", "--epochs", "2", "--valid-every", "1", "--batch-size", "8",
                "--no-resume"]
        stem = "geometry_Tiny_fixed_inorm-ddrop0.3-tproj_seed42"

        def run(name, *extra):
            out = os.path.join(root, name)
            code = 0
            try:
                train.main(base + ["--out", out, *extra])
            except SystemExit as e:
                code = e.code
            m = json.load(open(os.path.join(out, f"metrics_{stem}.json"), encoding="utf-8"))
            return code, m, sorted(os.listdir(out))

        _, dev, _ = run("dev", "--dev")
        mrr, epoch = dev["best_valid"]["mrr"], dev["best_epoch"]
        code, m, files = run("ok", "--expect-valid", f"{mrr!r}:{epoch}")
        assert code == 0 and "test" in m and m["expect_valid"]["ok"] is True, (code, m.get("expect_valid"))
        assert f"ranks_{stem}_test.csv" in files and f"ckpt_{stem}.pt" in files
        code, m, files = run("near", "--expect-valid", f"{mrr + 0.0004!r}:{epoch}")
        assert code == 0 and "test" in m and m["expect_valid"]["ok"] is True
        for name, spec in (("mrr", f"{mrr + 0.001!r}:{epoch}"), ("epoch", f"{mrr!r}:{epoch + 1}")):
            code, m, files = run(name, "--expect-valid", spec)
            assert code == train.EXPECT_MISMATCH_EXIT == 3, code
            ev = m["expect_valid"]
            assert "test" not in m and ev["ok"] is False and ev["got_mrr"] == mrr and ev["got_epoch"] == epoch, ev
            assert ev["tol"] == train.EXPECT_VALID_TOL == 5e-4
            assert not any(f.startswith(("ranks_", "resume_")) for f in files), files
            assert f"ckpt_{stem}.pt" in files
        _, m, _ = run("plain")
        assert "expect_valid" not in m and "test" in m


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all train CLI tests passed")
