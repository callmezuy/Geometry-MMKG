"""
Run specs, commands, HF paths and queue planning of NativE / SNAG / MoMoK (scripts/baseline_runs.py).
Run from Code/:  python tests/test_baseline_runs.py
"""
import contextlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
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

PATHS = {"out_dir": "/out"}


def _rec(b, lr, a2, epochs, best_epoch, mrr, seed=42, stopped=False, **kw):
    r = {"baseline": b, "lr": lr, "axis2": a2, "epochs": epochs, "best_epoch": best_epoch, "best_valid_mrr": mrr,
         "seed": seed, "stopped_early": stopped}
    r.update(kw)
    return r


def _spec(b, d, kind, s="control", seed=42, epochs=None, lr=None, a2=None):
    alr, aa2 = bt.SPECS[b]["author"]
    return br.RunSpec(b, d, s, lr or alr, a2 or aa2, epochs or bt.SPECS[b]["author_epochs"], seed, kind)


def test_dataset_names():
    assert br.dataset_name("native", "MKG-Y", "dstat") == "MKG-Y__dstat"
    assert br.dataset_name("snag", "FB15k-237-IMG", "control") == "FB15k-237-IMG-v0"
    assert br.dataset_name("snag", "MKG-Y", "dmean") == "MKG-Y-v0-Dmean"
    assert br.dataset_name("momok", "MKG-Y", "control") == "FB15K-237-branch-mkg-Y-v0"
    assert br.dataset_name("momok", "Spatial-VRD-Trans", "dmean") == "FB15K-237-branch-Spatial-VRD-Trans-v0-Dmean"


def test_native_command_fixed_values():
    c = br.command(_spec("native", "FB15k-237-IMG", "tune", epochs=500), PATHS)
    assert c[:2] == ["python", "run_adv_wgan_gp.py"]
    for f in ("-dataset=FB15k-237-IMG__control", "-batch_size=1024", "-margin=4", "-epoch=500", "-dim=250",
              "-neg_num=128", "-mu=0.0001", "-learning_rate=0.0001", "-lrg=0.0001", "-seed=42", "-select_on=valid",
              "-valid_steps=50", "-skip_test=1"):
        assert f in c, f
    assert any(x.startswith("-best_ckpt=") for x in c) and any(x.startswith("-record=") for x in c)
    assert not any(x.startswith("-rank_file") for x in c)


def test_snag_command_fixed_values_and_pool():
    c = br.command(_spec("snag", "FB15k-237-IMG", "tune", epochs=2000), PATHS)
    for f in ("-dataset=FB15k-237-IMG-v0", "-num_proj=1", "-use_intermediate=0", "-joint_way=Mformer_hd_mean",
              "-batch_size=1024", "-margin=12", "-dim=128", "-neg_num=32", "-noise_update=epoch",
              "-noise_ratio=0.2", "-mask_ratio=0.7", "-use_pool=0", "-add_noise=1", "-learning_rate=0.0001",
              "-num_hidden_layers=1", "-num_attention_heads=2", "-patience=10", "-valid_steps=100",
              "-select_on=valid", "-skip_test=1"):
        assert f in c, f
    assert not any(x.startswith("-lrg") for x in c)
    m = br.command(_spec("snag", "MKG-Y", "tune", epochs=2000), PATHS)
    assert "-use_pool=1" in m and "-dataset=MKG-Y-v0" in m


def test_momok_command_fixed_values():
    c = br.command(_spec("momok", "MKG-Y", "tune", epochs=4000), PATHS)
    assert c[:2] == ["python", "train.py"]
    flat = " ".join(c)
    for f in ("--dataset FB15K-237-branch-mkg-Y-v0", "--lr 0.0005", "--mu 0.0001", "--dim 300",
              "--batch_size 1024", "--epochs 4000", "--seed 42", "--select_on valid", "--eval_freq 100",
              "--skip_test 1", "--cuda 0"):
        assert f in flat, f
    assert "--best_ckpt" in c and "--record" in c and "--rank_file" not in c


def test_kinds_flags():
    for b in bt.SPECS:
        d = "FB15k-237-IMG"
        a = br.command(_spec(b, d, "author"), PATHS)
        assert any("skip_test" in x for x in a) and not any("rank_file" in x for x in a)
        t = br.command(_spec(b, d, "test", epochs=500), {"out_dir": "/o", "ckpt_in": "/in/k.pt"})
        assert any("test_only" in x for x in t) and any("rank_file" in x for x in t)
        assert "/in/k.pt" in " ".join(t)
        assert not any("skip_test" in x or "best_ckpt" in x or "record" in x for x in t)
        f = br.command(_spec(b, d, "formal", seed=43, epochs=500), PATHS)
        assert any("record" in x for x in f) and any("rank_file" in x for x in f)
        assert not any("skip_test" in x or "best_ckpt" in x or "test_only" in x for x in f)
        s = br.command(_spec(b, d, "smoke", epochs=2), PATHS)
        j = " ".join(s)
        assert "skip_test" not in j.replace("skip_test 0", "")
        assert all(k in j for k in ("best_ckpt", "record", "rank_file"))
        assert ("valid_steps=1 " in j + " ") or "--eval_freq 1 " in j + " "


def test_valid_only_command():
    for b in ("native", "snag"):
        sp = _spec(b, "MKG-Y", "smoke", epochs=2)
        c = br.valid_only_command(sp, {"out_dir": "/o", "native_dir": "/o"}, 1, "/o/v1.json")
        st = br.stem(sp)
        assert "-valid_batch=1" in c and "-record=/o/v1.json" in c
        assert any(a.startswith("-valid_only=") and a.endswith(f"ckpt_{st}.pt") for a in c)
        assert not any(a.startswith(("-skip_test", "-best_ckpt", "-rank_file", "-test_only")) for a in c)
        assert sum(a.startswith("-record=") for a in c) == 1
        assert c[:2] == br.command(sp, {"out_dir": "/o"})[:2]
    try:
        br.valid_only_command(_spec("momok", "MKG-Y", "smoke", epochs=2), {"out_dir": "/o"}, 1, "/o/x.json")
    except ValueError:
        pass
    else:
        raise AssertionError("MoMoK has no -valid_only")


def test_stem_and_hf_dir():
    s = _spec("native", "FB15k-237-IMG", "tune", epochs=500)
    assert br.stem(s) == "native_FB15k-237-IMG_control_lr0.0001-m4_seed42"
    assert br.hf_dir(s) == "native-tune/FB15k-237-IMG/control/lr0.0001-m4"
    a = _spec("native", "FB15k-237-IMG", "author")
    assert br.hf_dir(a).endswith("lr0.0001-m4-ep1000")
    d = _spec("momok", "MKG-Y", "tune", epochs=8000)
    assert br.stem(d) == "momok_MKG-Y_control_lr0.0005-mu0.0001-ep8000_seed42"
    assert br.hf_dir(_spec("snag", "MKG-Y", "formal", seed=43, epochs=2000)) == "snag-e3/MKG-Y/control"
    assert br.hf_dir(_spec("snag", "MKG-Y", "smoke", epochs=2)) == "snag-smoke/MKG-Y/control"
    for b in bt.SPECS:
        for k in br.KINDS:
            assert br.hf_dir(_spec(b, "MKG-Y", k)).startswith(b + "-")


def test_plan_requires_budget():
    with unknown_budgets(("snag", "MKG-Y")):
        for mode in ("base", "edge", "converge"):
            try:
                br.plan_runs("snag", "MKG-Y", "control", mode, [])
            except ValueError as e:
                assert str(e) == "no epoch budget for snag/MKG-Y: run mode author first", str(e)
            else:
                raise AssertionError(mode)


def test_plan_author_and_smoke():
    with unknown_budgets(("snag", "MKG-Y"), ("momok", "Spatial-VRD-Trans"), ("native", "MKG-Y")):
        p = br.plan_runs("snag", "MKG-Y", "control", "author", [], epochs=3000)
        assert len(p) == 1 and p[0].epochs == 3000 and p[0].kind == "author" and (p[0].lr, p[0].axis2) == (1e-4, 12)
        assert br.plan_runs("snag", "MKG-Y", "dmean", "author", []) == []
        assert br.plan_runs("momok", "Spatial-VRD-Trans", "control", "author", [])[0].epochs == 2000
        assert br.plan_runs("native", "MKG-Y", "control", "author", [], epochs=0)[0].epochs == 1000
    assert br.plan_runs("snag", "MKG-Y", "control", "author", [], epochs=3000) == []   # budget known: nothing to run
    sm = br.plan_runs("native", "MKG-Y", "dmean", "smoke", [])
    assert len(sm) == 1 and sm[0].epochs == 2 and sm[0].kind == "smoke"


def test_snag_author_needs_explicit_epochs():
    for ep in (None, 0):
        try:
            br.plan_runs("snag", "Spatial-VRD-Trans", "control", "author", [], epochs=ep)
        except ValueError as e:
            assert "--epochs" in str(e) and "P4.0" in str(e) and "11 h" in str(e), str(e)
        else:
            raise AssertionError(f"SNAG author mode without --epochs must refuse ({ep})")
    assert br.plan_runs("snag", "FB15k-237-IMG", "dmean", "author", []) == []   # nothing to run: no refusal


def test_author_only_cells_are_not_tuned():
    b, d = "snag", "Spatial-VRD-Trans"
    assert (b, d) not in bt.BUDGETS
    for s in ("control", "dmean"):
        p = br.plan_runs(b, d, s, "base", [])
        assert [(x.lr, x.axis2, x.epochs, x.seed, x.kind) for x in p] == [(1e-4, 12, 8000, 42, "author")]
        assert br.hf_dir(p[0]) == f"snag-tune/{d}/{s}/lr0.0001-m12-ep8000"
        for mode in ("edge", "converge", "test", "formal"):
            assert br.plan_runs(b, d, s, mode, []) == [], mode
        rec = [_rec(b, 1e-4, 12, 8000, 5900, 0.3759, stopped=True, kind="author")]
        for mode in ("base", "edge", "converge"):
            assert br.plan_runs(b, d, s, mode, rec) == [], mode
        assert [(x.seed, x.epochs, x.kind) for x in br.plan_runs(b, d, s, "test", rec)] == [(42, 8000, "test")]
        f = br.plan_runs(b, d, s, "formal", rec)
        assert [(x.seed, x.epochs, x.kind) for x in f] == [(43, 8000, "formal"), (44, 8000, "formal")]
        assert "-patience=10" in br.command(f[0], PATHS) and "-epoch=8000" in br.command(f[0], PATHS)


def test_snag_resume_flag():
    s = _spec("snag", "MKG-Y", "tune", epochs=2000)
    assert not any(x.startswith("-resume") for x in br.command(s, PATHS))
    p = {**PATHS, "resume": "/out/resume.pt"}
    assert "-resume=/out/resume.pt" in br.command(s, p)
    assert not any(x.startswith("-resume") for x in br.valid_only_command(s, p, 1, "/out/v.json"))


def test_author_mode_skips_existing_author_records_and_known_budget():
    # MoMoK MKG-Y: B is known (4000) -> nothing to run, whatever the records
    assert br.plan_runs("momok", "MKG-Y", "control", "author", []) == []
    old = bt.BUDGETS.pop(("momok", "MKG-Y"))
    try:
        reused = _rec("momok", 5e-4, 1e-4, 4000, 2000, 0.349, reused=True, kind="author")   # run 5, 4000 epochs
        assert br.plan_runs("momok", "MKG-Y", "control", "author", [reused]) == []
        assert br.plan_runs("momok", "MKG-Y", "control", "author", [reused], epochs=2000) == []
        other = _rec("momok", 1.5e-3, 1e-4, 4000, 2000, 0.3)                                 # not the author point
        f43 = _rec("momok", 5e-4, 1e-4, 4000, 2000, 0.3, seed=43)                            # not seed 42
        p = br.plan_runs("momok", "MKG-Y", "control", "author", [other, f43])
        assert len(p) == 1 and p[0].epochs == 2000
    finally:
        bt.BUDGETS[("momok", "MKG-Y")] = old


def _with_budget(key, value, fn):
    old = bt.BUDGETS.get(key)
    bt.BUDGETS[key] = value
    keep = dict(bt.OFFICIAL_SEEDS)
    try:
        return fn()
    finally:
        bt.OFFICIAL_SEEDS.clear()
        bt.OFFICIAL_SEEDS.update(keep)
        if old is None:
            del bt.BUDGETS[key]
        else:
            bt.BUDGETS[key] = old


def _grid(best=(3e-4, 8), author_best_epoch=300):
    return [_rec("native", lr, m, 500, author_best_epoch if (lr, m) == (1e-4, 4) else 300,
                 0.30 if (lr, m) == best else 0.20, kind="tune") for lr in (3e-5, 1e-4, 3e-4) for m in (4, 8)]


def test_probe_non_reusable_author_2b_run_is_never_chosen():
    """Reviewer's probe (NativE MKG-Y with B = 500): author run 1000 epochs, best epoch 700 > B, highest valid MRR;
    grid best (3e-4, 8) at epoch 300. converge plans nothing, test and formal take the grid choice at B."""
    def body():
        bt.OFFICIAL_SEEDS["MKG-Y"] = (43, 44)
        author = _rec("native", 1e-4, 4, 1000, 700, 0.99, kind="author")
        recs = _grid() + [author]
        assert br.plan_runs("native", "MKG-Y", "control", "converge", recs) == []
        t = br.plan_runs("native", "MKG-Y", "control", "test", recs)
        assert [(s.lr, s.axis2, s.epochs, s.kind) for s in t] == [(3e-4, 8, 500, "test")]
        f = br.plan_runs("native", "MKG-Y", "control", "formal", recs)
        assert [(s.lr, s.axis2, s.epochs, s.seed) for s in f] == [(3e-4, 8, 500, 43), (3e-4, 8, 500, 44)]
    _with_budget(("native", "MKG-Y"), 500, body)


def test_author_2b_run_is_the_convergence_rerun_of_the_author_point():
    def body():
        bt.OFFICIAL_SEEDS["MKG-Y"] = (43, 44)
        author = _rec("native", 1e-4, 4, 1000, 700, 0.35, kind="author")
        recs = _grid(best=(1e-4, 4), author_best_epoch=480) + [author]
        assert br.plan_runs("native", "MKG-Y", "control", "converge", recs) == []   # the author run is the rerun
        t = br.plan_runs("native", "MKG-Y", "control", "test", recs)
        assert [(s.lr, s.axis2, s.epochs) for s in t] == [(1e-4, 4, 1000)]
        f = br.plan_runs("native", "MKG-Y", "control", "formal", recs)
        assert [s.epochs for s in f] == [1000, 1000]
    _with_budget(("native", "MKG-Y"), 500, body)


def test_plan_base_reuse():
    full = br.plan_runs("native", "FB15k-237-IMG", "control", "base", [])
    assert len(full) == 6 and all(s.epochs == 500 and s.kind == "tune" and s.seed == 42 for s in full)
    rec = _rec("native", 1e-4, 4, 1000, 300, 0.30)
    five = br.plan_runs("native", "FB15k-237-IMG", "control", "base", [rec])
    assert len(five) == 5 and not any((s.lr, s.axis2) == (1e-4, 4) for s in five)
    late = _rec("native", 1e-4, 4, 1000, 800, 0.30)
    assert len(br.plan_runs("native", "FB15k-237-IMG", "control", "base", [late])) == 6


def test_plan_edge_and_converge():
    recs = [_rec("native", lr, m, 500, 300, 0.30 + (0.05 if (lr, m) == (3e-4, 8) else 0))
            for lr in (3e-5, 1e-4, 3e-4) for m in (4, 8)]
    e = br.plan_runs("native", "FB15k-237-IMG", "control", "edge", recs)
    assert sorted((s.lr, s.axis2, s.epochs) for s in e) == [(3e-4, 16, 500), (1e-3, 8, 500)]
    assert br.plan_runs("native", "FB15k-237-IMG", "control", "converge", recs) == []
    late = [dict(r, best_epoch=490) if (r["lr"], r["axis2"]) == (3e-4, 8) else r for r in recs]
    c = br.plan_runs("native", "FB15k-237-IMG", "control", "converge", late)
    assert [(s.lr, s.axis2, s.epochs) for s in c] == [(3e-4, 8, 1000)]


def test_plan_test_and_formal():
    # MKG-Y: no official seeds beyond 42
    mk = [_rec("momok", 5e-4, 1e-4, 4000, 3000, 0.4)]
    assert br.plan_runs("momok", "MKG-Y", "control", "formal", mk) == []
    t = br.plan_runs("momok", "MKG-Y", "control", "test", mk)
    assert len(t) == 1 and t[0].kind == "test" and t[0].seed == 42 and t[0].epochs == 4000
    recs = [_rec("momok", 5e-4, 1e-4, 1000, 600, 0.3), _rec("momok", 1.5e-3, 1e-4, 1000, 950, 0.32, kind="tune"),
            _rec("momok", 1.5e-3, 1e-4, 2000, 1500, 0.35, kind="tune")]   # grid choice late -> its 2B rerun wins
    f = br.plan_runs("momok", "FB15k-237-IMG", "control", "formal", recs)
    assert [(s.seed, s.epochs, s.lr, s.kind) for s in f] == [(43, 2000, 1.5e-3, "formal"), (44, 2000, 1.5e-3, "formal")]
    reused = [_rec("native", 1e-4, 4, 1000, 300, 0.4, reused=True, test_ranks="native/x/ranks.csv")]
    assert br.plan_runs("native", "FB15k-237-IMG", "control", "test", reused) == []
    assert [s.epochs for s in br.plan_runs("native", "FB15k-237-IMG", "control", "formal", reused)] == [500, 500]
    assert br.plan_runs("native", "FB15k-237-IMG", "control", "test", []) == []


def test_formal_epochs_of_author_choice_and_seed_filter():
    key = ("snag", "MKG-Y")
    old = bt.BUDGETS.get(key)
    bt.BUDGETS[key] = 2000
    try:
        au = _rec("snag", 1e-4, 12, 8000, 1900, 0.40)   # unflagged author run, reusable, best epoch late (> 0.9 B)
        f = br.plan_runs("snag", "MKG-Y", "control", "formal", [au])
        assert f == [] or all(s.epochs == 2000 for s in f)
        t = br.plan_runs("snag", "MKG-Y", "control", "test", [au])
        assert len(t) == 1 and t[0].epochs == 8000
        c = br.plan_runs("snag", "MKG-Y", "control", "converge", [au])   # an 8000 run is not the 2B rerun
        assert [(s.epochs, s.kind) for s in c] == [(4000, "tune")]
        bt.OFFICIAL_SEEDS["MKG-Y"], keep = (43, 44), bt.OFFICIAL_SEEDS["MKG-Y"]
        try:
            f = br.plan_runs("snag", "MKG-Y", "control", "formal", [au])
            assert [s.epochs for s in f] == [2000, 2000]
            rr = _rec("snag", 1e-4, 12, 4000, 3000, 0.45, kind="tune")   # 2B rerun is chosen
            f = br.plan_runs("snag", "MKG-Y", "control", "formal", [au, rr])
            assert [s.epochs for s in f] == [4000, 4000]
            ft = _rec("snag", 3e-4, 12, 2000, 1000, 0.99, seed=43)   # formal record never chosen
            f = br.plan_runs("snag", "MKG-Y", "control", "formal", [au, rr, ft])
            assert [(s.lr, s.epochs) for s in f] == [(1e-4, 4000)] * 2
        finally:
            bt.OFFICIAL_SEEDS["MKG-Y"] = keep
    finally:
        if old is None:
            del bt.BUDGETS[key]
        else:
            bt.BUDGETS[key] = old
    assert len(br.plan_runs("native", "FB15k-237-IMG", "control", "base",
                            [_rec("native", 3e-4, 8, 500, 300, 0.9, seed=43)])) == 6


def test_pending():
    a = _spec("native", "FB15k-237-IMG", "tune", epochs=500)
    b = _spec("native", "FB15k-237-IMG", "tune", epochs=500, lr=3e-4)
    remote = {f"{br.hf_dir(a)}/record_{br.stem(a)}.json"}
    assert br.pending([a, b], remote) == [b]
    t = _spec("native", "FB15k-237-IMG", "test", epochs=500)
    assert br.pending([t], {f"{br.hf_dir(t)}/record_{br.stem(t)}.json"}) == [t]
    assert br.pending([t], {f"{br.hf_dir(t)}/ranks_{br.stem(t)}.csv"}) == []


def test_runner_command():
    assert br.runner_command("snag", ["MKG-Y"], ["control", "dmean"], "base") == [
        "python", "scripts/baseline_molab_run.py", "snag", "--datasets", "MKG-Y", "--scenarios", "control", "dmean",
        "--mode", "base"]


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all baseline run tests passed")
