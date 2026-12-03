"""
Records of the reused old runs (scripts/baseline_records.py): parsing of the NativE / MoMoK logs, the budget the records
give, ties, record keys and paths, the VRD-Trans merge. Fixtures are lines of the real HF logs (the NativE first three
evaluations verbatim) and value lists read from them. Run from Code/:  python tests/test_baseline_records.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import baseline_records as rec  # noqa: E402
import baseline_runs as br  # noqa: E402
import baseline_tune as bt  # noqa: E402

# native_FB15k-237-IMG_control_seed42.log, as in the file: tqdm and the selector line share one physical line
NATIVE_EXCERPT = (
    "Epoch 49 | D loss: 96.306570, G loss 716.399251:   5%|▍         | 49/1000 [22:11<7:00:07, 26.51s/it]"
    "[ValidSelector] epoch 49: valid MRR 0.3313 | MR 181.9 | H@1 0.2390 | H@10 0.5148  (best 0.3313 @ epoch 49)\r"
    "Epoch 99 | D loss: 90.1, G loss 700.2:  10%|█         | 99/1000 [44:20<6:40:07, 26.51s/it]"
    "[ValidSelector] epoch 99: valid MRR 0.3369 | MR 177.1 | H@1 0.2447 | H@10 0.5222  (best 0.3369 @ epoch 99)\r"
    "Epoch 149 | D loss: 88.0, G loss 690.0:  15%|█▌        | 149/1000 [1:06:31<6:19:07, 26.51s/it]"
    "[ValidSelector] epoch 149: valid MRR 0.3400 | MR 177.8 | H@1 0.2480 | H@10 0.5216  (best 0.3400 @ epoch 149)\r")
# all 20 evaluations of that log (epoch 49, 99, ..., 999 0-based); the selector's best is epoch 499 (0.3400, a hair above
# the 0.3400 of epoch 149)
NATIVE_MRR = [0.3313, 0.3369, 0.34, 0.3393, 0.3396, 0.3379, 0.3385, 0.3378, 0.3388, 0.34, 0.3387, 0.3384, 0.3394, 0.3381,
              0.3389, 0.3362, 0.3383, 0.3397, 0.3379, 0.337]
# valid MRR 100..2000 of run 3 (FB15k-237-IMG, 2000 epochs; best 600) and run 4/5 of MKG-Y (1100..4000; 100..1000 from
# the log of the 2000-epoch run)
MOMOK_FB = [0.078, 0.272, 0.339, 0.358, 0.3620, 0.3631, 0.362, 0.362, 0.360, 0.359] + \
    [0.358, 0.358, 0.357, 0.357, 0.357, 0.357, 0.356, 0.356, 0.356, 0.356]
MKGY_HEAD = [0.0046, 0.0068, 0.0069, 0.0069, 0.0070, 0.0092, 0.0124, 0.0152, 0.0204, 0.0357]
MKGY_TAIL = [0.1206, 0.2858, 0.3246, 0.3381, 0.3416, 0.3445, 0.3458, 0.347, 0.3482, 0.3492, 0.3476, 0.3472, 0.347, 0.3458,
             0.3453, 0.3465, 0.3443, 0.3426, 0.3421, 0.342, 0.3407, 0.3399, 0.3381, 0.3373, 0.3375, 0.3377, 0.3373, 0.3389,
             0.3378, 0.3374]
VRD_RUN7 = [0.05, 0.12, 0.2, 0.26, 0.3, 0.32, 0.33, 0.334, 0.338, 0.34, 0.341, 0.342, 0.3423]   # 100..1300
VRD_RUN6 = [0.3420, 0.3419, 0.3423, 0.3412, 0.3394, 0.3393, 0.3379]                              # 1400..2000


def _write(text, name="train.log", folder=None):
    d = folder or tempfile.mkdtemp()
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def native_log(mrr=NATIVE_MRR, best_idx=9):
    best, parts = 0.0, []
    for i, m in enumerate(mrr):
        if i == best_idx:
            best, be = m, 50 * (i + 1) - 1
        elif i < best_idx and m > best:
            best, be = m, 50 * (i + 1) - 1
        parts.append(f"Epoch {50 * (i + 1) - 1} | D loss: 1.0, G loss 2.0: 5%|x| 49/1000 [00:01<00:01, 1s/it]"
                     f"[ValidSelector] epoch {50 * (i + 1) - 1}: valid MRR {m:.4f} | MR 1.0 | H@1 0.1 | H@10 0.2  "
                     f"(best {best:.4f} @ epoch {be})\r")
    return "".join(parts) + "\nTotal\n"


def momok_log(first, mrr, best=None, seconds=None):
    out = ["Namespace(lr=0.0005)\nUsing: cuda:0\n"]
    top = (0, 0)
    for i, m in enumerate(mrr):
        e = first + 100 * i
        out.append(f"\nEpoch {e:04d} , average loss 0.0037 , epoch_time 0.9\n\nEpoch: {e:04d}\n"
                   f"val_Hits@100: 0.4 val_Hits@10: 0.3 val_Hits@3: 0.2 val_Hits@1: 0.1 val_MR: 20.5 val_MRR: {m}\n"
                   f"best valid MRR {best[0] if best else m} at epoch {best[1] if best else e}\n\n")
    last = first + 100 * (len(mrr) - 1)
    out.append(f"\nTotal time elapsed: {seconds}s\n" if seconds else "")
    out.append(f"Best valid epoch {last}\nVal set results:\nval_Hits@100: 0.4 val_MRR: {mrr[-1]}\n"
               f"Test set results:\ntest_Hits@100: 0.5 test_MRR: 0.37\n")
    return "".join(out)


def test_native_excerpt_through_epoch_149():
    r = rec.from_native_log(_write(NATIVE_EXCERPT, "x.log"))
    assert r["history"] == [[50, 0.3313], [100, 0.3369], [150, 0.34]], r["history"]
    assert r["best_valid_mrr"] == 0.34 and r["best_epoch"] == 150 and r["every"] == 50
    assert r["reused"] is True and r["tested"] is True and r["stopped_early"] is False
    assert r["epochs"] == 150   # no entry: the last evaluated epoch


def test_native_full_history_best_is_selectors_499_zero_based():
    entry = rec.REUSED[("native", "FB15k-237-IMG", "control")]
    r = rec.from_native_log(_write(native_log(), "x.log"), entry)
    assert r["best_epoch"] == 500 and r["epochs"] == 1000 and len(r["history"]) == 20
    assert r["history"][0] == [50, 0.3313] and r["history"][-1] == [1000, 0.337]
    assert r["test_ranks"] == "native/FB15k-237-IMG/ranks_native_FB15k-237-IMG_control_seed42_test.csv"
    assert bt.budget_rule(r["history"], r["epochs"], False)["B"] == 500 == bt.BUDGETS[("native", "FB15k-237-IMG")]


def test_momok_fb_best_600_budget_1000():
    entry = rec.REUSED[("momok", "FB15k-237-IMG", "control")]
    r = rec.from_momok_log(_write(momok_log(100, MOMOK_FB, best=(0.3631, 600), seconds=7000.5)), entry)
    assert [h[0] for h in r["history"]] == list(range(100, 2001, 100))
    assert r["history"][5] == [600, 0.3631] and r["best_epoch"] == 600 and r["best_valid_mrr"] == 0.3631
    assert r["every"] == 100 and r["epochs"] == 2000 and r["seconds"] == 7000.5 and "sources" not in r
    assert r["test_ranks"] == ("momok/FB15k-237-IMG/FB15k-237-IMG_control_author-config_seed42/ranks_test.csv")
    assert bt.budget_rule(r["history"], r["epochs"], False)["B"] == 1000 == bt.BUDGETS[("momok", "FB15k-237-IMG")]


def test_momok_mkgy_resumed_run_takes_head_from_older_log():
    entry = rec.REUSED[("momok", "MKG-Y", "control")]
    head = _write(momok_log(100, MKGY_HEAD), folder=os.path.join(tempfile.mkdtemp(), "MKG-Y_run4"))
    tail = _write(momok_log(1100, MKGY_TAIL, best=(0.3492, 2000), seconds=2959.3),
                  folder=os.path.join(tempfile.mkdtemp(), "MKG-Y_run5"))
    r = rec.from_momok_log(tail, entry, head)
    assert [h[0] for h in r["history"]] == list(range(100, 4001, 100)) and len(r["history"]) == 40
    assert r["best_epoch"] == 2000 and r["best_valid_mrr"] == 0.3492 and r["epochs"] == 4000
    assert r["sources"] == ["MKG-Y_run4/train.log", "MKG-Y_run5/train.log"] and r["seconds"] is None
    assert bt.budget_rule(r["history"], r["epochs"], False)["B"] == 4000 == bt.BUDGETS[("momok", "MKG-Y")]
    # without the head the budget is the same: E is after epoch 1000
    r2 = rec.from_momok_log(tail, entry)
    assert bt.budget_rule(r2["history"], 4000, False)["B"] == 4000 and "sources" not in r2


def test_momok_log_ignores_final_val_and_test_lines_and_loss_lines():
    r = rec.from_momok_log(_write(momok_log(100, [0.1, 0.2, 0.3])))
    assert r["history"] == [[100, 0.1], [200, 0.2], [300, 0.3]]   # the closing "Val set results" line is not an epoch


def test_vrd_merge_run7_with_run6_and_sources():
    _, _, _, entry = rec.VRD_TRANS
    r7 = _write(momok_log(100, VRD_RUN7, best=(0.3423, 1300)), folder=os.path.join(tempfile.mkdtemp(), "run7"))
    r6 = _write(momok_log(1400, VRD_RUN6, best=(0.3423, 1300), seconds=900.0),
                folder=os.path.join(tempfile.mkdtemp(), "Spatial-VRD-Trans_control_author-config_seed42"))
    spec, rr = rec.make_record("momok", "Spatial-VRD-Trans", "control", r6, entry, r7)
    assert [h[0] for h in rr["history"]] == list(range(100, 2001, 100))
    assert rr["best_epoch"] == 1300 and rr["epochs"] == 2000
    assert rr["sources"] == ["run7/train.log", "Spatial-VRD-Trans_control_author-config_seed42/train.log"]
    assert rr["test_ranks"].startswith("momok/Spatial-VRD-Trans/") and rr["config_tag"] == "lr0.0005-mu0.0001-ep2000"
    assert spec.dataset == "Spatial-VRD-Trans"


def test_incomplete_log_is_refused():
    entry = rec.REUSED[("native", "FB15k-237-IMG", "control")]
    short = _write(NATIVE_EXCERPT, "x.log")
    try:
        rec.make_record("native", "FB15k-237-IMG", "control", short, entry)
    except ValueError as e:
        assert "ends at epoch 150" in str(e)
    else:
        raise AssertionError("an unfinished log must not become a record")


def test_count_ties():
    import numpy as np
    assert rec.count_ties(np.array([5.0, 1.0, 2.0, 3.0]), 1, set()) == 0
    assert rec.count_ties(np.array([5.0, 1.0, 1.0, 3.0]), 1, set()) == 1
    assert rec.count_ties(np.array([1.0, 1.0, 1.0, 1.0]), 0, set()) == 3
    # an equal score of another true answer is filtered, not a tie
    assert rec.count_ties(np.array([1.0, 1.0, 1.0, 3.0]), 0, {0, 2}) == 1
    assert rec.count_ties(np.array([1.0, 1.0, 1.0, 3.0]), 0, {1, 2}) == 0
    # agrees with filtered_rank: a tie-free query has an integer rank
    s = np.array([0.5, 0.1, 0.9, 0.3])
    assert rec.count_ties(s, 3, {1}) == 0


def test_native_ties_scores_per_query():
    """Ties are counted with the scoring shape of the validation pass (batch 1; see test_valid_selector)."""
    import inspect
    assert inspect.signature(rec.native_ties).parameters["batch"].default == 1


def test_record_keys_paths_and_reusable():
    entry = rec.REUSED[("native", "FB15k-237-IMG", "dmean")]
    spec, r = rec.make_record("native", "FB15k-237-IMG", "dmean", _write(native_log(), "x.log"), entry)
    need = {"every", "history", "best_epoch", "best_valid_mrr", "stopped_early", "epochs", "seconds", "tested", "args",
            "baseline", "dataset", "scenario", "kind", "lr", "axis2", "seed", "config_tag", "command", "commit",
            "reused", "test_ranks"}
    assert need <= set(r), need - set(r)
    assert (r["kind"], r["seed"], r["lr"], r["axis2"], r["epochs"], r["tested"]) == ("author", 42, 1e-4, 4, 1000, True)
    assert r["config_tag"] == "lr0.0001-m4-ep1000"
    assert r["command"] == "reused: native_FB15k-237-IMG_dmean_seed42" and r["commit"] == "unknown (pre-tune run)"
    assert br.hf_dir(spec) == "native-tune/FB15k-237-IMG/dmean/lr0.0001-m4-ep1000"
    assert r["source_checkpoint"] == "native/FB15k-237-IMG/native_FB15k-237-IMG_dmean_seed42.ckpt"
    assert bt.reusable(r, 500)
    root = tempfile.mkdtemp()
    p = rec.write_record(r, spec, root)
    assert p.replace(os.sep, "/").endswith(f"native-tune/FB15k-237-IMG/dmean/lr0.0001-m4-ep1000/record_{br.stem(spec)}.json")
    assert json.load(open(p))["config_tag"] == "lr0.0001-m4-ep1000"
    # the runner treats the uploaded record as the done file of the author spec
    assert br.pending([spec], {f"{br.hf_dir(spec)}/record_{br.stem(spec)}.json"}) == []


def test_reused_table_is_the_four_runs():
    keys = sorted(rec.REUSED)
    assert keys == [("momok", "FB15k-237-IMG", "control"), ("momok", "MKG-Y", "control"),
                    ("native", "FB15k-237-IMG", "control"), ("native", "FB15k-237-IMG", "dmean")]
    assert [rec.REUSED[k]["epochs"] for k in keys] == [2000, 4000, 1000, 1000]
    for k, e in rec.REUSED.items():
        assert e["log"].startswith(k[0] + "/") and e["ranks"].startswith(k[0] + "/")
        assert ("checkpoint" in e) == (k[0] == "native")
    assert rec.VRD_TRANS[:3] not in rec.REUSED


def test_cli_writes_momok_records_and_native_previews_only():
    logs, out = tempfile.mkdtemp(), tempfile.mkdtemp()
    for (b, ds, sc), e in rec.REUSED.items():
        p = os.path.join(logs, *e["log"].split("/"))
        if b == "native":
            _write(native_log(), os.path.basename(p), os.path.dirname(p))
        elif ds == "MKG-Y":
            _write(momok_log(1100, MKGY_TAIL, best=(0.3492, 2000)), "train.log", os.path.dirname(p))
            h = os.path.join(logs, *e["head_log"].split("/"))
            _write(momok_log(100, MKGY_HEAD), "train.log", os.path.dirname(h))
        else:
            _write(momok_log(100, MOMOK_FB, best=(0.3631, 600)), "train.log", os.path.dirname(p))
    assert rec.main(["--out", out, "--logs", logs]) == 0
    found = []
    for root, _, files in os.walk(out):
        found += [os.path.relpath(os.path.join(root, f), out).replace(os.sep, "/") for f in files]
    assert sorted(f.split("/")[0] for f in found) == ["_preview", "_preview", "momok-tune", "momok-tune"], found
    assert all(f.startswith("_preview/native-tune/") for f in found if "native" in f)
    prev = json.load(open(os.path.join(out, "_preview", "native-tune", "FB15k-237-IMG", "control", "lr0.0001-m4-ep1000",
                                       "record_native_FB15k-237-IMG_control_lr0.0001-m4-ep1000_seed42.json")))
    assert prev["ties_valid"] is None and prev["ties_test"] is None and prev["preview"] is True


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
