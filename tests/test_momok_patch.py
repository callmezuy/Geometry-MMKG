"""
The MoMoK changes of baselines/patches/MoMoK.diff (RESEARCH_PLAN.md P3.6), tested on a patched checkout:
  python scripts/setup_baseline.py momok --dest <dir>
  MOMOK_DIR=<dir> python tests/test_momok_patch.py          (pytest also works; skipped without MOMOK_DIR)
1. get_batch (label matrix built with torch) is bit-identical to the original numpy get_batch (get_batch_numpy).
2. get_protocol_metrics gives the filtered ranks of a brute-force count (ties at their mean) and writes them in file
   order.
3. train.py protocol flags (--skip_test, --best_ckpt, --test_only, --record, --resume) on a tiny dataset; needs CUDA.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace

import numpy as np
import torch

MOMOK = os.environ.get("MOMOK_DIR")


def _skip():
    if not MOMOK or not os.path.isdir(MOMOK):
        try:
            import pytest
            pytest.skip("set MOMOK_DIR to a checkout made by scripts/setup_baseline.py momok")
        except ImportError:
            print("skipped: set MOMOK_DIR")
            sys.exit(0)


def _corpus(n=9, n_rel=2, device="cpu", batch_size=4):
    if MOMOK not in sys.path:
        sys.path.insert(0, MOMOK)
    from utils.data_loader import ConvECorpus
    rng = np.random.default_rng(0)
    tri = sorted({(int(h), int(r), int(t)) for h, r, t in zip(rng.integers(0, n, 60), rng.integers(0, n_rel, 60),
                                                              rng.integers(0, n, 60))})
    split = lambda xs: (xs, ([t for _, _, t in xs], [h for h, _, _ in xs], [r for _, r, _ in xs]), set())  # noqa
    train, valid, test = tri[:30], tri[30:40], tri[40:]
    args = Namespace(device=device, batch_size=batch_size)
    return ConvECorpus(args, split(train), split(valid), split(test), {f"e{i}": i for i in range(n)},
                       {f"r{i}": i for i in range(n_rel)}), valid, test, n, n_rel


def test_gpu_labels_are_bit_identical_to_the_original():
    _skip()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    corpus, *_ = _corpus(device=dev)
    corpus.shuffle()
    for b in range(corpus.max_batch_num):
        i1, v1 = corpus.get_batch(b)
        i0, v0 = corpus.get_batch_numpy(b)
        assert torch.equal(i0, i1)
        assert v1.dtype == v0.dtype == torch.float32
        assert torch.equal(v0.to(v1.device), v1), b


class _Scores(torch.nn.Module):
    """Stub MoMoK: four identical predictions from a fixed table per (query entity, relation), with ties."""

    def __init__(self, n, n_rel2):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.table = (torch.randint(0, 4, (n, n_rel2, n), generator=g).float() / 4)   # many exact ties

    def forward(self, q):
        p = self.table[q[:, 0], q[:, 1]]
        return [p, p, p, p], None


def _brute(table, queries, true_of):
    out = []
    for e, rel, target in queries:
        s = table[e, rel]
        known = true_of[(e, rel)] - {target}
        others = [c for c in range(len(s)) if c not in known and c != target]
        out.append(1 + sum(s[c] > s[target] for c in others) + 0.5 * sum(s[c] == s[target] for c in others))
    return out


def test_ranks_match_a_brute_force_count():
    _skip()
    corpus, valid, test, n, n_rel = _corpus()
    model = _Scores(n, 2 * n_rel)
    true_of = {}
    for h, r, t in corpus.train_triples + corpus.val_triples + corpus.test_triples:
        true_of.setdefault((h, r), set()).add(t)
        true_of.setdefault((t, r + n_rel), set()).add(h)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ranks.csv")
        m = corpus.get_protocol_metrics(model, "test", rank_file=path)
        rows = open(path).read().splitlines()
    assert rows[0] == "h_id,r_id,t_id,rank_head,rank_tail"
    tail = _brute(model.table, [(h, r, t) for h, r, t in test], true_of)
    head = _brute(model.table, [(t, r + n_rel, h) for h, r, t in test], true_of)
    got = [tuple(int(v) for v in x.split(",")[:3]) + tuple(float(v) for v in x.split(",")[3:]) for x in rows[1:]]
    assert any(r % 1 for g in got for r in g[3:]), "the stub has ties: some rank should be x.5"
    assert got == [(h, r, t, rh, rt) for (h, r, t), rh, rt in zip(test, head, tail)]
    allr = np.array(head + tail, dtype=float)
    assert abs(m["MRR"] - np.mean(1 / allr)) < 1e-12 and abs(m["MR"] - allr.mean()) < 1e-12


def _tiny_dataset(name="FB15K-237-tiny-test", n=40, n_rel=4):
    """Our v0 format (scripts/prepare_momok_data.py): ids as tokens, 768-d image and text tables."""
    d = os.path.join(MOMOK, "datasets", name)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    tri = sorted({(int(h), int(r), int(t)) for h, r, t in zip(rng.integers(0, n, 400), rng.integers(0, n_rel, 400),
                                                              rng.integers(0, n, 400))})
    rng.shuffle(tri)
    for split, part in (("train", tri[:240]), ("valid", tri[240:280]), ("test", tri[280:320])):
        with open(os.path.join(d, split + ".txt"), "w") as f:
            f.writelines(f"e{h} r{r} e{t}\n" for h, r, t in part)
    with open(os.path.join(d, "entity2id.txt"), "w") as f:
        f.writelines(f"e{i} {i}\n" for i in range(n))
    with open(os.path.join(d, "relation2id.txt"), "w") as f:
        f.writelines(f"r{i} {i}\n" for i in range(n_rel))
    g = torch.Generator().manual_seed(0)
    torch.save(torch.randn(n, 768, generator=g), os.path.join(d, "img_features.pth"))
    torch.save(torch.randn(n, 768, generator=g), os.path.join(d, "text_features.pth"))
    return name, d


def _run(name, *flags):
    cmd = [sys.executable, "train.py", "--dataset", name, "--epochs", "2", "--eval_freq", "1", "--save", "0",
           "--batch_size", "64", "--seed", "7"] + [str(x) for x in flags]
    r = subprocess.run(cmd, cwd=MOMOK, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _mrr(rank_file):
    rows = [x.split(",") for x in open(rank_file).read().splitlines()[1:]]
    ranks = np.array([float(v) for x in rows for v in x[3:]])
    return float(np.mean(1 / ranks))


def test_flags_end_to_end():
    _skip()
    if not torch.cuda.is_available():
        print("skipped: train.py needs CUDA")
        return
    name, d = _tiny_dataset()
    out = tempfile.mkdtemp()
    p = lambda f: os.path.join(out, f)  # noqa
    try:
        # tuning run: no test metric anywhere, no rank file, record says so
        log = _run(name, "--skip_test", 1, "--best_ckpt", p("b.pth"), "--record", p("r.json"),
                   "--rank_file", p("never.csv"), "--resume", p("s.pth"))
        assert "Test set results" not in log and "test_MRR" not in log
        assert not os.path.exists(p("never.csv"))
        rec = json.load(open(p("r.json")))
        assert [e for e, _ in rec["history"]] == [1, 2] and rec["tested"] is False and rec["every"] == 1
        assert rec["epochs"] == 2 and rec["stopped_early"] is False and rec["seconds"] > 0
        assert rec["best_epoch"] in (1, 2) and abs(rec["best_valid_mrr"] - max(m for _, m in rec["history"])) < 1e-12
        assert all(isinstance(v, (int, float, str, bool, type(None))) for v in rec["args"].values())
        assert os.path.exists(p("b.pth"))
        # resume after epoch 1 (the state file holds epoch 1) gives the same history
        _run(name, "--skip_test", 1, "--record", p("r_resumed.json"), "--resume", p("s.pth"))
        again = json.load(open(p("r_resumed.json")))
        assert [e for e, _ in again["history"]] == [1, 2]
        assert np.allclose([m for _, m in again["history"]], [m for _, m in rec["history"]], atol=1e-6, rtol=0)
        # a resume file written before the record patch: loads without --record, refused with --record
        old = torch.load(p("s.pth"), map_location="cpu", weights_only=False)
        del old["history"], old["seconds"]
        torch.save(old, p("old.pth"))
        _run(name, "--skip_test", 1, "--resume", p("old.pth"))
        cmd = [sys.executable, "train.py", "--dataset", name, "--epochs", "2", "--eval_freq", "1", "--save", "0",
               "--batch_size", "64", "--seed", "7", "--skip_test", "1", "--resume", p("old.pth"),
               "--record", p("r_old.json")]
        r = subprocess.run(cmd, cwd=MOMOK, capture_output=True, text=True)
        assert r.returncode != 0 and "no run history" in (r.stdout + r.stderr) and not os.path.exists(p("r_old.json"))
        # test only: loads the checkpoint, writes the rank file; same test MRR as a normal run
        _run(name, "--test_only", p("b.pth"), "--rank_file", p("t_only.csv"))
        assert os.path.exists(p("t_only.csv"))
        log = _run(name, "--rank_file", p("t_normal.csv"), "--record", p("r_normal.json"))
        assert json.load(open(p("r_normal.json")))["tested"] is True and "test_MRR" in log
        assert abs(_mrr(p("t_only.csv")) - _mrr(p("t_normal.csv"))) < 1e-6
        # --skip_test 1 is refused unless the selection is on valid
        r = subprocess.run([sys.executable, "train.py", "--dataset", name, "--skip_test", "1", "--select_on", "original"],
                           cwd=MOMOK, capture_output=True, text=True)
        assert r.returncode != 0 and "skip_test" in (r.stdout + r.stderr)
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
