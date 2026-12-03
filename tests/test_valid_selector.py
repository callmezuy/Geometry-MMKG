"""
Check baselines/{NativE,SNAG}/.../mmkgc/config/ValidSelector.py (validation-based checkpoint selection).
Run from Code/:  python tests/test_valid_selector.py
"""
import filecmp
import importlib.util
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATHS = [os.path.join(ROOT, "baselines", "NativE", "mmkgc", "config", "ValidSelector.py"),
         os.path.join(ROOT, "baselines", "SNAG", "SNAG_MKGC", "mmkgc", "config", "ValidSelector.py")]


def load(path):  # import the file alone (the mmkgc packages load the OpenKE C++ library)
    spec = importlib.util.spec_from_file_location("ValidSelector", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ToyKGE(nn.Module):
    """OpenKE-style model: predict() returns scores where LOWER is better."""
    def __init__(self, n, r, d=6):
        super().__init__()
        self.ent_tot = n
        self.ent = nn.Embedding(n, d)
        self.rel = nn.Embedding(r, d)
        self.frozen = nn.Embedding.from_pretrained(torch.randn(n, d)).requires_grad_(False)

    def predict(self, data):
        h, t, r = self.ent(data["batch_h"]), self.ent(data["batch_t"]), self.rel(data["batch_r"])
        return (h + r - t).abs().sum(-1).detach().cpu().numpy()


def write_split(d, name, triples):
    with open(os.path.join(d, name), "w") as f:
        f.write(f"{len(triples)}\n")
        for h, r, t in triples:
            f.write(f"{h} {t} {r}\n")  # OpenKE order: h t r


def test_valid_selector():
    assert filecmp.cmp(PATHS[0], PATHS[1], shallow=False), "NativE and SNAG copies differ"
    vs = load(PATHS[0])
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, R = 120, 3
    trip = sorted({(int(rng.integers(N)), int(rng.integers(R)), int(rng.integers(N))) for _ in range(600)})
    trip += [(4, 1, int(t)) for t in range(10, 20)] + [(int(h), 2, 9) for h in range(30, 40)]
    trip = sorted(set(trip))
    train, valid, test = trip[0::3], trip[1::3], trip[2::3]
    with tempfile.TemporaryDirectory() as d:
        for n, s in (("train2id.txt", train), ("valid2id.txt", valid), ("test2id.txt", test)):
            write_split(d, n, s)
        model = ToyKGE(N, R)
        logs = []
        sel = vs.ValidSelector(d, every=5, patience=2, log=logs.append)

        # 1) ranks equal an independent brute force (strict ties, filtered, head + tail)
        E, Rm = model.ent.weight.detach(), model.rel.weight.detach()
        tails, heads = {}, {}
        for h, r, t in trip:
            tails.setdefault((h, r), set()).add(t); heads.setdefault((r, t), set()).add(h)
        ranks = []
        for h, r, t in valid:
            sh = (E + Rm[r] - E[t]).abs().sum(1)      # every entity as head
            st = (E[h] + Rm[r] - E).abs().sum(1)      # every entity as tail
            ranks.append(1 + sum(1 for e in range(N) if sh[e] < sh[h] and e not in heads[(r, t)]))
            ranks.append(1 + sum(1 for e in range(N) if st[e] < st[t] and e not in tails[(h, r)]))
        exp = np.mean(1 / np.array(ranks, dtype=float))
        got = sel.evaluate(model)["mrr"]
        assert abs(got - exp) < 1e-12, (got, exp)

        # 2) best weights kept, restored; frozen tables are not copied
        assert sel.due(4) and not sel.due(3)
        assert not sel.step(model, 4)
        best = model.ent.weight.detach().clone()
        assert "frozen.weight" not in sel.best_state
        with torch.no_grad():
            model.ent.weight.add_(torch.randn_like(model.ent.weight) * 5)
        worse = sel.best_mrr / 2   # random weights are not reliably worse; control the metric
        sel.evaluate = lambda m: {"mrr": worse, "mr": 0.0, "hit10": 0.0, "hit3": 0.0, "hit1": 0.0}
        assert not sel.step(model, 9)          # 1 evaluation without improvement
        assert sel.step(model, 14)             # 2 -> patience reached -> stop
        sel.restore_best(model)
        assert torch.equal(model.ent.weight.detach(), best) and sel.best_epoch == 4

        # 3) seeded subset
        sub = vs.ValidSelector(d, max_triples=20, seed=1, log=lambda *_: None)
        sub2 = vs.ValidSelector(d, max_triples=20, seed=1, log=lambda *_: None)
        assert len(sub.triples) == 20 and sub.triples == sub2.triples and set(sub.triples) <= set(valid)
    print(f"OK: {len(valid)} valid triples, MRR {got:.4f} == brute force; best epoch restored; patience works")


def make_data(d, N=120, R=3):
    rng = np.random.default_rng(0)
    trip = sorted({(int(rng.integers(N)), int(rng.integers(R)), int(rng.integers(N))) for _ in range(600)})
    train, valid, test = trip[0::3], trip[1::3], trip[2::3]
    for n, s in (("train2id.txt", train), ("valid2id.txt", valid), ("test2id.txt", test)):
        write_split(d, n, s)
    return N, R


def int_toy(N, R):
    m = ToyKGE(N, R)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():  # small integers -> many exact score ties
        m.ent.weight.copy_(torch.randint(0, 3, m.ent.weight.shape, generator=g).float())
        m.rel.weight.copy_(torch.randint(0, 2, m.rel.weight.shape, generator=g).float())
    return m


def test_half_rank():
    vs = load(PATHS[0])
    r = vs.filtered_rank(np.array([0.5, 0.2, 0.5, 0.5, 0.9]), 0, {0, 3})
    assert isinstance(r, float) and r == 2.5, r  # 1 + 1 lower + 0.5 * 1 equal (entity 3 filtered)


def test_batched_equals_per_query():
    vs = load(PATHS[0])
    with tempfile.TemporaryDirectory() as d:
        N, R = make_data(d)
        model = int_toy(N, R)
        quiet = lambda *_: None
        a = vs.ValidSelector(d, batch=1, log=quiet)
        b = vs.ValidSelector(d, batch=7, log=quiet)
        ra, rb = a._ranks(model), b._ranks(model)
        assert any(x != int(x) for x in ra), "toy data produced no ties"
        assert list(ra) == list(rb)
        assert a.evaluate(model) == b.evaluate(model)


def test_record_epochs_are_completed():
    vs = load(PATHS[0])
    with tempfile.TemporaryDirectory() as d:
        N, R = make_data(d)
        model = ToyKGE(N, R)
        sel = vs.ValidSelector(d, every=50, log=lambda *_: None)
        sel.step(model, 49)
        sel.step(model, 99)
        rec = sel.record()
        assert [h[0] for h in rec["history"]] == [50, 100], rec
        assert rec["best_epoch"] in (50, 100) and rec["every"] == 50
        assert rec["stopped_early"] is False and rec["n_valid"] == len(sel.triples)
        assert rec["best_valid_mrr"] == sel.best_mrr
        path = os.path.join(d, "rec.json")
        vs.write_record(path, sel, {"epochs": 100})
        import json
        got = json.load(open(path))
        assert got["epochs"] == 100 and got["best_epoch"] == rec["best_epoch"]


def test_save_load_learnable():
    vs = load(PATHS[0])
    with tempfile.TemporaryDirectory() as d:
        N, R = make_data(d)
        model = ToyKGE(N, R)
        sel = vs.ValidSelector(d, every=5, log=lambda *_: None)
        sel.step(model, 4)
        path = os.path.join(d, "best.pt")
        sel.save_best(path)
        assert "frozen.weight" not in torch.load(path, weights_only=True)
        fresh = ToyKGE(N, R)
        fresh.frozen.weight.data.copy_(model.frozen.weight)
        vs.load_learnable(fresh, path)
        q = {"batch_h": torch.arange(N), "batch_t": torch.tensor([3]), "batch_r": torch.tensor([1]),
             "mode": "head_batch"}
        assert np.array_equal(model.predict(q), fresh.predict(q))
        torch.save({"nope.weight": torch.zeros(1)}, path)
        try:
            vs.load_learnable(fresh, path)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unknown key accepted")


def test_valid_only_json_batch_1_equals_batch_7():
    import json
    vs = load(PATHS[0])
    with tempfile.TemporaryDirectory() as d:
        N, R = make_data(d)
        model = int_toy(N, R)
        quiet = lambda *_: None  # noqa: E731
        out = {}
        for b in (1, 7):
            p = os.path.join(d, f"v{b}.json")
            got = vs.valid_only(p, vs.ValidSelector(d, batch=b, log=quiet), model)
            out[b] = json.load(open(p))
            assert got == out[b] and out[b]["batch"] == b
        assert out[1]["mrr"] == out[7]["mrr"] and out[1]["ranks_sha256"] == out[7]["ranks_sha256"]
        assert out[1]["n_ranks"] == 2 * len(vs.ValidSelector(d, log=quiet).triples)
        sel = vs.ValidSelector(d, batch=1, log=quiet)
        assert abs(out[1]["mrr"] - sel.evaluate(model)["mrr"]) == 0.0
        # one changed rank changes the hash
        other = int_toy(N, R)
        with torch.no_grad():
            other.ent.weight[0] += 1
        p = os.path.join(d, "o.json")
        assert vs.valid_only(p, sel, other)["ranks_sha256"] != out[1]["ranks_sha256"]


def test_default_batch_is_one():
    """Per-query validation by default: on the Molab GPU (RTX PRO 6000 Blackwell, CUDA 13) the projection GEMMs of
    NativE round differently for n and 16n rows, so batch 16 changed 78 of 5330 valid ranks (03/12/2026)."""
    import inspect
    for p in PATHS:
        vs = load(p)
        assert inspect.signature(vs.ValidSelector.__init__).parameters["batch"].default == 1, p


def test_tester_delegates():
    for p in PATHS:
        t = open(os.path.join(os.path.dirname(p), "Tester.py")).read()
        assert "from .ValidSelector import filtered_rank" in t, p
        assert "RANK MISMATCH" in t, p


if __name__ == "__main__":
    test_valid_selector()
    test_half_rank()
    test_batched_equals_per_query()
    test_record_epochs_are_completed()
    test_save_load_learnable()
    test_valid_only_json_batch_1_equals_batch_7()
    test_default_batch_is_one()
    test_tester_delegates()
    print("all tests passed")
