"""
E8b (scripts/e8_native_probe.py): Python scoring of a NativE AdvRelRotatE checkpoint, seen / new split of the ranks,
attention weights, ID replacement, initial-vector reconstruction and the pre-registered readings
(docs/superpowers/specs/2026-12-01-e8-id-models-design.md, sections 5.2, 6.2, 9).
Run from Code/:  python tests/test_e8_native_probe.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e8_native_probe as nb  # noqa: E402

N, R, DIM = 9, 2, 4


def _model(seed=0):
    torch.manual_seed(seed)
    img, txt = torch.randn(N, 5), torch.randn(N, 6)
    m = nb.build_model(img, txt, N, R, DIM, margin=4.0)
    with torch.no_grad():                                 # make the attention and the gate non-trivial
        m.ent_embeddings.weight.mul_(30)
        m.rel_gate.weight.normal_()
        m.ent_attn.weight.normal_()
    return m.eval()


def _brute(m, h, r, t, mode):
    """Distances from NativE's own forward (predict = -(margin - dist))."""
    if mode == "tail":
        data = {"batch_h": torch.tensor([h]), "batch_t": torch.arange(N), "batch_r": torch.tensor([r]),
                "mode": "tail_batch"}
    else:
        data = {"batch_h": torch.arange(N), "batch_t": torch.tensor([t]), "batch_r": torch.tensor([r]),
                "mode": "head_batch"}
    return torch.from_numpy(m.predict(data)) + m.margin.item()


def test_distance_rows_match_native_forward():
    m = _model()
    for r in range(R):
        J = nb.joint_table(m, r, batch=4)
        for h, t in ((0, 3), (5, 2)):
            got_t = nb.distance_rows(m, J, torch.tensor([h]), r, "tail", chunk=4)[0]
            got_h = nb.distance_rows(m, J, torch.tensor([t]), r, "head", chunk=4)[0]
            assert torch.allclose(got_t, _brute(m, h, r, t, "tail"), atol=1e-4), (got_t, _brute(m, h, r, t, "tail"))
            assert torch.allclose(got_h, _brute(m, h, r, t, "head"), atol=1e-4)


def test_ranks_filtered_strict_and_split():
    m = _model(1)
    triples = np.array([[0, 0, 3], [5, 1, 2], [4, 0, 3]])
    true = {(0, 0): {3, 6}, (5, 1): {2}, (4, 0): {3}}
    seen = np.zeros(N, bool)
    seen[[0, 1, 2, 3, 4]] = True
    out = nb.rank_queries(m, triples, true, seen, device=torch.device("cpu"), q_chunk=2, e_chunk=4)
    for i, (h, r, t) in enumerate(triples):
        for side, (known, ans) in (("tail", (h, t)), ("head", (t, h))):
            d = _brute(m, h, r, t, side)
            others = (true.get((h, r), set()) if side == "tail" else
                      {hh for (hh, rr), ts in true.items() if rr == r and t in ts}) - {ans}
            keep = np.ones(N, bool)
            keep[list(others)] = False
            keep[ans] = False
            better = (d.numpy() < d[ans].item()) & keep
            assert out[f"rank_{side}"][i] == 1 + better.sum()
            assert out[f"seen_above_{side}"][i] == (better & seen).sum()
            assert out[f"new_above_{side}"][i] == (better & ~seen).sum()
            assert out[f"n_seen_{side}"][i] == (keep & seen).sum() and out[f"n_new_{side}"][i] == (keep & ~seen).sum()


def test_attention_rows_sum_to_one():
    m = _model(2)
    a = nb.attention_table(m, 1, batch=4)
    assert a.shape == (N, 3) and torch.allclose(a.sum(1), torch.ones(N), atol=1e-6)


def test_replace_ids_only_new_rows():
    m = _model(3)
    new = np.zeros(N, bool)
    new[[6, 7, 8]] = True
    before = m.ent_embeddings.weight.detach().clone()
    m1 = nb.replace_ids(m, new, "mean_seen")
    w = m1.ent_embeddings.weight.detach()
    assert torch.equal(w[~torch.from_numpy(new)], before[~torch.from_numpy(new)])
    assert torch.allclose(w[6], before[~torch.from_numpy(new)].mean(0)) and torch.equal(w[6], w[8])
    m0 = nb.replace_ids(m, new, "zero")
    assert torch.equal(m0.ent_embeddings.weight[7], torch.zeros(2 * DIM))
    assert torch.equal(m.ent_embeddings.weight.detach(), before)           # the original is untouched


def test_init_reconstruction_is_deterministic():
    img, txt = torch.randn(N, 5), torch.randn(N, 6)
    a = nb.initial_ids(img, txt, N, R, DIM, margin=4.0, seed=42)
    b = nb.initial_ids(img, txt, N, R, DIM, margin=4.0, seed=42)
    rng = (4.0 + 2.0) / (2 * DIM)
    assert torch.equal(a, b) and a.abs().max() <= rng + 1e-7
    torch.manual_seed(42)
    m = nb.build_model(img, txt, N, R, DIM, margin=4.0)
    assert torch.equal(m.ent_embeddings.weight.detach(), a)
    cos = nb.row_cosine(a, a + 1e-3 * torch.randn_like(a))
    assert cos.min() > 0.99


def test_readings():
    assert nb.read_a(0.95, 0.30)[0] == "not learned"
    assert nb.read_a(0.95, 0.70)[0] == "report numbers"
    assert nb.read_a(0.02, 0.01)[0] == "reconstruction failed"
    assert nb.read_c(0.10, 0.50)[0] == "group, then random"
    assert nb.read_c(0.30, 0.50)[0] == "report shape"
    assert nb.read_c(0.10, 0.60)[0] == "report shape"
    assert nb.read_d(0.004, 0.001, 0.008)[0] == "a cause"
    assert nb.read_d(0.002, -0.001, 0.004)[0] == "not the main cause"
    assert nb.read_d(0.004, -0.001, 0.008)[0] == "report as is"
    assert nb.check_match(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4]))[0]
    ok, frac, _, dmax, top_bad = nb.check_match(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 9]))
    assert not ok and abs(frac - 0.75) < 1e-12 and dmax == 5                       # a difference above 2
    ok, *_ , top_bad = nb.check_match(np.array([1, 2, 51, 20001]), np.array([1, 2, 50, 20000]))
    assert not ok and top_bad == 1                                                 # unequal within the top 100
    deep = np.full(2000, 30000.0)
    py = deep.copy()
    py[:40] += np.where(np.arange(40) % 2, 1, -2)                                   # +-1 / 2 deep in the ranking
    ok, frac, dmrr, dmax, top_bad = nb.check_match(np.concatenate([[1.0], py]), np.concatenate([[1.0], deep]))
    assert ok and dmax == 2 and top_bad == 0 and frac < 0.999


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E8b tests passed")
