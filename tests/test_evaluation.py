"""
Brute-force check of core/models/evaluation.py (head + tail filtered ranks).
Run from Code/:  python tests/test_evaluation.py      (pytest also works if installed)
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.models.evaluation import evaluate_link_prediction  # noqa: E402


class ToyModel(nn.Module):
    def __init__(self, num_rel, dim):
        super().__init__()
        self.embed_dim = dim
        self.proj = nn.Linear(3 * dim, dim)
        self.relation_embeddings = nn.Embedding(num_rel, dim)

    def forward_fusion(self, t, r, d):
        return self.proj(torch.cat([t, r, d], dim=-1))


def brute_force(model, text, rgb, depth, triples, true_tails, true_heads):
    with torch.no_grad():
        E = model.forward_fusion(text, rgb, depth)
        R = model.relation_embeddings.weight
    rt, rh = [], []
    for h, r, t in triples:
        # Each direction uses one expression for candidates and true answer
        # (mathematically equal to -||h + r - t||_1; avoids float-rounding self-ties).
        q_tail, q_head = E[h] + R[r], E[t] - R[r]
        s_tail = -(q_tail - E).abs().sum(1)            # candidate tails
        s_head = -(q_head - E).abs().sum(1)            # candidate heads
        ok_t = torch.ones(len(E), dtype=torch.bool)
        ok_t[list(true_tails[(h, r)] - {t})] = False
        ok_h = torch.ones(len(E), dtype=torch.bool)
        ok_h[list(true_heads[(r, t)] - {h})] = False
        rt.append(int(((s_tail > s_tail[t]) & ok_t).sum()) + 1)
        rh.append(int(((s_head > s_head[h]) & ok_h).sum()) + 1)
    return np.array(rh), np.array(rt)


def test_ranks_match_brute_force():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, R, D = 300, 4, 8
    text, rgb, depth = (torch.randn(N, D) for _ in range(3))
    model = ToyModel(R, D)
    all_triples = {(int(rng.integers(N)), int(rng.integers(R)), int(rng.integers(N))) for _ in range(900)}
    # many shared (h, r) and (r, t) so filtering matters
    all_triples |= {(5, 1, int(t)) for t in rng.integers(N, size=20)} | {(int(h), 2, 7) for h in rng.integers(N, size=20)}
    all_triples = sorted(all_triples)
    test = all_triples[::3]
    true_tails, true_heads = {}, {}
    for h, r, t in all_triples:
        true_tails.setdefault((h, r), set()).add(t)
        true_heads.setdefault((r, t), set()).add(h)

    loader = [{"h_id": torch.tensor([x[0] for x in test[i:i + 64]]),
               "r_id": torch.tensor([x[1] for x in test[i:i + 64]]),
               "t_id": torch.tensor([x[2] for x in test[i:i + 64]])} for i in range(0, len(test), 64)]
    res = evaluate_link_prediction(model, text, rgb, depth, loader, true_tails, torch.device("cpu"),
                                   entity_chunk_size=37, return_ranks=True, desc="test")
    exp_h, exp_t = brute_force(model, text, rgb, depth, test, true_tails, true_heads)
    assert np.array_equal(res["ranks"]["rank_tail"], exp_t), "tail ranks differ"
    assert np.array_equal(res["ranks"]["rank_head"], exp_h), "head ranks differ"
    pooled = np.concatenate([exp_h, exp_t])
    assert abs(res["mrr"] - np.mean(1 / pooled)) < 1e-12
    assert abs(res["mr"] - pooled.mean()) < 1e-9
    print(f"OK: {len(test)} triples, MRR {res['mrr']:.4f}, tail {res['tail']['mrr']:.4f}, head {res['head']['mrr']:.4f}")


class RelToyModel(ToyModel):
    """Entity representations depend on the query relation (like GeometryMMKG with rel_gate)."""
    relation_conditioned = True

    def __init__(self, num_rel, dim):
        super().__init__(num_rel, dim)
        self.rel_bias = nn.Embedding(num_rel, dim)

    def forward_fusion(self, t, r, d, mask=None, rel=None):
        return self.proj(torch.cat([t, r, d], dim=-1)) * (1 + self.rel_bias(rel).tanh()) + mask[:, None].float()


def test_relation_conditioned_ranks_match_brute_force():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    N, R, D = 120, 3, 6
    text, rgb, depth = (torch.randn(N, D) for _ in range(3))
    mask = torch.rand(N) > 0.2
    model = RelToyModel(R, D)
    all_triples = sorted({(int(rng.integers(N)), int(rng.integers(R)), int(rng.integers(N))) for _ in range(400)})
    test = all_triples[::2]
    true_tails, true_heads = {}, {}
    for h, r, t in all_triples:
        true_tails.setdefault((h, r), set()).add(t)
        true_heads.setdefault((r, t), set()).add(h)
    loader = [{"h_id": torch.tensor([x[0] for x in test[i:i + 50]]),
               "r_id": torch.tensor([x[1] for x in test[i:i + 50]]),
               "t_id": torch.tensor([x[2] for x in test[i:i + 50]])} for i in range(0, len(test), 50)]
    res = evaluate_link_prediction(model, text, rgb, depth, loader, true_tails, torch.device("cpu"),
                                   entity_chunk_size=29, return_ranks=True, desc="test", all_mask=mask)
    rh, rt = [], []
    with torch.no_grad():
        for h, r, t in test:
            E = model.forward_fusion(text, rgb, depth, mask, torch.full((N,), r, dtype=torch.long))
            eh, et = brute_force_single(E, model.relation_embeddings.weight[r], h, t,
                                        true_tails[(h, r)], true_heads[(r, t)])
            rh.append(eh); rt.append(et)
    assert [tuple(x) for x in zip(res["ranks"]["h"], res["ranks"]["r"], res["ranks"]["t"])] == test
    assert np.array_equal(res["ranks"]["rank_tail"], np.array(rt)), "tail ranks differ"
    assert np.array_equal(res["ranks"]["rank_head"], np.array(rh)), "head ranks differ"
    print(f"OK (relation-conditioned): {len(test)} triples, MRR {res['mrr']:.4f}")


def brute_force_single(E, rvec, h, t, tails, heads):
    q_tail, q_head = E[h] + rvec, E[t] - rvec
    s_tail = -(q_tail - E).abs().sum(1)
    s_head = -(q_head - E).abs().sum(1)
    ok_t = torch.ones(len(E), dtype=torch.bool)
    ok_t[list(tails - {t})] = False
    ok_h = torch.ones(len(E), dtype=torch.bool)
    ok_h[list(heads - {h})] = False
    return int(((s_head > s_head[h]) & ok_h).sum()) + 1, int(((s_tail > s_tail[t]) & ok_t).sum()) + 1


class DupModel(ToyModel):
    """Fused rows are exact copies for entities that share a text row (like text-only entities of one class)."""

    def forward_fusion(self, t, r, d):
        return self.proj(torch.cat([t, torch.zeros_like(r), torch.zeros_like(d)], dim=-1))

    def tie_inputs(self, t, r, d, mask=None, geo=None):
        return t


def brute_force_half(E, R, triples, true_tails, true_heads, key, eps=1e-4):
    """Tie rule of E7 (half): 1 + #strictly better + #(row identical to the answer's row) / 2, both among the
    non-filtered candidates; identical rows are never counted as better. Also returns, per query, whether a
    non-identical candidate scores within eps of the answer (a float near-tie, compared strictly as before and
    known to move a rank by one; such queries are left out of the comparison)."""
    rh, rt, nh, nt = [], [], [], []
    for h, r, t in triples:
        for side, ans, s, others in (("t", t, -(E[h] + R[r] - E).abs().sum(1), true_tails[(h, r)] - {t}),
                                     ("h", h, -(E[t] - R[r] - E).abs().sum(1), true_heads[(r, t)] - {h})):
            ok = torch.ones(len(E), dtype=torch.bool)
            ok[list(others)] = False
            ok[ans] = False
            same = (key == key[ans]).all(1) & ok
            better = (s > s[ans]) & ok & ~same
            near = bool((((s - s[ans]).abs() < eps) & ok & ~same).any())
            (rt if side == "t" else rh).append(1 + int(better.sum()) + int(same.sum()) / 2)
            (nt if side == "t" else nh).append(near)
    return np.array(rh), np.array(rt), np.array(nh), np.array(nt)


def _dup_case(seed=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N, R, D = 200, 3, 6
    base = torch.randn(20, D)                       # 20 distinct texts shared by 200 entities -> many identical rows
    text = base[torch.as_tensor(rng.integers(20, size=N))]
    rgb, depth = torch.randn(N, D), torch.randn(N, D)
    model = DupModel(R, D)
    all_triples = sorted({(int(rng.integers(N)), int(rng.integers(R)), int(rng.integers(N))) for _ in range(500)})
    test = all_triples[::2]
    true_tails, true_heads = {}, {}
    for h, r, t in all_triples:
        true_tails.setdefault((h, r), set()).add(t)
        true_heads.setdefault((r, t), set()).add(h)
    loader = [{"h_id": torch.tensor([x[0] for x in test[i:i + 40]]),
               "r_id": torch.tensor([x[1] for x in test[i:i + 40]]),
               "t_id": torch.tensor([x[2] for x in test[i:i + 40]])} for i in range(0, len(test), 40)]
    return model, text, rgb, depth, test, true_tails, true_heads, loader


def test_half_tie_rule_on_identical_rows():
    model, text, rgb, depth, test, true_tails, true_heads, loader = _dup_case()
    res = evaluate_link_prediction(model, text, rgb, depth, loader, true_tails, torch.device("cpu"),
                                   entity_chunk_size=23, return_ranks=True, desc="test")
    with torch.no_grad():
        E = model.forward_fusion(text, rgb, depth)
    exp_h, exp_t, near_h, near_t = brute_force_half(E, model.relation_embeddings.weight.detach(), test, true_tails,
                                                    true_heads, key=text)
    assert near_t.mean() < 0.1 and near_h.mean() < 0.1
    assert np.array_equal(res["ranks"]["rank_tail"][~near_t], exp_t[~near_t]), "tail ranks differ"
    assert np.array_equal(res["ranks"]["rank_head"][~near_h], exp_h[~near_h]), "head ranks differ"
    assert np.abs(res["ranks"]["rank_tail"] - exp_t).max() <= 1 and np.abs(res["ranks"]["rank_head"] - exp_h).max() <= 1
    assert (exp_t[~near_t] % 1 == 0.5).sum() > 10, "the case must contain ties"
    assert res["tie_rule"] == "half" and 0 < res["tie_share"] <= 1


def test_identical_groups_exact():
    from core.models.evaluation import identical_groups
    torch.manual_seed(4)
    x = torch.randn(50, 7)
    x[10], x[20], x[33] = x[3], x[3], x[3]
    x[40] = x[41]
    g = identical_groups(x)
    _, ref = torch.unique(x, dim=0, return_inverse=True)
    for i in range(50):
        for j in range(50):
            assert (g[i] == g[j]) == (ref[i] == ref[j])


def test_no_duplicates_keeps_the_old_ranks():
    """Without identical rows the half rule gives exactly the strict ranks (the E3 numbers stay)."""
    test_ranks_match_brute_force()


def test_tie_counts_recover_the_strict_rank():
    import tempfile
    from core.models.evaluation import save_tie_counts
    model, text, rgb, depth, test, true_tails, true_heads, loader = _dup_case()
    res = evaluate_link_prediction(model, text, rgb, depth, loader, true_tails, torch.device("cpu"),
                                   entity_chunk_size=23, return_ranks=True, desc="test")
    r = res["ranks"]
    strict_t = r["rank_tail"] - r["tied_tail"] / 2
    assert np.all(strict_t % 1 == 0) and np.all(strict_t >= 1) and r["tied_tail"].sum() > 0
    assert abs(res["tie_share"] - np.mean(np.concatenate([r["tied_head"], r["tied_tail"]]) > 0)) < 1e-12
    with tempfile.TemporaryDirectory() as d:
        assert save_tie_counts(r, os.path.join(d, "t.csv"))
        no_ties = {**r, "tied_head": np.zeros_like(r["tied_head"]), "tied_tail": np.zeros_like(r["tied_tail"])}
        assert not save_tie_counts(no_ties, os.path.join(d, "u.csv")) and not os.path.exists(os.path.join(d, "u.csv"))


def test_save_ranks_writes_halves():
    import tempfile
    from core.models.evaluation import save_ranks
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.csv")
        save_ranks({"h": [0, 1], "r": [0, 0], "t": [1, 2], "rank_head": np.array([1.0, 2.5]),
                    "rank_tail": np.array([3.0, 4.0])}, p)
        lines = open(p).read().splitlines()
        assert lines[1] == "0,0,1,1,3" and lines[2] == "1,0,2,2.5,4"


if __name__ == "__main__":
    test_ranks_match_brute_force()
    test_relation_conditioned_ranks_match_brute_force()
    test_half_tie_rule_on_identical_rows()
    test_identical_groups_exact()
    test_tie_counts_recover_the_strict_rank()
    test_save_ranks_writes_halves()
    print("all evaluation tests passed")
