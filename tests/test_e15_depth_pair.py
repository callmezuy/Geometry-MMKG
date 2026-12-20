"""
E15 H4 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 7.2, 11): the variant depth_stats_mlp, i.e.
depth_stats_only plus a relation-specific non-linear depth term

    score(h, r, t) = TransE(h, r, t) + w_r . phi([z_h, z_t, z_h - z_t]) * keep_h * keep_t

phi: MLP 3k -> 64 -> 64 (ReLU), shared; w_r per relation, zero at init; keep = has an image and depth not dropped.
Run from Code/:  python tests/test_e15_depth_pair.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core.models.evaluation as ev  # noqa: E402
from core.data_engineering.fast_dataset import EntityFeatures  # noqa: E402
from core.models.end_to_end import VARIANT_DEPTH_STATS, VARIANTS, GeometryMMKGModel, effective_options  # noqa: E402
from core.models.kg_reasoning import TripleIndex, _side_loss, in_batch_loss  # noqa: E402

CPU = torch.device("cpu")
D, R, K, H = 8, 3, 9, 64
# two images: entities 0-6 in image 0, 7-13 in image 1; 3 and 10 have no image
N = 14
IMG = torch.tensor([0] * 7 + [1] * 7)
MASK = torch.ones(N, dtype=torch.bool)
MASK[[3, 10]] = False
TRAIN = torch.tensor([[0, 0, 1], [2, 1, 4], [7, 2, 8], [9, 0, 11], [12, 1, 13], [5, 2, 6]])
TEST = torch.tensor([[0, 1, 2], [1, 0, 3], [4, 2, 5], [7, 0, 9], [8, 1, 10], [11, 2, 12], [13, 0, 7], [6, 1, 0]])


def _variant_model(variant, seed=0, depth_dropout=0.0):
    kw = dict(VARIANTS[variant])
    opts = effective_options(kw, input_norm=True, depth_dropout=depth_dropout, text_proj=True, depth_stats_dim=K,
                             depth_stats=VARIANT_DEPTH_STATS.get(variant))
    torch.manual_seed(seed)
    return GeometryMMKGModel(R, embed_dim=D, dropout=0.0, **kw, **opts).eval()


def _randomize(m, seed=1, skip=()):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if not any(name.startswith(s) for s in skip):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)


def _feats(seed=0):
    g = torch.Generator().manual_seed(seed)
    text, rgb, depth = (torch.randn(N, D, generator=g) for _ in range(3))
    geo = torch.randn(N, K, generator=g)
    geo[~MASK] = 0.0
    return EntityFeatures(text, rgb, depth, MASK.clone(), CPU, geo=geo)


def _true_triplets():
    out = {}
    for h, r, t in torch.cat([TRAIN, TEST]).tolist():
        out.setdefault((h, r), set()).add(t)
    return out


def _phi_brute(m, z_h, z_t):
    """phi([z_h, z_t, z_h - z_t]) straight from the definition, float64."""
    p = m.pair_scorer
    x = torch.cat([z_h, z_t, z_h - z_t], dim=-1).double()
    a = torch.relu(x @ p.lin1.weight.double().T + p.lin1.bias.double())
    return torch.relu(a @ p.lin2.weight.double().T + p.lin2.bias.double())


def _score_brute(m, E, geo, keep, h, r, t):
    """Full score of (h, r, t) for broadcast index tensors, float64."""
    Rw = m.relation_embeddings.weight.double()
    transe = -(E.double()[h] + Rw[r] - E.double()[t]).abs().sum(-1)
    w = m.pair_scorer.w.weight.double()[r]
    pair = (_phi_brute(m, geo[h], geo[t]) * w).sum(-1) * keep.double()[h] * keep.double()[t]
    return transe + pair


def _evaluate(m, f, chunk=32768, image=True):
    loader = [{"h_id": TEST[:4, 0], "r_id": TEST[:4, 1], "t_id": TEST[:4, 2]},
              {"h_id": TEST[4:, 0], "r_id": TEST[4:, 1], "t_id": TEST[4:, 2]}]
    return ev.evaluate_link_prediction(m, f.text, f.rgb, f.depth, loader, _true_triplets(), CPU,
                                       entity_chunk_size=chunk, return_ranks=True, desc="t", all_mask=f.mask,
                                       all_geo=f.geo, entity_image=IMG if image else None)


def test_variant_starts_as_depth_stats_only():
    assert VARIANTS["depth_stats_mlp"] == dict(VARIANTS["depth_stats_only"], depth_pair_dim=H)
    assert VARIANT_DEPTH_STATS["depth_stats_mlp"] is True
    m = _variant_model("depth_stats_mlp")
    p = m.pair_scorer
    assert (p.lin1.in_features, p.lin1.out_features, p.lin2.out_features) == (3 * K, H, H)
    assert p.w.weight.shape == (R, H) and torch.count_nonzero(p.w.weight) == 0
    assert _variant_model("depth_stats_only").pair_scorer is None
    try:
        GeometryMMKGModel(R, embed_dim=D, use_depth=False, depth_pair_dim=H)
    except ValueError:
        pass
    else:
        raise AssertionError("the depth pair term needs the depth statistics")


def test_pair_score_definition_and_mask():
    m = _variant_model("depth_stats_mlp")
    _randomize(m)
    f = _feats()
    h, t = torch.tensor([0, 1, 3, 2, 10]), torch.tensor([2, 3, 4, 5, 9])
    r = torch.tensor([0, 1, 2, 1, 0])
    with torch.no_grad():
        got = m.depth_pair_score(f.geo[h], f.geo[t], MASK[h], MASK[t], r)
    want = (_phi_brute(m, f.geo[h], f.geo[t]) * m.pair_scorer.w.weight.double()[r]).sum(-1)
    want = want * (MASK[h] & MASK[t]).double()
    assert torch.allclose(got.double(), want, atol=1e-5)
    assert got[1] == 0 and got[2] == 0 and got[4] == 0          # head or tail without an image
    assert (got[[0, 3]] != 0).all()


def _shared_pair(seed=1):
    """(depth_stats_only, depth_stats_mlp) with the same random weights; w_r = 0, phi random."""
    a = _variant_model("depth_stats_only")
    _randomize(a, seed)
    b = _variant_model("depth_stats_mlp")
    b.load_state_dict(a.state_dict(), strict=False)
    g = torch.Generator().manual_seed(seed + 10)
    with torch.no_grad():
        for p in (b.pair_scorer.lin1, b.pair_scorer.lin2):
            p.weight.copy_(torch.randn(p.weight.shape, generator=g))
            p.bias.copy_(torch.randn(p.bias.shape, generator=g))
    return a, b


def test_zero_w_gives_bit_identical_loss_and_ranks():
    a, b = _shared_pair()
    f = _feats()
    idx = TripleIndex(TRAIN, N, R)
    for m in (a, b):
        m.train()
        m.fusion_module.depth_dropout = 0.3                    # the same dropout draw in both models
    torch.manual_seed(5)
    la, _ = in_batch_loss(a, f, TRAIN[:, 0], TRAIN[:, 1], TRAIN[:, 2], idx, margin=1.0, adv_temp=1.0)
    torch.manual_seed(5)
    lb, _ = in_batch_loss(b, f, TRAIN[:, 0], TRAIN[:, 1], TRAIN[:, 2], idx, margin=1.0, adv_temp=1.0)
    assert torch.equal(la, lb)
    ra, rb = _evaluate(a.eval(), f)["ranks"], _evaluate(b.eval(), f)["ranks"]
    for k in ("rank_head", "rank_tail", "tied_head", "tied_tail", "rank_head_img", "rank_tail_img", "rank_rel"):
        assert np.array_equal(ra[k], rb[k]), k


def _brute_ranks(m, f):
    """Filtered head / tail ranks over all entities, in-image ranks and relation ranks, from _score_brute."""
    with torch.no_grad():
        E = m.forward_fusion(f.text, f.rgb, f.depth, f.mask, geo=f.geo)
    true = _true_triplets()
    keep = f.mask
    ents = torch.arange(N)
    out = {k: [] for k in ("rank_head", "rank_tail", "rank_head_img", "rank_tail_img", "rank_rel")}
    for h, r, t in TEST.tolist():
        s_t = _score_brute(m, E, f.geo, keep, torch.full((N,), h), torch.full((N,), r), ents)
        s_h = _score_brute(m, E, f.geo, keep, ents, torch.full((N,), r), torch.full((N,), t))
        ok_t = torch.ones(N, dtype=torch.bool)
        ok_t[list(true.get((h, r), set()) | {t})] = False
        ok_h = torch.ones(N, dtype=torch.bool)
        ok_h[[e for e in range(N) if t in true.get((e, r), set())] + [h]] = False
        same = IMG == IMG[h]
        out["rank_tail"].append(int(((s_t > s_t[t]) & ok_t).sum()) + 1)
        out["rank_head"].append(int(((s_h > s_h[h]) & ok_h).sum()) + 1)
        out["rank_tail_img"].append(int(((s_t > s_t[t]) & ok_t & same).sum()) + 1)
        out["rank_head_img"].append(int(((s_h > s_h[h]) & ok_h & same).sum()) + 1)
        rs = torch.arange(R)
        s_r = _score_brute(m, E, f.geo, keep, torch.full((R,), h), rs, torch.full((R,), t))
        ok_r = torch.tensor([t not in true.get((h, rr), set()) for rr in range(R)])
        out["rank_rel"].append(int(((s_r > s_r[r]) & ok_r).sum()) + 1)
    return out


def test_ranks_match_brute_force_scores():
    m = _variant_model("depth_stats_mlp")
    _randomize(m)
    f = _feats()
    got = _evaluate(m, f)["ranks"]
    want = _brute_ranks(m, f)
    for k, v in want.items():
        assert np.array_equal(np.asarray(got[k], dtype=np.float64), np.asarray(v, dtype=np.float64)), \
            (k, got[k], v)
    # the pair term matters here: the same weights without it rank differently
    m0 = _variant_model("depth_stats_mlp")
    m0.load_state_dict(m.state_dict())
    with torch.no_grad():
        m0.pair_scorer.w.weight.zero_()
    r0 = _evaluate(m0, f)["ranks"]
    assert any(not np.array_equal(r0[k], got[k]) for k in want)


def test_chunked_ranking_equals_unchunked():
    m = _variant_model("depth_stats_mlp")
    _randomize(m)
    f = _feats()
    full = _evaluate(m, f)
    old = ev.PAIR_BLOCK_BYTES
    try:
        ev.PAIR_BLOCK_BYTES = 1                                # one candidate per block
        small = _evaluate(m, f, chunk=3)
    finally:
        ev.PAIR_BLOCK_BYTES = old
    for k in full["ranks"]:
        assert np.array_equal(full["ranks"][k], small["ranks"][k]), k
    assert full["mrr"] == small["mrr"]


def test_loss_matches_brute_force_and_trains_the_pair_term():
    m = _variant_model("depth_stats_mlp")
    _randomize(m)
    f = _feats()
    idx = TripleIndex(TRAIN, N, R)
    h, r, t = TRAIN[:, 0], TRAIN[:, 1], TRAIN[:, 2]
    loss, _ = in_batch_loss(m, f, h, r, t, idx, margin=1.0, adv_temp=1.0)
    with torch.no_grad():
        cand = torch.unique(torch.cat([h, t]))
        E = m.forward_fusion(f.text, f.rgb, f.depth, f.mask, geo=f.geo)
        hc, tc = torch.searchsorted(cand, h), torch.searchsorted(cand, t)
        C = len(cand)
        d_tail = -_score_brute(m, E, f.geo, f.mask, h[:, None].expand(-1, C), r[:, None].expand(-1, C),
                               cand[None, :].expand(len(h), -1))
        d_head = -_score_brute(m, E, f.geo, f.mask, cand[None, :].expand(len(h), -1), r[:, None].expand(-1, C),
                               t[:, None].expand(-1, C))
        tail_ok = ~idx.contains(h[:, None], r[:, None], cand[None, :])
        head_ok = ~idx.contains(cand[None, :], r[:, None], t[:, None])
        lt = _side_loss(d_tail.float(), tc, tail_ok, 1.0, 1.0)[0].mean()
        lh = _side_loss(d_head.float(), hc, head_ok, 1.0, 1.0)[0].mean()
    assert torch.allclose(loss, (lt + lh) / 2, atol=1e-4)
    loss.backward()
    assert m.pair_scorer.w.weight.grad.abs().sum() > 0
    assert m.pair_scorer.lin1.weight.grad.abs().sum() > 0


def test_pair_term_dropped_with_the_depth():
    # depth dropout 1: every entity loses its depth, so the pair term is zero like the statistics term
    a, b = _shared_pair()
    _randomize(b, seed=4)                                      # w_r random as well
    a.load_state_dict(b.state_dict(), strict=False)
    f = _feats()
    idx = TripleIndex(TRAIN, N, R)
    for m in (a, b):
        m.train()
        m.fusion_module.depth_dropout = 1.0
    la, _ = in_batch_loss(a, f, TRAIN[:, 0], TRAIN[:, 1], TRAIN[:, 2], idx, margin=1.0, adv_temp=1.0)
    lb, _ = in_batch_loss(b, f, TRAIN[:, 0], TRAIN[:, 1], TRAIN[:, 2], idx, margin=1.0, adv_temp=1.0)
    assert torch.equal(la, lb)


def test_tie_groups_split_same_row_different_depth():
    m = _variant_model("depth_stats_mlp")
    _randomize(m)
    f = _feats()
    f.text[1], f.rgb[1], f.depth[1] = f.text[0], f.rgb[0], f.depth[0]      # 0, 1: same features ...
    f.geo[1] = f.geo[0] + 1.0                                              # ... different depth
    f.text[5], f.rgb[5], f.depth[5], f.geo[5] = f.text[4], f.rgb[4], f.depth[4], f.geo[4]   # 4, 5: identical
    table = ev.fused_entity_table(m, f.text, f.rgb, f.depth, CPU, CPU, all_mask=f.mask, all_geo=f.geo)
    g = ev.tie_groups(m, table, f.text, f.rgb, f.depth, f.mask, f.geo)
    assert g[0] != g[1] and g[4] == g[5]


def test_train_logs_the_pair_term_size():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import train
    f = _feats()
    assert train.depth_pair_norm(_variant_model("depth_stats_only"), f, TRAIN) is None
    m = _variant_model("depth_stats_mlp")
    assert train.depth_pair_norm(m, f, TRAIN) == 0.0                         # w_r = 0 at init
    _randomize(m)
    with torch.no_grad():
        want = m.depth_pair_score(f.geo[TRAIN[:, 0]], f.geo[TRAIN[:, 2]], MASK[TRAIN[:, 0]], MASK[TRAIN[:, 2]],
                                  TRAIN[:, 1]).abs().mean()
    assert abs(train.depth_pair_norm(m, f, TRAIN) - float(want)) < 1e-6


def test_missing_geo_refused():
    m = _variant_model("depth_stats_mlp")
    f = _feats()
    loader = [{"h_id": TEST[:, 0], "r_id": TEST[:, 1], "t_id": TEST[:, 2]}]
    try:
        ev.evaluate_link_prediction(m, f.text, f.rgb, f.depth, loader, _true_triplets(), CPU, desc="t",
                                    all_mask=f.mask, all_geo=None)
    except ValueError:
        pass
    else:
        raise AssertionError("the pair term needs the depth statistics in the evaluation")


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"done fail={fails}")
    sys.exit(1 if fails else 0)
