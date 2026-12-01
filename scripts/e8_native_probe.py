"""
E8b: why NativE fails on unseen entities, read from its Spatial-VRD checkpoint (RESEARCH_PLAN P6.0, C1;
docs/superpowers/specs/2026-12-01-e8-id-models-design.md 5.2 and 6.2, rules fixed before any E8 number was computed).
Nothing is trained; the baseline code is not changed (the model class of baselines/NativE is only imported).

(0) The filtered test ranks are recomputed in Python (joint embedding = attention over ID / image / text as
    AdvRelRotatE.get_joint_embeddings, RotatE distance as AdvRelRotatE._calc, OpenKE tie rule: only strictly closer
    candidates count) and must match the C++ rank file (every rank within 2, every C++ rank <= 100 equal,
    |delta MRR| <= 1e-4; amended 01/12/2026, see the spec); otherwise E8b stops.
(a) Initial ID vectors rebuilt with torch.manual_seed(seed) + the constructor of run_adv_wgan_gp.py; cosine between
    initial and final ID vector, and relative change, for seen / new entities ("new" = in no train triple).
(b) Attention weight on ID / image / text, seen vs new, per relation and weighted by the test triples.
(c) Per query: seen and new candidates closer than the answer; share of seen candidates above the answer and the
    answer's percentile among the new candidates (KS test against uniform).
(d) Diagnostic only: the test ranks after replacing every new entity's ID vector by the mean ID of the seen entities
    (d1) or by zeros (d2), paired bootstrap against the original.
  python scripts/e8_native_probe.py --ckpt CKPT --ranks RANKS.csv --data data/Spatial-VRD [--out experiment_results/e8b_native]
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baselines", "NativE"))
import e3_summary as es  # noqa: E402

MATCH_MAX_DIFF = 2      # spec 5.2 (0), amended 01/12/2026: float near-ties deep in the ranking
MATCH_TOP = 100         # ranks the C++ tester puts at <= MATCH_TOP must be equal
MATCH_MRR = 1e-4


# ---------------------------------------------------------------- model
def build_model(img, text, ent_tot, rel_tot, dim, margin, epsilon=2.0):
    """AdvRelRotatE exactly as run_adv_wgan_gp.py builds it (draws from the torch CPU generator in the same order)."""
    from mmkgc.module.model.AdvRelRotatE import AdvRelRotatE
    return AdvRelRotatE(ent_tot=ent_tot, rel_tot=rel_tot, dim=dim, margin=margin, epsilon=epsilon, img_emb=img,
                        text_emb=text)


def load_checkpoint(path, dim, margin):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    n, rel = sd["ent_embeddings.weight"].shape[0], sd["rel_embeddings.weight"].shape[0]
    m = build_model(sd["img_embeddings.weight"], sd["text_embeddings.weight"], n, rel, dim, margin)
    m.load_state_dict(sd)
    return m.eval(), sd


def initial_ids(img, text, ent_tot, rel_tot, dim, margin, seed=42):
    torch.manual_seed(seed)
    return build_model(img, text, ent_tot, rel_tot, dim, margin).ent_embeddings.weight.detach().clone()


def row_cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


@torch.no_grad()
def joint_table(m, rel, ents=None, batch=8192, device=None):
    """Joint embeddings of the entities under relation `rel` (the attention temperature depends on it)."""
    device = device or next(m.parameters()).device
    ids = torch.arange(m.ent_tot) if ents is None else torch.as_tensor(ents)
    rg = m.rel_gate(torch.tensor([rel], device=device))
    out = []
    for i in range(0, len(ids), batch):
        e = ids[i:i + batch].to(device)
        es_, ev, et = m.get_batch_ent_multimodal_embs(e)
        out.append(m.get_joint_embeddings(es_, ev, et, rg))
    return torch.cat(out)


@torch.no_grad()
def attention_table(m, rel, batch=8192):
    """[N, 3] attention weights (ID, image, text) under relation `rel`, as get_joint_embeddings."""
    device = next(m.parameters()).device
    rg = m.rel_gate(torch.tensor([rel], device=device))
    out = []
    for i in range(0, m.ent_tot, batch):
        e = torch.arange(i, min(i + batch, m.ent_tot), device=device)
        es_, ev, et = m.get_batch_ent_multimodal_embs(e)
        u = torch.tanh(torch.stack((es_, ev, et), dim=1))
        out.append(torch.softmax(m.ent_attn(u).squeeze(-1) / torch.sigmoid(rg), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def distance_rows(m, J, known, rel, mode, chunk=4096):
    """[B, N] RotatE distances of the queries with known entities `known` to every entity (AdvRelRotatE._calc).
    tail: rotate f(h) by r and compare with every f(e); head: rotate f(t) back by r and compare with every f(e)."""
    device = J.device
    phase = m.rel_embeddings.weight[rel].to(device) / (m.rel_embedding_range.item() / m.pi_const.item())
    cr, ci = torch.cos(phase), torch.sin(phase)
    k = J[torch.as_tensor(known, device=device)]
    kr, ki = torch.chunk(k, 2, dim=-1)
    if mode == "tail":
        qr, qi = kr * cr - ki * ci, kr * ci + ki * cr
    else:
        qr, qi = cr * kr + ci * ki, cr * ki - ci * kr
    er, ei = torch.chunk(J, 2, dim=-1)
    out = torch.empty(len(k), len(J), device=device)
    for i in range(0, len(J), chunk):
        dr = qr[:, None, :] - er[None, i:i + chunk]
        di = qi[:, None, :] - ei[None, i:i + chunk]
        out[:, i:i + chunk] = torch.stack([dr, di], dim=0).norm(dim=0).sum(dim=-1)
    return out


def _head_filter(true):
    heads = {}
    for (h, r), ts in true.items():
        for t in ts:
            heads.setdefault((r, t), set()).add(h)
    return heads


@torch.no_grad()
def rank_queries(m, triples, true, seen, device=None, q_chunk=32, e_chunk=4096):
    """Filtered strict ranks of every (h, r, t) both ways, and the seen / new candidates closer than the answer."""
    device = device or next(m.parameters()).device
    m = m.to(device)
    heads = _head_filter(true)
    seen_t = torch.as_tensor(np.asarray(seen), device=device)
    n = len(triples)
    out = {f"{k}_{s}": np.zeros(n, np.int64) for k in ("rank", "seen_above", "new_above", "n_seen", "n_new")
           for s in ("tail", "head")}
    for rel in np.unique(triples[:, 1]):
        J = joint_table(m, int(rel), device=device)
        idx_all = np.flatnonzero(triples[:, 1] == rel)
        for i in range(0, len(idx_all), q_chunk):
            idx = idx_all[i:i + q_chunk]
            h, t = triples[idx, 0], triples[idx, 2]
            for side, known, ans in (("tail", h, t), ("head", t, h)):
                D = distance_rows(m, J, known, int(rel), side, e_chunk)
                rows = torch.arange(len(idx), device=device)
                ans_t = torch.as_tensor(ans, device=device)
                true_d = D[rows, ans_t]
                keep = torch.ones_like(D, dtype=torch.bool)
                keep[rows, ans_t] = False
                for j, (hh, tt) in enumerate(zip(h, t)):
                    others = (true.get((int(hh), int(rel)), set()) if side == "tail"
                              else heads.get((int(rel), int(tt)), set()))
                    if others:
                        keep[j, torch.as_tensor(sorted(others), device=device)] = False
                keep[rows, ans_t] = False
                better = (D < true_d[:, None]) & keep
                out[f"rank_{side}"][idx] = (better.sum(1) + 1).cpu().numpy()
                out[f"seen_above_{side}"][idx] = (better & seen_t).sum(1).cpu().numpy()
                out[f"new_above_{side}"][idx] = (better & ~seen_t).sum(1).cpu().numpy()
                out[f"n_seen_{side}"][idx] = (keep & seen_t).sum(1).cpu().numpy()
                out[f"n_new_{side}"][idx] = (keep & ~seen_t).sum(1).cpu().numpy()
    return out


def replace_ids(m, new_mask, how):
    """A copy of the model whose ID vectors of the new entities are the mean of the seen ones or zeros."""
    m2 = copy.deepcopy(m)
    new = torch.as_tensor(np.asarray(new_mask))
    with torch.no_grad():
        w = m2.ent_embeddings.weight
        fill = w[~new.to(w.device)].mean(0) if how == "mean_seen" else torch.zeros(w.shape[1], device=w.device)
        w[new.to(w.device)] = fill
    return m2


# ---------------------------------------------------------------- readings (spec 6.2)
def check_match(py, cpp):
    """(ok, share of equal ranks, |delta MRR|, largest |difference|, unequal ranks among C++ ranks <= MATCH_TOP)."""
    py, cpp = np.asarray(py, float), np.asarray(cpp, float)
    diff = np.abs(py - cpp)
    share = float(np.mean(diff == 0))
    dmrr = float(abs(np.mean(1 / py) - np.mean(1 / cpp)))
    top_bad = int(((cpp <= MATCH_TOP) & (diff > 0)).sum())
    ok = diff.max() <= MATCH_MAX_DIFF and top_bad == 0 and dmrr <= MATCH_MRR
    return ok, share, dmrr, float(diff.max()), top_bad


def read_a(cos_new, cos_seen):
    if cos_new < 0.5 and cos_seen < 0.5:
        return "reconstruction failed", "the rebuilt initial vectors do not match; only the distribution is reported"
    if cos_new >= 0.9 and cos_seen <= 0.5:
        return "not learned", "the ID vectors of the new entities are practically not learned"
    return "report numbers", "the numbers are reported without the sentence"


def read_c(share_seen_above, mean_new_pct):
    if share_seen_above <= 0.2 and 0.45 <= mean_new_pct <= 0.55:
        return "group, then random", ("the model separates the group of new entities but ranks almost at random "
                                      "within it")
    return "report shape", "the observed shape is written as it is"


def read_d(delta, lo, hi):
    if delta > es.THRESHOLD + es.EPS and lo > 0:
        return "a cause", "the random ID part is one cause of the failure (diagnostic, out-of-distribution input)"
    if abs(delta) <= es.THRESHOLD + es.EPS:
        return "not the main cause", "the ID part is not the main cause (diagnostic)"
    return "report as is", "reported as is (diagnostic)"


# ---------------------------------------------------------------- main
def _metrics(rh, rt):
    r = np.concatenate([rh, rt]).astype(float)
    return {"mrr": float(np.mean(1 / r)), "mr": float(np.mean(r)), "hits@1": float(np.mean(r <= 1)),
            "hits@10": float(np.mean(r <= 10))}


def _sorted_ranks(path):
    from e8_mkgy_seen import read_sorted
    return read_sorted(path)


def run(ckpt, ranks_path, data_dir, dim=250, margin=4.0, seed=42, n_boot=es.N_BOOT, device=None):
    from core.data_engineering.fast_dataset import get_all_true_triplets, load_triples
    from scipy.stats import kstest
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, sd = load_checkpoint(ckpt, dim, margin)
    train = load_triples(data_dir, "train").numpy()
    test = load_triples(data_dir, "test").numpy()
    order = np.lexsort((test[:, 2], test[:, 1], test[:, 0]))
    test = test[order]
    seen = np.zeros(m.ent_tot, bool)
    seen[train[:, 0]] = True
    seen[train[:, 2]] = True
    true = get_all_true_triplets(data_dir)
    md, data = ["## E8b: NativE checkpoint, Spatial-VRD (control, seed 42)", ""], {}
    data["entities"] = {"seen": int(seen.sum()), "new": int((~seen).sum())}

    # (0)
    out = rank_queries(m, test, true, seen, device=device)
    ckeys, crh, crt = _sorted_ranks(ranks_path)
    if not np.array_equal(ckeys, test):
        raise ValueError("the C++ rank file has other test triples")
    ok, share, dmrr, dmax, top_bad = check_match(np.concatenate([out["rank_head"], out["rank_tail"]]),
                                                 np.concatenate([crh, crt]))
    data["check"] = {"ok": ok, "share_equal": share, "abs_delta_mrr": dmrr, "max_abs_diff": dmax,
                     "unequal_in_top": top_bad, "python": _metrics(out["rank_head"], out["rank_tail"]),
                     "cpp": _metrics(crh, crt)}
    md += [f"(0) Python vs C++ ranks: {share:.5f} equal, largest difference {dmax:.0f}, {top_bad} unequal among C++ "
           f"ranks <= {MATCH_TOP}, |Δ MRR| {dmrr:.2e} → **{'pass' if ok else 'FAIL'}** (rule amended 01/12/2026, spec "
           f"5.2)", ""]
    if not ok:
        md.append("E8b stops here (spec 6.2).")
        return "\n".join(md) + "\n", data

    # (a)
    m_cpu = m.to("cpu")
    init = initial_ids(sd["img_embeddings.weight"], sd["text_embeddings.weight"], m.ent_tot, m.rel_tot, dim, margin,
                       seed)
    final = m_cpu.ent_embeddings.weight.detach()
    cos = row_cosine(init, final).numpy()
    rel_change = ((final - init).norm(dim=1) / init.norm(dim=1)).numpy()
    rng = m_cpu.ent_embedding_range.item()
    a = {"cos_new": float(np.median(cos[~seen])), "cos_seen": float(np.median(cos[seen])),
         "rel_change_new": float(np.median(rel_change[~seen])), "rel_change_seen": float(np.median(rel_change[seen])),
         "std_new": float(final[torch.from_numpy(~seen)].std()), "std_seen": float(final[torch.from_numpy(seen)].std()),
         "std_init": rng / np.sqrt(3)}
    a["reading"] = read_a(a["cos_new"], a["cos_seen"])
    data["a"] = a
    md += ["### (a) ID vectors: initial vs final (median over entities)", "",
           "| Entities | cos(initial, final) | ‖final − initial‖ / ‖initial‖ | std of the final vectors |",
           "|---|---|---|---|",
           f"| seen | {a['cos_seen']:.4f} | {a['rel_change_seen']:.3f} | {a['std_seen']:.5f} |",
           f"| new | {a['cos_new']:.4f} | {a['rel_change_new']:.3f} | {a['std_new']:.5f} |", "",
           f"std of the initial uniform distribution {a['std_init']:.5f}. Reading: **{a['reading'][0]}**: "
           f"{a['reading'][1]}.", ""]

    # (b)
    m = m.to(device)
    rel_n = np.bincount(test[:, 1], minlength=m.rel_tot)
    att_seen, att_new = np.zeros(3), np.zeros(3)
    for rel in np.flatnonzero(rel_n):
        A = attention_table(m, int(rel)).cpu().numpy()
        att_seen += rel_n[rel] * A[seen].mean(0)
        att_new += rel_n[rel] * A[~seen].mean(0)
    att_seen, att_new = att_seen / rel_n.sum(), att_new / rel_n.sum()
    data["b"] = {"seen": att_seen.tolist(), "new": att_new.tolist()}
    md += ["### (b) Attention weights (ID / image / text), weighted by the test triples of each relation", "",
           "| Entities | ID | image | text |", "|---|---|---|---|",
           f"| seen | {att_seen[0]:.3f} | {att_seen[1]:.3f} | {att_seen[2]:.3f} |",
           f"| new | {att_new[0]:.3f} | {att_new[1]:.3f} | {att_new[2]:.3f} |", ""]

    # (c)
    seen_above = np.concatenate([out["seen_above_tail"], out["seen_above_head"]])
    n_seen = np.concatenate([out["n_seen_tail"], out["n_seen_head"]])
    new_above = np.concatenate([out["new_above_tail"], out["new_above_head"]])
    n_new = np.concatenate([out["n_new_tail"], out["n_new_head"]])
    share_seen = float(np.mean(seen_above / n_seen))
    pct_new = new_above / np.maximum(n_new, 1)
    ks = kstest(pct_new, "uniform")
    c = {"share_seen_above": share_seen, "mean_new_percentile": float(pct_new.mean()),
         "median_new_percentile": float(np.median(pct_new)), "ks_stat": float(ks.statistic),
         "ks_p": float(ks.pvalue), "mean_n_seen": float(n_seen.mean()), "mean_n_new": float(n_new.mean())}
    c["reading"] = read_c(c["share_seen_above"], c["mean_new_percentile"])
    data["c"] = c
    md += ["### (c) Where the answer stands (every answer of Spatial-VRD is a new entity)", "",
           f"- Share of the seen candidates closer than the answer: **{share_seen:.3f}** (random 0.5; "
           f"{c['mean_n_seen']:.0f} seen candidates per query).",
           f"- Percentile of the answer among the new candidates: mean **{c['mean_new_percentile']:.3f}**, median "
           f"{c['median_new_percentile']:.3f} (random 0.5); KS against uniform D = {c['ks_stat']:.3f} "
           f"(p = {c['ks_p']:.2g}).",
           f"- Reading: **{c['reading'][0]}**: {c['reading'][1]}.", ""]

    # (d)
    rr0 = (1 / out["rank_head"] + 1 / out["rank_tail"]) / 2
    md += ["### (d) Diagnostic: new entities' ID replaced at test (out-of-distribution input)", "",
           "| Replacement | MRR | MR | H@1 | H@10 | Δ MRR vs original [95% CI] | Reading |", "|---|---|---|---|---|---|---|",
           f"| none (original) | {data['check']['python']['mrr']:.4f} | {data['check']['python']['mr']:.1f} | "
           f"{data['check']['python']['hits@1']:.4f} | {data['check']['python']['hits@10']:.4f} | | |"]
    data["d"] = {}
    for how in ("mean_seen", "zero"):
        o = rank_queries(replace_ids(m, ~seen, how), test, true, seen, device=device)
        rr = (1 / o["rank_head"] + 1 / o["rank_tail"]) / 2
        delta, lo, hi, _ = es.bootstrap(rr - rr0, n_boot)
        mt = _metrics(o["rank_head"], o["rank_tail"])
        reading = read_d(delta, lo, hi) if how == "mean_seen" else ("reported", "")
        data["d"][how] = {**mt, "delta": float(delta), "lo": float(lo), "hi": float(hi), "reading": reading}
        md.append(f"| {how} | {mt['mrr']:.4f} | {mt['mr']:.1f} | {mt['hits@1']:.4f} | {mt['hits@10']:.4f} | "
                  f"{delta:+.4f} [{lo:+.4f}, {hi:+.4f}] | {reading[0]} |")
    md += ["", f"Reading of (d1): **{data['d']['mean_seen']['reading'][0]}**: {data['d']['mean_seen']['reading'][1]}.",
           ""]
    return "\n".join(md) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ranks", required=True, help="the C++ rank file of the same checkpoint")
    p.add_argument("--data", required=True)
    p.add_argument("--dim", type=int, default=250)
    p.add_argument("--margin", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=es.N_BOOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    md, data = run(a.ckpt, a.ranks, a.data, a.dim, a.margin, a.seed, a.n_boot)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if a.out:
        with open(a.out + ".md", "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        with open(a.out + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
