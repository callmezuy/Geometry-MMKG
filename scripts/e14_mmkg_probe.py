"""
E14 H1 / H2 (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 5.2, 5.3): does the depth table of an MMKG
carry information about relations that the RGB / text tables do not, and how much of the depth vector can the RGB
vector predict?

Relation probe. Pairs (head, tail) from the TRAIN triples, labelled with their set of relations (multi-label: top-1 is
correct if it is any true relation of the pair); reported on the pairs of the VALID triples. The test split is never
read. 10 % of the train pairs are held out for early stopping, chosen by HEAD entity so that no head is on both sides.
Features are [f(head), f(tail)] for every table of the feature set, standardised with train statistics; `const` is a
single constant input (the probe learns only the relation frequencies). Entities without an image keep the shared fill
vector of the tables, as in every model. Same classifier as scripts/depth_probe.py (MLP 512 or linear, AdamW 1e-3,
early stopping on held-out top-1), but the pair matrix is never materialised: each batch is gathered from the entity
tables, so FB15k-237-IMG fits a 4 GB GPU.

R² (H1). Entities that appear in a train triple and have an image, split 70 / 10 / 20 (seed 0): fit / choose the
hyper-parameter / report. Ridge from SRC to DST (λ on a log grid, chosen on the 10 %, refit on fit + choice) and an MLP
(one hidden layer, early stopping on the 10 %). R² = 1 − SSE / SST over every output dimension of the report part (SST
around the fit mean), so dimensions count by their variance. Also linear CKA between the two tables on the report part.

Outputs: <out>_<mlp|linear>.json (per feature set: mean, std, per_seed; r2) and <out>_<mlp|linear>_correct.npz (per
feature set: bool [seeds, valid pairs], top-1 correct), read by scripts/e14_summary.py.

  python scripts/e14_mmkg_probe.py --data data/MKG-Y --out experiment_results/e14/mkgy_probe
  python scripts/e14_mmkg_probe.py --data data/FB15k-237-IMG --out experiment_results/e14/fb_probe
  H2, with the depth table that does not go through DINOv2 (spec 5.4):
  ... --extra dstat=results/geometry-e14/MKG-Y/ent_img_dstat.pt --feature-sets ... dstat text+rgb+dstat rgb+dstat
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.data_engineering.fast_dataset import load_triples  # noqa: E402
from depth_probe import Probe, build_pairs, read_names, targets  # noqa: E402

FEATURE_SETS = ["const", "text", "rgb", "depth", "text+rgb", "text+rgb+depth", "rgb+depth"]
R2_PAIRS = ["rgb:depth", "depth:rgb", "rgb:text"]
TABLES = ("text", "rgb", "depth")
HOLDOUT_FRAC = 0.1
HOLDOUT_SEED = 0
R2_SEED = 0
R2_SPLIT = (0.7, 0.1, 0.2)            # fit / choose / report
LAMBDAS = 10.0 ** np.arange(-2.0, 4.01, 0.5)
EPS = 1e-6


# ---------- relation probe ----------

def holdout_by_head(heads, frac=HOLDOUT_FRAC, seed=HOLDOUT_SEED):
    """bool [P]: pairs whose head is among a random `frac` of the distinct heads."""
    uniq = np.unique(heads)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(uniq, size=max(1, int(len(uniq) * frac)), replace=False)
    return np.isin(heads, chosen)


def side_moments(F, idx):
    """Mean and (population) std of F[idx] over rows, without materialising F[idx]."""
    w = np.bincount(idx, minlength=len(F)).astype(np.float64)
    n = w.sum()
    F64 = F.astype(np.float64)
    mu = (w @ F64) / n
    var = (w @ (F64 ** 2)) / n - mu ** 2
    return mu, np.sqrt(np.clip(var, 0.0, None))


class PairFeatures:
    """[f(head), f(tail)] for each table of a feature set ("text+rgb", ...), standardised with the statistics of the
    train pairs (heads and tails separately, as columns of the concatenated pair matrix would be). "const" = one
    column of zeros."""

    def __init__(self, tables, fs, heads, tails, device):
        self.device = device
        self.const = fs == "const"
        self.parts = []
        if self.const:
            self.dim = 1
            return
        for name in fs.split("+"):
            F = tables[name]
            T = torch.from_numpy(np.ascontiguousarray(F, dtype=np.float32)).to(device)
            sides = []
            for idx in (heads, tails):
                mu, sd = side_moments(F, idx)
                sides.append((torch.tensor(mu, dtype=torch.float32, device=device),
                              torch.tensor(sd + EPS, dtype=torch.float32, device=device)))
            self.parts.append((T, sides))
        self.dim = sum(2 * T.shape[1] for T, _ in self.parts)

    def batch(self, h, t):
        h, t = h.to(self.device), t.to(self.device)
        if self.const:
            return torch.zeros(len(h), 1, device=self.device)
        out = []
        for T, ((mu_h, sd_h), (mu_t, sd_t)) in self.parts:
            out.append((T[h] - mu_h) / sd_h)
            out.append((T[t] - mu_t) / sd_t)
        return torch.cat(out, 1)


def _top1(model, pf, h, t, bs):
    preds = []
    with torch.no_grad():
        for i in range(0, len(h), bs):
            preds.append(model(pf.batch(h[i:i + bs], t[i:i + bs])).argmax(1).cpu())
    return torch.cat(preds).numpy()


def train_eval(pf, tr, ho, va, seed, hidden, device, max_epochs=200, patience=10, bs=1024):
    """tr / ho / va = (heads, tails, Y [P, C] float32 rows summing to 1); Y of `va` may be None. Same loss, optimiser
    and early stopping as depth_probe.train_eval. Returns the top-1 class of every valid pair.
    "const" is not trained: with a constant input the cross-entropy optimum is the train relation frequencies, so its
    top-1 is the most frequent train relation. (Training it lets early stopping keep a near-random bias: a linear probe
    gave 0.297 / 0.159 / 0.0004 on the 3 seeds of MKG-Y, 19/12/2026.)"""
    if pf.const:
        return np.full(len(va[0]), int(np.asarray(tr[2]).sum(0).argmax()), dtype=np.int64)
    torch.manual_seed(seed)
    to_t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.int64))  # noqa: E731
    h_tr, t_tr, h_ho, t_ho, h_va, t_va = (to_t(x) for x in (tr[0], tr[1], ho[0], ho[1], va[0], va[1]))
    Y_tr = torch.from_numpy(tr[2])
    m = Probe(pf.dim, Y_tr.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad = -1.0, None, 0
    for _ep in range(max_epochs):
        m.train()
        for idx in torch.randperm(len(h_tr), generator=g).split(bs):
            loss = -(Y_tr[idx].to(device) * torch.log_softmax(m(pf.batch(h_tr[idx], t_tr[idx])), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        pred = _top1(m, pf, h_ho, t_ho, 8192)
        acc = (ho[2][np.arange(len(pred)), pred] > 0).mean()
        if acc > best + 1e-4:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    return _top1(m, pf, h_va, t_va, 8192)


# ---------- R² and CKA ----------

def _r2_split(n, seed=R2_SEED):
    perm = np.random.default_rng(seed).permutation(n)
    n_fit, n_ch = int(n * R2_SPLIT[0]), int(n * R2_SPLIT[1])
    return perm[:n_fit], perm[n_fit:n_fit + n_ch], perm[n_fit + n_ch:]


def _r2(Y, P, mean):
    return float(1.0 - ((Y - P) ** 2).sum() / ((Y - mean) ** 2).sum())


def _ridge_fit(X, Y, lambdas):
    """Weights [len(lambdas), d, k] of centred ridge on standardised X (intercept = mean of Y)."""
    s, V = np.linalg.eigh(X.T @ X)
    XtY = V.T @ (X.T @ Y)
    return [V @ (XtY / (s + lam)[:, None]) for lam in lambdas]


def ridge_r2(X, Y, seed=R2_SEED, lambdas=LAMBDAS):
    """Out-of-sample R² of ridge regression Y ~ X (split 70 / 10 / 20: fit / choose λ / report)."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    fit, ch, rep = _r2_split(len(X), seed)

    def prep(rows):
        mu, sd = X[rows].mean(0), X[rows].std(0) + EPS
        return (lambda A: (A - mu) / sd), Y[rows].mean(0)
    f, ymu = prep(fit)
    Ws = _ridge_fit(f(X[fit]), Y[fit] - ymu, lambdas)
    sse = [((Y[ch] - ymu - f(X[ch]) @ W) ** 2).sum() for W in Ws]
    lam = float(lambdas[int(np.argmin(sse))])
    both = np.concatenate([fit, ch])
    f, ymu = prep(both)
    W = _ridge_fit(f(X[both]), Y[both] - ymu, [lam])[0]
    return {"r2": _r2(Y[rep], ymu + f(X[rep]) @ W, ymu), "lambda": lam, "n_fit": int(len(both)), "n_report": int(len(rep))}


def mlp_r2(X, Y, seed=R2_SEED, hidden=1024, device=torch.device("cpu"), max_epochs=200, patience=10, bs=256):
    """Out-of-sample R² of an MLP (one hidden layer) Y ~ X, early stopping on the 10 % choice part."""
    X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32)
    fit, ch, rep = _r2_split(len(X), seed)
    xm, xs = X[fit].mean(0), X[fit].std(0) + EPS
    ym, ys = Y[fit].mean(0), Y[fit].std(0) + EPS
    to = lambda A: torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32)).to(device)  # noqa: E731
    Xf, Yf, Xc, Yc, Xr = to((X[fit] - xm) / xs), to((Y[fit] - ym) / ys), to((X[ch] - xm) / xs), to((Y[ch] - ym) / ys), \
        to((X[rep] - xm) / xs)
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, Y.shape[1])).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(max_epochs):
        m.train()
        for idx in torch.randperm(len(Xf), generator=g).split(bs):
            idx = idx.to(device)
            loss = ((m(Xf[idx]) - Yf[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            val = float(((m(Xc) - Yc) ** 2).mean())
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        P = m(Xr).cpu().numpy().astype(np.float64) * ys + ym
    return {"r2": _r2(Y[rep].astype(np.float64), P, Y[fit].astype(np.float64).mean(0)), "epochs": ep + 1,
            "hidden": hidden}


def linear_cka(X, Y):
    """Linear CKA (Kornblith et al. 2019) between two row-aligned matrices."""
    X = np.asarray(X, np.float64) - np.mean(X, 0)
    Y = np.asarray(Y, np.float64) - np.mean(Y, 0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


# ---------- main ----------

def load_tables(data, extra):
    tables = {k: torch.load(os.path.join(data, f"ent_{k}_emb.pt"), weights_only=True).float().numpy() for k in TABLES}
    for spec in extra:
        name, rest = spec.split("=", 1)
        path, key = (rest.rsplit(":", 1) if ":" in os.path.basename(rest) else (rest, None))
        blob = torch.load(path, weights_only=False)
        x = (blob if key is None else blob[key])
        x = (x if torch.is_tensor(x) else torch.as_tensor(x)).float().numpy()
        if x.shape[0] != len(tables["text"]) or not np.isfinite(x).all():
            raise ValueError(f"{spec}: expected a filled [{len(tables['text'])}, k] table, got {x.shape}")
        tables[name] = x
    return tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="output stem; writes <out>_<mlp|linear>.json and _correct.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--hidden", type=int, default=512, help="0 = linear probe")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS)
    ap.add_argument("--extra", nargs="+", default=[], metavar="NAME=PATH[:KEY]",
                    help="extra filled per-entity tables, e.g. dstat=results/geometry-e14/MKG-Y/ent_img_dstat.pt")
    ap.add_argument("--r2", nargs="*", default=R2_PAIRS, metavar="SRC:DST", help="R² / CKA pairs; empty = none")
    ap.add_argument("--mlp-r2-hidden", type=int, default=1024)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    tables = load_tables(a.data, a.extra)
    mask = torch.load(os.path.join(a.data, "ent_img_mask.pt"), weights_only=True).numpy().astype(bool)
    n_rel = len(read_names(os.path.join(a.data, "relation2id.txt")))
    train = load_triples(a.data, "train").numpy()
    valid = load_triples(a.data, "valid").numpy()
    classes = list(range(n_rel))
    h_all, t_all, rs_all = build_pairs(train)
    h_va, t_va, rs_va = build_pairs(valid)
    Y_all, Y_va = targets(rs_all, classes), targets(rs_va, classes)
    ho = holdout_by_head(h_all)
    tr = (h_all[~ho], t_all[~ho], Y_all[~ho])
    hold = (h_all[ho], t_all[ho], Y_all[ho])
    va = (h_va, t_va, None)
    print(f"{a.data}: train pairs {len(tr[0])}, holdout {len(hold[0])}, valid {len(h_va)}, relations {n_rel}, "
          f"device {device}", flush=True)

    tag = "mlp" if a.hidden else "linear"
    res = {"args": vars(a), "device": str(device), "data": a.data, "n_train": int(len(tr[0])),
           "n_holdout": int(len(hold[0])), "n_valid": int(len(h_va)), "n_relations": n_rel, "feature_sets": {}, "r2": {}}
    correct = {}
    for fs in a.feature_sets:
        pf = PairFeatures(tables, fs, tr[0], tr[1], device)
        per_seed, rows = [], []
        for s in a.seeds:
            pred = train_eval(pf, tr, hold, va, s, a.hidden, device, max_epochs=a.max_epochs)
            c = Y_va[np.arange(len(pred)), pred] > 0
            rows.append(c)
            per_seed.append(float(c.mean()))
        correct[fs] = np.stack(rows)
        res["feature_sets"][fs] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed)),
                                   "per_seed": per_seed}
        print(f"  {fs:<20} {np.mean(per_seed):.4f} +- {np.std(per_seed):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        del pf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ents = np.unique(train[:, [0, 2]])
    ents = ents[mask[ents]]
    for pair in a.r2 or []:
        src, dst = pair.split(":")
        X, Y = tables[src][ents], tables[dst][ents]
        res["r2"][pair] = {"ridge": ridge_r2(X, Y), "mlp": mlp_r2(X, Y, hidden=a.mlp_r2_hidden, device=device),
                           "cka": linear_cka(X[_r2_split(len(X))[2]], Y[_r2_split(len(X))[2]]),
                           "n_entities": int(len(ents))}
        r = res["r2"][pair]
        print(f"  R² {pair:<12} ridge {r['ridge']['r2']:.4f} (λ {r['ridge']['lambda']:g})  mlp {r['mlp']['r2']:.4f}  "
              f"CKA {r['cka']:.4f}", flush=True)
    res["total_sec"] = time.time() - t0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(f"{a.out}_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(f"{a.out}_{tag}_correct.npz", **correct)
    print(f"wrote {a.out}_{tag}.json  ({res['total_sec'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
