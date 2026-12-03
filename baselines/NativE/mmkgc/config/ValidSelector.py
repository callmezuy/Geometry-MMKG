# coding:utf-8
"""
[Geometry-MMKG] Checkpoint selection on the VALIDATION split (RESEARCH_PLAN.md, P3.0).

Upstream behaviour differs between baselines:
  * SNAG keeps the checkpoint with the best TEST MRR and early-stops on it (test leakage);
  * NativE trains a fixed number of epochs and tests the last checkpoint.
For the comparison every model selects its checkpoint on validation MRR and touches the
test split exactly once. Use `-select_on valid` (run scripts); `-select_on original` keeps the
upstream behaviour (needed to check that our copy still reproduces the published numbers).

Evaluation is pure Python (no OpenKE C++ state, so it cannot disturb the test loader):
filtered ranks over ALL entities, head + tail pooled, no type constraint, half tie rule
(rank = 1 + #entities with a strictly lower score + 0.5 * #entities with an equal score, the
true answer and the other true answers from train+valid+test excluded). The rule is identical
to the strict one for continuous scores; it only differs on exact ties.
Queries are scored one at a time by default (batch=1: one predict call per query over all entities).
batch > 1 scores B queries per predict call; it equals batch=1 on a toy model (tests/test_valid_selector.py)
but not on the Molab GPU (RTX PRO 6000 Blackwell, CUDA 13: the projection GEMMs round differently for n and
B*n rows; 78 of 5330 MKG-Y valid ranks changed, 03/12/2026) and it was not faster there, so runs use 1.

This file is identical in baselines/NativE/mmkgc/config/ and baselines/SNAG/SNAG_MKGC/mmkgc/config/.
"""
import os

import numpy as np
import torch


def read_triples(path):
    """OpenKE *2id.txt: first line = count, then 'h t r' per line. Returns list of (h, r, t)."""
    out = []
    with open(path) as f:
        next(f)
        for line in f:
            x = line.split()
            if len(x) >= 3:
                out.append((int(x[0]), int(x[2]), int(x[1])))
    return out


def load_filters(in_path):
    tails, heads = {}, {}
    for fn in ("train2id.txt", "valid2id.txt", "test2id.txt"):
        p = os.path.join(in_path, fn)
        if os.path.exists(p):
            for h, r, t in read_triples(p):
                tails.setdefault((h, r), set()).add(t)
                heads.setdefault((r, t), set()).add(h)
    return tails, heads


def filtered_rank(score, true_id, true_set):
    """score: lower is better (OpenKE predict). rank = 1 + #lower + 0.5 * #equal, excluding
    true_id and every id in true_set."""
    s = np.asarray(score).reshape(-1)
    v = s[true_id]
    lower = int((s < v).sum())
    equal = int((s == v).sum()) - 1  # the true id itself
    others = [e for e in true_set if e != true_id]
    if others:
        o = s[np.asarray(others, dtype=np.int64)]
        lower -= int((o < v).sum())
        equal -= int((o == v).sum())
    return 1.0 + lower + 0.5 * equal


def write_record(path, selector, extra):
    """JSON run record: selector.record() merged with `extra` (extra wins on clashes)."""
    import json
    rec = dict(selector.record())
    rec.update(extra)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)


def valid_only(path, selector, model):
    """One validation pass of `model` (weights already loaded, no training) at the selector's batch size.
    Writes and returns {"mrr", "ranks_sha256" (sha256 of the float64 rank list, triple order), "n_ranks", "batch"}:
    the Molab smoke run checks that the saved checkpoint gives the run record's best valid MRR (run scripts:
    -valid_only)."""
    import hashlib
    import json
    rk = selector._ranks(model)
    out = {"mrr": float(np.mean(1 / rk)),
           "ranks_sha256": hashlib.sha256(np.ascontiguousarray(rk, dtype="<f8").tobytes()).hexdigest(),
           "n_ranks": int(rk.size), "batch": selector.batch}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def load_learnable(model, path):
    """Load a file written by ValidSelector.save_best into `model` (frozen tables untouched)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    known = set(dict(model.named_parameters())) | set(dict(model.named_buffers()))
    missing = [k for k in state if k not in known]
    if missing:
        raise RuntimeError(f"[ValidSelector] unknown keys in saved state: {missing[:5]}")
    model.load_state_dict(state, strict=False)


class ValidSelector(object):
    """Evaluate every `every` epochs on the validation split, keep the best weights in memory.

    Trainers call  stop = selector.step(kge_model, epoch)  and  selector.restore_best(kge_model).
    patience > 0: stop after `patience` evaluations without improvement (0 = never stop early,
    i.e. the same epoch budget as upstream). max_triples > 0: evaluate on a fixed random subset
    (seeded) of the validation split, for very large graphs (Spatial-VG).
    """

    def __init__(self, in_path, split="valid2id.txt", every=10, patience=0, max_triples=0, seed=0, log=print, batch=1):
        self.every = max(1, int(every))
        self.patience = int(patience)
        self.log = log
        self.batch = max(1, int(batch))
        self.stopped_early = False
        triples = read_triples(os.path.join(in_path, split))
        if not triples:
            raise ValueError(f"ValidSelector: no triples in {os.path.join(in_path, split)}")
        if max_triples and len(triples) > max_triples:
            idx = np.sort(np.random.default_rng(seed).choice(len(triples), size=max_triples, replace=False))
            triples = [triples[i] for i in idx]
        self.triples = triples
        self.tails, self.heads = load_filters(in_path)
        self.best_mrr, self.best_epoch, self.best_state = -1.0, -1, None
        self.bad, self.history = 0, []
        self.log(f"[ValidSelector] {split}: {len(triples)} triples, every {self.every} epochs, "
                 f"patience {self.patience or 'off'}")

    def due(self, epoch):
        return (epoch + 1) % self.every == 0

    @torch.no_grad()
    def _ranks(self, model):
        """Filtered half ranks, [head, tail] per validation triple, in triple order. One predict
        call per batch: B queries are concatenated into flat arrays of length B * ent_tot."""
        was_training = model.training
        model.eval()
        dev = next(model.parameters()).device
        n = model.ent_tot
        all_e = torch.arange(n, dtype=torch.long, device=dev)
        ranks = []
        for i in range(0, len(self.triples), self.batch):
            chunk = self.triples[i:i + self.batch]
            B = len(chunk)
            H = torch.tensor([x[0] for x in chunk], dtype=torch.long, device=dev)
            R = torch.tensor([x[1] for x in chunk], dtype=torch.long, device=dev)
            T = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=dev)
            Rn, Hn, Tn = R.repeat_interleave(n), H.repeat_interleave(n), T.repeat_interleave(n)
            sh = np.asarray(model.predict({"batch_h": all_e.repeat(B), "batch_t": Tn, "batch_r": Rn,
                                           "mode": "head_batch"})).reshape(B, n)
            st = np.asarray(model.predict({"batch_h": Hn, "batch_t": all_e.repeat(B), "batch_r": Rn,
                                           "mode": "tail_batch"})).reshape(B, n)
            for j, (h, r, t) in enumerate(chunk):
                ranks.append(filtered_rank(sh[j], h, self.heads.get((r, t), ())))
                ranks.append(filtered_rank(st[j], t, self.tails.get((h, r), ())))
        if was_training:
            model.train()
        return np.asarray(ranks, dtype=np.float64)

    def evaluate(self, model):
        rk = self._ranks(model)
        return {"mrr": float(np.mean(1 / rk)), "mr": float(rk.mean()), "hit10": float(np.mean(rk <= 10)),
                "hit3": float(np.mean(rk <= 3)), "hit1": float(np.mean(rk <= 1))}

    def step(self, model, epoch):
        """Evaluate, remember the best weights. Returns True when training should stop."""
        m = self.evaluate(model)
        self.history.append((epoch, m["mrr"]))
        if m["mrr"] > self.best_mrr:
            self.best_mrr, self.best_epoch, self.bad = m["mrr"], epoch, 0
            # Only weights that change: trainable parameters + buffers (frozen modality
            # tables can be GBs and never change).
            st = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
            st.update({k: b.detach().cpu().clone() for k, b in model.named_buffers()})
            self.best_state = st
        else:
            self.bad += 1
        self.log(f"[ValidSelector] epoch {epoch}: valid MRR {m['mrr']:.4f} | MR {m['mr']:.1f} | "
                 f"H@1 {m['hit1']:.4f} | H@10 {m['hit10']:.4f}  (best {self.best_mrr:.4f} @ epoch {self.best_epoch})")
        self.stopped_early = self.patience > 0 and self.bad >= self.patience
        return self.stopped_early

    def record(self):
        """Run record fragment. Epochs are completed epochs (stored 0-based epoch + 1)."""
        return {"every": self.every,
                "history": [[e + 1, m] for e, m in self.history],
                "best_epoch": self.best_epoch + 1,
                "best_valid_mrr": self.best_mrr,
                "stopped_early": bool(self.stopped_early),
                "n_valid": len(self.triples)}

    def save_best(self, path):
        """Save the best weights (trainable parameters + buffers) for load_learnable."""
        if self.best_state is None:
            raise RuntimeError("[ValidSelector] nothing to save: no validation run happened")
        torch.save(self.best_state, path)

    def restore_best(self, model):
        if self.best_state is None:
            self.log("[ValidSelector] no validation run happened; keeping the last weights")
            return
        missing = [k for k in self.best_state if k not in dict(model.named_parameters()) and k not in dict(model.named_buffers())]
        if missing:
            raise RuntimeError(f"[ValidSelector] unknown keys in saved state: {missing[:5]}")
        model.load_state_dict(self.best_state, strict=False)
        self.log(f"[ValidSelector] restored best weights: epoch {self.best_epoch}, valid MRR {self.best_mrr:.4f}")
