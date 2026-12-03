"""
Run records of the old author-configuration runs that the baseline tune reuses (spec 5.7 / 5.8). These runs were made
before the tune and keep their files under native/ and momok/ on HF (read only, never moved); here their logs are turned
into run records in the format of the tune (scripts/baseline_runs.py, scripts/baseline_tune.py), placed as an author run
(seed 42, tag with -ep<epochs run>) under <b>-tune/.

  python scripts/baseline_records.py --out <dir> [--logs <dir with the logs, laid out as on HF>]
      [--vrd-merge <run 7 train.log> <run 6 train.log>]
writes the MoMoK records to <dir>/momok-tune/... (laid out as hf_dir; uploading is the user's step) and the NativE records
only as a preview under <dir>/_preview/ with the ties unknown: a NativE record is uploaded by
`scripts/baseline_molab_run.py native --mode reuse-check`, and only when the old checkpoint has no tied candidates.
Without --logs the logs are downloaded (read only) from the results repo.

Pure Python at import; native_ties needs torch and the NativE sources (Molab only).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_runs as br  # noqa: E402
import baseline_tune as bt  # noqa: E402

RESULTS_REPO = "callmezuy/geometry-mmkg-results"
COMMIT = "unknown (pre-tune run)"
SEED = 42

_NATIVE = "native/FB15k-237-IMG/"
_MOMOK = "momok/"


def _native(scenario):
    name = f"native_FB15k-237-IMG_{scenario}_seed42"
    return {"name": name, "log": f"{_NATIVE}{name}.log", "ranks": f"{_NATIVE}ranks_{name}_test.csv",
            "checkpoint": f"{_NATIVE}{name}.ckpt", "epochs": 1000}


def _momok(dataset, name, epochs, head=None):
    e = {"name": name, "log": f"{_MOMOK}{dataset}/{name}/train.log", "ranks": f"{_MOMOK}{dataset}/{name}/ranks_test.csv",
         "epochs": epochs}
    if head:   # run 5 resumed at epoch 1000: its log starts at 1100, the first 1000 epochs are in the log of run 4
        e["head_log"] = f"{_MOMOK}{dataset}/{head}/train.log"
    return e


# (baseline, dataset, scenario) -> the old run. NativE: author config, seed 42, 1000 epochs (checkpoint = the full old
# checkpoint, read by reuse-check). MoMoK: run 3 (FB15k-237-IMG, 2000 epochs) and run 5 (MKG-Y, 4000 epochs).
REUSED = {
    ("native", "FB15k-237-IMG", "control"): _native("control"),
    ("native", "FB15k-237-IMG", "dmean"): _native("dmean"),
    ("momok", "FB15k-237-IMG", "control"): _momok("FB15k-237-IMG", "FB15k-237-IMG_control_author-config_seed42", 2000),
    ("momok", "MKG-Y", "control"): _momok("MKG-Y", "MKG-Y_control_author-config_seed42_ep4000", 4000,
                                          head="MKG-Y_control_author-config_seed42"),
}

# Spatial-VRD-Trans (runs 6 and 7) is not a reused grid point by default: built only on request (--vrd-merge), because
# run 7 (epochs 100-1300) was still running. Run 6 (epochs 1400-2000, resumed) holds the test ranks.
VRD_TRANS = ("momok", "Spatial-VRD-Trans", "control",
             _momok("Spatial-VRD-Trans", "Spatial-VRD-Trans_control_author-config_seed42", 2000))

_NATIVE_LINE = re.compile(r"\[ValidSelector\] epoch (\d+): valid MRR ([\d.]+) .*?\(best ([\d.]+) @ epoch (\d+)\)")
_MOMOK_EPOCH = re.compile(r"^Epoch: (\d+)\s*$")
_MOMOK_VAL = re.compile(r"val_MRR: ([\d.]+)")
_MOMOK_BEST = re.compile(r"best valid MRR ([\d.]+) at epoch (\d+)")
_MOMOK_TIME = re.compile(r"Total time elapsed: ([\d.]+)s")


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _label(path):
    """Short name of a log for "sources": its folder and file name."""
    parts = os.path.normpath(str(path)).replace(os.sep, "/").split("/")
    return "/".join(parts[-2:])


def _every(history, default):
    if len(history) >= 2:
        return history[1][0] - history[0][0]
    return default


def _fragment(history, best_mrr, best_epoch, every, entry, epochs):
    rec = {"every": every, "history": history, "best_epoch": best_epoch, "best_valid_mrr": best_mrr,
           "stopped_early": False, "epochs": epochs, "seconds": None, "tested": True, "args": {}, "reused": True,
           "test_ranks": entry["ranks"] if entry else None}
    return rec


def parse_native(text):
    """[[completed epoch, valid MRR]], best MRR, best completed epoch (from the last selector line, which carries the
    selector's own best: strict improvement, so no rounding ties)."""
    rows = _NATIVE_LINE.findall(text)
    if not rows:
        raise ValueError("no [ValidSelector] line in the log")
    history = [[int(e) + 1, float(m)] for e, m, _, _ in rows]
    return history, float(rows[-1][2]), int(rows[-1][3]) + 1


def from_native_log(log_path, entry=None, epochs=None):
    """Record fragment of a NativE run from its log (epoch printed 0-based, stored as completed epochs). entry: the
    REUSED entry (test_ranks, epochs); epochs: override, else entry epochs, else the last evaluated epoch."""
    history, best, best_epoch = parse_native(_read(log_path))
    n = epochs or (entry["epochs"] if entry else history[-1][0])
    return _fragment(history, best, best_epoch, _every(history, bt.SPECS["native"]["valid_every"]), entry, n)


def parse_momok(text):
    """[[epoch, valid MRR]] from the "Epoch: N" line followed by its val_MRR line; the last "best valid MRR X at
    epoch N" line (the run's own best, it also carries the best of a resumed state); seconds of the run."""
    history, pending, best = [], None, None
    for line in text.splitlines():
        m = _MOMOK_EPOCH.match(line.strip())
        if m:
            pending = int(m.group(1))
            continue
        v = _MOMOK_VAL.search(line)
        if v and pending is not None:
            history.append([pending, float(v.group(1))])
            pending = None
        b = _MOMOK_BEST.search(line)
        if b:
            best = (float(b.group(1)), int(b.group(2)))
    t = _MOMOK_TIME.findall(text)
    return history, best, float(t[-1]) if t else None


def from_momok_log(log_path, entry=None, head_log=None, epochs=None):
    """Record fragment of a MoMoK run from its log. head_log: the log of the part before a resume; its evaluations
    before the first one of log_path are prepended and the record says so ("sources")."""
    history, best, seconds = parse_momok(_read(log_path))
    if not history:
        raise ValueError(f"no evaluation in {log_path}")
    sources = None
    if head_log:
        head, _, _ = parse_momok(_read(head_log))
        first = history[0][0]
        history = [h for h in head if h[0] < first] + history
        sources = [_label(head_log), _label(log_path)]
        seconds = None   # the time of one part does not describe the whole run
    if best is None:
        best = min(((m, e) for e, m in history), key=lambda t: (-t[0], t[1]))
    best_mrr, best_epoch = best
    n = epochs or (entry["epochs"] if entry else history[-1][0])
    rec = _fragment(history, best_mrr, best_epoch, _every(history, bt.SPECS["momok"]["valid_every"]), entry, n)
    rec["seconds"] = seconds
    if sources:
        rec["sources"] = sources
    return rec


def check_complete(rec, every):
    """A log that stops before the epochs of the run, or has a hole, must not become a record."""
    h = rec["history"]
    if h[-1][0] != rec["epochs"]:
        raise ValueError(f"log ends at epoch {h[-1][0]}, the run has {rec['epochs']}")
    gaps = [(a[0], b[0]) for a, b in zip(h, h[1:]) if b[0] - a[0] != every]
    if h[0][0] != every or gaps:
        raise ValueError(f"history is not every {every} epochs from {every}: first {h[0][0]}, gaps {gaps[:3]}")


def make_record(baseline, dataset, scenario, log_path, entry=None, head_log=None):
    """(RunSpec, record) of a reused author run: the fragment of the log plus the runner keys. The record is complete
    except for ties_valid / ties_test of NativE (reuse-check)."""
    entry = entry or REUSED[(baseline, dataset, scenario)]
    if baseline == "native":
        rec = from_native_log(log_path, entry)
    else:
        rec = from_momok_log(log_path, entry, head_log)
    lr, a2 = bt.SPECS[baseline]["author"]
    spec = br.RunSpec(baseline, dataset, scenario, lr, a2, rec["epochs"], SEED, "author")
    check_complete(rec, bt.SPECS[baseline]["valid_every"])
    rec.update(baseline=baseline, dataset=dataset, scenario=scenario, kind="author", lr=lr, axis2=a2, seed=SEED,
               config_tag=br._tag(spec), command=f"reused: {entry['name']}", commit=COMMIT)
    if baseline == "native":
        rec["source_checkpoint"] = entry["checkpoint"]
    return spec, rec


def record_path(spec, root):
    """Where the record lies in a folder laid out as HF."""
    return os.path.join(root, *br.hf_dir(spec).split("/"), f"record_{br.stem(spec)}.json")


def write_record(rec, spec, root):
    path = record_path(spec, root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    return path


# ---- ties ------------------------------------------------------------------------------------------------------------

def count_ties(scores, true_id, true_set):
    """Candidates whose score equals the true answer's score exactly (the half rule of filtered_rank then differs from
    the strict rank), not counting the true answer and the other true answers in true_set."""
    import numpy as np
    s = np.asarray(scores).reshape(-1)
    v = s[true_id]
    equal = int((s == v).sum()) - 1
    others = [e for e in true_set if e != true_id]
    if others:
        equal -= int((s[np.asarray(others, dtype=np.int64)] == v).sum())
    return equal


def native_ties(native_dir, data_name, ckpt, dim=250, margin=4.0, batch=1):
    """(ties_valid, ties_test) of the old full NativE checkpoint: the model is built as in run_adv_wgan_gp.py, the
    checkpoint loaded, every valid / test query (head and tail) scored over all entities as the ValidSelector does (per query, batch 1).
    Needs torch, the NativE sources and its data under <native_dir>/benchmarks and /embeddings (Molab)."""
    import numpy as np
    import torch
    sys.path.insert(0, native_dir)
    cwd = os.getcwd()
    os.chdir(native_dir)   # the data paths of the script are relative to the NativE folder
    try:
        from mmkgc.config.ValidSelector import load_filters, read_triples
        from mmkgc.module.model import AdvRelRotatE
        in_path = f"./benchmarks/{data_name}/"
        tails, heads = load_filters(in_path)
        n_ent = int(open(os.path.join(in_path, "entity2id.txt")).readline())
        n_rel = int(open(os.path.join(in_path, "relation2id.txt")).readline())
        model = AdvRelRotatE(ent_tot=n_ent, rel_tot=n_rel, dim=dim, margin=margin, epsilon=2.0,
                             img_emb=torch.load(f"./embeddings/{data_name}-visual.pth", weights_only=False),
                             text_emb=torch.load(f"./embeddings/{data_name}-textual.pth", weights_only=False))
        model.load_checkpoint(ckpt)
        if torch.cuda.is_available():
            model.cuda()
        model.eval()
        dev = next(model.parameters()).device
        all_e = torch.arange(n_ent, dtype=torch.long, device=dev)
        out = []
        for split in ("valid2id.txt", "test2id.txt"):
            triples = read_triples(os.path.join(in_path, split))
            ties = 0
            with torch.no_grad():
                for i in range(0, len(triples), batch):
                    chunk = triples[i:i + batch]
                    B = len(chunk)
                    H, R, T = (torch.tensor([x[k] for x in chunk], dtype=torch.long, device=dev) for k in range(3))
                    sh = np.asarray(model.predict({"batch_h": all_e.repeat(B), "batch_t": T.repeat_interleave(n_ent),
                                                   "batch_r": R.repeat_interleave(n_ent),
                                                   "mode": "head_batch"})).reshape(B, n_ent)
                    st = np.asarray(model.predict({"batch_h": H.repeat_interleave(n_ent), "batch_t": all_e.repeat(B),
                                                   "batch_r": R.repeat_interleave(n_ent),
                                                   "mode": "tail_batch"})).reshape(B, n_ent)
                    for j, (h, r, t) in enumerate(chunk):
                        ties += count_ties(sh[j], h, heads.get((r, t), ()))
                        ties += count_ties(st[j], t, tails.get((h, r), ()))
            out.append(ties)
        return out[0], out[1]
    finally:
        os.chdir(cwd)


# ---- CLI -------------------------------------------------------------------------------------------------------------

def _find(logs, hf_path, out):
    """The local copy of an HF file: <logs>/<hf path>, else a read-only download into <out>/_logs."""
    if logs:
        p = os.path.join(logs, *hf_path.split("/"))
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} (the log {hf_path} is not under --logs)")
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=RESULTS_REPO, filename=hf_path, repo_type="dataset",
                           local_dir=os.path.join(out, "_logs"), token=os.environ.get("HF_TOKEN") or None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs", default=None)
    ap.add_argument("--vrd-merge", nargs=2, metavar=("RUN7_LOG", "RUN6_LOG"), default=None,
                    help="also write the Spatial-VRD-Trans record: run 7 (epochs 100-1300) merged with run 6 (1400-2000)")
    a = ap.parse_args(argv)
    for (b, ds, sc), entry in REUSED.items():
        log = _find(a.logs, entry["log"], a.out)
        head = _find(a.logs, entry["head_log"], a.out) if entry.get("head_log") else None
        spec, rec = make_record(b, ds, sc, log, entry, head)
        if b == "native":
            rec.update(ties_valid=None, ties_test=None, preview=True)
            path = write_record(rec, spec, os.path.join(a.out, "_preview"))
        else:
            path = write_record(rec, spec, a.out)
        print(f"{b}/{ds}/{sc}: best {rec['best_valid_mrr']} @ {rec['best_epoch']} of {rec['epochs']}  -> {path}")
    if a.vrd_merge:
        b, ds, sc, entry = VRD_TRANS
        spec, rec = make_record(b, ds, sc, a.vrd_merge[1], entry, a.vrd_merge[0])
        print(f"{b}/{ds}/{sc}: best {rec['best_valid_mrr']} @ {rec['best_epoch']} of {rec['epochs']}  -> "
              f"{write_record(rec, spec, a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
