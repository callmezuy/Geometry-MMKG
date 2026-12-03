"""
NativE data preparation on Molab: the data cell of notebooks/native.py as a function. Downloads one dataset (HF tag v0),
checks the feature tables, builds benchmarks/<dataset>/ and one NativE dataset name <dataset>__<scenario> per scenario
(symlinks to the benchmark and to the visual / textual tables). The notebook itself is not changed.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_REVISION = "v0"
REPOS = {"FB15k-237-IMG": "callmezuy/fb15k237-img", "MKG-Y": "callmezuy/mkg-y",
         "Spatial-VRD-Trans": "callmezuy/spatial-vrd-trans"}
SCENARIOS = {"control": "ent_rgb_emb.pt", "dmean": "ent_rgb_depth_mean_emb.pt"}
DSTAT_DATASETS = ("Spatial-VRD-Trans",)   # dstat table is built from ent_depth_stats.pt
OPENKE = ["entity2id.txt", "relation2id.txt", "train2id.txt", "valid2id.txt", "test2id.txt"]


def _link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def prepare(dataset, data_dir, native_dir, repo_root):
    """Returns {scenario: NativE dataset name}. dstat is included only for Spatial-VRD-Trans, and only when its table
    passes every check of scripts/native_dstat.py (otherwise it is left out and the reason is printed)."""
    import torch
    from huggingface_hub import snapshot_download
    has_dstat = dataset in DSTAT_DATASETS
    snapshot_download(repo_id=REPOS[dataset], repo_type="dataset", revision=DATA_REVISION, local_dir=data_dir,
                      allow_patterns=OPENKE + list(SCENARIOS.values()) + [
                          "ent_text_emb.pt", "ent_img_mask.pt", "ent_fill.pt", "relation_category.tsv",
                          "feature_stats.json"] + (["ent_depth_stats.pt"] if has_dstat else []))
    with open(os.path.join(data_dir, "entity2id.txt"), encoding="utf-8") as f:
        n_ent = int(f.readline())

    def load(fn):
        return torch.load(os.path.join(data_dir, fn), map_location="cpu", weights_only=True)

    mask, fill = load("ent_img_mask.pt"), load("ent_fill.pt")
    miss = ~mask
    const = {"control": fill["rgb"], "dmean": (fill["rgb"] + fill["depth"]) / 2}
    for tag, fn in list(SCENARIOS.items()) + [("text", "ent_text_emb.pt")]:
        x = load(fn)
        assert x.dim() == 2 and x.shape[0] == n_ent and x.dtype == torch.float32, (fn, tuple(x.shape))
        assert torch.isfinite(x).all(), f"{fn}: non-finite values"
        if tag in const and miss.any():
            assert torch.allclose(x[miss], const[tag].expand(int(miss.sum()), -1), atol=1e-5), \
                f"{fn}: missing-image rows are not the constant fill"
        del x

    bench = os.path.join(native_dir, "benchmarks", dataset)
    os.makedirs(bench, exist_ok=True)
    os.makedirs(os.path.join(native_dir, "embeddings"), exist_ok=True)
    for fn in OPENKE:
        shutil.copyfile(os.path.join(data_dir, fn), os.path.join(bench, fn))

    scenarios = dict(SCENARIOS)
    if has_dstat:
        sys.path.insert(0, os.path.join(repo_root, "scripts"))
        import native_dstat as nd
        try:
            table, info = nd.build_dstat_table(data_dir)
            record = nd.check_dstat_table(table, info, data_dir, nd.EXPECTED[dataset])
            torch.save(table, os.path.join(data_dir, nd.DSTAT_FILE))
            with open(os.path.join(data_dir, nd.RECORD_FILE), "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
            scenarios["dstat"] = nd.DSTAT_FILE
        except Exception as e:   # control and dmean still run
            print(f"dstat disabled: table check failed: {e}", file=sys.stderr)

    names = {}
    for tag, fn in scenarios.items():
        run = f"{dataset}__{tag}"
        _link(bench, os.path.join(native_dir, "benchmarks", run))
        _link(os.path.join(data_dir, fn), os.path.join(native_dir, "embeddings", f"{run}-visual.pth"))
        _link(os.path.join(data_dir, "ent_text_emb.pt"), os.path.join(native_dir, "embeddings", f"{run}-textual.pth"))
        names[tag] = run
    return names
