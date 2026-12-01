"""
Data access for GeometryMMKG on the v0 datasets (data/README.md).

Triples come from the OpenKE files `{split}2id.txt` (first line = count, then `head_id tail_id relation_id`),
the same files every baseline reads; they are returned as LongTensor [M, 3] in (h, r, t) order.
Entity features are the frozen tables `ent_{text,rgb,depth}_emb.pt` [n, 768] plus `ent_img_mask.pt` [n].
"""
import os
from collections import defaultdict

import torch


def read_count(path):
    with open(path, encoding="utf-8") as f:
        return int(f.readline().strip())


# Scene graphs whose entity names are '<image id>_<box index>' (E1, RESEARCH_PLAN P6.0).
IMAGE_ID_FROM_NAME = frozenset({"Spatial-VRD", "Spatial-VRD-Trans"})


def entity_image_ids(data_dir):
    """Image id of every entity, LongTensor [N] numbered 0.. in order of first appearance in entity2id.txt, or None
    when the dataset has no shared image (the MMKG datasets).

    Only the datasets of IMAGE_ID_FROM_NAME are recognised, by folder name: their names are '<image>_<box>' and the
    image is the part before the last '_' (5073960523_0 -> 5073960523). The rule is not guessed from the names,
    since KG entity names may contain '_' too. Spatial-VG is not supported yet (its names are box indices; the image
    comes from VG-SGG.h5 img_to_first_box / img_to_last_box) and returns None. Boxes without any triple keep their
    image id: they are candidates like every other entity."""
    dataset = os.path.basename(os.path.normpath(data_dir))
    if dataset not in IMAGE_ID_FROM_NAME:
        return None
    ids, index = [], {}
    with open(os.path.join(data_dir, "entity2id.txt"), encoding="utf-8") as f:
        n = int(f.readline().strip())
        for line in f:
            if not line.strip():
                continue
            name = line.split("\t")[0].strip()
            if "_" not in name:
                raise ValueError(f"{dataset}: entity name {name!r} is not '<image>_<box>'")
            ids.append(index.setdefault(name.rsplit("_", 1)[0], len(index)))
    if len(ids) != n:
        raise ValueError(f"{dataset}/entity2id.txt: header says {n} entities, read {len(ids)}")
    return torch.tensor(ids, dtype=torch.long)


def load_triples(data_dir, split):
    """(h, r, t) LongTensor [M, 3] from `{split}2id.txt`."""
    rows = []
    with open(os.path.join(data_dir, f"{split}2id.txt"), encoding="utf-8") as f:
        n = int(f.readline().strip())
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                h, t, r = map(int, parts)
                rows.append((h, r, t))
    if len(rows) != n:
        raise ValueError(f"{split}2id.txt: header says {n} rows, read {len(rows)}")
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 3)


def get_all_true_triplets(data_dir, splits=("train", "valid", "test")):
    """{(h, r): set(t)} over train + valid + test, the filter set of the evaluation (RESEARCH_PLAN.md 4.3)."""
    all_true = defaultdict(set)
    for split in splits:
        for h, r, t in load_triples(data_dir, split).tolist():
            all_true[(h, r)].add(t)
    return all_true


class TripleBatches:
    """Iterable of {"h_id", "r_id", "t_id"} batches over a [M, 3] triple tensor (fixed order), for evaluation."""

    def __init__(self, triples, batch_size):
        self.triples, self.batch_size = triples, batch_size

    def __len__(self):
        return (len(self.triples) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for i in range(0, len(self.triples), self.batch_size):
            b = self.triples[i:i + self.batch_size]
            yield {"h_id": b[:, 0], "r_id": b[:, 1], "t_id": b[:, 2]}


class EntityFeatures:
    """Frozen feature tables and image mask; `gather(ids)` returns them on the compute device.
    `store` is where the tables live (GPU when they fit, else CPU; RESEARCH_PLAN.md P1.6)."""

    def __init__(self, text, rgb, depth, mask, device, store=None, geo=None):
        store = store or device
        self.text, self.rgb, self.depth = text.to(store), rgb.to(store), depth.to(store)
        self.mask = mask.to(store)
        self.geo = None if geo is None else geo.to(store)  # optional depth statistics [N, k] (P2.9)
        self.device, self.store = device, store

    def __len__(self):
        return len(self.text)

    def gather(self, ids):
        ids = ids.to(self.store)
        return tuple(x[ids].to(self.device, non_blocking=True)
                     for x in (self.text, self.rgb, self.depth, self.mask))

    def gather_geo(self, ids):
        """Depth statistics of `ids` on the compute device, or None when the table has none."""
        if self.geo is None:
            return None
        return self.geo[ids.to(self.store)].to(self.device, non_blocking=True)


def load_entity_features(data_dir, device, keep_on_gpu=None, depth_path=None):
    """Load the v0 feature tables and check them (shape, dtype, finite, mask length).
    keep_on_gpu: None = automatic (tables on the GPU if they take < 50% of the free memory).
    depth_path: read the depth vectors from this file instead of ent_depth_emb.pt (E11: another depth model; the
    table must hold the same entities in the same order, checked by the shape)."""
    n = read_count(os.path.join(data_dir, "entity2id.txt"))
    load = lambda fn: torch.load(os.path.join(data_dir, fn), map_location="cpu", weights_only=True)  # noqa: E731
    tables = {k: load(f"ent_{k}_emb.pt") for k in ("text", "rgb")}
    tables["depth"] = (load("ent_depth_emb.pt") if depth_path is None
                       else torch.load(depth_path, map_location="cpu", weights_only=True))
    mask = load("ent_img_mask.pt")
    for k, x in tables.items():
        if x.dim() != 2 or x.shape[0] != n or x.dtype != torch.float32:
            raise ValueError(f"ent_{k}_emb.pt: expected float32 [{n}, d], got {x.dtype} {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError(f"ent_{k}_emb.pt has non-finite values")
    if mask.dtype != torch.bool or mask.shape != (n,):
        raise ValueError(f"ent_img_mask.pt: expected bool [{n}], got {mask.dtype} {tuple(mask.shape)}")
    store = device
    if device.type == "cuda":
        need = sum(x.numel() * 4 for x in tables.values())
        free, _ = torch.cuda.mem_get_info(device)
        if keep_on_gpu is False or (keep_on_gpu is None and need >= 0.5 * free):
            store = torch.device("cpu")
    return EntityFeatures(tables["text"], tables["rgb"], tables["depth"], mask, device, store)


def load_depth_stats(spec, n_entities, mask, train_triples):
    """Depth statistics for the depth_stats option (P2.9). spec = a data table (ent_depth_stats.pt of
    scripts/depth_stats.py, a plain tensor) or 'PATH[:KEY]' of a scripts/vrd_depth_stats.py output (KEY default grid9).
    Standardised with the mean / std of the TRAIN entities that have an image; entities without an image or without
    statistics get 0 (the model ignores them through the mask). Returns (float32 [N, k], info dict)."""
    path, key = (spec.rsplit(":", 1) if ":" in os.path.basename(spec) else (spec, "grid9"))
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if torch.is_tensor(blob):
        x, key, blob = blob.float(), None, {"model": "zipdepth"}
    else:
        x = blob[key].float()
    if x.dim() != 2 or x.shape[0] != n_entities:
        raise ValueError(f"{spec}: expected [{n_entities}, k], got {tuple(x.shape)}")
    ok = torch.isfinite(x).all(dim=1) & mask.cpu()
    tr = torch.zeros(n_entities, dtype=torch.bool)
    tr[train_triples[:, [0, 2]].reshape(-1)] = True
    ref = x[tr & ok]
    mu, sd = ref.mean(0), ref.std(0).clamp_min(1e-6)
    z = ((x - mu) / sd).masked_fill(~ok.unsqueeze(1), 0.0)
    info = {"path": path, "key": key, "model": blob.get("model"), "dim": int(x.shape[1]),
            "n_with_stats": int(ok.sum()), "n_train_ref": int(len(ref))}
    return z.contiguous(), info
