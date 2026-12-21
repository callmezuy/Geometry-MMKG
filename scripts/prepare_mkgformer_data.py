"""
Write FB15k-237-IMG (our v0 files) for the MKGformer code (RESEARCH_PLAN.md P3.4), at the data level only.
The MKGformer checkout is the git submodule baselines/MKGformer; its code is not changed here.

Writes, under <mkg> (= baselines/MKGformer/MKG):
  dataset/FB15k-237-IMG-v0/train.tsv, dev.tsv, test.tsv   our v0 split (valid.txt -> dev.tsv), count line dropped
  dataset/FB15k-237-IMG-v0/entities.txt                   entity2id order
  dataset/FB15k-237-IMG-v0/entity2text.txt                v0 names, entity2id order
  dataset/FB15k-237-IMG-v0/entity2textlong.txt            v0 descriptions (KG-BERT), entity2id order
  dataset/FB15k-237-IMG-v0/relations.txt                  relation2id order
  dataset/FB15k-237-IMG-v0/relation2text.txt              the AUTHORS' relation text (their dataset/FB15k-237 file,
                                                          the input format of the paper), relation2id order
  dataset/FB15k-images/m.xxx/<image>                      every status-ok image of our image_index.tsv
  dataset/FB15k-237-IMG-v0/gm_prepare.json                sources, checks, counts

Why these choices:
  * Candidate set = our 14,541 entities (section 4.2: the same candidates for every model). The authors'
    entity2textlong.txt lists 14,951 entities; MKGformer ranks against every entity of that file, so the
    released files would add 410 entities that occur in no triple. MKGformer's ids follow entity2textlong.txt,
    so writing it in entity2id order makes its ids equal ours (scripts/patch_mkgformer.py relies on this).
  * The split is the standard KG-BERT split; the script checks that it is line-for-line the authors' copy.
  * Entity text: ours equals the authors' text for every entity (one description differs only by leading spaces).
  * Relation text: the authors' file differs from ours (KG-BERT relation strings); it is part of the model's input
    ("[MASK] [SEP] <relation text> [PAD] [SEP] [UNK] <tail text>"), so the authors' version is kept.
  * Images: placeholders are excluded (section 3.2, image_index.tsv status), so an entity whose images are all
    placeholders, or that has none, gets no folder; MKGformer then feeds zero tensors, its own rule for a
    missing image. Everything else is the original code: up to 7 images drawn at random per example
    (1 full, 3 aux, 3 rcnn).

Usage (from the repository root):
  python scripts/prepare_mkgformer_data.py --data data/FB15k-237-IMG --zip data/raw/fb15k237/fb15k_wn18_images.zip \
      --mkg baselines/MKGformer/MKG
"""
import argparse
import json
import os
import shutil
import zipfile
from collections import Counter

DATA_NAME = "FB15k-237-IMG-v0"   # must contain "FB15k" (MKGformer's Verbalizer picks its template by name)
AUTHOR_DIR = os.path.join("dataset", "FB15k-237")
IMG_DIR = os.path.join("dataset", "FB15k-images")   # fixed in MKGformer for --task_name fb15k-237
SPLITS = [("train", "train.tsv"), ("valid", "dev.tsv"), ("test", "test.tsv")]


def read_count_file(path):
    with open(path, encoding="utf-8") as f:
        n = int(f.readline())
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    if len(rows) != n:
        raise ValueError(f"{path}: header says {n} rows, read {len(rows)}")
    return rows


def read_text(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                k, v = line.rstrip("\n").split("\t", 1)
                out[k] = v
    return out


def entity_folder(ent):
    """MKGformer: entity[1:].replace('/', '.'), i.e. /m/0abc -> m.0abc."""
    return ent[1:].replace("/", ".")


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")


def prepare(data, zip_path, mkg):
    out = os.path.join(mkg, "dataset", DATA_NAME)
    os.makedirs(out, exist_ok=True)
    ents = [r[0] for r in sorted(read_count_file(os.path.join(data, "entity2id.txt")), key=lambda r: int(r[1]))]
    rels = [r[0] for r in sorted(read_count_file(os.path.join(data, "relation2id.txt")), key=lambda r: int(r[1]))]
    ent_set, rel_set = set(ents), set(rels)
    info = {"data": os.path.abspath(data), "zip": os.path.abspath(zip_path), "n_entities": len(ents),
            "n_relations": len(rels), "triples": {}}

    # split: ours, checked against the authors' copy
    for split, tsv in SPLITS:
        rows = read_count_file(os.path.join(data, f"{split}.txt"))
        bad = [r for r in rows if len(r) != 3 or r[0] not in ent_set or r[2] not in ent_set or r[1] not in rel_set]
        if bad:
            raise ValueError(f"{split}: {len(bad)} triples with unknown ids, e.g. {bad[:2]}")
        lines = ["\t".join(r) for r in rows]
        write_lines(os.path.join(out, tsv), lines)
        author = os.path.join(mkg, AUTHOR_DIR, tsv)
        if os.path.exists(author):
            with open(author, encoding="utf-8") as f:
                theirs = [l.rstrip("\n") for l in f if l.strip()]
            if theirs != lines:
                raise ValueError(f"{split}: our split differs from the authors' {AUTHOR_DIR}/{tsv}")
            info.setdefault("split_check", "line-for-line equal to the authors' dataset/FB15k-237 split")
        info["triples"][split] = len(lines)

    # entity text: ours, entity2id order
    for fn in ("entity2text.txt", "entity2textlong.txt"):
        text = read_text(os.path.join(data, fn))
        missing = [e for e in ents if e not in text]
        if missing:
            raise ValueError(f"{fn}: no text for {len(missing)} entities, e.g. {missing[:3]}")
        write_lines(os.path.join(out, fn), [f"{e}\t{text[e]}" for e in ents])
    write_lines(os.path.join(out, "entities.txt"), ents)

    # relation text: the authors' file, relation2id order
    rel_text = read_text(os.path.join(mkg, AUTHOR_DIR, "relation2text.txt"))
    missing = [r for r in rels if r not in rel_text]
    if missing:
        raise ValueError(f"authors' relation2text.txt lacks {len(missing)} relations, e.g. {missing[:3]}")
    write_lines(os.path.join(out, "relations.txt"), rels)
    write_lines(os.path.join(out, "relation2text.txt"), [f"{r}\t{rel_text[r]}" for r in rels])

    # images: status-ok members of image_index.tsv, one folder per entity
    members, status = {}, Counter()
    with open(os.path.join(data, "image_index.tsv"), encoding="utf-8") as f:
        for line in f:
            e, member, st = line.rstrip("\n").split("\t")
            status[st] += 1
            if st == "ok":
                members.setdefault(e, []).append(member)
    img_root = os.path.join(mkg, IMG_DIR)
    shutil.rmtree(img_root, ignore_errors=True)   # the submodule ships 4 empty sample folders
    os.makedirs(img_root)
    n_img = 0
    with zipfile.ZipFile(zip_path) as z:
        for e in ents:
            if e not in members:
                continue
            d = os.path.join(img_root, entity_folder(e))
            os.makedirs(d)
            names = [os.path.basename(m) for m in members[e]]
            if len(set(names)) != len(names):
                raise ValueError(f"{e}: two images with the same file name")
            for m, name in zip(members[e], names):
                with open(os.path.join(d, name), "wb") as f:
                    f.write(z.read(m))
                n_img += 1
    per_ent = [len(members[e]) for e in ents if e in members]
    info.update({
        "entity_text": "v0 entity2text.txt / entity2textlong.txt (KG-BERT)",
        "relation_text": "authors' dataset/FB15k-237/relation2text.txt",
        "image_index_status": dict(status),
        "n_images": n_img, "n_entities_with_image": len(per_ent), "n_entities_without_image": len(ents) - len(per_ent),
        "images_per_entity": {"min": min(per_ent), "max": max(per_ent), "mean": round(sum(per_ent) / len(per_ent), 2)},
        "missing_image_rule": "no folder -> MKGformer's zero tensors (original code)",
    })
    with open(os.path.join(out, "gm_prepare.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="our v0 FB15k-237-IMG folder")
    ap.add_argument("--zip", required=True, help="MKGformer image store fb15k_wn18_images.zip")
    ap.add_argument("--mkg", default=os.path.join("baselines", "MKGformer", "MKG"))
    a = ap.parse_args()
    print(json.dumps(prepare(a.data, a.zip, a.mkg), indent=1))


if __name__ == "__main__":
    main()
