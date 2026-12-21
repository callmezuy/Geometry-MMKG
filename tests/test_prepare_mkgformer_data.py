"""scripts/prepare_mkgformer_data.py on a toy dataset: ids, text sources, images without placeholders, split check."""
import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import prepare_mkgformer_data as prep  # noqa: E402

ENTS = ["/m/0b", "/m/0a", "/m/0c"]          # entity2id order differs from sorted order on purpose
RELS = ["/r/y", "/r/x"]
SPLIT = {"train": [("/m/0a", "/r/x", "/m/0b"), ("/m/0c", "/r/y", "/m/0a")],
         "valid": [("/m/0b", "/r/x", "/m/0c")], "test": [("/m/0a", "/r/y", "/m/0c")]}


def _count_file(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(rows)}\n")
        for r in rows:
            f.write("\t".join(r) + "\n")


def _toy(tmp_path, author_split=None):
    data, mkg = tmp_path / "data", tmp_path / "mkg"
    author = mkg / "dataset" / "FB15k-237"
    data.mkdir()
    author.mkdir(parents=True)
    _count_file(data / "entity2id.txt", [(e, str(i)) for i, e in enumerate(ENTS)])
    _count_file(data / "relation2id.txt", [(r, str(i)) for i, r in enumerate(RELS)])
    for s, rows in SPLIT.items():
        _count_file(data / f"{s}.txt", rows)
    for fn, fmt in (("entity2text.txt", "name {}"), ("entity2textlong.txt", "long {}")):
        (data / fn).write_text("".join(f"{e}\t{fmt.format(e)}\n" for e in reversed(ENTS)), encoding="utf-8")
    (data / "relation2text.txt").write_text("".join(f"{r}\tkgbert {r}\n" for r in RELS), encoding="utf-8")
    # authors' copy: same split, their relation text (with an extra relation), one extra entity in their text files
    for s, tsv in prep.SPLITS:
        rows = (author_split or SPLIT)[s]
        (author / tsv).write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    (author / "relation2text.txt").write_text("/r/x\tx text\n/r/y\ty text\n/r/z\tz text\n", encoding="utf-8")
    # images: /m/0b two ok, /m/0a only a placeholder, /m/0c one ok
    zpath = tmp_path / "img.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for m in ("FB15k-images/m.0b/bing_1.jpg", "FB15k-images/m.0b/google_2.jpg",
                  "FB15k-images/m.0a/bing_1.jpg", "FB15k-images/m.0c/bing_3.jpg"):
            z.writestr(m, m.encode())
    (data / "image_index.tsv").write_text(
        "/m/0b\tFB15k-images/m.0b/bing_1.jpg\tok\n/m/0b\tFB15k-images/m.0b/google_2.jpg\tok\n"
        "/m/0a\tFB15k-images/m.0a/bing_1.jpg\tplaceholder_hash\n/m/0c\tFB15k-images/m.0c/bing_3.jpg\tok\n",
        encoding="utf-8")
    # the submodule's sample folder must disappear
    (mkg / "dataset" / "FB15k-images" / "m.0zz").mkdir(parents=True)
    return data, zpath, mkg


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def test_ids_text_and_images(tmp_path):
    data, zpath, mkg = _toy(tmp_path)
    info = prep.prepare(str(data), str(zpath), str(mkg))
    out = mkg / "dataset" / prep.DATA_NAME
    assert "FB15k" in prep.DATA_NAME
    # MKGformer numbers entities by entity2textlong.txt order and relations by relations.txt: both must be ours
    assert [l.split("\t")[0] for l in _lines(out / "entity2textlong.txt")] == ENTS
    assert [l.split("\t")[0] for l in _lines(out / "entity2text.txt")] == ENTS
    assert _lines(out / "entities.txt") == ENTS
    assert _lines(out / "relations.txt") == RELS
    assert _lines(out / "entity2textlong.txt")[0] == "/m/0b\tlong /m/0b"
    assert _lines(out / "relation2text.txt") == ["/r/y\ty text", "/r/x\tx text"]   # authors' text, our order
    assert _lines(out / "dev.tsv") == ["/m/0b\t/r/x\t/m/0c"]                       # valid -> dev, no count line
    imgs = mkg / "dataset" / "FB15k-images"
    assert sorted(os.listdir(imgs)) == ["m.0b", "m.0c"]                            # placeholder-only entity: no folder
    assert sorted(os.listdir(imgs / "m.0b")) == ["bing_1.jpg", "google_2.jpg"]
    assert (imgs / "m.0c" / "bing_3.jpg").read_bytes() == b"FB15k-images/m.0c/bing_3.jpg"
    assert info["n_entities_without_image"] == 1 and info["n_images"] == 3
    assert json.loads((out / "gm_prepare.json").read_text(encoding="utf-8"))["split_check"].startswith("line-for-line")


def test_split_must_match_authors(tmp_path):
    other = dict(SPLIT, test=[("/m/0c", "/r/y", "/m/0a")])
    data, zpath, mkg = _toy(tmp_path, author_split=other)
    with pytest.raises(ValueError, match="test"):
        prep.prepare(str(data), str(zpath), str(mkg))


def test_entity_folder_rule():
    assert prep.entity_folder("/m/0_00") == "m.0_00"   # data_module.py: entity[1:].replace('/', '.')
