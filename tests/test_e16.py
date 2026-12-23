"""
E16: C2 with the non-linear pair scorer on the knowledge graphs (docs/superpowers/specs/2026-12-23-e16-c2-pair-scorer-design.md).
* scripts/e16_tables.py: the random control table rand17.pt, the PCA-17 of the depth vector dpca17.pt (fit on the train
  entities with an image), the E14 ent_img_dstat.pt copied after its sha256 check, and e16_tables.json.
* scripts/e3_cells.py: E16_CELLS (dstat_mlp, dpca_mlp, rand_mlp on FB15k-237-IMG and MKG-Y, variant depth_stats_mlp),
  tables, tune folders, the reduced grid.
* scripts/e3_summary.py: pairs P1 / P2 and the indicator pairs, read_e16 (rules of spec section 6).
* notebooks/geometry.py: the E16 tune cell and the E3 branch use the same names.
Run from Code/:  python tests/test_e16.py
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, CODE)
import e16_tables as et  # noqa: E402
import e3_cells as e3  # noqa: E402
import e3_summary as es  # noqa: E402
import tune_summary as ts  # noqa: E402

E16_SETS = ("FB15k-237-IMG", "MKG-Y")
E16_NAMES = ("dstat_mlp", "dpca_mlp", "rand_mlp")


# ---------------------------------------------------------------- tables

def test_random_table_repeats_with_the_seed():
    a, b = et.random_table(50, 17, seed=0), et.random_table(50, 17, seed=0)
    assert a.dtype == torch.float32 and tuple(a.shape) == (50, 17)
    assert torch.equal(a, b)
    assert not torch.equal(a, et.random_table(50, 17, seed=1))
    big = et.random_table(20000, 17, seed=0)
    assert abs(float(big.mean())) < 0.02 and abs(float(big.std()) - 1.0) < 0.02


def test_fit_rows_are_train_entities_with_an_image():
    mask = torch.tensor([True, True, False, True, True])
    train = torch.tensor([[0, 0, 1], [2, 1, 1]])          # (h, r, t): entities 0, 1, 2 appear in train
    assert et.fit_rows(mask, train, 5).tolist() == [True, True, False, False, False]


def _emb(n=200, d=12, seed=3):
    g = np.random.default_rng(seed)
    # correlated columns, so the components are distinct
    return torch.from_numpy((g.normal(size=(n, d)) @ g.normal(size=(d, d))).astype(np.float32))


def test_pca_matches_the_covariance_eigenvectors():
    emb = _emb()
    fit = torch.zeros(len(emb), dtype=torch.bool)
    fit[:150] = True
    k = 5
    table, ratio = et.pca_table(emb, fit, k)
    assert table.dtype == torch.float32 and tuple(table.shape) == (len(emb), k)
    x = emb[fit].double().numpy()
    mu = x.mean(0)
    w, v = np.linalg.eigh(np.cov(x - mu, rowvar=False))
    order = np.argsort(w)[::-1][:k]
    ref = (emb.double().numpy() - mu) @ v[:, order]
    got = table.double().numpy()
    for j in range(k):   # same component up to sign
        s = np.sign(got[:, j] @ ref[:, j])
        assert np.allclose(got[:, j], s * ref[:, j], atol=1e-3), j
    assert np.allclose(ratio, w[order] / w.sum(), atol=1e-6)
    assert np.allclose(got[:150].mean(0), 0.0, atol=1e-4)


def test_pca_ignores_rows_outside_the_fit_and_has_a_fixed_sign():
    emb = _emb()
    fit = torch.zeros(len(emb), dtype=torch.bool)
    fit[:150] = True
    a, _ = et.pca_table(emb, fit, 5)
    other = emb.clone()
    other[150:] = 1000.0
    b, _ = et.pca_table(other, fit, 5)
    assert torch.allclose(a[:150], b[:150], atol=1e-5)
    # the sign convention: on each component the loading of largest magnitude is positive, so a run on another
    # machine (another SVD sign) gives the same table
    c, _ = et.pca_table(emb[:, torch.randperm(emb.shape[1], generator=torch.Generator().manual_seed(0))], fit, 5)
    assert torch.allclose(a, c, atol=1e-4)


def _write_split(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(rows)}\n")
        for h, r, t in rows:
            f.write(f"{h}\t{t}\t{r}\n")


def _tiny_dataset(root, n=60, d=24):
    data = os.path.join(root, "data")
    os.makedirs(data)
    g = np.random.default_rng(0)
    mask = torch.from_numpy(g.random(n) > 0.2)
    torch.save(mask, os.path.join(data, "ent_img_mask.pt"))
    torch.save(_emb(n, d), os.path.join(data, "ent_depth_emb.pt"))
    _write_split(os.path.join(data, "train2id.txt"), [(i, i % 3, (i + 1) % 40) for i in range(40)])
    _write_split(os.path.join(data, "valid2id.txt"), [(45, 0, 50)])
    e14 = os.path.join(root, "e14")
    os.makedirs(e14)
    dstat = torch.from_numpy(g.random((n, 17)).astype(np.float32))
    torch.save(dstat, os.path.join(e14, "ent_img_dstat.pt"))
    with open(os.path.join(e14, "ent_img_dstat.pt"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(e14, "ent_img_dstat.json"), "w", encoding="utf-8") as f:
        json.dump({"table": "ent_img_dstat.pt", "sha256": sha}, f)
    return data, e14, mask


def test_build_writes_the_three_tables_and_the_record():
    from core.data_engineering.fast_dataset import load_depth_stats, load_triples
    with tempfile.TemporaryDirectory() as root:
        data, e14, mask = _tiny_dataset(root)
        out = os.path.join(root, "out")
        info = et.build(data, e14, out, k=17)
        assert sorted(info["tables"]) == sorted(e3.E16_TABLE.values())
        for name in e3.E16_TABLE.values():
            path = os.path.join(out, name)
            with open(path, "rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == info["tables"][name]["sha256"], name
            t = torch.load(path, weights_only=True)
            assert torch.is_tensor(t) and t.dtype == torch.float32 and tuple(t.shape) == (60, 17), name
            # train.py reads it as a plain --depth-stats table
            z, meta = load_depth_stats(path, 60, mask, load_triples(data, "train"))
            assert meta["dim"] == 17 and torch.isfinite(z).all()
        with open(os.path.join(e14, "ent_img_dstat.pt"), "rb") as a, open(os.path.join(out, "ent_img_dstat.pt"),
                                                                           "rb") as b:
            assert a.read() == b.read()
        with open(os.path.join(out, et.RECORD), encoding="utf-8") as f:
            rec = json.load(f)
        assert rec["tables"] == info["tables"]
        assert rec["tables"]["rand17.pt"]["seed"] == 0
        pca = rec["tables"]["dpca17.pt"]
        assert pca["n_fit"] == int(et.fit_rows(mask, load_triples(data, "train"), 60).sum())
        assert len(pca["variance_ratio"]) == 17 and 0 < pca["variance_kept"] <= 1.0
        # same inputs -> same bytes (the notebook checks the sha256 on Molab)
        again = et.build(data, e14, os.path.join(root, "out2"), k=17)
        assert {k: v["sha256"] for k, v in again["tables"].items()} == {k: v["sha256"] for k, v in
                                                                          info["tables"].items()}


def test_build_refuses_an_e14_table_that_changed():
    with tempfile.TemporaryDirectory() as root:
        data, e14, _ = _tiny_dataset(root)
        torch.save(torch.zeros(60, 17), os.path.join(e14, "ent_img_dstat.pt"))
        try:
            et.build(data, e14, os.path.join(root, "out"), k=17)
        except ValueError as e:
            assert "sha256" in str(e)
        else:
            raise AssertionError("a changed E14 table must be refused")


# ---------------------------------------------------------------- cells

def test_e16_cells():
    assert e3.E16_CELLS == {ds: E16_NAMES for ds in E16_SETS}
    assert e3.E16_TABLE == {"dstat_mlp": "ent_img_dstat.pt", "dpca_mlp": "dpca17.pt", "rand_mlp": "rand17.pt"}
    assert e3.E16_GRID == {"lr": [3e-4, 1e-3], "dropout": [0.0, 0.1]}
    for c in E16_NAMES:
        assert e3.cell_variant(c) == "depth_stats_mlp" and e3.is_e16(c)
        assert not e3.is_e15(c) and not e3.is_e14(c)
        for ds in E16_SETS:
            assert e3.source_dir(ds, c) == f"geometry-e16/{ds}/{c}"
            assert e3.e16_table_path(ds, c) == f"geometry-e16/{ds}/{e3.E16_TABLE[c]}"
            assert e3.CELLS[ds][-3:] == E16_NAMES
    assert not e3.is_e16("depth_stats_mlp")
    assert "FB15K-237-ind" not in e3.E16_CELLS          # spec 9.3


def test_reduced_grid_keeps_the_edge_rule():
    tested = [(lr, do) for lr in e3.E16_GRID["lr"] for do in e3.E16_GRID["dropout"]]
    assert ts.edge_points(tested, (1e-3, 0.0)) == [{"lr": 3e-3, "dropout": 0.0, "axis": "lr", "edge": "high"}]
    pts = ts.edge_points(tested, (3e-4, 0.1))
    assert {(p["lr"], p["dropout"]) for p in pts} == {(1e-4, 0.1), (3e-4, 0.3)}


def test_resolve_an_e16_cell():
    with tempfile.TemporaryDirectory() as root:
        src = os.path.join(root, "geometry-e16", "MKG-Y", "rand_mlp", "depth_stats_mlp")
        tag = "inorm-ddrop0.3-tproj-dstat_rand17"
        for lr, do, mrr in ((3e-4, 0.0, 0.30), (3e-4, 0.1, 0.31), (1e-3, 0.0, 0.33), (1e-3, 0.1, 0.32),
                            (3e-3, 0.0, 0.325)):
            cfg = f"lr{lr:g}-do{do:g}"
            os.makedirs(os.path.join(src, cfg))
            m = {"tune": True, "variant": "depth_stats_mlp", "config": {"lr": lr, "dropout": do}, "seed": 42,
                 "options_tag": tag, "epoch_budget": {"epochs": 1000}, "best_epoch": 500, "code_commit": "abc",
                 "best_valid": {"mrr": mrr, "hits@1": 0.1, "hits@10": 0.5, "mr": 10.0}}
            with open(os.path.join(src, cfg, f"metrics_geometry_MKG-Y_depth_stats_mlp_{tag}_{cfg}_seed42.json"), "w",
                      encoding="utf-8") as f:
                json.dump(m, f)
        r = e3.resolve(root, "MKG-Y", "rand_mlp")
        assert (r["variant"], r["lr"], r["dropout"], r["source_dir"]) == ("depth_stats_mlp", 1e-3, 0.0,
                                                                           "geometry-e16/MKG-Y/rand_mlp")


# ---------------------------------------------------------------- summary

def test_e16_pairs():
    mmkg = [(a, b) for a, b, _ in es.PAIRS["mmkg"]]
    assert es.E16_P1 == ("dstat_mlp", "rand_mlp") and es.E16_P2 == ("dpca_mlp", "rand_mlp")
    for p in (es.E16_P1, es.E16_P2, ("rand_mlp", "no_depth"), ("dstat_mlp", "no_depth"), ("dpca_mlp", "fixed")):
        assert p in mmkg, p
    assert es.PAIRS["mmkg"][0] == ("fixed", "no_depth", "C2")


def test_read_e16_rules():
    def v(fb1, fb2, mk1, mk2):
        return {"FB15k-237-IMG": {es.E16_P1: fb1, es.E16_P2: fb2}, "MKG-Y": {es.E16_P1: mk1, es.E16_P2: mk2}}
    assert es.read_e16(v("equal", "equal", "equal", "equal"))[0] == "C2 holds with the pair scorer"
    assert es.read_e16(v("yes (negative)", "equal", "equal", "yes (negative)"))[0] == "C2 holds with the pair scorer"
    assert es.read_e16(v("yes", "equal", "yes", "equal"))[0] == "C2 rewrite"
    assert es.read_e16(v("equal", "yes", "unclear", "yes"))[0] == "C2 rewrite"
    # one pair "yes" on exactly one set, the two pairs each on one set, or "unclear": not consistent (rule 3)
    for case in (v("yes", "equal", "equal", "equal"), v("yes", "equal", "equal", "yes"),
                 v("unclear", "equal", "equal", "equal")):
        assert es.read_e16(case)[0] == "inconsistent", case
    assert es.read_e16({"FB15k-237-IMG": {es.E16_P1: "equal", es.E16_P2: "equal"}})[0] == "incomplete"
    assert es.read_e16({"FB15k-237-IMG": {es.E16_P1: "equal"}, "MKG-Y": {es.E16_P1: "equal",
                                                                      es.E16_P2: "equal"}})[0] == "incomplete"


def test_claims_carry_the_e16_line():
    st = lambda verdict: {"verdict": verdict, "mean": 0.0}  # noqa: E731
    data = {ds: {"pairs": {"dstat_mlp - rand_mlp": st("equal"), "dpca_mlp - rand_mlp": st("equal")}}
            for ds in E16_SETS}
    lines = es._claims(data, list(E16_SETS), es.KINDS)
    assert any("C2 holds with the pair scorer" in x for x in lines), lines
    assert not any("E16" in x for x in es._claims({ds: {"pairs": {}} for ds in E16_SETS}, list(E16_SETS), es.KINDS))


# ---------------------------------------------------------------- notebook

def test_notebook_wires_e16():
    with open(os.path.join(CODE, "notebooks", "geometry.py"), encoding="utf-8") as f:
        nb = f.read()
    assert "▶ Chạy tune E16" in nb
    assert "grid=_e3c.E16_GRID" in nb
    assert "fetch_e16_table" in nb and "e3c.is_e16(_cell)" in nb
    assert 'f"geometry-e16/{DATASET}/*/*/*/metrics_*.json"' in nb
    for ds in E16_SETS:
        for name in e3.E16_TABLE.values():
            assert f'"geometry-e16/{ds}/{name}"' in nb, (ds, name)


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok ", _name)
    print("all E16 tests passed")
