"""
E14 H1 / H2 relation probe on MMKG and the RGB -> depth R² (docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md
5.2, 5.3, 8.1, 11): scripts/e14_mmkg_probe.py and scripts/e14_summary.py.
Run from Code/:  python tests/test_e14_probe.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
import e14_mmkg_probe as probe  # noqa: E402
import e14_summary as summ  # noqa: E402


# ---------- probe pieces ----------

def test_holdout_by_head_keeps_each_head_on_one_side():
    rng = np.random.default_rng(1)
    heads = rng.integers(0, 50, size=400)
    ho = probe.holdout_by_head(heads, frac=0.1, seed=0)
    assert ho.dtype == bool and len(ho) == len(heads)
    assert not (set(heads[ho]) & set(heads[~ho]))
    assert 0 < ho.sum() < len(heads)
    assert np.array_equal(ho, probe.holdout_by_head(heads, frac=0.1, seed=0))


def test_side_moments_equal_moments_of_the_materialised_rows():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(30, 5)).astype(np.float32)
    idx = rng.integers(0, 30, size=200)
    mu, sd = probe.side_moments(F, idx)
    np.testing.assert_allclose(mu, F[idx].mean(0), atol=1e-5)
    np.testing.assert_allclose(sd, F[idx].std(0), atol=1e-5)


def test_pair_features_equal_standardised_concatenation():
    rng = np.random.default_rng(3)
    tables = {"text": rng.normal(size=(20, 4)).astype(np.float32),
              "rgb": rng.normal(size=(20, 3)).astype(np.float32)}
    h_tr, t_tr = rng.integers(0, 20, 100), rng.integers(0, 20, 100)
    pf = probe.PairFeatures(tables, "text+rgb", h_tr, t_tr, device=torch.device("cpu"))
    h, t = np.array([0, 5, 7]), np.array([3, 3, 19])
    got = pf.batch(torch.from_numpy(h), torch.from_numpy(t)).numpy()
    X_tr = np.concatenate([tables["text"][h_tr], tables["text"][t_tr], tables["rgb"][h_tr], tables["rgb"][t_tr]], 1)
    X = np.concatenate([tables["text"][h], tables["text"][t], tables["rgb"][h], tables["rgb"][t]], 1)
    want = (X - X_tr.mean(0)) / (X_tr.std(0) + 1e-6)
    np.testing.assert_allclose(got, want, atol=1e-4)
    assert pf.dim == 14


def test_const_feature_set_is_one_constant_column():
    pf = probe.PairFeatures({}, "const", np.array([0, 1]), np.array([1, 0]), device=torch.device("cpu"))
    x = pf.batch(torch.tensor([0, 1, 1]), torch.tensor([1, 0, 0]))
    assert x.shape == (3, 1) and float(x.abs().max()) == 0.0


def test_const_probe_predicts_the_most_frequent_train_relation_for_every_seed_and_head():
    rng = np.random.default_rng(9)
    n = 300
    rel = rng.choice(3, size=n, p=[0.2, 0.7, 0.1])
    Y = np.eye(3, dtype=np.float32)[rel]
    h, t = rng.integers(0, 40, n), rng.integers(0, 40, n)
    pf = probe.PairFeatures({}, "const", h, t, device=torch.device("cpu"))
    for hidden in (0, 16):
        for seed in (0, 1, 2):
            pred = probe.train_eval(pf, (h, t, Y), (h[:30], t[:30], Y[:30]), (h[:50], t[:50], None), seed, hidden,
                                    torch.device("cpu"), max_epochs=3)
            assert (pred == 1).all(), (hidden, seed, pred[:10])


def test_ridge_r2_is_one_for_an_exact_linear_map_and_near_zero_for_noise():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 10))
    A = rng.normal(size=(10, 6))
    r = probe.ridge_r2(X, X @ A, seed=0)
    assert r["r2"] > 0.999, r
    r0 = probe.ridge_r2(X, rng.normal(size=(600, 6)), seed=0)
    assert abs(r0["r2"]) < 0.05, r0


def test_mlp_r2_fits_a_nonlinear_map():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    Y = np.stack([np.tanh(X[:, 0] * X[:, 1]), X[:, 2] ** 2], 1)
    r = probe.mlp_r2(X, Y, seed=0, hidden=64, device=torch.device("cpu"), max_epochs=200)
    assert r["r2"] > 0.8, r


def test_linear_cka_is_one_for_rotated_and_scaled_copies():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(300, 8))
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert abs(probe.linear_cka(X, 3.0 * X @ Q) - 1.0) < 1e-9
    assert probe.linear_cka(X, rng.normal(size=(300, 8))) < 0.2


# ---------- reading rules (spec 8.1) ----------

def test_bootstrap_gain_ci_is_zero_for_identical_predictions():
    c = np.random.default_rng(7).random((3, 500)) > 0.5
    lo, hi = summ.bootstrap_gain(c, c, n_boot=200, seed=0)
    assert lo == 0.0 and hi == 0.0


def test_bootstrap_gain_ci_contains_the_gain():
    rng = np.random.default_rng(8)
    b = rng.random((3, 2000)) > 0.5
    a = b | (rng.random((3, 2000)) < 0.1)
    g = (a.astype(float) - b).mean()
    lo, hi = summ.bootstrap_gain(a, b, n_boot=500, seed=0)
    assert lo < g < hi and lo > 0


def test_gain_verdict_levels():
    assert summ.gain_verdict([0.006, 0.007, 0.005], (0.001, 0.011)) == "them"
    assert summ.gain_verdict([0.006, 0.010, -0.001], (0.001, 0.011)) == "chua_ro"     # one seed negative
    assert summ.gain_verdict([0.001, -0.002, 0.002], (-0.004, 0.005)) == "khong_them"
    assert summ.gain_verdict([0.001, -0.002, 0.002], (-0.02, 0.02)) == "chua_ro_thieu_do_chinh_xac"
    assert summ.gain_verdict([-0.008, -0.007, -0.009], (-0.012, -0.004)) == "chua_ro"   # negative, |gain| >= 0.005
    assert summ.gain_verdict([0.0049999999999, 0.005, 0.005], (0.0, 0.01)) == "them"   # 1e-9 tolerance


def _v(add_d, info_d="them", add_h=None, info_h=None, r2=0.7):
    return {"info_depth": info_d, "add_depth": add_d, "info_dstat": info_h, "add_dstat": add_h, "r2_rgb_depth": r2}


def test_classify_cells():
    assert summ.classify(_v("them"))["cell"] == "d"
    assert summ.classify(_v("khong_them", r2=0.7, add_h="khong_them", info_h="them"))["cell"] == "a"
    assert summ.classify(_v("khong_them", r2=0.3, add_h="khong_them", info_h="them"))["cell"] == "a_text"
    assert summ.classify(_v("khong_them", add_h="them", info_h="them"))["cell"] == "b"
    assert summ.classify(_v("khong_them", info_d="khong_them", add_h="khong_them", info_h="khong_them"))["cell"] == "c"
    assert summ.classify(_v("chua_ro", add_h="khong_them", info_h="them"))["cell"] == "chua_ro"


def test_classify_b_wins_over_a_and_keeps_the_a_flag():
    c = summ.classify(_v("khong_them", r2=0.8, add_h="them", info_h="them"))
    assert c["cell"] == "b" and c["also_a"] is True


def test_classify_without_dstat_waits_for_h2_unless_a_or_d():
    assert summ.classify(_v("them"))["cell"] == "d"
    assert summ.classify(_v("khong_them", r2=0.8))["cell"] == "a"
    assert summ.classify(_v("khong_them", info_d="khong_them"))["cell"] == "cho_h2"


# ---------- end to end on a tiny dataset without a test split ----------

def _write_names(path, names):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(names)}\n")
        for i, n in enumerate(names):
            f.write(f"{n}\t{i}\n")


def _write_triples(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(rows)}\n")
        for h, r, t in rows:
            f.write(f"{h} {t} {r}\n")


def _tiny_dataset(d, n_ent=60, n_rel=4, seed=0):
    rng = np.random.default_rng(seed)
    _write_names(os.path.join(d, "entity2id.txt"), [f"e{i}" for i in range(n_ent)])
    _write_names(os.path.join(d, "relation2id.txt"), [f"r{i}" for i in range(n_rel)])
    typ = rng.integers(0, n_rel, n_ent)            # relation = type of the tail, visible in rgb and depth
    rows = [(int(h), int(typ[t]), int(t)) for h, t in rng.integers(0, n_ent, size=(500, 2)) if h != t]
    _write_triples(os.path.join(d, "train2id.txt"), rows[:400])
    _write_triples(os.path.join(d, "valid2id.txt"), rows[400:])
    onehot = np.eye(n_rel, dtype=np.float32)[typ]
    rgb = np.concatenate([onehot, rng.normal(size=(n_ent, 4)).astype(np.float32)], 1)
    torch.save(torch.from_numpy(rng.normal(size=(n_ent, 6)).astype(np.float32)), os.path.join(d, "ent_text_emb.pt"))
    torch.save(torch.from_numpy(rgb), os.path.join(d, "ent_rgb_emb.pt"))
    torch.save(torch.from_numpy(rgb @ rng.normal(size=(8, 5)).astype(np.float32)), os.path.join(d, "ent_depth_emb.pt"))
    mask = np.ones(n_ent, dtype=bool)
    mask[:3] = False
    torch.save(torch.from_numpy(mask), os.path.join(d, "ent_img_mask.pt"))


def test_end_to_end_never_reads_test_and_writes_probe_and_r2():
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "Tiny")
        os.makedirs(data)
        _tiny_dataset(data)
        out = os.path.join(tmp, "e14_tiny")
        r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "e14_mmkg_probe.py"), "--data", data,
                            "--out", out, "--hidden", "16", "--max-epochs", "5", "--mlp-r2-hidden", "16",
                            "--feature-sets", "const", "text", "depth", "text+rgb", "text+rgb+depth",
                            "--r2", "rgb:depth", "rgb:text"],
                           cwd=tmp, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr[-3000:]
        res = json.load(open(out + "_mlp.json", encoding="utf-8"))
        assert set(res["feature_sets"]) == {"const", "text", "depth", "text+rgb", "text+rgb+depth"}
        assert len(res["feature_sets"]["text"]["per_seed"]) == 3
        assert res["n_valid"] > 0 and res["n_train"] > 0 and res["n_holdout"] > 0
        assert {"rgb:depth", "rgb:text"} <= set(res["r2"])
        assert {"ridge", "mlp", "cka"} <= set(res["r2"]["rgb:depth"])
        with np.load(out + "_mlp_correct.npz") as corr:
            assert corr["text+rgb"].shape == (3, res["n_valid"])
        s = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "e14_summary.py"), "probe",
                            out + "_mlp.json", "--out", os.path.join(tmp, "e14_summary"), "--n-boot", "200"],
                           cwd=tmp, capture_output=True, text=True, encoding="utf-8")
        assert s.returncode == 0, s.stderr[-3000:]
        got = json.load(open(os.path.join(tmp, "e14_summary.json"), encoding="utf-8"))
        assert got["classification"]["cell"] in {"a", "a_text", "c", "d", "chua_ro", "cho_h2"}
        assert os.path.exists(os.path.join(tmp, "e14_summary.md"))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E14 probe tests passed")
