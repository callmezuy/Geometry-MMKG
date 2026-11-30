"""
E10 summary (scripts/e10_summary.py): the co-location test of the depth gain on the scene graphs
(docs/superpowers/specs/2026-11-29-e10-co-location-design.md, sections 5, 6 and 10).
Run from Code/:  python tests/test_e10_summary.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_summary as es  # noqa: E402
import e10_summary as e10  # noqa: E402


# ---------------------------------------------------------------- 1. gap
def test_gap():
    s = np.array([[0.1] * 9, [0.4] * 9, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]])
    h, t = np.array([0, 0, 2]), np.array([1, 2, 1])
    assert np.allclose(e10.gap(s, h, t), [0.3, np.mean(np.abs(s[0] - s[2])), np.mean(np.abs(s[2] - s[1]))])
    assert np.allclose(e10.gap_of_means(s, h, t), [0.3, 0.4, 0.1])
    mask = np.array([True, True, False])
    keep, dropped = e10.with_image(mask, h, t)
    assert keep.tolist() == [True, False, False] and dropped == 2


# ---------------------------------------------------------------- 2. random partners
def test_random_partners():
    img = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    mask = np.ones(10, bool)
    mask[3] = False                                       # entity 3 has no image: never a partner
    h = np.array([0, 1, 4, 7, 9, 0])
    t = np.array([1, 2, 5, 8, 9, 2])
    same = e10.random_partners(h, t, img, mask, same_image=True, seed=0)
    for hh, tt, p in zip(h, t, same):
        if p < 0:
            continue
        assert img[p] == img[hh] and p != hh and p != tt and mask[p]
    assert same[3] == -1 and same[4] == -1                # images 2 and 3: no third box with an image
    other = e10.random_partners(h, t, img, mask, same_image=False, seed=0)
    assert all(img[p] != img[hh] and mask[p] for hh, p in zip(h, other))
    assert np.array_equal(same, e10.random_partners(h, t, img, mask, same_image=True, seed=0))
    assert np.array_equal(other, e10.random_partners(h, t, img, mask, same_image=False, seed=0))


# ---------------------------------------------------------------- 3. within-relation rank
def test_within_rank():
    gap = np.array([0.3, 0.1, 0.1, 0.5, 2.0, 1.0, 3.0])
    rel = np.array([0, 0, 0, 0, 1, 1, 1])
    q = e10.within_rank(gap, rel)
    assert np.allclose(q[:4], [2 / 3, 1 / 6, 1 / 6, 1.0])          # ties: average rank
    assert np.allclose(q[4:], [0.5, 0.0, 1.0])
    keep = e10.big_relations(rel, min_n=4)
    assert keep.tolist() == [True] * 4 + [False] * 3


# ---------------------------------------------------------------- 4. slope and its bootstrap
def _rel_data(n_rel=6, per=300, seed=0):
    rng = np.random.default_rng(seed)
    rel = np.repeat(np.arange(n_rel), per)
    q = np.concatenate([rng.permutation(per) / (per - 1) for _ in range(n_rel)])
    return rng, rel, q


def test_slope():
    rng, rel, q = _rel_data()
    d = -0.05 * q + 0.01 * rng.standard_normal(len(q))
    b, lo, hi = e10.slope_bootstrap(d, q, rel, n_boot=300)
    assert abs(b - e10.slope(d, q, rel)) < 1e-12 and b < 0 and hi < 0
    flat = 0.01 * rng.standard_normal(len(q))
    b, lo, hi = e10.slope_bootstrap(flat, q, rel, n_boot=300)
    assert lo < 0 < hi
    by_rel = 0.2 * rel + 0.0001 * rng.standard_normal(len(q))      # depends on the relation only
    assert abs(e10.slope(by_rel, q, rel)) < 1e-3
    a = e10.slope_bootstrap(d, q, rel, n_boot=120, chunk=120)
    c = e10.slope_bootstrap(d, q, rel, n_boot=120, chunk=17)
    assert np.allclose(a, c, rtol=0, atol=1e-15), (a, c)
    assert e10.slope_bootstrap(d, q, rel, n_boot=50) == e10.slope_bootstrap(d, q, rel, n_boot=50)


# ---------------------------------------------------------------- 5. readings
def test_verdict_and_readings():
    neg = [(-0.03, -0.01)] * 3
    assert e10.m2_verdict([-0.02, -0.01, -0.03], neg) == "yes"
    assert e10.m2_verdict([0.02, 0.01, 0.03], [(0.01, 0.03)] * 3) == "reverse"
    assert e10.m2_verdict([-0.02, -0.01, -0.03], [(-0.03, -0.01), (-0.02, 0.001), (-0.04, -0.01)]) == "unclear"
    assert e10.m2_verdict([-0.02, 0.01, -0.03], neg) == "unclear"
    assert e10.m2_verdict([-0.02], [(-0.03, -0.01)]) == "yes"                  # one seed (VG)
    vrd, vg = es.VRD_SETS, "Spatial-VG"
    assert e10.read_m2({vrd[0]: "yes", vrd[1]: "yes", vg: "yes"})[0] == "co-location (all three)"
    assert e10.read_m2({vrd[0]: "yes", vrd[1]: "yes", vg: "unclear"})[0] == "co-location (VRD sets)"
    assert e10.read_m2({vrd[0]: "yes", vrd[1]: "yes"})[0] == "co-location (VRD sets)"
    assert e10.read_m2({vrd[0]: "yes", vrd[1]: "unclear", vg: "yes"})[0] == "inconsistent"
    assert e10.read_m2({vrd[0]: "unclear", vrd[1]: "unclear", vg: "yes"})[0] == "not supported"
    assert e10.read_m2({vrd[0]: "reverse", vrd[1]: "yes", vg: "yes"})[0] == "reverse"
    assert e10.read_m2({vrd[0]: "yes"})[0] == "incomplete"


# ---------------------------------------------------------------- 6. M3 reads the E6 output
def test_relation_deltas_from_e6():
    e6 = {"Spatial-VRD": {"relations": {
        "on": {"n": 500, "pairs": {"depth_stats_only - no_depth": {"mean": 0.01}}},
        "for": {"n": 5, "pairs": {"depth_stats_only - no_depth": {"mean": 0.2}}}}}}
    assert e10.relation_deltas(e6, "Spatial-VRD", "depth_stats_only - no_depth") == {"on": 0.01}
    assert e10.relation_deltas(e6, "Spatial-VRD", "box_grid9 - box") == {}
    rho, lo, hi = e10.spearman_bootstrap([0.1, 0.2, 0.3, 0.4, 0.5], [5, 4, 3, 2, 1], n_boot=200)
    assert abs(rho + 1) < 1e-12 and lo <= hi


# ---------------------------------------------------------------- end to end on a tiny scene graph
DS = "Spatial-VRD"
N_IMG, BOX = 300, 8                                       # 300 images x 8 boxes


def _write_data(root):
    import torch
    d = os.path.join(root, "data", DS)
    os.makedirs(d)
    n = N_IMG * BOX
    with open(os.path.join(d, "entity2id.txt"), "w") as f:
        f.write(f"{n}\n" + "".join(f"{i // BOX}_{i % BOX}\t{i}\n" for i in range(n)))
    rng = np.random.default_rng(0)
    s = rng.random((n, 9)).astype(np.float32)
    torch.save(torch.from_numpy(s), os.path.join(d, "ent_depth_stats.pt"))
    mask = torch.ones(n, dtype=torch.bool)
    mask[5] = False
    torch.save(mask, os.path.join(d, "ent_img_mask.pt"))
    with open(os.path.join(d, "relation_category.tsv"), "w") as f:
        f.write("relation\tid\tcategory\tcount\non\t0\tGEOMETRIC\t1\nhas\t1\tPOSSESSIVE\t1\n")
    train = [(i * BOX, i * BOX + 1, i % 2) for i in range(N_IMG)]
    with open(os.path.join(d, "train2id.txt"), "w") as f:
        f.write(f"{len(train)}\n" + "".join(f"{h} {t} {r}\n" for h, t, r in train))
    return os.path.join(root, "data"), s


def _test_keys():
    rows = []
    for i in range(N_IMG):
        for j, (a, b) in enumerate(((2, 3), (4, 5), (6, 7))):
            rows.append((i * BOX + a, j % 2, i * BOX + b))
    return np.array(rows)


def _write_cell(root, cell, seeds, s, gain=0.0):
    d = os.path.join(root, "e3", DS, cell)
    os.makedirs(d, exist_ok=True)
    json.dump({"dataset": DS, "cell": cell, "variant": cell, "options_tag": "tag", "lower_bound": False},
              open(os.path.join(d, "e3_cell.json"), "w"))
    keys = _test_keys()
    g = np.abs(s[keys[:, 0]] - s[keys[:, 2]]).mean(axis=1)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rh = rng.integers(2, 40, len(keys)).astype(float)
        rt = rng.integers(2, 40, len(keys)).astype(float)
        if gain:                                          # a better rank when the depth gap is small
            boost = np.where(g < np.median(g), gain, 0)
            rh, rt = np.maximum(1, rh - boost), np.maximum(1, rt - boost)
        stem = f"geometry_{DS}_{cell}_tag_seed{seed}"
        json.dump({"seed": seed, "variant": cell, "test": {"mrr": 0.1}},
                  open(os.path.join(d, f"metrics_{stem}.json"), "w"))
        with open(os.path.join(d, f"ranks_{stem}_test.csv"), "w") as f:
            f.write("h_id,r_id,t_id,rank_head,rank_tail\n")
            f.writelines(f"{h},{r},{t},{a},{b}\n" for (h, r, t), a, b in zip(keys, rh, rt))


def test_summarize_tiny():
    with tempfile.TemporaryDirectory() as root:
        data_root, s = _write_data(root)
        _write_cell(root, "no_depth", (42, 43, 44), s)
        _write_cell(root, "depth_stats_only", (42, 43, 44), s, gain=20)
        e6 = {DS: {"relations": {"on": {"n": 600, "pairs": {"depth_stats_only - no_depth": {"mean": 0.01}}},
                                 "has": {"n": 300, "pairs": {"depth_stats_only - no_depth": {"mean": 0.02}}}}}}
        md, data = e10.summarize(os.path.join(root, "e3"), data_root, [DS], e6, cells={DS: ("no_depth",
                                 "depth_stats_only")}, seeds={DS: (42, 43, 44)}, n_boot=200, min_rel=100)
        d = data[DS]
        assert d["m1"]["n_dropped_no_image"] == 0 and d["m1"]["n_true"] == N_IMG
        m2 = d["m2"]["depth_stats_only - no_depth"]
        assert m2["verdict"] == "yes" and all(v["beta"] < 0 for v in m2["seeds"].values())
        assert m2["n_dropped_no_image"] == 1                     # test triple (4, 5) of image 0: entity 5 has no image
        assert "M2" in md and "Readings" in md


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E10 summary tests passed")
