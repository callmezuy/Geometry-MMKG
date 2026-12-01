"""
scripts/native_dstat.py: the NativE +Dstat table (RGB features + 9 standardised depth statistics).
Run from Code/:  python tests/test_native_dstat.py
"""
import copy
import os
import sys
import tempfile

import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import native_dstat as nd  # noqa: E402
from core.data_engineering.fast_dataset import load_depth_stats, load_triples  # noqa: E402
from test_feature_transe import _tiny_dataset  # noqa: E402


def _make(root):
    d = os.path.join(root, "Spatial-VRD-Trans")
    os.makedirs(d)
    _tiny_dataset(d, scene_graph=True)
    torch.save(torch.randn(12, 9, generator=torch.Generator().manual_seed(1)), os.path.join(d, "ent_depth_stats.pt"))
    return d


def _fails(expect_name, table, info, d, expected):
    try:
        nd.check_dstat_table(table, info, d, expected)
    except ValueError as e:
        assert expect_name in str(e), f"{expect_name!r} not named in: {e}"
    else:
        raise AssertionError(f"check '{expect_name}' should have failed")


def test_build():
    with tempfile.TemporaryDirectory() as root:
        d = _make(root)
        table, info = nd.build_dstat_table(d)
        rgb = torch.load(os.path.join(d, "ent_rgb_emb.pt"), weights_only=False)
        fill = torch.load(os.path.join(d, "ent_fill.pt"), weights_only=False)
        mask = torch.load(os.path.join(d, "ent_img_mask.pt"), weights_only=False)
        z, _ = load_depth_stats(os.path.join(d, "ent_depth_stats.pt"), 12, mask, load_triples(d, "train"))
        assert table.shape == (12, 17) and table.dtype == torch.float32
        assert torch.equal(table[:, :8], rgb) and torch.equal(table[:, 8:], z)
        for i in (3, 7):
            assert torch.equal(table[i], torch.cat([fill["rgb"], torch.zeros(9)]))
        assert "/" not in info["path"] and "\\" not in info["path"]
        assert nd.tensor_sha256(table) == nd.tensor_sha256(nd.build_dstat_table(d)[0])


def test_check_passes():
    with tempfile.TemporaryDirectory() as root:
        d = _make(root)
        table, info = nd.build_dstat_table(d)
        ref = nd.reference(d)
        rec = nd.check_dstat_table(table, info, d, ref)
        assert len(rec["sha256"]) == 64 and rec["shape"] == [12, 17] and rec["depth_stats"] == info
        near = copy.deepcopy(ref)
        near["mu"] = [m * (1 + 1e-8) for m in near["mu"]]
        nd.check_dstat_table(table, info, d, near)


def test_check_fails():
    with tempfile.TemporaryDirectory() as root:
        d = _make(root)
        table, info = nd.build_dstat_table(d)
        ref = nd.reference(d)
        bad = copy.deepcopy(ref)
        bad["rgb_sha256"] = "0" * 64
        _fails("rgb_sha256", table, info, d, bad)
        bad = copy.deepcopy(ref)
        bad["n_train_ref"] += 1
        _fails("n_train_ref", table, info, d, bad)
        bad = copy.deepcopy(ref)
        bad["mu"][0] *= 1 + 1e-3
        _fails("mu", table, info, d, bad)
        moved = table.clone()
        moved[3] += 1.0
        _fails("missing rows", moved, info, d, ref)
        _fails("shape", table[:, :16], info, d, ref)
        for key, edit in (("depth_stats_sha256", lambda b: b.update(depth_stats_sha256="0" * 64)),
                          ("n_with_stats", lambda b: b.update(n_with_stats=b["n_with_stats"] + 1)),
                          ("sd", lambda b: b["sd"].__setitem__(0, b["sd"][0] * (1 + 1e-3)))):
            bad = copy.deepcopy(ref)
            edit(bad)
            _fails(key, table, info, d, bad)
        mask = torch.load(os.path.join(d, "ent_img_mask.pt"), weights_only=False)
        row = int(mask.nonzero()[0])                       # a row with an image, hence with statistics
        moved = table.clone()
        moved[row, 8:] += 0.01
        _fails("z columns", moved, info, d, ref)
        moved = table.clone()
        moved[row, 0] += 0.01
        _fails("rgb columns", moved, info, d, ref)
        moved = table.clone()
        moved[row, 0] = float("nan")
        _fails("finite", moved, info, d, ref)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
