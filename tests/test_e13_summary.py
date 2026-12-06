"""
E13 granularity gate (docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md 5.2, 7.3, 11): read a
scripts/depth_probe.py output with the feature sets text+rgb+<model><cells> and apply the pre-registered gate.
Run from Code/:  python tests/test_e13_summary.py
"""
import json
import os
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "scripts"))
import e13_summary as e13  # noqa: E402

CELLS = (1, 4, 9, 16, 25)


def _probe(front, rel52, other=0.80, dav2_shift=-0.01):
    """front / rel52: {cells: [acc seed 0, 1, 2]} for ZipDepth; DAV2 = ZipDepth + dav2_shift."""
    def fsets(acc_by_cells, key):
        out = {"text+rgb": {key: {"mean": 0.5, "std": 0.0, "per_seed": [0.5, 0.5, 0.5]}}}
        for prefix, shift in (("z", 0.0), ("d", dav2_shift)):
            for c, accs in acc_by_cells.items():
                a = [x + shift for x in accs]
                out[f"text+rgb+{prefix}{c}"] = {key: {"mean": sum(a) / 3, "std": 0.0, "per_seed": a}}
        return out
    flat = {c: [other] * 3 for c in CELLS}
    return {"args": {"seeds": [0, 1, 2]}, "tasks": {
        "rel52": {"n_valid": 100, "feature_sets": fsets(rel52, "all")},
        "front": {"n_valid": 50, "feature_sets": fsets(front, "acc")},
        "vertical": {"n_valid": 50, "feature_sets": fsets(flat, "acc")},
        "horizontal": {"n_valid": 50, "feature_sets": fsets(flat, "acc")}}}


def _flat(v):
    return {c: [v] * 3 for c in CELLS}


def test_nine_numbers_enough_when_finer_grids_do_not_help():
    g = e13.granularity_gate(_probe(_flat(0.7), _flat(0.4)))
    assert g["passed"] is False and g["n_star"] is None
    assert "9 số là đủ" in g["reading"]
    assert g["tasks"]["front"]["gain"] == 0.0


def test_front_passes_with_the_larger_mean_gain():
    front = _flat(0.70)
    front[16] = [0.715, 0.725, 0.72]          # +0.02 on average, all seeds positive
    front[25] = [0.73, 0.70, 0.75]            # +0.0267 on average, seed 1 not positive
    g = e13.granularity_gate(_probe(front, _flat(0.4)))
    t = g["tasks"]["front"]
    assert t["cells"] == 25 and abs(t["gain"] - 0.08 / 3) < 1e-12   # K = argmax of the mean gain
    assert t["all_seeds_positive"] is False and t["passed"] is False  # ... and its seeds decide
    assert g["passed"] is False
    front[25] = [0.71, 0.71, 0.71]
    g = e13.granularity_gate(_probe(front, _flat(0.4)))
    assert g["tasks"]["front"]["cells"] == 16 and g["tasks"]["front"]["passed"] is True
    assert g["passed"] is True and g["n_star"] == 16


def test_threshold_is_inclusive_and_needs_every_seed():
    rel = _flat(0.40)
    rel[16] = [0.405, 0.405, 0.405]           # exactly +0.005
    assert e13.granularity_gate(_probe(_flat(0.7), rel))["tasks"]["rel52"]["passed"] is True
    rel[16] = [0.4049, 0.4049, 0.4049]
    assert e13.granularity_gate(_probe(_flat(0.7), rel))["passed"] is False
    rel[16] = [0.42, 0.42, 0.40]              # mean +0.0133 but seed 2 is 0
    assert e13.granularity_gate(_probe(_flat(0.7), rel))["passed"] is False
    front = _flat(0.80)
    front[16] = [0.82, 0.82, 0.82]            # +0.02 in accuracies, 0.0199999999999999 in floats
    g = e13.granularity_gate(_probe(front, _flat(0.4)))
    assert g["tasks"]["front"]["gain"] < 0.02 and g["tasks"]["front"]["passed"] is True


def test_n_star_follows_rel52_when_both_pass_with_different_grids():
    front, rel = _flat(0.70), _flat(0.40)
    front[25] = [0.73, 0.73, 0.73]
    rel[16] = [0.41, 0.41, 0.41]
    g = e13.granularity_gate(_probe(front, rel))
    assert g["tasks"]["front"]["cells"] == 25 and g["tasks"]["rel52"]["cells"] == 16
    assert g["passed"] is True and g["n_star"] == 16


def test_only_zipdepth_decides():
    """DAV2 gains are reported, never used by the gate."""
    front = _flat(0.70)
    g = e13.granularity_gate(_probe(front, _flat(0.4), dav2_shift=0.0))
    assert g["passed"] is False
    p = _probe(front, _flat(0.4))
    for c in (16, 25):
        p["tasks"]["front"]["feature_sets"][f"text+rgb+d{c}"]["acc"]["per_seed"] = [0.9, 0.9, 0.9]
        p["tasks"]["front"]["feature_sets"][f"text+rgb+d{c}"]["acc"]["mean"] = 0.9
    assert e13.granularity_gate(p)["passed"] is False


def test_missing_feature_set_is_an_error():
    p = _probe(_flat(0.7), _flat(0.4))
    del p["tasks"]["front"]["feature_sets"]["text+rgb+z25"]
    try:
        e13.granularity_gate(p)
        raise AssertionError("a probe without text+rgb+z25 was read")
    except KeyError as e:
        assert "z25" in str(e)


def test_curve_and_markdown():
    p = _probe(_flat(0.7), _flat(0.4))
    md, data = e13.summarize_granularity(p)
    assert set(data["curve"]) == {"zipdepth", "dav2"}
    assert abs(data["curve"]["zipdepth"]["front"][9]["mean"] - 0.7) < 1e-12
    assert abs(data["curve"]["dav2"]["front"][9]["mean"] - 0.69) < 1e-12
    assert data["curve"]["zipdepth"]["front"]["text+rgb"]["mean"] == 0.5
    assert "Cổng độ mịn" in md and "9 số là đủ" in md


def test_command_line():
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe_mlp.json")
        json.dump(_probe(_flat(0.7), _flat(0.4)), open(path, "w", encoding="utf-8"))
        out = os.path.join(tmp, "e13")
        r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "e13_summary.py"), "granularity", path,
                            "--out", out], cwd=tmp, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.load(open(out + ".json", encoding="utf-8"))["gate"]["passed"] is False
        assert os.path.exists(out + ".md")


GEO_SETS = ("text+rgb+box", "text+rgb+box+z9", "text+rgb+box+m9", "text+rgb+box+gc", "text+rgb+box+gg",
            "text+rgb", "text+rgb+z9", "text+rgb+gc", "text+rgb+gg")


def _geo_probe(acc):
    """acc: {task: {feature set: [seed 0, 1, 2]}}; every other set and task holds 0.5."""
    tasks = {}
    for task in e13.TASKS:
        key = e13.METRIC.get(task, "acc")
        sets = {}
        for fs in GEO_SETS:
            a = acc.get(task, {}).get(fs, [0.5, 0.5, 0.5])
            sets[fs] = {key: {"mean": sum(a) / 3, "std": 0.0, "per_seed": a}}
        tasks[task] = {"n_valid": 100, "feature_sets": sets}
    return {"args": {"seeds": [0, 1, 2]}, "tasks": tasks}


def test_geo3d_gate_compares_gravity_frame_with_grid9_given_the_box():
    """Gate 7.1: (text+rgb+box+geo3d_grav) - (text+rgb+box+grid9), paired per seed, front >= 0.02 or
    rel52 >= 0.005 with every seed > 0. text+rgb+box alone does not enter the gate."""
    g = e13.geo3d_gate(_geo_probe({"front": {"text+rgb+box": [0.9, 0.9, 0.9]}}))
    assert g["passed"] is False and "không thêm gì ngoài box 2D" in g["reading"]
    p = _geo_probe({"front": {"text+rgb+box+z9": [0.70, 0.72, 0.71], "text+rgb+box+gg": [0.72, 0.74, 0.73]}})
    g = e13.geo3d_gate(p)
    t = g["tasks"]["front"]
    assert abs(t["gain"] - 0.02) < 1e-12 and all(abs(x - 0.02) < 1e-12 for x in t["per_seed"])
    assert t["passed"] is True and g["passed"] is True and "box_geo3d" in g["reading"]


def test_geo3d_gate_needs_every_seed_and_the_threshold():
    p = _geo_probe({"rel52": {"text+rgb+box+z9": [0.60, 0.60, 0.60], "text+rgb+box+gg": [0.62, 0.62, 0.60]}})
    assert e13.geo3d_gate(p)["passed"] is False                       # mean +0.0133, seed 2 not positive
    p = _geo_probe({"rel52": {"text+rgb+box+z9": [0.60, 0.60, 0.60], "text+rgb+box+gg": [0.6049] * 3}})
    assert e13.geo3d_gate(p)["passed"] is False                       # below +0.005
    p = _geo_probe({"rel52": {"text+rgb+box+z9": [0.60, 0.60, 0.60], "text+rgb+box+gg": [0.605] * 3}})
    assert e13.geo3d_gate(p)["passed"] is True                        # inclusive
    p = _geo_probe({"front": {"text+rgb+box+z9": [0.80] * 3, "text+rgb+box+gg": [0.82] * 3}})
    assert e13.geo3d_gate(p)["tasks"]["front"]["passed"] is True      # 0.0199999... in floats


def test_geo3d_steps_are_reported_not_gated():
    """m9 - z9 (metres), gc - m9 (intrinsics), gg - gc (gravity) per task, with and without the box branch."""
    p = _geo_probe({"front": {"text+rgb+box+z9": [0.70] * 3, "text+rgb+box+m9": [0.71] * 3,
                              "text+rgb+box+gc": [0.73] * 3, "text+rgb+box+gg": [0.72] * 3}})
    md, data = e13.summarize_geo3d(p)
    steps = data["steps"]["front"]
    assert abs(steps["metric (m9 - z9)"]["gain"] - 0.01) < 1e-12
    assert abs(steps["intrinsics (gc - m9)"]["gain"] - 0.02) < 1e-12
    assert abs(steps["gravity (gg - gc)"]["gain"] + 0.01) < 1e-12
    assert data["gate"]["passed"] is True
    assert set(data["table"]["front"]) == set(GEO_SETS)
    assert "Cổng 3D 7.1" in md and "chỉ báo" in md


def test_geo3d_missing_set_is_an_error_and_command_line():
    import subprocess
    p = _geo_probe({})
    del p["tasks"]["rel52"]["feature_sets"]["text+rgb+box+gg"]
    try:
        e13.geo3d_gate(p)
        raise AssertionError("a probe without text+rgb+box+gg was read")
    except KeyError as e:
        assert "box+gg" in str(e)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe_mlp.json")
        json.dump(_geo_probe({}), open(path, "w", encoding="utf-8"))
        out = os.path.join(tmp, "e13_geo3d")
        r = subprocess.run([sys.executable, os.path.join(CODE, "scripts", "e13_summary.py"), "geo3d", path,
                            "--out", out], cwd=tmp, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.load(open(out + ".json", encoding="utf-8"))["gate"]["passed"] is False


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all E13 summary tests passed")
