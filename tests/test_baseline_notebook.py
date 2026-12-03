"""
Launch / progress / summary helpers of the baseline notebooks (scripts/baseline_notebook.py).
Run from Code/:  python tests/test_baseline_notebook.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import baseline_notebook as bn  # noqa: E402


class FakeProc:
    pid = 4242


def test_launch_refuses_when_alive():
    with tempfile.TemporaryDirectory() as d:
        runs = os.path.join(d, "native")
        os.makedirs(runs)
        open(os.path.join(runs, "run_native.pid"), "w").write("99")
        calls = []
        msg = bn.launch(["x"], runs, {}, alive=lambda pid: pid == "99", popen=lambda *a, **k: calls.append(1))
        assert not calls and "99" in msg


def test_launch_starts_when_dead_and_writes_pid():
    with tempfile.TemporaryDirectory() as d:
        runs = os.path.join(d, "snag")
        os.makedirs(runs)
        open(os.path.join(runs, "run_snag.pid"), "w").write("99")
        seen = {}

        def popen(argv, **kw):
            seen.update(argv=argv, **kw)
            return FakeProc()
        msg = bn.launch(["python", "r.py"], runs, {"A": "1"}, alive=lambda pid: False, popen=popen)
        assert seen["argv"] == ["python", "r.py"] and seen["start_new_session"] and seen["env"] == {"A": "1"}
        assert open(os.path.join(runs, "run_snag.pid")).read() == "4242" and "4242" in msg


def test_progress_tail():
    with tempfile.TemporaryDirectory() as d:
        assert "chưa chạy" in bn.progress(d)
        open(os.path.join(d, "progress.txt"), "w", encoding="utf-8").write("".join(f"l{i}\n" for i in range(100)))
        out = bn.progress(d, lines=3)
        assert out == "l97\nl98\nl99\n"


def test_progress_shows_runner_output_tail():
    with tempfile.TemporaryDirectory() as d:
        runs = os.path.join(d, "snag")
        os.makedirs(runs)
        open(os.path.join(runs, "run_snag.out"), "w", encoding="utf-8").write(
            "".join(f"o{i}\n" for i in range(50)) + "error: argument --mode: invalid choice\n")
        out = bn.progress(runs, lines=3, out_lines=2)
        assert "chưa chạy" in out and "run_snag.out" in out
        assert out.rstrip().endswith("o49\nerror: argument --mode: invalid choice") and "o48" not in out
        open(os.path.join(runs, "progress.txt"), "w", encoding="utf-8").write("p1\nALLDONE 10:00:00\n")
        out = bn.progress(runs, lines=3, out_lines=2)
        assert out.startswith("p1\nALLDONE 10:00:00\n") and "invalid choice" in out
        assert bn.progress(runs, lines=3, out_lines=0) == "p1\nALLDONE 10:00:00\n"


def test_notebook_mode_dropdowns():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def text(name):
        return open(os.path.join(root, "notebooks", name), encoding="utf-8").read()
    assert 'options=list(brn.MODES) + ["reuse-check"]' in text("native.py")   # NativE only: the old runs
    for nb in ("snag.py", "momok.py"):
        assert "reuse-check" not in text(nb), nb
    assert "bắt buộc" in text("snag.py") and "P4.0" in text("snag.py")   # SNAG author epochs: no silent 8000


_FILES = ["native-tune/FB15k-237-IMG/control/a/record_a.json", "native-tune/MKG-Y/control/b/record_b.json",
          "native-tune/FB15k-237-IMG/control/a/train.log"]


def _with_module(value, fn):
    """Run fn with sys.modules['baseline_tune_summary'] = value (None makes the import raise ImportError)."""
    saved = sys.modules.get("baseline_tune_summary", False)
    sys.modules["baseline_tune_summary"] = value
    try:
        return fn()
    finally:
        if saved is False:
            del sys.modules["baseline_tune_summary"]
        else:
            sys.modules["baseline_tune_summary"] = saved


def test_summary_fallback_lists_records():
    md = _with_module(None, lambda: bn.summary_md("native", ["FB15k-237-IMG"], ["control"], "tok",
                                                  list_files=lambda t, p: _FILES))
    assert "record_a.json" in md and "record_b.json" not in md and "train.log" not in md


def test_summary_uses_summarize_when_present():
    import types
    calls, got = [], []
    fake = types.ModuleType("baseline_tune_summary")
    fake.summarize = lambda root, b, d, s: calls.append((root, b, d, s)) or {"markdown": f"MD {d} {s}"}
    with tempfile.TemporaryDirectory() as d:
        md = _with_module(fake, lambda: bn.summary_md("native", ["FB15k-237-IMG"], ["control", "dstat"], "tok",
                                                      root=d, list_files=lambda t, p: _FILES,
                                                      download=lambda t, p, r: got.append(p)))
        assert calls == [(os.path.join(d, "native-tune"), "native", "FB15k-237-IMG", "control")]
    assert md == "MD FB15k-237-IMG control" and got == [_FILES[0]]


def test_proc_alive_zombie_and_missing():
    noop = lambda pid, flags: None  # noqa: E731

    def gone(pid):
        raise FileNotFoundError(pid)
    assert bn._proc_alive("5", read_stat=lambda p: "5 (python x) S 1 2", waitpid=noop)
    assert not bn._proc_alive("5", read_stat=lambda p: "5 (py) (Z) Z 1 2", waitpid=noop)
    assert not bn._proc_alive("5", read_stat=gone, waitpid=noop)
    assert bn._proc_alive("5", read_stat=lambda p: "5 (a) R 1", waitpid=lambda p, f: (_ for _ in ()).throw(ChildProcessError()))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all baseline notebook tests passed")
