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


def test_summary_fallback_lists_records():
    saved = sys.modules.pop("baseline_tune_summary", None)
    files = ["native-tune/FB15k-237-IMG/control/a/record_a.json", "native-tune/MKG-Y/control/b/record_b.json",
             "native-tune/FB15k-237-IMG/control/a/train.log"]
    md = bn.summary_md("native", ["FB15k-237-IMG"], ["control"], "tok", list_files=lambda t, p: files)
    if saved is None:
        assert "record_a.json" in md and "record_b.json" not in md and "train.log" not in md
    else:
        sys.modules["baseline_tune_summary"] = saved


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
