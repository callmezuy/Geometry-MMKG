"""
Check the tuning flags of the NativE and SNAG run scripts (args parsing + text checks;
the OpenKE C++ library does not load on every machine, so the scripts are not executed).
Run from Code/:  python tests/test_baseline_flags.py
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = {
    "NativE": (os.path.join(ROOT, "baselines", "NativE", "args.py"),
               os.path.join(ROOT, "baselines", "NativE", "run_adv_wgan_gp.py")),
    "SNAG": (os.path.join(ROOT, "baselines", "SNAG", "SNAG_MKGC", "args.py"),
             os.path.join(ROOT, "baselines", "SNAG", "SNAG_MKGC", "run_mmkgc.py")),
}


def parse(args_py, argv):
    spec = importlib.util.spec_from_file_location("baseline_args", args_py)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    old = sys.argv
    sys.argv = ["x"] + argv
    try:
        return m.get_args()
    finally:
        sys.argv = old


def test_defaults():
    for name, (args_py, _) in TARGETS.items():
        a = parse(args_py, [])
        assert a.skip_test == 0, name
        assert a.best_ckpt == "" and a.test_only == "" and a.record == "", name
        assert a.valid_batch == 1 and a.valid_only == "", name


def test_parse():
    for name, (args_py, _) in TARGETS.items():
        a = parse(args_py, ["-skip_test", "1", "-record", "r.json", "-best_ckpt", "b.pt",
                            "-test_only", "c.pt", "-valid_batch", "16", "-valid_only", "v.pt"])
        assert a.skip_test == 1 and a.record == "r.json", name
        assert a.best_ckpt == "b.pt" and a.test_only == "c.pt" and a.valid_batch == 16, name
        assert a.valid_only == "v.pt", name


def test_run_scripts_text():
    for name, (_, run_py) in TARGETS.items():
        text = open(run_py, encoding="utf-8").read()
        for token in ("args.skip_test", "args.test_only", "args.best_ckpt", "args.record",
                      "args.valid_batch", "args.skip_test or args.best_ckpt or args.record", "sys.exit(4)", "load_learnable", "write_record",
                      "args.valid_only", "valid_only(args.record", "-valid_only needs -record"):
            assert token in text, f"{name}: {token} missing in {os.path.basename(run_py)}"


def test_provenance_lists_flags():
    text = open(os.path.join(ROOT, "baselines", "PROVENANCE.md"), encoding="utf-8").read()
    for token in ("-skip_test", "-best_ckpt", "-test_only", "-record", "-valid_batch", "-valid_only"):
        assert token in text, token


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
        print("ok", fn.__name__)
