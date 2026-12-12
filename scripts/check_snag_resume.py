"""
Check of SNAG's -resume (baselines/SNAG/SNAG_MKGC/mmkgc/config/ResumeState.py): a killed and resumed training run must
be the run that was not stopped. Three short runs of one configuration, validation (200 triples)
after every epoch:
  a  without -resume
  b  the same again (tells whether two plain runs are equal on this GPU at all)
  c  with -resume, the process killed in the middle of the epoch after --kill-after validations, then started again
Compares the validation histories and the best weights with a. Needs the prepared SNAG data and the built C++ library;
writes only to --out. Exit code 0: c equals a exactly; 1: it does not.
  python scripts/check_snag_resume.py --data Spatial-VRD-Trans --scenario control --out /marimo/runs/snag-resume-check
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import baseline_runs as br  # noqa: E402
import baseline_tune as bt  # noqa: E402


def argv_of(spec, d, resume):
    paths = {"out_dir": d}
    if resume:
        paths["resume"] = os.path.join(d, "resume.pt")
    cmd = br.command(spec, paths)
    cmd = [a for a in cmd if not a.startswith(("-valid_steps=", "-save=", "-exp_id="))]
    name = os.path.basename(d)
    return [sys.executable] + cmd[1:] + ["-valid_steps=1", "-valid_max=200", f"-save=resume-check-{name}", f"-exp_id=resume-check-{name}"]


def run(argv, cwd, log, kill_when=None):
    """Run to the end, or kill the process as soon as kill_when() is true. Returns the exit code (None: killed)."""
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        while p.poll() is None:
            if kill_when is not None and kill_when():
                p.kill()
                p.wait()
                return None
            time.sleep(0.05)
    return p.returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="Spatial-VRD-Trans")
    p.add_argument("--scenario", default="control", choices=["control", "dmean"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--kill-after", type=int, default=2, help="validations before the kill")
    p.add_argument("--snag", default=os.path.join(REPO, "baselines", "SNAG", "SNAG_MKGC"))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import torch
    lr, margin = bt.SPECS["snag"]["author"]
    spec = br.RunSpec("snag", a.data, a.scenario, lr, margin, a.epochs, 42, "tune")
    st = br.stem(spec)
    res = {}
    for name in "abc":
        d = os.path.join(os.path.abspath(a.out), name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        log, cmd = os.path.join(d, "train.log"), argv_of(spec, d, name == "c")
        if name == "c":
            f, seen = os.path.join(d, "resume.pt"), []

            def due():
                try:
                    m = os.path.getmtime(f)
                except OSError:   # not written yet, or being replaced
                    return False
                if m not in seen:
                    seen.append(m)
                    if len(seen) == a.kill_after:
                        time.sleep(1.0)   # into the next epoch
                return len(seen) >= a.kill_after
            if run(cmd, a.snag, log, due) is not None:
                sys.exit(f"run c ended before it could be killed, see {log}")
            print(f"run c killed after {len(seen)} saved states", flush=True)
        rc = run(cmd, a.snag, log)
        if rc != 0:
            sys.exit(f"run {name}: exit code {rc}, see {log}")
        with open(os.path.join(d, f"record_{st}.json"), encoding="utf-8") as fh:
            rec = json.load(fh)
        res[name] = rec, torch.load(os.path.join(d, f"ckpt_{st}.pt"), map_location="cpu", weights_only=True)
        print(name, "resumed at", rec["resumed_at"], "valid MRR", [m for _, m in rec["history"]], flush=True)

    def compare(x):
        (ra, wa), (rx, wx) = res["a"], res[x]
        dm = max(abs(m - n) for (_, m), (_, n) in zip(ra["history"], rx["history"]))
        dw = max(float((wa[k].double() - wx[k].double()).abs().max()) for k in wa)
        same = ra["history"] == rx["history"] and set(wa) == set(wx) and all(torch.equal(wa[k], wx[k]) for k in wa)
        print(f"a against {x}: {'EQUAL' if same else 'DIFFERENT'} (largest difference: valid MRR {dm:.2e}, "
              f"weights {dw:.2e})")
        return same
    plain, resumed = compare("b"), compare("c")
    assert res["c"][0]["resumed_at"], "run c was not resumed"
    if resumed:
        print("OK: the resumed run equals the run without a stop")
    elif not plain:
        print("NOT EXACT: two plain runs differ on this GPU too; compare the two largest differences above")
    else:
        print("FAIL: the resumed run differs although plain runs are equal")
    return 0 if resumed else 1


if __name__ == "__main__":
    sys.exit(main())
