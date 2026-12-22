"""
Run MKGformer's MKG/main.py unchanged under pytorch_lightning 1.9 (RESEARCH_PLAN.md P3.4).

The authors pin pytorch_lightning 1.3.1 and torch 1.7, which cannot run on a current GPU (Blackwell needs torch >= 2.7
with CUDA 12.8). Lightning 1.9.5 is the last 1.x release and the first that accepts torch 2's LR scheduler classes;
it keeps everything else main.py uses (Trainer.add_argparse_args / from_argparse_args, *_epoch_end hooks, --gpus).
Three attributes are gone: lit_models/base.py num_training_steps reads Trainer.num_gpus, num_processes and tpu_cores
(removed in 1.8 / 1.9; 1.9 keeps num_gpus and tpu_cores only as properties that raise), only to compute the number
of devices for the warm-up / linear-decay schedule. This launcher puts them back with the values Lightning 1.3.1
gives on one device (--gpus "0,": num_gpus 1, num_processes 1, tpu_cores None).
The same function also reads Trainer.max_steps: `if max_steps and max_steps < estimated: return max_steps`. Its
default was None in 1.3.1 (no step limit, so the estimate is used) but is -1 in 1.9, which returns -1 steps: the
warm-up schedule then gives lr 0 at every step and nothing trains (seen on Molab, 21/12/2026). The launcher passes
--max_steps 1000000000 unless the command gives one: no step limit in practice (max_epochs still ends training), and
the estimate is used, as in 1.3.1. It also wraps get_linear_schedule_with_warmup to print the schedule length and stop
if it is not positive. With these, the schedule is the original one. Nothing else is changed; the model code is the
authors' (plus scripts/patch_mkgformer.py, which only adds rank output).

Usage (cwd = baselines/MKGformer/MKG, same arguments as main.py):
  python <repo>/scripts/mkgformer_main.py --gpus "0," --max_epochs=15 ...
"""
import os
import runpy
import sys

import pytorch_lightning as pl

def _num_gpus(trainer):
    from pytorch_lightning.accelerators import CUDAAccelerator
    return trainer.num_devices if isinstance(trainer.accelerator, CUDAAccelerator) else 0


pl.Trainer.num_gpus = property(_num_gpus)
pl.Trainer.num_processes = property(lambda self: self.num_devices)
pl.Trainer.tpu_cores = property(lambda self: None)

import transformers.optimization as _opt   # lit_models/transformer.py imports the function from here
_linear = _opt.get_linear_schedule_with_warmup


def _checked_linear(optimizer, num_warmup_steps, num_training_steps, *args, **kwargs):
    print(f"lr schedule: linear, {num_warmup_steps:g} warm-up steps of {num_training_steps} training steps", flush=True)
    if num_training_steps <= 0:
        raise SystemExit(f"lr schedule has {num_training_steps} training steps: lr would be 0 at every step")
    return _linear(optimizer, num_warmup_steps, num_training_steps, *args, **kwargs)


_opt.get_linear_schedule_with_warmup = _checked_linear

if __name__ == "__main__":   # DataLoader workers started by spawn re-import this file: they must not rerun main.py
    sys.argv[0] = os.path.abspath("main.py")
    if not any(a == "--max_steps" or a.startswith("--max_steps=") for a in sys.argv):
        sys.argv += ["--max_steps", "1000000000"]   # = no step limit, the 1.3.1 default (see above)
    sys.path.insert(0, os.path.dirname(sys.argv[0]))
    runpy.run_path(sys.argv[0], run_name="__main__")
