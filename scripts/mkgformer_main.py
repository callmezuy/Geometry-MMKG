"""
Run MKGformer's MKG/main.py unchanged under pytorch_lightning 1.9 (RESEARCH_PLAN.md P3.4).

The authors pin pytorch_lightning 1.3.1 and torch 1.7, which cannot run on a current GPU (Blackwell needs torch >= 2.7
with CUDA 12.8). Lightning 1.9.5 is the last 1.x release and the first that accepts torch 2's LR scheduler classes;
it keeps everything else main.py uses (Trainer.add_argparse_args / from_argparse_args, *_epoch_end hooks, --gpus).
Three attributes are gone: lit_models/base.py num_training_steps reads Trainer.num_gpus, num_processes and tpu_cores
(removed in 1.8 / 1.9; 1.9 keeps num_gpus and tpu_cores only as properties that raise), only to compute the number
of devices for the warm-up / linear-decay schedule. This launcher puts them back with the values Lightning 1.3.1
gives on one device (--gpus "0,": num_gpus 1, num_processes 1, tpu_cores None), so the schedule is the original
one. Nothing else is changed; the model code is the authors' (plus scripts/patch_mkgformer.py, which only adds rank
output).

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

if __name__ == "__main__":   # DataLoader workers started by spawn re-import this file: they must not rerun main.py
    sys.argv[0] = os.path.abspath("main.py")
    sys.path.insert(0, os.path.dirname(sys.argv[0]))
    runpy.run_path(sys.argv[0], run_name="__main__")
