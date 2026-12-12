# coding:utf-8
"""
[Geometry-MMKG] Resume file of a SNAG training run (`-resume <path>`, needs `-select_on valid`).

A Molab session ends after 12 h; on Spatial-VRD-Trans the authors' 8000 epochs take about 13 h. With -resume the
trainer writes the whole training state after every validation, and the same command started again goes on from
there. A run that is stopped and resumed trains on the same batches and the same noise as a run that is not stopped
(scripts/check_snag_resume.py compares the two).

The state: learnable parameters and buffers, the Adam state, the torch CPU / CUDA random states (dropout and the noise of
update_noise), the random state of the C++ sampler (one 64-bit number per thread, the global `next_random` of
mmkgc/base/Random.h, read and written through ctypes), the validation history with the best weights, the seconds so
far. Nothing else is random during training. The noise tables are drawn again before every step and are not saved. The
frozen feature tables are not saved either: the file keeps their sha256 and a resume with other tables is refused.
"""
import ctypes
import hashlib
import os
import time

import torch

# paths and names: they may differ between the sessions of one run; every other argument must be the same
IGNORED_ARGS = {"save", "resume", "best_ckpt", "record", "rank_file", "dump_path", "data_path", "exp_id", "exp_name",
                "command", "no_tensorboard"}
SELECTOR_FIELDS = ("best_mrr", "best_epoch", "best_state", "bad", "history", "stopped_early")


def run_args(args):
    return {k: v for k, v in vars(args).items()
            if k not in IGNORED_ARGS and isinstance(v, (bool, int, float, str, type(None)))}


def _sampler_random(loader):
    """The sampler's random numbers, one unsigned 64-bit integer per thread (a ctypes pointer, read / write)."""
    return ctypes.POINTER(ctypes.c_ulonglong).in_dll(loader.lib, "next_random")


def get_sampler_random(loader):
    p = _sampler_random(loader)
    return [int(p[i]) for i in range(loader.work_threads)]


def set_sampler_random(loader, values):
    if len(values) != loader.work_threads:
        raise RuntimeError(f"[ResumeState] {len(values)} sampler threads in the file, {loader.work_threads} here")
    p = _sampler_random(loader)
    for i, v in enumerate(values):
        p[i] = v


def _is_noise(name):
    return "noise" in name


def learnable(model):
    out = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
    out.update({k: b.detach().cpu().clone() for k, b in model.named_buffers()})
    return out


def frozen_digest(model):
    """sha256 over the frozen parameters (feature tables, margin, ranges) without the noise tables."""
    h = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        if not p.requires_grad and not _is_noise(k):
            h.update(k.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def plain_tensors(model):
    """Tensors kept as plain attributes (means and standard deviations the noise is drawn from)."""
    return {k: v for k, v in vars(model).items() if isinstance(v, torch.Tensor) and not _is_noise(k)}


class ResumeState(object):

    def __init__(self, path, trainer, log=print):
        self.path, self.trainer, self.log = path, trainer, log
        self.model = trainer.model.model   # the KGE model inside NegativeSampling
        self.digest = frozen_digest(self.model)
        self.seconds_before, self.resumed_at, self.t0 = 0.0, [], time.time()

    def seconds(self):
        """Training seconds of all sessions of the run (the time lost after the last saved state is not counted)."""
        return self.seconds_before + time.time() - self.t0

    def save(self, epoch):
        """After the validation of `epoch` (0-based)."""
        t, s = self.trainer, self.trainer.valid_selector
        state = {"epoch": epoch, "args": run_args(t.args), "frozen_sha256": self.digest,
                 "model": learnable(self.model),
                 "plain": {k: v.detach().cpu().clone() for k, v in plain_tensors(self.model).items()},
                 "optimizer": t.optimizer.state_dict(),
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "sampler_random": get_sampler_random(t.data_loader),
                 "cross_sampling_flag": t.data_loader.cross_sampling_flag,
                 "selector": {k: getattr(s, k) for k in SELECTOR_FIELDS},
                 "seconds": self.seconds(), "resumed_at": self.resumed_at}
        torch.save(state, self.path + ".tmp")
        os.replace(self.path + ".tmp", self.path)

    def load(self):
        """Put the saved state into the trainer (model on its device, optimizer built). Returns the first epoch to
        train: 0 without a file."""
        if not os.path.exists(self.path):
            return 0
        t, s = self.trainer, self.trainer.valid_selector
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        here = run_args(t.args)
        diff = {k: (state["args"].get(k), here.get(k)) for k in set(state["args"]) | set(here)
                if state["args"].get(k) != here.get(k)}
        if diff:
            raise RuntimeError(f"[ResumeState] {self.path} is of another run: (file, now) {diff}")
        if state["frozen_sha256"] != self.digest:
            raise RuntimeError(f"[ResumeState] {self.path} was trained with other feature tables")
        now = learnable(self.model)
        if set(now) != set(state["model"]):
            raise RuntimeError(f"[ResumeState] other weights in {self.path}: {sorted(set(now) ^ set(state['model']))[:5]}")
        self.model.load_state_dict(state["model"], strict=False)
        plain = plain_tensors(self.model)
        if set(plain) != set(state["plain"]):
            raise RuntimeError(f"[ResumeState] other tensors in {self.path}: {sorted(set(plain) ^ set(state['plain']))}")
        for k, v in plain.items():
            v.data.copy_(state["plain"][k])
        t.optimizer.load_state_dict(state["optimizer"])
        for k in SELECTOR_FIELDS:
            setattr(s, k, state["selector"][k])
        t.data_loader.cross_sampling_flag = state["cross_sampling_flag"]
        set_sampler_random(t.data_loader, state["sampler_random"])
        self.seconds_before = state["seconds"]
        self.resumed_at = state["resumed_at"] + [state["epoch"] + 1]
        torch.set_rng_state(state["torch_rng"])   # last: nothing after this line may draw a random number
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.log(f"[ResumeState] resumed from {self.path} after epoch {state['epoch']} "
                 f"(best valid MRR {s.best_mrr:.4f} @ epoch {s.best_epoch}, {self.seconds_before:.0f} s so far)")
        return state["epoch"] + 1
