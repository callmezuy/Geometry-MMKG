#!/bin/bash
# MKGformer on Molab (RESEARCH_PLAN.md P3.4, limited version of 19/12/2026): FB15k-237-IMG only, the authors' config
# (scripts/pretrain_fb15k-237-image.sh, then scripts/fb15k-237-image.sh), seed 42, no tuning. Started by
# notebooks/mkgformer.py.
#   MKG_MODE=smoke  about 10 minutes: both phases on a few training batches, then the FULL test pass of phase 2 with
#                   the rank file and compute_metrics.py (checks the whole chain; the numbers mean nothing); gives the
#                   seconds per step for the time estimate (the notebook shows it). Nothing uploaded, no HF token.
#   MKG_MODE=full   the real run. Needs HF_TOKEN (write). Phase 1 (pretrain, 15 epochs) -> its best checkpoint goes
#                   to HF, so a new session skips phase 1; phase 2 (12 epochs) cannot resume inside the phase.
# REPO_ROOT = this repository (default /marimo/Geometry-MMKG). Progress: /marimo/runs/mkgformer_<mode>/logs/progress.txt
#
# Environment: the authors pin torch 1.7 / transformers 4.19 / pytorch_lightning 1.3.1. Molab's Blackwell GPU needs
# torch >= 2.7 (CUDA 12.8), so the run uses its own Python 3.10 venv: torch 2.7.1+cu128, transformers 4.19.0 (the
# authors' version), pytorch_lightning 1.9.5 through scripts/mkgformer_main.py (see there). Molab's own Python
# (transformers 5) only prepares data, downloads and uploads.
MODE=${MKG_MODE:-full}
SEED=${MKG_SEED:-42}
WORKERS=${MKG_WORKERS:-16}
DS=FB15k-237-IMG
R=${REPO_ROOT:-/marimo/Geometry-MMKG}
MKG=$R/baselines/MKGformer/MKG
DATA=/marimo/data/$DS
RUNS=/marimo/runs/mkgformer_$MODE
LOG=$RUNS/logs
OUT=$RUNS/out
VENV=/marimo/venvs/mkgformer
VPY=$VENV/bin/python
PY=$(which python)
HF_RESULTS=callmezuy/geometry-mmkg-results
HF_DIR=mkgformer/$DS                       # the rank file sits here (scripts/results_table.py)
HF_RUN=$HF_DIR/seed$SEED                   # logs, metrics, checkpoints
# a smoke run always starts clean (its phase 1 checkpoint must not be reused by the next smoke run)
[ $MODE = smoke ] && rm -rf $LOG $OUT $RUNS/pretrain_best.ckpt
mkdir -p $LOG $OUT
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
step() { echo "START $1 $(date +%T)" >> $LOG/progress.txt; }
done_() { echo "END $1 rc=$2 $(date +%T)" >> $LOG/progress.txt; }
fail() { echo "ALLDONE failed at $1 $(date +%T)" >> $LOG/progress.txt; exit 1; }
echo "mode: $MODE, seed $SEED, workers $WORKERS ($(date +%F))" >> $LOG/progress.txt

cd /marimo
if [ $MODE = full ] && $PY -c "
import os, sys; from huggingface_hub import HfApi
sys.exit(0 if HfApi(token=os.environ['HF_TOKEN']).file_exists('$HF_RESULTS', '$HF_DIR/ranks_mkgformer_${DS}_seed${SEED}_test.csv', repo_type='dataset') else 1)
" 2>/dev/null; then
  echo "ALLDONE already on HF ($HF_DIR): nothing to run $(date +%T)" >> $LOG/progress.txt
  exit 0
fi
step setup
if ! $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "NO GPU in this sandbox: choose a GPU machine on Molab, then run the notebook again" >> $LOG/progress.txt
  fail no_gpu
fi
{
  ($PY -m pip install -q uv gdown || uv pip install --python $PY uv gdown) &&
  # a new Molab session keeps only the .py/.md files of the old venv (no bin/python, no pyvenv.cfg): uv refuses that
  # folder, also with --clear, so remove it first
  { [ -x $VPY ] || { rm -rf $VENV && $PY -m uv venv --python 3.10 $VENV; }; } &&
  $PY -m uv pip install --python $VPY "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 &&
  $PY -m uv pip install --python $VPY "transformers==4.19.0" "tokenizers==0.12.1" "pytorch_lightning==1.9.5" \
    "torchmetrics==0.11.4" "numpy==1.26.4" "setuptools==69.5.1" pillow tensorboard &&
  $VPY -c "
import torch, transformers, pytorch_lightning as pl
x = torch.randn(256, 256, device='cuda')
print('venv ok:', torch.__version__, transformers.__version__, pl.__version__, torch.cuda.get_device_name(0), float((x @ x).sum()))
"
} > $LOG/setup.log 2>&1
rc=$?; done_ setup $rc; [ $rc -ne 0 ] && fail setup
tail -1 $LOG/setup.log >> $LOG/progress.txt

step data
{
  { [ -f $MKG/main.py ] || git -C $R submodule update --init baselines/MKGformer; } &&
  git -C $R/baselines/MKGformer -c core.autocrlf=false checkout -q -- . &&
  $PY $R/scripts/patch_mkgformer.py $MKG &&
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='callmezuy/fb15k237-img', repo_type='dataset', revision='v0', local_dir='$DATA', allow_patterns=['*.txt','*.tsv'])" &&
  mkdir -p /marimo/raw &&
  { [ -s /marimo/raw/fb15k_wn18_images.zip ] || $PY -m gdown 197c4fCLVC6F7sCBqZIDwm5tjWeGJnZ5- -O /marimo/raw/fb15k_wn18_images.zip; } &&
  echo "a778238cdef7876eda64cff89d8599c63ebb684b1efdf71ccd034ed04272bdb7  /marimo/raw/fb15k_wn18_images.zip" | sha256sum -c - &&
  $PY $R/scripts/prepare_mkgformer_data.py --data $DATA --zip /marimo/raw/fb15k_wn18_images.zip --mkg $MKG &&
  # main.py loads 'bert-base-uncased' and 'openai/clip-vit-base-patch32' by name: folders of those names in the working
  # directory win over the Hub (transformers 4.19 cannot use the current Hub cache). Same weights, read offline.
  $PY -c "
from huggingface_hub import snapshot_download as s
s('bert-base-uncased', local_dir='$MKG/bert-base-uncased', allow_patterns=['config.json', 'vocab.txt', 'tokenizer_config.json', 'pytorch_model.bin'])
s('openai/clip-vit-base-patch32', local_dir='$MKG/openai/clip-vit-base-patch32', allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])
"
} > $LOG/data.log 2>&1
rc=$?; done_ data $rc; [ $rc -ne 0 ] && fail data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# the authors' two commands; only --seed (theirs is 7), --num_workers and, in smoke, the batch limits differ
COMMON="--gpus 0, --num_workers=$WORKERS --model_name_or_path bert-base-uncased --accumulate_grad_batches 1
  --model_class UnimoKGC --check_val_every_n_epoch 1 --overwrite_cache --data_dir dataset/FB15k-237-IMG-v0
  --task_name fb15k-237 --max_seq_length 64 --seed $SEED"
P1="--max_epochs=15 --batch_size 64 --pretrain 1 --bce 0 --eval_batch_size 64 --lr 5e-4"
P2="--max_epochs=12 --batch_size 96 --label_smoothing 0.3 --pretrain 0 --bce 1 --eval_batch_size 128 --lr 4e-5"
if [ $MODE = smoke ]; then
  P1="$P1 --limit_train_batches 30 --limit_val_batches 5 --limit_test_batches 2"
  P2="$P2 --limit_train_batches 150 --limit_val_batches 20"
  P1=${P1/--max_epochs=15/--max_epochs=1}; P2=${P2/--max_epochs=12/--max_epochs=1}
fi
best_ckpt() {   # save_top_k=1: phase folder output/ holds exactly one checkpoint
  local n; n=$(find $MKG/output -name '*.ckpt' | wc -l)
  [ "$n" = 1 ] || { echo "expected 1 checkpoint in output/, found $n" >&2; return 1; }
  find $MKG/output -name '*.ckpt'
}
tb_curve() {    # valid metrics per epoch from the TensorBoard log of a phase -> JSON
  $VPY - "$1" "$2" <<'PYEOF'
import glob, json, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
rows = {}
for f in sorted(glob.glob(sys.argv[1] + "/**/events.out.tfevents.*", recursive=True)):
    ea = EventAccumulator(f); ea.Reload()
    for tag in ea.Tags()["scalars"]:
        if tag.startswith(("Eval/", "Test/")):
            for e in ea.Scalars(tag):
                rows.setdefault(tag, []).append([e.step, e.value])
json.dump(rows, open(sys.argv[2], "w"), indent=1)
PYEOF
}
hf_up() {       # hf_up <local file> <path in repo> <message>
  $PY -c "import os, sys; from huggingface_hub import HfApi; HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], repo_id='$HF_RESULTS', repo_type='dataset', commit_message=sys.argv[3])" "$@"
}

# ------------------------------------------------------------------ phase 1: image-text entity modelling (pretrain)
P1_CKPT=$RUNS/pretrain_best.ckpt
cd $MKG
if [ $MODE = full ] && [ ! -s $P1_CKPT ]; then
  step restore
  HF_HUB_OFFLINE=0 $PY -c "
import os; from huggingface_hub import hf_hub_download
p = hf_hub_download('$HF_RESULTS', '$HF_RUN/pretrain/pretrain_best.ckpt', repo_type='dataset', token=os.environ['HF_TOKEN'], local_dir='$RUNS/hf')
os.replace(p, '$P1_CKPT'); print('restored', '$P1_CKPT')
" > $LOG/restore.log 2>&1 && echo "phase 1 restored from HF" >> $LOG/progress.txt
  done_ restore $?
fi
if [ ! -s $P1_CKPT ]; then
  step phase1
  rm -rf output training
  $VPY $R/scripts/mkgformer_main.py $COMMON $P1 > $LOG/phase1.log 2>&1
  rc=$?; done_ phase1 $rc; [ $rc -ne 0 ] && fail phase1
  CK=$(best_ckpt) || fail phase1_ckpt
  echo "phase 1 best: ${CK#$MKG/}" >> $LOG/progress.txt
  mv "$CK" $P1_CKPT
  mkdir -p $OUT/pretrain && cp $LOG/phase1.log $OUT/pretrain/ && tb_curve training/logs $OUT/pretrain/valid_curve.json
  rm -rf training
  if [ $MODE = full ]; then
    step upload_phase1
    HF_HUB_OFFLINE=0 hf_up $P1_CKPT $HF_RUN/pretrain/pretrain_best.ckpt "MKGformer $DS seed $SEED: phase 1 checkpoint" > $LOG/upload1.log 2>&1 &&
    HF_HUB_OFFLINE=0 hf_up $OUT/pretrain/phase1.log $HF_RUN/pretrain/phase1.log "MKGformer $DS seed $SEED: phase 1 log" >> $LOG/upload1.log 2>&1
    done_ upload_phase1 $?
  fi
fi

# ------------------------------------------------------------------ phase 2: missing entity prediction (link prediction)
step phase2
rm -rf output training
RANKS=$OUT/ranks_mkgformer_${DS}_seed${SEED}_test.csv
# scripts/patch_mkgformer.py: strict filtered ranks per test triple (head and tail), checked against test.tsv
MKG_RANK_FILE=$RANKS $VPY $R/scripts/mkgformer_main.py $COMMON $P2 --checkpoint $P1_CKPT > $LOG/phase2.log 2>&1
rc=$?; done_ phase2 $rc; [ $rc -ne 0 ] && fail phase2
CK=$(best_ckpt) || fail phase2_ckpt
echo "phase 2 best: ${CK#$MKG/}" >> $LOG/progress.txt
mv "$CK" $OUT/model_best.ckpt
cp $LOG/phase2.log $OUT/ && tb_curve training/logs $OUT/valid_curve.json

step metrics
{
  $PY $R/scripts/compute_metrics.py --data $DATA --ranks mkgformer=$RANKS --out $OUT/metrics_mkgformer_test.md &&
  cp $MKG/dataset/FB15k-237-IMG-v0/gm_prepare.json $OUT/ &&
  $PY - <<PYEOF
import json, subprocess
pip = subprocess.run(["$VPY", "-m", "pip", "freeze"], capture_output=True, text=True).stdout
if not pip.strip():
    pip = subprocess.run(["uv", "pip", "freeze", "--python", "$VPY"], capture_output=True, text=True).stdout
git = lambda *a: subprocess.run(["git", "-C", *a], capture_output=True, text=True).stdout.strip()
json.dump({"dataset": "$DS", "seed": $SEED, "num_workers": $WORKERS,
           "phase1_args": "$P1".split(), "phase2_args": "$P2".split(), "common_args": """$COMMON""".split(),
           "repo_commit": git("$R", "rev-parse", "HEAD"), "mkgformer_commit": git("$R/baselines/MKGformer", "rev-parse", "HEAD"),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
           "venv": pip.splitlines(), "progress": open("$LOG/progress.txt").read().splitlines()},
          open("$OUT/run_info.json", "w"), indent=1)
PYEOF
} > $LOG/metrics.log 2>&1
rc=$?; done_ metrics $rc; [ $rc -ne 0 ] && fail metrics
if [ $MODE = smoke ]; then
  echo "ALLDONE smoke $(date +%T)" >> $LOG/progress.txt
  exit 0
fi

step upload
# HF_HUB_OFFLINE=0: the run is offline since the data step (exported above); the 23/12 run failed here without it
HF_HUB_OFFLINE=0 $PY - <<PYEOF > $LOG/upload2.log 2>&1
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(repo_id="$HF_RESULTS", repo_type="dataset", folder_path="$OUT", path_in_repo="$HF_RUN",
                  ignore_patterns=["ranks_*", "model_best.ckpt", "pretrain/*"], commit_message="MKGformer $DS seed $SEED: logs, metrics")
api.upload_file(path_or_fileobj="$RANKS", path_in_repo="$HF_DIR/" + os.path.basename("$RANKS"), repo_id="$HF_RESULTS",
                repo_type="dataset", commit_message="MKGformer $DS seed $SEED: test ranks")
api.upload_file(path_or_fileobj="$OUT/model_best.ckpt", path_in_repo="$HF_RUN/model_best.ckpt", repo_id="$HF_RESULTS",
                repo_type="dataset", commit_message="MKGformer $DS seed $SEED: phase 2 checkpoint (best valid Hits@10)")
print("uploaded")
PYEOF
rc=$?; done_ upload $rc; [ $rc -ne 0 ] && fail upload
echo "ALLDONE $(date +%T)" >> $LOG/progress.txt
