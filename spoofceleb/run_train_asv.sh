#!/usr/bin/env bash
# Train the ASV branch for SpoofCeleb: VoxCeleb2 (dev + test) + SpoofCeleb train (bona fide),
# validated on SpoofCeleb development (model selection) and VoxCeleb1-O.
#
#   bash spoofceleb/run_train_asv.sh                 # full run, settings of the released checkpoint
#   bash spoofceleb/run_train_asv.sh --resume        # extra arguments go to train_asv.py
#
# Each path below can also be set from the environment (e.g. GPU=1 SPOOFCELEB=... bash ...).
set -euo pipefail

SPOOFCELEB=${SPOOFCELEB:-/path/to/SpoofCeleb}                 # flac/{train,development,evaluation}, metadata/*.csv
VOX2=${VOX2:-/path/to/voxceleb2/wav}                          # dev + test speakers: <speaker>/<session>/<utt>.wav, 16 kHz
VOX1=${VOX1:-/path/to/voxceleb1/wav}                          # <speaker>/<session>/<utt>.wav, 16 kHz
VOX1_TRIALS=${VOX1_TRIALS:-/path/to/voxceleb1/veri_test2.txt} # VoxCeleb1-O (cleaned) trial list
LISTS=${LISTS:-data/spoofceleb}                               # lists written by prepare_voxceleb.py
EXP=${EXP:-exp/spoofceleb_asv}
GPU=${GPU:-0}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/.."

# 1. VoxCeleb lists (once)
if [ ! -f "$LISTS/vox2_train.csv" ] || [ ! -f "$LISTS/vox1_wav.scp" ] || [ ! -f "$LISTS/vox1_O_cleaned.kaldi" ]; then
  "$PYTHON" spoofceleb/prepare_voxceleb.py --vox2_dir "$VOX2" --vox1_dir "$VOX1" \
    --vox1_trials "$VOX1_TRIALS" --out_dir "$LISTS"
fi

# 2. Training (all hyperparameters default to the values of the released checkpoint)
CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" spoofceleb/train_asv.py \
  --spoofceleb_dir "$SPOOFCELEB" \
  --vox2_dir "$VOX2" --vox2_csv "$LISTS/vox2_train.csv" \
  --vox1_wav_scp "$LISTS/vox1_wav.scp" --vox1_trials "$LISTS/vox1_O_cleaned.kaldi" \
  --out_dir "$EXP" "$@"

# 3. Once the CM branch is trained as well (run_train_cm.sh), merge both into one checkpoint:
# python tools/build_checkpoint.py --asv exp/spoofceleb_asv/best_branch.pt --cm exp/spoofceleb_cm/best_branch.pt \
#     --dataset spoofceleb --out checkpoints/spoofceleb
