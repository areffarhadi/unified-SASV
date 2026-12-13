#!/usr/bin/env bash
# Train the CM (bona fide vs spoof) branch on SpoofCeleb train, validated on SpoofCeleb development.
#
#   bash spoofceleb/run_train_cm.sh                  # full run, settings of the released checkpoint
#   bash spoofceleb/run_train_cm.sh --resume         # extra arguments go to train_cm.py
#
# Each path below can also be set from the environment (e.g. GPU=1 SPOOFCELEB=... bash ...).
set -euo pipefail

SPOOFCELEB=${SPOOFCELEB:-/path/to/SpoofCeleb}   # flac/{train,development,evaluation}, metadata/*.csv
EXP=${EXP:-exp/spoofceleb_cm}
GPU=${GPU:-0}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/.."

# Training (all hyperparameters default to the values of the released checkpoint)
CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" spoofceleb/train_cm.py --spoofceleb_dir "$SPOOFCELEB" --out_dir "$EXP" "$@"

# Once the ASV branch is trained as well (run_train_asv.sh), merge both into one checkpoint:
# python tools/build_checkpoint.py --asv exp/spoofceleb_asv/best_branch.pt --cm exp/spoofceleb_cm/best_branch.pt \
#     --dataset spoofceleb --out checkpoints/spoofceleb
