#!/usr/bin/env bash
# SASV evaluation on SpoofCeleb with the released checkpoint (or a local one).
#
#   bash spoofceleb/run_eval.sh                    # evaluation split, GPU 0
#   GPUS="0 1 2 3" bash spoofceleb/run_eval.sh     # split extraction over 4 GPUs
set -euo pipefail

DATA_ROOT=/path/to/SpoofCeleb             # contains flac/, metadata/, protocol/
MODEL=${MODEL:-areffarhadi/unified-SASV}  # Hugging Face repo id, or a local checkpoint dir
SPLIT=${SPLIT:-evaluation}                # evaluation | development
OUT_DIR=${OUT_DIR:-exp/eval_spoofceleb_${SPLIT}}
GPUS=(${GPUS:-0})

cd "$(dirname "$0")/.."
N=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python spoofceleb/evaluate.py \
    --model "$MODEL" --subfolder spoofceleb --data_root "$DATA_ROOT" --split "$SPLIT" \
    --out_dir "$OUT_DIR" --stage extract --num_shards "$N" --shard_id "$i" &
done
wait
python spoofceleb/evaluate.py --model "$MODEL" --subfolder spoofceleb --data_root "$DATA_ROOT" \
  --split "$SPLIT" --out_dir "$OUT_DIR" --stage score --num_shards "$N"
