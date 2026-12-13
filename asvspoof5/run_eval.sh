#!/usr/bin/env bash
# SASV evaluation on ASVspoof5 Track 2 with the released checkpoint (or a local one).
#
#   GPUS="0 1 2 3" bash asvspoof5/run_eval.sh      # ~500k utterances: use several GPUs
set -euo pipefail

ASVSPOOF5=/path/to/ASVspoof5              # contains flac_E_eval/ and the protocol .tsv files
AUDIO_DIR=$ASVSPOOF5/flac_E_eval
ENROLL=$ASVSPOOF5/ASVspoof5.eval.track_2.enroll.tsv
TRIALS=$ASVSPOOF5/ASVspoof5.eval.track_2.trial.tsv
MODEL=${MODEL:-areffarhadi/unified-SASV}  # Hugging Face repo id, or a local checkpoint dir
OUT_DIR=${OUT_DIR:-exp/eval_asvspoof5_track2}
GPUS=(${GPUS:-0})

cd "$(dirname "$0")/.."
N=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python asvspoof5/evaluate.py \
    --model "$MODEL" --subfolder asvspoof5 --audio_dir "$AUDIO_DIR" --enroll "$ENROLL" --trials "$TRIALS" \
    --out_dir "$OUT_DIR" --stage extract --num_shards "$N" --shard_id "$i" &
done
wait
python asvspoof5/evaluate.py --model "$MODEL" --subfolder asvspoof5 --audio_dir "$AUDIO_DIR" \
  --enroll "$ENROLL" --trials "$TRIALS" --out_dir "$OUT_DIR" --stage score --num_shards "$N"
