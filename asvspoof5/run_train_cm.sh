#!/usr/bin/env bash
# Train the CM branch (wavelet prompts + cross-layer attention + attentive
# pooling head with DSU) on ASVspoof5 bona fide vs spoof, validated on the
# Track 1 development set.
#
#   CUDA_VISIBLE_DEVICES=0 bash asvspoof5/run_train_cm.sh
#
# Defaults of train_cm.py are the settings of the released checkpoint.
set -euo pipefail

ASVSPOOF5=/path/to/ASVspoof5                      # flac_T/, flac_D/ and the ASVspoof5.*.tsv protocols
CODEC_AUG_DIR=${CODEC_AUG_DIR:-$ASVSPOOF5/flac_T_codec_aug}  # from prepare_codec_augmentation.py
OUT_DIR=${OUT_DIR:-exp/asvspoof5_cm}

cd "$(dirname "$0")/.."
python asvspoof5/train_cm.py \
  --train_audio "$ASVSPOOF5/flac_T" \
  --train_protocol "$ASVSPOOF5/ASVspoof5.train.tsv" \
  --dev_audio "$ASVSPOOF5/flac_D" \
  --dev_protocol "$ASVSPOOF5/ASVspoof5.dev.track_1.tsv" \
  --codec_aug_dir "$CODEC_AUG_DIR" \
  --out_dir "$OUT_DIR" "$@"

# After the ASV branch is trained as well (run_train_asv.sh), merge both
# branches into one checkpoint that UnifiedSASV.from_pretrained / evaluate.py
# can load:
#
# python tools/build_checkpoint.py \
#   --asv exp/asvspoof5_asv/best_branch.pt \
#   --cm  exp/asvspoof5_cm/best_branch.pt \
#   --dataset asvspoof5 --out checkpoints/asvspoof5
