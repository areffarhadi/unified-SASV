# Training the unified model on ASVspoof5

The unified model is one frozen W2V-BERT 2.0 encoder shared by two branches
that are trained **independently** and merged afterwards:

| script | branch | data | loss | validation (each epoch) |
|---|---|---|---|---|
| `train_asv.py` | ASV: wavelet prompts + MHFA head | bona fide utterances of `ASVspoof5.train.tsv` (18,797 utts, 400 speakers) | ArcFace over speakers | EER on the bona fide target / non-target trials of the Track 2 dev protocol |
| `train_cm.py` | CM: wavelet prompts + cross-layer attention + attentive pooling head with DSU | all of `ASVspoof5.train.tsv` (182,357 utts, bona fide = class 1, spoof = class 0) | cross-entropy + 0.1 x embedding-variance penalty | EER of P(bona fide) on `ASVspoof5.dev.track_1.tsv` |

Only the branch parameters (and the ArcFace class weights) are optimized; the
backbone is never updated. The epoch with the lowest dev EER is kept. The
default arguments of both scripts are the settings of the released
checkpoint.

## Requirements

* The package requirements (`requirements.txt`).
* Online codec augmentation uses torchaudio's FFmpeg integration
  (`torchaudio.io.AudioEffector`, with `libopus`). It was used with
  torchaudio 2.5.1; recent torchaudio releases deprecate or remove this API.
  Codecs that fail a start-up probe are skipped, and the training log lists
  the codecs that are active (`augmentation: ...`).
* The offline Speex data is written with the `ffmpeg` command-line tool, which
  must be built with `libspeex` (`ffmpeg -encoders | grep speex`).
* One 24 GB GPU per branch (batch size 8, fp32).

## Data layout

Download ASVspoof5 (training, development and evaluation audio, and the
protocols) and arrange it as:

```
ASVspoof5/
├── flac_T/                              T_*.flac       training audio
├── flac_D/                              D_*.flac       development audio (incl. D_A* enrollment)
├── flac_E_eval/                         E_*.flac       evaluation audio (evaluation only)
├── ASVspoof5.train.tsv
├── ASVspoof5.dev.track_1.tsv
├── ASVspoof5.dev.track_2.enroll.tsv
├── ASVspoof5.dev.track_2.trial.tsv
├── ASVspoof5.eval.track_2.enroll.tsv    (evaluation only)
├── ASVspoof5.eval.track_2.trial.tsv     (evaluation only)
└── flac_T_codec_aug/                    created below
```

The `.tsv` files come from the protocol archive (`ASVspoof5_protocols.tar`);
extract them next to the audio folders, or pass their paths explicitly.

## Data preparation: offline Speex copies

Training uses codec augmentation (probability 0.35 per utterance). Opus and
plain band-limiting are applied on the fly, but Speex is read from
pre-encoded copies of the training set:

```bash
python asvspoof5/prepare_codec_augmentation.py \
    --audio_dir  /path/to/ASVspoof5/flac_T \
    --protocol   /path/to/ASVspoof5/ASVspoof5.train.tsv \
    --output_dir /path/to/ASVspoof5/flac_T_codec_aug \
    --num_workers 16
```

This encodes every training file with Speex through ffmpeg and decodes it
back to 16 kHz FLAC, in 8 conditions:

| directory | Speex mode | encoder sample rate | ffmpeg `-quality` | sampling weight |
|---|---|---|---|---|
| `speex_nb_q{0,2,5,8}` | narrowband | 8 kHz | 0 / 2 / 5 / 8 | 6 / 5 / 3 / 2 |
| `speex_wb_q{0,2,5,8}` | wideband | 16 kHz | 0 / 2 / 5 / 8 | 2 / 1.5 / 1 / 1 |

The output takes about 0.5 TB (8 x 182,357 files, written as 24-bit FLAC).
Existing files are skipped, so the script can be re-run after an
interruption. Pass the output directory to the training scripts as
`--codec_aug_dir`.

## Training augmentation

Each training utterance is processed in this order:

1. **RawBoost** algorithm 4 (Tak et al., ICASSP 2022): linear/non-linear
   convolutive noise, impulsive signal-dependent noise and stationary
   coloured noise in series, on the full utterance (`--rawboost_algo`, 0 = off).
2. **Codec augmentation** with probability 0.35 (`--codec_aug_prob`, 0 = off).
   When applied: 40 % an offline Speex copy of the same file (condition drawn
   with the weights above; this replaces the RawBoost output), 40 % an 8 kHz
   channel (opus at 4-20 kbit/s in 70 % of the cases, otherwise plain
   16 -> 8 -> 16 kHz resampling), 20 % opus at 6-30 kbit/s at 16 kHz. Opus bit
   rates are drawn from a Beta(1.5, 4) distribution scaled to the range.
3. The first 64,600 samples (~4 s; shorter utterances are repeated) and
   normalization to zero mean and unit variance.

Validation audio gets step 3 only.

## Training

Edit the dataset path at the top of the launchers, then run each branch on its
own GPU (extra arguments are passed to the Python script):

```bash
CUDA_VISIBLE_DEVICES=0 bash asvspoof5/run_train_asv.sh   # -> exp/asvspoof5_asv
CUDA_VISIBLE_DEVICES=1 bash asvspoof5/run_train_cm.sh    # -> exp/asvspoof5_cm
```

or call the scripts directly:

```bash
python asvspoof5/train_asv.py \
    --train_audio $ASVSPOOF5/flac_T --train_protocol $ASVSPOOF5/ASVspoof5.train.tsv \
    --dev_audio $ASVSPOOF5/flac_D \
    --dev_enroll $ASVSPOOF5/ASVspoof5.dev.track_2.enroll.tsv \
    --dev_trial $ASVSPOOF5/ASVspoof5.dev.track_2.trial.tsv \
    --codec_aug_dir $ASVSPOOF5/flac_T_codec_aug --out_dir exp/asvspoof5_asv

python asvspoof5/train_cm.py \
    --train_audio $ASVSPOOF5/flac_T --train_protocol $ASVSPOOF5/ASVspoof5.train.tsv \
    --dev_audio $ASVSPOOF5/flac_D --dev_protocol $ASVSPOOF5/ASVspoof5.dev.track_1.tsv \
    --codec_aug_dir $ASVSPOOF5/flac_T_codec_aug --out_dir exp/asvspoof5_cm
```

Default hyperparameters:

| | ASV branch (`train_asv.py`) | CM branch (`train_cm.py`) |
|---|---|---|
| prompts per layer (regular + wavelet) | 15 + 8 | 6 + 4 |
| head | MHFA, 8 heads, compression 128, embedding 256, adapter 128, dropout 0.1 | cross-layer attention over layers 1-24 (4 heads), attentive pooling (4 heads, 256), embedding 256, adapter 128, dropout 0.2, DSU p = 0.5 |
| prompt dropout | 0.1 | 0.1 (also in the cross-layer attention) |
| loss | ArcFace, margin 0.3, scale 30 | cross-entropy + 0.1 x max(0, 0.5 - mean embedding variance) |
| optimizer | AdamW, lr 1e-4, weight decay 1e-4 | AdamW, lr 1e-4, weight decay 0.01 |
| schedule | cosine over 20 epochs down to 1e-6 (lr / 100) | cosine over 20 epochs down to 1e-6 |
| batch size, gradient clipping | 8, max norm 1.0 | 8 (incomplete last batch dropped), max norm 1.0 |
| audio | 64,600 samples, RawBoost 4, codec augmentation 0.35 | same |

On an RTX 4090 an epoch takes roughly 20 min of training plus ~12 min of
validation for the ASV branch, and roughly 5 h of training plus ~1 h of
validation for the CM branch.

Each output directory contains:

* `args.json`: the arguments of the run,
* `train.log`: the training log (also printed),
* `best_branch.pt`: the branch with the lowest dev EER,
  `{"branch": "asv" | "cm", "config", "state_dict", "epoch", "metric"}`
  (`metric` = dev EER in %),
* `last.pt`: the state after the latest epoch, including optimizer and
  scheduler; continue an interrupted run with `--resume`.

For a quick functional test add, e.g.,
`--num_epochs 1 --limit_train_batches 20 --limit_val_items 200`
(at most 20 training batches per epoch; validation on 200 evenly spaced dev
trials / utterances).

## Building the unified checkpoint

Merge the two branches into `config.json` + `model.safetensors`:

```bash
python tools/build_checkpoint.py \
    --asv exp/asvspoof5_asv/best_branch.pt \
    --cm  exp/asvspoof5_cm/best_branch.pt \
    --dataset asvspoof5 --out checkpoints/asvspoof5
```

The result loads with `UnifiedSASV.from_pretrained("checkpoints/asvspoof5")`
and can be scored on the Track 2 evaluation protocol with
`asvspoof5/evaluate.py` (see `asvspoof5/run_eval.sh`).
