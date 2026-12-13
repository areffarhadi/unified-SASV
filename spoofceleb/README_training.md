# Training on SpoofCeleb

The two branches of the Unified Shared Encoder are trained independently on top of the
same frozen W2V-BERT 2.0 encoder and merged afterwards:

| Branch | Script | Training data | Validation / model selection |
|---|---|---|---|
| ASV | `train_asv.py` | VoxCeleb2 (dev + test) + SpoofCeleb `train` (bona fide only) | SpoofCeleb `development` bona fide speaker pairs (EER, selects the checkpoint); VoxCeleb1-O (EER, reported only) |
| CM | `train_cm.py` | SpoofCeleb `train` (bona fide + spoof) | SpoofCeleb `development` (CM EER of P(bona fide), selects the checkpoint) |

In both scripts only the branch parameters (prompts and head) are optimized (plus the
ArcFace class weights for ASV); the backbone receives no updates and stays in eval mode.
Every argument defaults to the value used to train the released `spoofceleb` checkpoint.
One branch at batch size 8 fits on a single 24 GB GPU.

## 1. Data

### SpoofCeleb

The official release, unchanged:

```
SpoofCeleb/
├── flac/
│   ├── train/{a00,a01,...,a10}/<speaker>/<utt>.flac
│   ├── development/{a00,a06,...}/<speaker>/<utt>.flac
│   └── evaluation/{a00,a15,...}/<speaker>/<utt>.flac
├── metadata/{train,development,evaluation}.csv    # file,speaker,attack (a00 = bona fide)
└── protocol/*.csv                                 # SASV / SDD protocols (used by evaluate.py)
```

Training reads `flac/train` + `metadata/train.csv`, validation reads
`flac/development` + `metadata/development.csv`.

### VoxCeleb (ASV branch only)

* **VoxCeleb2**, dev and test, converted to 16 kHz mono WAV and placed under **one** root
  (`<speaker>/<session>/<utt>.wav`, 6,112 speakers). The official release ships AAC
  (`.m4a`); convert e.g. with `ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav`. If dev and
  test live in separate folders, symlink the speaker folders of both into one directory:

  ```bash
  mkdir -p /path/to/voxceleb2/wav
  ln -s /path/to/voxceleb2/dev/wav/id* /path/to/voxceleb2/test/wav/id* /path/to/voxceleb2/wav/
  ```

* **VoxCeleb1** WAV files (`<speaker>/<session>/<utt>.wav`) and the cleaned
  VoxCeleb1-O trial list `veri_test2.txt` (`<1|0> <enroll> <test>`), used for validation.

## 2. Data preparation

`prepare_voxceleb.py` writes the VoxCeleb lists (`run_train_asv.sh` runs it automatically
when they are missing):

```bash
python spoofceleb/prepare_voxceleb.py \
    --vox2_dir /path/to/voxceleb2/wav \
    --vox1_dir /path/to/voxceleb1/wav \
    --vox1_trials /path/to/voxceleb1/veri_test2.txt \
    --out_dir data/spoofceleb
```

| Output | Content |
|---|---|
| `vox2_train.csv` | `file,speaker,attack` (paths relative to `--vox2_dir`, attack `a00`), sorted by speaker and path |
| `vox1_wav.scp` | `<speaker>/<session>/<utt>.wav <absolute path>` |
| `vox1_O_cleaned.kaldi` | `<enroll> <test> target\|nontarget` |

SpoofCeleb needs no preparation.

## 3. Training

Edit the paths at the top of the launchers (or set them in the environment), then:

```bash
bash spoofceleb/run_train_asv.sh     # -> exp/spoofceleb_asv/
bash spoofceleb/run_train_cm.sh      # -> exp/spoofceleb_cm/
```

or call the scripts directly:

```bash
python spoofceleb/train_asv.py --spoofceleb_dir /path/to/SpoofCeleb \
    --vox2_dir /path/to/voxceleb2/wav --vox2_csv data/spoofceleb/vox2_train.csv \
    --vox1_wav_scp data/spoofceleb/vox1_wav.scp --vox1_trials data/spoofceleb/vox1_O_cleaned.kaldi \
    --out_dir exp/spoofceleb_asv

python spoofceleb/train_cm.py --spoofceleb_dir /path/to/SpoofCeleb --out_dir exp/spoofceleb_cm
```

Select the GPU with `CUDA_VISIBLE_DEVICES` (launchers: `GPU=1 bash ...`). Arguments
given to a launcher are passed on to its training script.

### What the recipes do

All utterances are loaded at 16 kHz, cut to their first 64,600 samples (~4 s; shorter
ones are repeated) and normalized to zero mean and unit variance.

**ASV branch** (`train_asv.py`)

* 6 regular + 4 wavelet prompt tokens per layer (prompt dropout 0.1); MHFA head over all
  24 layers with 8 heads, compression 128, 256-d embedding, refiner bottleneck 128,
  head dropout 0.1.
* ArcFace (margin 0.3, scale 30) over all training speakers; SpoofCeleb speaker indices
  are placed after the VoxCeleb2 ones.
* Augmentation: with probability 1/5 each, additive Gaussian noise with standard deviation
  0.005 or 0.01 is added to the normalized waveform; otherwise it is left unchanged
  (`--no-noise_aug` disables it).
* AdamW (lr 1e-4, weight decay 1e-4), cosine annealing to 1e-6 over 20 epochs (stepped
  per epoch), gradient-norm clipping at 1.0, batch size 8, shuffled.
* After each epoch: cosine scoring of 100,000 random pairs (fixed seed 42) of the 7,963
  bona fide SpoofCeleb development utterances, and of the VoxCeleb1-O trials. The lowest
  SpoofCeleb development EER is kept as `best_branch.pt`.

**CM branch** (`train_cm.py`)

* 6 regular + 4 wavelet prompt tokens per layer (prompt dropout 0.1); cross-layer
  attention over all 24 layers (4 heads), attentive temporal pooling (4 heads, 256-d),
  refiner bottleneck 128, 256-d embedding, head dropout 0.2, linear 2-class output
  (class 0 = bona fide, 1 = spoof).
* DSU (resampled feature statistics) on the fused features with probability 0.5 per
  batch during training; no waveform augmentation.
* Loss: cross-entropy with class weights [10, 1] (bona fide, spoof) plus
  `0.1 * max(0, 0.5 - mean per-dimension batch variance of the 256-d embedding)`.
* AdamW (lr 1e-4 constant, weight decay 0.01), gradient-norm clipping at 1.0, batch size 8,
  shuffled, last incomplete batch dropped, 20 epochs.
* After each epoch: CM EER of P(bona fide) on the full SpoofCeleb development set
  (55,741 utterances); the lowest is kept as `best_branch.pt`.

An epoch covers every training utterance (ASV ≈ 1.36 M utterances, CM ≈ 2.54 M), so a
full run takes days; `--resume` continues from `last.pt` after an interruption.

### Outputs (`--out_dir`)

| File | Content |
|---|---|
| `best_branch.pt` | `{"branch": "asv"\|"cm", "config": <ASVBranch/CMBranch kwargs>, "state_dict", "epoch", "metric"}`; `metric` is the selection EER in % |
| `last.pt` | branch (+ ArcFace), optimizer (+ scheduler) state of the last epoch, for `--resume` |
| `metrics.jsonl` | one line per epoch: learning rate, training loss / accuracy, validation EERs |
| `train.log` | training log |
| `args.json` | arguments of the latest run |

### Quick test

`--limit_train_batches N` stops every epoch after N batches and `--limit_val_items N`
validates on N utterances spread over each validation list:

```bash
python spoofceleb/train_cm.py --spoofceleb_dir /path/to/SpoofCeleb --out_dir /tmp/cm_test \
    --num_epochs 2 --limit_train_batches 10 --limit_val_items 128 --log_interval 2
```

## 4. Building the unified checkpoint

Merge the two best branches into one `config.json` + `model.safetensors`:

```bash
python tools/build_checkpoint.py \
    --asv exp/spoofceleb_asv/best_branch.pt \
    --cm  exp/spoofceleb_cm/best_branch.pt \
    --dataset spoofceleb --out checkpoints/spoofceleb
```

The result loads with `UnifiedSASV.from_pretrained("checkpoints/spoofceleb")` and can be
evaluated with `spoofceleb/evaluate.py --model checkpoints/spoofceleb`.
