# Unified Shared Encoder for Spoofing-Aware Speaker Verification

Official code and checkpoints for

> **Unified Shared Encoder in Spoof-Aware Speaker Verification with Hybrid Wavelet Prompt Tuning**
> Aref Farhadipour, Srikanth Madikeri, Teodora Vukovic, Volker Dellwo, Petr Motlicek
> IEEE SLT 2026 · [arXiv:2610.08845](https://arxiv.org/abs/2610.08845)

**Checkpoints:** [huggingface.co/areffarhadi/unified-SASV](https://huggingface.co/areffarhadi/unified-SASV)

A single **frozen W2V-BERT 2.0** encoder is shared by two task branches. Each branch
steers the encoder with its own **hybrid wavelet prompts** (regular prompts plus
prompts passed through a Haar DWT) injected into all 24 Conformer layers, and has
its own lightweight head:

| Branch | Prompts | Layer aggregation | Head | Loss |
|---|---|---|---|---|
| ASV | regular + wavelet, all 24 layers | separate softmax-weighted sums for keys and values | MHFA attentive pooling → Refiner → 256-d embedding | ArcFace (m = 0.3, s = 30) |
| CM  | regular + wavelet, all 24 layers | 4-head cross-layer attention | DSU → 4-head attentive pooling → Refiner → 256-d → 2 classes | weighted cross-entropy |

The branches are trained independently with the backbone frozen and are combined only
at inference by a parameter-free rule:

```
s_SASV = sigmoid( cos(e_enroll, e_test) ) · P(bona fide | test)
```

## Released checkpoints

Each checkpoint holds both heads (ASV + CM) and their prompts; the backbone is loaded
from [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0).

| Checkpoint | ASV branch | CM branch | Trainable params |
|---|---|---|---|
| [`spoofceleb`](https://huggingface.co/areffarhadi/unified-SASV/tree/main/spoofceleb) | 6 + 4 prompt tokens/layer, trained on VoxCeleb2 + SpoofCeleb train | 6 + 4 prompt tokens/layer, trained on SpoofCeleb train | 0.97M + 5.50M |
| [`asvspoof5`](https://huggingface.co/areffarhadi/unified-SASV/tree/main/asvspoof5) | 15 + 8 prompt tokens/layer, trained on ASVspoof5 train | 6 + 4 prompt tokens/layer, trained on ASVspoof5 train (RawBoost + codec augmentation) | 1.29M + 5.50M |

## Installation

```bash
git clone https://github.com/areffarhadi/unified-SASV.git
cd unified-SASV
pip install -r requirements.txt   # or: pip install -e .
```

## Quick start

Score one trial (the checkpoint is downloaded from the Hugging Face Hub):

```bash
python inference.py --checkpoint spoofceleb --enroll enroll.flac --test test.flac
python inference.py --checkpoint asvspoof5  --enroll e1.flac e2.flac e3.flac --test test.flac
```

From Python:

```python
import torch
from usasv import UnifiedSASV, load_audio, sasv_score

model = UnifiedSASV.from_pretrained("areffarhadi/unified-SASV", subfolder="spoofceleb", device="cuda")
wavs = torch.stack([load_audio("enroll.flac"), load_audio("test.flac")]).cuda()   # 16 kHz, first 64,600 samples
with torch.no_grad():
    out = model(wavs)
asv = out["asv_embedding"][0] @ out["asv_embedding"][1]    # cosine similarity
cm = out["bonafide_prob"][1]                               # P(bona fide) of the test utterance
print(float(asv), float(cm), float(sasv_score(asv, cm)))   # higher SASV score = accept
```

`model(wavs)` returns the L2-normalized ASV embeddings, the CM logits and the bona fide
probabilities for a batch of waveforms; the backbone runs once for feature extraction
and once per branch through its Conformer layers.

## Evaluation

### SpoofCeleb

Expects the official SpoofCeleb release (`flac/{train,development,evaluation}`,
`metadata/*.csv`, `protocol/sasv_*_evaluation_protocol.csv`).

```bash
python spoofceleb/evaluate.py --data_root /path/to/SpoofCeleb --split evaluation --out_dir exp/eval_spoofceleb
# or, splitting the extraction over several GPUs:
GPUS="0 1 2 3" bash spoofceleb/run_eval.sh      # set DATA_ROOT inside the script
```

Every trial of `sasv_evaluation_evaluation_protocol.csv` is scored. The script reports
SASV-EER, SV-EER (target vs non-target), SPF-EER (target vs spoof), min a-DCF and CM-EER
(per utterance over `metadata/evaluation.csv`), and writes per-trial scores to
`sasv_scores.tsv`.

### ASVspoof5 (Track 2)

Expects the ASVspoof5 eval audio (`flac_E_eval`) and the Track 2 protocols.

```bash
python asvspoof5/evaluate.py \
    --audio_dir /path/to/ASVspoof5/flac_E_eval \
    --enroll /path/to/ASVspoof5.eval.track_2.enroll.tsv \
    --trials /path/to/ASVspoof5.eval.track_2.trial.tsv \
    --out_dir exp/eval_asvspoof5
# ~500k utterances: split the extraction over several GPUs
GPUS="0 1 2 3" bash asvspoof5/run_eval.sh       # set ASVSPOOF5 inside the script
```

The ASV score of a trial is the mean cosine similarity between the test utterance and the
speaker's enrollment utterances. CM-EER uses the CM score of the test utterance of every
trial (bona fide vs spoof).

min a-DCF uses C_miss = 1, C_fa = 10, π_tar = 0.9405, π_non = 0.0095, π_spf = 0.05 for both
datasets. Pass `--model /path/to/checkpoint_dir` to either script to evaluate your own
checkpoint.

## Training

Each branch is trained on its own; `tools/build_checkpoint.py` then merges the two
branch checkpoints into one unified checkpoint (`config.json` + `model.safetensors`).

* SpoofCeleb recipe: [`spoofceleb/README_training.md`](spoofceleb/README_training.md)
* ASVspoof5 recipe: [`asvspoof5/README_training.md`](asvspoof5/README_training.md)

```bash
bash spoofceleb/run_train_asv.sh
bash spoofceleb/run_train_cm.sh
python tools/build_checkpoint.py --asv exp/spoofceleb_asv/best_branch.pt \
    --cm exp/spoofceleb_cm/best_branch.pt --dataset spoofceleb --out checkpoints/spoofceleb
```

## Repository layout

```
usasv/                 shared model code
  frontend.py          frozen W2V-BERT 2.0 with deep prompt injection
  prompts.py           hybrid (regular + Haar-wavelet) prompts
  heads.py             MHFA (ASV), cross-layer attention + DSU + attentive pooling (CM)
  model.py             ASVBranch, CMBranch, UnifiedSASV (save/load)
  fusion.py            s_SASV = sigmoid(s_ASV) * P(bona fide)
  metrics.py           EER, min a-DCF
  inference.py         batched / sharded embedding and CM-score extraction
spoofceleb/            SpoofCeleb recipe: data, training, evaluation
asvspoof5/             ASVspoof5 recipe: data, augmentation, training, evaluation
tools/build_checkpoint.py   merge ASV + CM branch checkpoints into one model
inference.py           score a single trial
```

## Citation

```bibtex
@inproceedings{farhadipour2026unified,
  title     = {Unified Shared Encoder in Spoof-Aware Speaker Verification with Hybrid Wavelet Prompt Tuning},
  author    = {Farhadipour, Aref and Madikeri, Srikanth and Vukovic, Teodora and Dellwo, Volker and Motlicek, Petr},
  booktitle = {IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  eprint    = {2610.08845},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2610.08845}
}
```

## License

Code and checkpoints are released under the [MIT License](LICENSE). The W2V-BERT 2.0
backbone is distributed by Meta under its own license. SpoofCeleb, ASVspoof5, VoxCeleb,
MUSAN and RIR data are not included and are subject to their own terms.
