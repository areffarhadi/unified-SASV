"""ASVspoof5 protocols and datasets for the ASV and CM training recipes.

Protocol formats (whitespace separated):

* ``ASVspoof5.train.tsv`` / ``ASVspoof5.dev.track_1.tsv``::

      SPEAKER  FILE_ID  GENDER  -  -  -  CODEC_COND  ATTACK  LABEL  -
      T_3734   T_0000000011  F  -  -  -  -  bonafide  bonafide  -

* ``ASVspoof5.dev.track_2.enroll.tsv``::  SPEAKER  UTT_1,UTT_2,UTT_3
* ``ASVspoof5.dev.track_2.trial.tsv``::   SPEAKER  TEST_UTT  GENDER  CONDITION  LABEL

Audio is read from ``<audio_dir>/<FILE_ID>.flac`` (16 kHz).
"""

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

from augment import CodecAugmentation, rawboost
from usasv.audio import normalize, pad_or_crop

CM_LABELS = {"bonafide": 1, "spoof": 0}  # class index 1 = bona fide


def _read_rows(path: str, min_cols: int) -> List[List[str]]:
    with open(path) as f:
        return [p for p in (line.split() for line in f) if len(p) >= min_cols]


def _exists(audio_dir: str, file_id: str) -> bool:
    return os.path.exists(os.path.join(audio_dir, f"{file_id}.flac"))


def asv_train_items(protocol: str, audio_dir: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Bona fide utterances of the training protocol with speaker class indices.

    Speakers are numbered in order of first appearance. Returns
    ``([(file_id, speaker_index)], speakers)``.
    """
    items, speakers, index = [], [], {}
    for p in _read_rows(protocol, 9):
        speaker, file_id, label = p[0], p[1], p[8]
        if label != "bonafide" or not _exists(audio_dir, file_id):
            continue
        if speaker not in index:
            index[speaker] = len(speakers)
            speakers.append(speaker)
        items.append((file_id, index[speaker]))
    return items, speakers


def cm_items(protocol: str, audio_dir: str) -> List[Tuple[str, int]]:
    """``[(file_id, label)]`` with label 1 = bona fide, 0 = spoof."""
    return [(p[1], CM_LABELS[p[8]]) for p in _read_rows(protocol, 9)
            if p[8] in CM_LABELS and _exists(audio_dir, p[1])]


def read_enrollment(path: str) -> Dict[str, List[str]]:
    """Track 2 enrollment: ``{speaker: [utterance ids]}``."""
    return {p[0]: p[1].split(",") for p in _read_rows(path, 2)}


def read_bonafide_trials(path: str) -> List[Tuple[str, str, bool]]:
    """Track 2 trials with a bona fide test utterance: ``[(speaker, test_utt, is_target)]``."""
    return [(p[0], p[1], p[4] == "target") for p in _read_rows(path, 5)
            if p[3] == "bonafide" and p[4] in ("target", "nontarget")]


def even_subset(items: Sequence, n: Optional[int]) -> List:
    """``n`` items evenly spaced over ``items`` (all items if ``n`` is None or too large)."""
    if not n or n >= len(items):
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, n).astype(int)]


class TrainAugmentation:
    """RawBoost, then codec augmentation, on the raw (1, N) waveform."""

    def __init__(self, rawboost_algo: int = 4, codec_aug_prob: float = 0.35, codec_aug_dir: Optional[str] = None):
        self.rawboost_algo = rawboost_algo
        self.codec = CodecAugmentation(codec_aug_prob, codec_aug_dir) if codec_aug_prob > 0 else None

    def describe(self) -> str:
        codec = self.codec.describe() if self.codec else "off"
        return f"RawBoost algo={self.rawboost_algo or 'off'}; codec augmentation: {codec}"

    def __call__(self, wav: torch.Tensor, sr: int, file_id: str) -> torch.Tensor:
        if self.rawboost_algo:
            wav = torch.as_tensor(rawboost(wav[0].numpy(), sr, self.rawboost_algo), dtype=torch.float32)[None]
        if self.codec is not None:
            wav = self.codec(wav, file_id=file_id)
        return wav


class ASVspoof5Audio(Dataset):
    """``(file_id, target)`` items -> ``(waveform, target)``.

    The waveform is the first ``num_samples`` samples (repeated if shorter),
    normalized to zero mean and unit variance; ``augment`` (training only) is
    applied to the full utterance before cropping.
    """

    def __init__(self, items: Sequence[Tuple[str, object]], audio_dir: str, num_samples: int = 64600,
                 augment: Optional[Callable] = None):
        self.items = list(items)
        self.audio_dir = audio_dir
        self.num_samples = num_samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        file_id, target = self.items[idx]
        wav, sr = torchaudio.load(os.path.join(self.audio_dir, f"{file_id}.flac"))
        if self.augment is not None:
            wav = self.augment(wav, sr, file_id)
        return normalize(pad_or_crop(wav, self.num_samples)), target
