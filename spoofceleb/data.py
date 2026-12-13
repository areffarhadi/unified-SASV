"""Datasets for the SpoofCeleb training recipe.

Every utterance is loaded at 16 kHz, cut to its first ``num_samples`` samples
(shorter signals are repeated) and normalized to zero mean / unit variance,
exactly as at inference time (:mod:`usasv.audio`).

List formats
------------
* SpoofCeleb ``metadata/{train,development,evaluation}.csv`` and the VoxCeleb2
  list written by ``prepare_voxceleb.py``: header ``file,speaker,attack``, one
  utterance per line; ``file`` is relative to the audio root and attack ``a00``
  is bona fide.
* Kaldi ``wav.scp`` (``<utt-id> <path>``) and trials
  (``<enroll-id> <test-id> target|nontarget``) for VoxCeleb1 validation.
"""

import csv
import os
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, Subset

from usasv.audio import NUM_SAMPLES, SAMPLE_RATE, normalize, pad_or_crop

BONAFIDE = "a00"


def load_waveform(path: str, num_samples: int = NUM_SAMPLES) -> torch.Tensor:
    """Read a file -> mono 16 kHz, fixed-length, normalized (num_samples,) tensor."""
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return normalize(pad_or_crop(wav.mean(dim=0), num_samples))


def read_utterance_list(csv_path: str) -> List[Tuple[str, str, str]]:
    """``file,speaker,attack`` CSV (with header) -> [(file, speaker, attack), ...]."""
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    return [tuple(r) for r in rows[1:] if len(r) == 3]


def utt_id(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def strip_wav(key: str) -> str:
    return key[:-4] if key.endswith(".wav") else key


def evenly_spaced_subset(dataset: Dataset, limit: Optional[int]) -> Dataset:
    """At most ``limit`` items spread over the whole list (lists are sorted by attack/speaker)."""
    if not limit or limit >= len(dataset):
        return dataset
    return Subset(dataset, np.unique(np.linspace(0, len(dataset) - 1, limit).round().astype(int)).tolist())


class GaussianNoise:
    """Training-time noise augmentation of the ASV branch.

    Applied to the normalized, fixed-length waveform. Draws one of five equally
    likely options: no change, additive white Gaussian noise with std 0.005,
    with std 0.01, and two more no-change options.
    """

    STDS = (None, 0.005, 0.01, None, None)

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        std = self.STDS[random.randint(0, len(self.STDS) - 1)]
        return wav if std is None else wav + torch.randn_like(wav) * std


class SpeakerDataset(Dataset):
    """Bona fide utterances labelled with a speaker index (ASV training / validation).

    Speaker indices follow the order of first appearance in the list and are
    shifted by ``speaker_offset`` so several corpora can share one classifier.
    Returns ``(waveform, utt_id, speaker_index)``.
    """

    def __init__(self, audio_root: str, csv_path: str, num_samples: int = NUM_SAMPLES,
                 augment=None, speaker_offset: int = 0):
        self.audio_root = audio_root
        self.num_samples = num_samples
        self.augment = augment
        self.speaker_to_index: Dict[str, int] = {}
        self.items: List[Tuple[str, int]] = []
        for path, speaker, attack in read_utterance_list(csv_path):
            if attack != BONAFIDE:
                continue
            idx = self.speaker_to_index.setdefault(speaker, len(self.speaker_to_index))
            self.items.append((path, idx + speaker_offset))

    @property
    def num_speakers(self) -> int:
        return len(self.speaker_to_index)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, speaker = self.items[i]
        wav = load_waveform(os.path.join(self.audio_root, path), self.num_samples)
        if self.augment is not None:
            wav = self.augment(wav)
        return wav, utt_id(path), speaker


class SpoofDataset(Dataset):
    """All utterances of a SpoofCeleb split with label 0 = bona fide (``a00``), 1 = spoof.

    Returns ``(waveform, utt_id, label)``.
    """

    def __init__(self, audio_root: str, csv_path: str, num_samples: int = NUM_SAMPLES):
        self.audio_root = audio_root
        self.num_samples = num_samples
        self.items = [(path, 0 if attack == BONAFIDE else 1) for path, _, attack in read_utterance_list(csv_path)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        return load_waveform(os.path.join(self.audio_root, path), self.num_samples), utt_id(path), label


class WavScpDataset(Dataset):
    """Kaldi ``wav.scp`` -> ``(waveform, utt_id)``; ids are stored without a ``.wav`` suffix.

    ``keep`` restricts the list to the given ids (e.g. the utterances of a trial list).
    """

    def __init__(self, wav_scp: str, num_samples: int = NUM_SAMPLES, keep: Optional[Set[str]] = None):
        self.num_samples = num_samples
        self.items = []
        with open(wav_scp) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and (keep is None or strip_wav(parts[0]) in keep):
                    self.items.append((strip_wav(parts[0]), parts[1]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        key, path = self.items[i]
        return load_waveform(path, self.num_samples), key


def read_trials(path: str) -> List[Tuple[str, str, bool]]:
    """Kaldi trials -> [(enroll, test, is_target), ...] with ``.wav`` suffixes removed."""
    trials = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                trials.append((strip_wav(parts[0]), strip_wav(parts[1]), parts[2] == "target"))
    return trials


def sample_pairs(num_items: int, max_pairs: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Index pairs (i < j) used to score speaker validation without a trial list.

    All pairs if there are at most ``max_pairs`` of them, otherwise ``max_pairs``
    distinct pairs drawn uniformly (the same pairs as
    ``np.random.seed(seed); np.random.choice(n_pairs, max_pairs, replace=False)``
    over ``np.triu_indices(num_items, k=1)``).
    """
    total = num_items * (num_items - 1) // 2
    if total <= max_pairs:
        return np.triu_indices(num_items, k=1)
    flat = np.random.RandomState(seed).choice(total, max_pairs, replace=False)
    # map flat indices of the row-major upper triangle back to (i, j) without materializing it
    row_len = np.arange(num_items - 1, -1, -1)
    row_start = np.concatenate(([0], np.cumsum(row_len)[:-1]))
    i = np.searchsorted(row_start, flat, side="right") - 1
    j = flat - row_start[i] + i + 1
    return i, j

