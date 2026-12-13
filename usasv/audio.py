"""Audio loading used for training and evaluation."""

import torch
import torchaudio

SAMPLE_RATE = 16000
NUM_SAMPLES = 64600  # ~4 s at 16 kHz


def normalize(waveform: torch.Tensor) -> torch.Tensor:
    """Zero mean, unit variance."""
    waveform = waveform - waveform.mean()
    return waveform / torch.sqrt(waveform.var() + 1e-7)


def pad_or_crop(waveform: torch.Tensor, num_samples: int = NUM_SAMPLES) -> torch.Tensor:
    """Keep the first ``num_samples`` samples; shorter signals are repeated to fill."""
    waveform = waveform.reshape(-1)
    n = waveform.shape[0]
    if n >= num_samples:
        return waveform[:num_samples]
    return waveform.repeat(num_samples // n + 1)[:num_samples]


def load_audio(path: str, num_samples: int = NUM_SAMPLES) -> torch.Tensor:
    """Load a mono 16 kHz file -> fixed-length, normalized (num_samples,) tensor."""
    waveform, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    waveform = waveform.mean(dim=0) if waveform.dim() == 2 else waveform
    return normalize(pad_or_crop(waveform, num_samples))
