"""Training-time waveform augmentation for the ASVspoof5 recipes.

* RawBoost (Tak et al., ICASSP 2022), algorithm 4 = LnL convolutive + ISD
  impulsive + SSI coloured additive noise in series.
* Codec augmentation: online opus at 16 kHz / 8 kHz and 16 -> 8 -> 16 kHz
  bandwidth reduction (torchaudio + FFmpeg), plus offline Speex files written
  by ``prepare_codec_augmentation.py``.

Both act on the raw (1, N) waveform, before cropping and normalization.
"""

import os
import random
import warnings
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from scipy import signal

warnings.filterwarnings("ignore", message=".*AudioEffector.*deprecated.*")
warnings.filterwarnings("ignore", message=".*CodecConfig.*deprecated.*")
warnings.filterwarnings("ignore", message=".*StreamingMedia.*deprecated.*")


# --------------------------------------------------------------------------- #
# RawBoost
#
# Adapted from the reference implementation by Hemlata Tak, Madhu Kamble,
# Jose Patino, Massimiliano Todisco and Nicholas Evans:
#   "RawBoost: A Raw Data Boosting and Augmentation Method applied to Automatic
#   Speaker Verification Anti-Spoofing", Proc. ICASSP 2022, pp. 6382-6386.
#   https://github.com/TakHemlata/RawBoost-antispoofing
# The signal processing and the order of random draws are unchanged.
# --------------------------------------------------------------------------- #
def _rand_range(x1, x2, integer):
    y = np.random.uniform(low=x1, high=x2, size=(1,))[0]
    return int(y) if integer else y


def _norm_wav(x, always):
    if always or np.amax(abs(x)) > 1:
        x = x / np.amax(abs(x))
    return x


def _gen_notch_coeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs):
    b = 1
    for _ in range(nBands):
        fc = _rand_range(minF, maxF, 0)
        bw = _rand_range(minBW, maxBW, 0)
        c = _rand_range(minCoeff, maxCoeff, 1)
        if c / 2 == int(c / 2):
            c = c + 1
        f1 = fc - bw / 2
        f2 = fc + bw / 2
        if f1 <= 0:
            f1 = 1 / 1000
        if f2 >= fs / 2:
            f2 = fs / 2 - 1 / 1000
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs), b)
    G = _rand_range(minG, maxG, 0)
    _, h = signal.freqz(b, 1, fs=fs)
    return pow(10, G / 20) * b / np.amax(abs(h))


def _filter_fir(x, b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    return y[int(N / 2):int(y.shape[0] - N / 2)]


def lnl_convolutive_noise(x, N_f, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG,
                          minBiasLinNonLin, maxBiasLinNonLin, fs):
    """Linear and non-linear convolutive noise."""
    y = np.zeros(x.shape[0])
    for i in range(N_f):
        if i == 1:
            minG = minG - minBiasLinNonLin
            maxG = maxG - maxBiasLinNonLin
        b = _gen_notch_coeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
        y = y + _filter_fir(np.power(x, (i + 1)), b)
    y = y - np.mean(y)
    return _norm_wav(y, 0)


def isd_additive_noise(x, P, g_sd):
    """Impulsive signal-dependent noise."""
    beta = _rand_range(0, P, 0)
    y = x.copy()
    x_len = x.shape[0]
    n = int(x_len * (beta / 100))
    p = np.random.permutation(x_len)[:n]
    f_r = np.multiply(((2 * np.random.rand(p.shape[0])) - 1), ((2 * np.random.rand(p.shape[0])) - 1))
    r = g_sd * x[p] * f_r
    y[p] = x[p] + r
    return _norm_wav(y, 0)


def ssi_additive_noise(x, SNRmin, SNRmax, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs):
    """Stationary signal-independent (coloured) additive noise."""
    noise = np.random.normal(0, 1, x.shape[0])
    b = _gen_notch_coeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
    noise = _filter_fir(noise, b)
    noise = _norm_wav(noise, 1)
    SNR = _rand_range(SNRmin, SNRmax, 0)
    noise = noise / np.linalg.norm(noise, 2) * np.linalg.norm(x, 2) / 10.0 ** (0.05 * SNR)
    return x + noise


def rawboost(x: np.ndarray, sr: int, algo: int = 4, N_f=5, nBands=5, minF=20, maxF=8000, minBW=100,
             maxBW=1000, minCoeff=10, maxCoeff=100, minG=0, maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20,
             P=10, g_sd=2, SNRmin=10, SNRmax=40) -> np.ndarray:
    """Apply RawBoost to a 1-D waveform.

    algo: 1 = LnL convolutive, 2 = ISD impulsive, 3 = SSI coloured additive,
    4 = 1+2+3 in series, 5 = 1+2, 6 = 1+3, 7 = 2+3, 8 = 1 || 2 in parallel,
    anything else = unchanged.
    """
    lnl = dict(N_f=N_f, nBands=nBands, minF=minF, maxF=maxF, minBW=minBW, maxBW=maxBW, minCoeff=minCoeff,
               maxCoeff=maxCoeff, minG=minG, maxG=maxG, minBiasLinNonLin=minBiasLinNonLin,
               maxBiasLinNonLin=maxBiasLinNonLin, fs=sr)
    ssi = dict(SNRmin=SNRmin, SNRmax=SNRmax, nBands=nBands, minF=minF, maxF=maxF, minBW=minBW, maxBW=maxBW,
               minCoeff=minCoeff, maxCoeff=maxCoeff, minG=minG, maxG=maxG, fs=sr)
    if algo == 1:
        x = lnl_convolutive_noise(x, **lnl)
    elif algo == 2:
        x = isd_additive_noise(x, P, g_sd)
    elif algo == 3:
        x = ssi_additive_noise(x, **ssi)
    elif algo == 4:
        x = lnl_convolutive_noise(x, **lnl)
        x = isd_additive_noise(x, P, g_sd)
        x = ssi_additive_noise(x, **ssi)
    elif algo == 5:
        x = lnl_convolutive_noise(x, **lnl)
        x = isd_additive_noise(x, P, g_sd)
    elif algo == 6:
        x = lnl_convolutive_noise(x, **lnl)
        x = ssi_additive_noise(x, **ssi)
    elif algo == 7:
        x = isd_additive_noise(x, P, g_sd)
        x = ssi_additive_noise(x, **ssi)
    elif algo == 8:
        x = _norm_wav(lnl_convolutive_noise(x, **lnl) + isd_additive_noise(x, P, g_sd), 0)
    return x


# --------------------------------------------------------------------------- #
# Codec augmentation
# --------------------------------------------------------------------------- #
# Sampling weight of each offline condition (sub-directory of --codec_aug_dir);
# narrowband and low-quality Speex are drawn more often. Unknown names get 1.0.
OFFLINE_WEIGHTS = {
    "speex_nb_q0": 6.0,
    "speex_nb_q2": 5.0,
    "speex_nb_q5": 3.0,
    "speex_nb_q8": 2.0,
    "speex_wb_q0": 2.0,
    "speex_wb_q2": 1.5,
    "speex_wb_q5": 1.0,
    "speex_wb_q8": 1.0,
}

# Online codec pools: (encoder, container, min bit rate, max bit rate)
ONLINE_CODECS_16K = [("libopus", "ogg", 6_000, 30_000)]
ONLINE_CODECS_8K = [("libopus", "ogg", 4_000, 20_000)]


class CodecAugmentation:
    """Random codec / channel simulation applied with probability ``prob``.

    When applied, one branch is drawn:

    * 40 %: an offline Speex version of the same file (``<codec_aug_dir>/<condition>/<file_id>.flac``,
      condition drawn with :data:`OFFLINE_WEIGHTS`); if no offline file is
      available, the 8 kHz opus branch is used instead.
    * 40 %: 8 kHz branch: opus at 4-20 kbit/s on the 8 kHz-resampled signal
      (70 %) or plain 16 -> 8 -> 16 kHz bandwidth reduction (30 %).
    * 20 %: opus at 6-30 kbit/s at 16 kHz.

    Bit rates are drawn from a Beta(1.5, 4) distribution (biased toward low
    rates). The output always has the input's shape. An offline file replaces
    the input completely, so augmentation applied earlier (RawBoost) is lost
    on that branch. Online codecs need torchaudio's FFmpeg integration
    (``torchaudio.io.AudioEffector``); codecs that fail a start-up probe are
    skipped.
    """

    def __init__(self, prob: float = 0.35, codec_aug_dir: Optional[str] = None):
        self.prob = prob
        self.verified_16k = self._probe(ONLINE_CODECS_16K, 16000)
        self.verified_8k = self._probe(ONLINE_CODECS_8K, 8000)
        self.offline_dirs: List[str] = []
        self.offline_weights: List[float] = []
        if codec_aug_dir:
            if not os.path.isdir(codec_aug_dir):
                raise FileNotFoundError(f"codec_aug_dir not found: {codec_aug_dir}")
            for name in sorted(os.listdir(codec_aug_dir)):
                path = os.path.join(codec_aug_dir, name)
                if os.path.isdir(path):
                    self.offline_dirs.append(path)
                    self.offline_weights.append(OFFLINE_WEIGHTS.get(name, 1.0))

    def describe(self) -> str:
        online = [f"{e}@16k" for e, *_ in self.verified_16k] + [f"{e}@8k" for e, *_ in self.verified_8k]
        offline = [f"{os.path.basename(d)}(w={w})" for d, w in zip(self.offline_dirs, self.offline_weights)]
        return f"prob={self.prob} online={online or 'none'} offline={offline or 'none'}"

    # -- primitives -------------------------------------------------------- #
    @staticmethod
    def _encode_decode(wav_tc: torch.Tensor, sr: int, encoder: str, fmt: str, bitrate: int) -> torch.Tensor:
        from torchaudio.io import AudioEffector, CodecConfig

        eff = AudioEffector(format=fmt, encoder=encoder, codec_config=CodecConfig(bit_rate=bitrate))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return eff.apply(wav_tc, sr)

    @classmethod
    def _probe(cls, pool, sr) -> List[Tuple[str, str, int, int]]:
        ok = []
        test = torch.zeros(sr, 1)
        for encoder, fmt, lo, hi in pool:
            try:
                out = cls._encode_decode(test, sr, encoder, fmt, (lo + hi) // 2)
                if out is not None and out.numel() > 0:
                    ok.append((encoder, fmt, lo, hi))
            except Exception:
                pass
        return ok

    @staticmethod
    def _low_biased_bitrate(lo: int, hi: int) -> int:
        return int(lo + np.random.beta(1.5, 4.0) * (hi - lo))

    @staticmethod
    def _resample(wav: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
        return torchaudio.functional.resample(wav, orig_sr, new_sr)

    @staticmethod
    def _match_length(wav: torch.Tensor, n: int) -> torch.Tensor:
        if wav.shape[-1] >= n:
            return wav[..., :n]
        return torch.nn.functional.pad(wav, (0, n - wav.shape[-1]))

    # -- branches (input and output: (1, N) at 16 kHz; output length may differ) -- #
    def _opus_16k(self, wav: torch.Tensor) -> torch.Tensor:
        enc, fmt, lo, hi = random.choice(self.verified_16k)
        out = self._encode_decode(wav.T, 16000, enc, fmt, self._low_biased_bitrate(lo, hi))
        return out.T

    def _opus_8k(self, wav: torch.Tensor) -> torch.Tensor:
        enc, fmt, lo, hi = random.choice(self.verified_8k)
        bitrate = self._low_biased_bitrate(lo, hi)
        wav_8k = self._resample(wav, 16000, 8000)
        out = self._encode_decode(wav_8k.T, 8000, enc, fmt, bitrate)
        return self._resample(out.T, 8000, 16000)

    def _bandwidth_reduction(self, wav: torch.Tensor) -> torch.Tensor:
        return self._resample(self._resample(wav, 16000, 8000), 8000, 16000)

    def _offline(self, file_id: str) -> Optional[torch.Tensor]:
        chosen = random.choices(self.offline_dirs, weights=self.offline_weights, k=1)[0]
        path = os.path.join(chosen, f"{file_id}.flac")
        if not os.path.exists(path):
            return None
        try:
            return torchaudio.load(path)[0][:1]
        except Exception:
            return None

    def __call__(self, wav: torch.Tensor, file_id: Optional[str] = None) -> torch.Tensor:
        """(1, N) 16 kHz waveform -> augmented (1, N) waveform."""
        if random.random() > self.prob:
            return wav
        n = wav.shape[-1]
        out = wav
        try:
            r = random.random()
            if r < 0.40 and file_id and self.offline_dirs:
                out = self._offline(file_id)
                if out is None:
                    if self.verified_8k:
                        out = self._opus_8k(wav)
                    elif self.verified_16k:
                        out = self._opus_16k(wav)
                    else:
                        out = wav
            elif r < 0.80:
                if self.verified_8k and random.random() < 0.7:
                    out = self._opus_8k(wav)
                else:
                    out = self._bandwidth_reduction(wav)
            elif self.verified_16k:
                out = self._opus_16k(wav)
        except Exception:
            out = wav  # a failed encode leaves the sample unchanged
        return self._match_length(out, n).reshape(wav.shape)
