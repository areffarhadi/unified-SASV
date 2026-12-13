"""Parameter-free SASV score: s_SASV = sigmoid(s_ASV) * P(bona fide)."""

import numpy as np
import torch


def sasv_score(asv_score, bonafide_prob):
    """Combine the ASV cosine score with the CM bona fide posterior of the test utterance."""
    if isinstance(asv_score, torch.Tensor):
        return torch.sigmoid(asv_score) * bonafide_prob
    asv_score = np.asarray(asv_score, dtype=float)
    return 1.0 / (1.0 + np.exp(-asv_score)) * np.asarray(bonafide_prob, dtype=float)
