"""Frozen W2V-BERT 2.0 encoder shared by the ASV and CM branches."""

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, Wav2Vec2BertModel

from .prompts import WaveletPrompts

DEFAULT_BACKBONE = "facebook/w2v-bert-2.0"


class W2VBertFrontend(nn.Module):
    """Frozen W2V-BERT 2.0 that runs its Conformer layers with branch-specific prompts.

    The backbone weights are never updated and the module always stays in eval
    mode. Feature extraction and the feature projection are computed once per
    batch; the transformer stack is then run once per task branch, each time
    with that branch's prompts.
    """

    def __init__(self, backbone: str = DEFAULT_BACKBONE):
        super().__init__()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(backbone)
        self.model = Wav2Vec2BertModel.from_pretrained(backbone)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @property
    def num_layers(self) -> int:
        return self.model.config.num_hidden_layers

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()  # the backbone stays frozen (no dropout) during training
        return self

    def compute_features(self, waveforms: torch.Tensor) -> torch.Tensor:
        """(B, N) 16 kHz waveforms -> (B, T, 160) log-mel input features (on CPU)."""
        if waveforms.dim() == 1:
            waveforms = waveforms.unsqueeze(0)
        audio = [w.detach().cpu().numpy().astype(np.float32) for w in waveforms]
        return self.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")["input_features"]

    @torch.no_grad()
    def project(self, waveforms: Optional[torch.Tensor] = None, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Waveforms (B, N) or precomputed input features (B, T, 160) -> (B, T, D) input to layer 1."""
        if features is None:
            features = self.compute_features(waveforms)
        device = next(self.model.parameters()).device
        hidden, _ = self.model.feature_projection(features.to(device))
        return self.model.encoder.dropout(hidden)

    def run_layers(
        self,
        hidden: torch.Tensor,
        prompts: WaveletPrompts,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> List[torch.Tensor]:
        """Run every Conformer layer with deep prompt injection.

        At layer l the input is [P_wavelet_l ; P_regular_l ; H_{l-1}] and the
        prompt positions are dropped from the output. Returns the audio-frame
        outputs (B, T, D) of the requested layers (0-based; default: all).
        """
        batch_size = hidden.size(0)
        n_prompt = prompts.num_tokens
        keep = set(range(self.num_layers)) if layer_indices is None else set(layer_indices)
        outputs = []
        h = hidden
        for idx, layer in enumerate(self.model.encoder.layers):
            p = prompts(idx, batch_size)
            audio = h if idx == 0 else h[:, n_prompt:, :]
            h = layer(torch.cat([p, audio], dim=1))[0]
            if idx in keep:
                outputs.append(h[:, n_prompt:, :])
        return outputs
