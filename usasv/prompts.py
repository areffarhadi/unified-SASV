"""Hybrid wavelet prompt tuning (WPT).

Every transformer layer of the frozen backbone receives two learnable prompt
banks: regular prompts, and wavelet prompts that pass through a single-level
2D Haar DWT before they are prepended to the hidden states.
"""

import math

import torch
import torch.nn as nn


class WaveletBlock(nn.Module):
    """Single-level 2D Haar DWT applied to a (B, L, D) prompt matrix.

    The low-pass and the three high-pass sub-bands are concatenated and
    reshaped back to (B, L, D).
    """

    def __init__(self, wave: str = "haar", J: int = 1, input_dim: int = 1024):
        super().__init__()
        from pytorch_wavelets import DWTForward

        self.dwt = DWTForward(J=J, wave=wave)
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, D = x.shape
        assert D == self.input_dim, f"expected dim {self.input_dim}, got {D}"
        x = x.unsqueeze(1)                       # (B, 1, L, D)
        low, high = self.dwt(x)                  # (B, 1, L/2, D/2), [(B, 1, 3, L/2, D/2)]
        bands = torch.cat((low.unsqueeze(2), high[0]), dim=2)
        return bands.view(B, -1, D)


class WaveletPrompts(nn.Module):
    """Per-layer regular + wavelet prompt banks for one task branch."""

    def __init__(
        self,
        num_layers: int = 24,
        num_prompt_tokens: int = 6,
        num_wavelet_tokens: int = 4,
        dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.num_prompt_tokens = num_prompt_tokens
        self.num_wavelet_tokens = num_wavelet_tokens
        self.dim = dim

        self.prompt_embeddings = nn.Parameter(torch.zeros(num_layers, num_prompt_tokens, dim))
        self.wavelet_prompt_embeddings = nn.Parameter(torch.zeros(num_layers, num_wavelet_tokens, dim))
        self.wavelet_block = WaveletBlock(wave="haar", J=1, input_dim=dim)
        self.prompt_dropout = nn.Dropout(p=dropout)

        val = math.sqrt(6.0 / float(2 * dim))
        nn.init.uniform_(self.prompt_embeddings.data, -val, val)
        nn.init.uniform_(self.wavelet_prompt_embeddings.data, -val, val)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_wavelet_tokens

    def forward(self, layer_idx: int, batch_size: int) -> torch.Tensor:
        """Return the (B, num_tokens, D) prompt block for one layer: [wavelet ; regular]."""
        prompt = self.prompt_embeddings[layer_idx].unsqueeze(0).expand(batch_size, -1, -1)
        prompt = self.prompt_dropout(prompt)
        wavelet = self.wavelet_prompt_embeddings[layer_idx].unsqueeze(0).expand(batch_size, -1, -1)
        wavelet = self.prompt_dropout(self.wavelet_block(wavelet))
        return torch.cat([wavelet, prompt], dim=1)
