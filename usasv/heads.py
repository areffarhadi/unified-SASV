"""Task heads: layer-fused MHFA (ASV) and cross-layer attention + attentive pooling (CM)."""

import math
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_linear_and_norm(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


def _refiner(dim: int, bottleneck: int, dropout: float) -> nn.Sequential:
    """Residual bottleneck (the "Refiner"): dim -> bottleneck -> dim."""
    return nn.Sequential(
        nn.Linear(dim, bottleneck),
        nn.BatchNorm1d(bottleneck),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(bottleneck, dim),
    )


def _embedding_mlp(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.PReLU(),
        nn.Dropout(dropout),
        nn.Linear(out_dim, out_dim),
    )


# --------------------------------------------------------------------------- #
# ASV head
# --------------------------------------------------------------------------- #
class MHFAHead(nn.Module):
    """Layer-fused Multi-Head Factorized Attentive pooling.

    Keys and values are separate softmax-weighted sums over all layers,
    compressed, pooled with multi-head attention over time, then mapped to the
    speaker embedding by a projection, the Refiner and an embedding MLP.
    """

    def __init__(
        self,
        feature_dim: int = 1024,
        num_layers: int = 24,
        num_heads: int = 8,
        compression_dim: int = 128,
        embedding_dim: int = 256,
        adapter_bottleneck: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.compression_dim = compression_dim
        self.embedding_dim = embedding_dim

        self.layer_weights_key = nn.Parameter(torch.zeros(num_layers))
        self.layer_weights_value = nn.Parameter(torch.zeros(num_layers))
        nn.init.uniform_(self.layer_weights_key.data, -0.1, 0.1)
        nn.init.uniform_(self.layer_weights_value.data, -0.1, 0.1)

        self.key_projection = nn.Linear(feature_dim, compression_dim)
        self.value_projection = nn.Linear(feature_dim, compression_dim)
        self.attention_projection = nn.Linear(compression_dim, num_heads)
        self.embedding_projection = nn.Sequential(
            nn.Linear(num_heads * compression_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.Dropout(dropout),
        )
        self.adapter = _refiner(embedding_dim, adapter_bottleneck, dropout)
        self.adapter_norm = nn.LayerNorm(embedding_dim)
        self.embedding_layer = _embedding_mlp(embedding_dim, embedding_dim, dropout)
        self.dropout = nn.Dropout(dropout)
        _init_linear_and_norm(self)

    def forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(layer_features, dim=0) if isinstance(layer_features, (list, tuple)) else layer_features
        L, B, _, _ = x.shape
        assert L == self.num_layers, f"expected {self.num_layers} layers, got {L}"
        w_k = F.softmax(self.layer_weights_key, dim=0).view(L, 1, 1, 1)
        w_v = F.softmax(self.layer_weights_value, dim=0).view(L, 1, 1, 1)
        k = self.dropout(self.key_projection((x * w_k).sum(dim=0)))     # (B, T, C)
        v = self.dropout(self.value_projection((x * w_v).sum(dim=0)))   # (B, T, C)

        attn = F.softmax(self.attention_projection(k), dim=1)          # (B, T, H), over time
        attn = attn.transpose(1, 2).unsqueeze(-1)                       # (B, H, T, 1)
        pooled = (attn * v.unsqueeze(1)).sum(dim=2)                     # (B, H, C)
        pooled = pooled.reshape(B, self.num_heads * self.compression_dim)

        emb = self.embedding_projection(pooled)
        emb = self.adapter_norm(self.adapter(emb) + emb)
        return self.embedding_layer(emb)


# --------------------------------------------------------------------------- #
# CM head
# --------------------------------------------------------------------------- #
class CrossLayerAttention(nn.Module):
    """Multi-head attention across layers at every frame, averaged over layers."""

    def __init__(self, feature_dim: int = 1024, num_layers: int = 24, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert feature_dim % num_heads == 0
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.layer_norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, layer_outputs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = layer_outputs[0].shape[:2]
        N, H, Hd = self.num_layers, self.num_heads, self.head_dim
        s = torch.stack(layer_outputs, dim=1)                           # (B, N, T, D)

        def flat(x):  # (B, N, T, D) -> (B*H*T, N, Hd)
            return x.view(B, N, T, H, Hd).permute(0, 3, 2, 1, 4).contiguous().view(B * H * T, N, Hd)

        q, k, v = flat(self.query_proj(s)), flat(self.key_proj(s)), flat(self.value_proj(s))
        w = self.dropout(F.softmax(torch.bmm(q, k.transpose(1, 2)) / (Hd ** 0.5), dim=-1))
        out = torch.bmm(w, v).view(B, H, T, N, Hd).mean(dim=3)          # average over layers
        out = out.transpose(1, 2).contiguous().view(B, T, self.feature_dim)
        out = self.layer_norm(self.dropout(self.out_proj(out)))
        return out, w.view(B, H, T, N, N)


class DSU(nn.Module):
    """Domain Shifts with Uncertainty: resamples per-utterance channel statistics (training only)."""

    def __init__(self, p: float = 0.5, eps: float = 1e-6, factor: float = 1.0):
        super().__init__()
        self.p, self.eps, self.factor = p, eps, factor

    def _sqrtvar(self, x: torch.Tensor) -> torch.Tensor:
        return (x.var(dim=0, keepdim=True) + self.eps).sqrt().repeat(x.shape[0], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or np.random.random() > self.p:
            return x
        x = x.permute(0, 2, 1)                                          # (B, D, T)
        mean = x.mean(dim=2)
        std = (x.var(dim=2) + self.eps).sqrt()
        beta = mean + torch.randn_like(mean) * self.factor * self._sqrtvar(mean)
        gamma = std + torch.randn_like(std) * self.factor * self._sqrtvar(std)
        x = (x - mean.unsqueeze(2)) / std.unsqueeze(2) * gamma.unsqueeze(2) + beta.unsqueeze(2)
        return x.permute(0, 2, 1)


class CMHead(nn.Module):
    """Multi-head attentive temporal pooling + Refiner + embedding MLP (with DSU in training)."""

    def __init__(
        self,
        input_dim: int = 1024,
        pooled_dim: int = 256,
        embedding_dim: int = 256,
        adapter_bottleneck: int = 128,
        dropout: float = 0.2,
        num_heads: int = 4,
        use_dsu: bool = True,
        dsu_p: float = 0.5,
    ):
        super().__init__()
        assert pooled_dim % num_heads == 0
        self.pooled_dim = pooled_dim
        self.num_heads = num_heads
        self.head_dim = pooled_dim // num_heads
        self.dsu = DSU(p=dsu_p) if use_dsu else None
        self.q_proj = nn.Linear(input_dim, pooled_dim)
        self.k_proj = nn.Linear(input_dim, pooled_dim)
        self.v_proj = nn.Linear(input_dim, pooled_dim)
        self.out_proj = nn.Linear(pooled_dim, pooled_dim)
        self.adapter = _refiner(pooled_dim, adapter_bottleneck, dropout)
        self.adapter_norm = nn.LayerNorm(pooled_dim)
        self.embedding_layer = _embedding_mlp(pooled_dim, embedding_dim, dropout)
        _init_linear_and_norm(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        if self.dsu is not None:
            x = self.dsu(x)

        def heads(t):
            return t.view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        pooled = torch.matmul(attn, v).mean(dim=2).reshape(B, self.pooled_dim)   # mean over time
        pooled = self.out_proj(pooled)
        refined = self.adapter_norm(self.adapter(pooled) + pooled)
        return self.embedding_layer(refined)
