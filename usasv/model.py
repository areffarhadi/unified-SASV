"""Unified Shared Encoder (USE) for spoofing-aware speaker verification.

One frozen W2V-BERT 2.0 encoder is shared by two task branches. Each branch
owns its own wavelet prompts and head:

* ASV branch: prompts + layer-fused MHFA head -> speaker embedding
* CM branch:  prompts + cross-layer attention + attentive pooling head -> bona fide / spoof logits

The branches are trained independently and combined only at inference
(see :func:`usasv.fusion.sasv_score`).
"""

import json
import os
from typing import Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import DEFAULT_BACKBONE, W2VBertFrontend
from .heads import CMHead, CrossLayerAttention, MHFAHead
from .prompts import WaveletPrompts

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def is_local_checkpoint(path: str) -> bool:
    """True if ``path`` is a directory holding a unified checkpoint (config.json)."""
    return os.path.isfile(os.path.join(path, CONFIG_NAME))


class ASVBranch(nn.Module):
    def __init__(
        self,
        num_layers: int = 24,
        hidden_size: int = 1024,
        num_prompt_tokens: int = 6,
        num_wavelet_tokens: int = 4,
        prompt_dropout: float = 0.1,
        num_heads: int = 8,
        compression_dim: int = 128,
        embedding_dim: int = 256,
        adapter_bottleneck: int = 128,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.prompts = WaveletPrompts(num_layers, num_prompt_tokens, num_wavelet_tokens, hidden_size, prompt_dropout)
        self.head = MHFAHead(hidden_size, num_layers, num_heads, compression_dim, embedding_dim,
                             adapter_bottleneck, head_dropout)

    def forward(self, frontend: W2VBertFrontend, hidden: torch.Tensor) -> torch.Tensor:
        """Projected features (B, T, D) -> unnormalized speaker embedding (B, E)."""
        return self.head(frontend.run_layers(hidden, self.prompts))


class CMBranch(nn.Module):
    def __init__(
        self,
        num_layers: int = 24,
        hidden_size: int = 1024,
        num_prompt_tokens: int = 6,
        num_wavelet_tokens: int = 4,
        prompt_dropout: float = 0.1,
        layers_to_use: Optional[List[int]] = None,
        crosslayer_heads: int = 4,
        attn_heads: int = 4,
        pooled_dim: int = 256,
        embedding_dim: int = 256,
        adapter_bottleneck: int = 128,
        head_dropout: float = 0.2,
        use_dsu: bool = True,
        dsu_p: float = 0.5,
        bonafide_index: int = 0,
    ):
        super().__init__()
        self.layers_to_use = list(layers_to_use) if layers_to_use else list(range(1, num_layers + 1))
        self.layer_indices = [l - 1 for l in self.layers_to_use]
        self.bonafide_index = bonafide_index
        self.prompts = WaveletPrompts(num_layers, num_prompt_tokens, num_wavelet_tokens, hidden_size, prompt_dropout)
        self.layer_fusion = CrossLayerAttention(hidden_size, len(self.layers_to_use), crosslayer_heads, prompt_dropout)
        self.head = CMHead(hidden_size, pooled_dim, embedding_dim, adapter_bottleneck, head_dropout,
                           attn_heads, use_dsu, dsu_p)
        self.classifier = nn.Linear(embedding_dim, 2)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, frontend: W2VBertFrontend, hidden: torch.Tensor) -> torch.Tensor:
        """Projected features (B, T, D) -> 2-class logits (B, 2)."""
        layers = frontend.run_layers(hidden, self.prompts, self.layer_indices)
        fused, _ = self.layer_fusion(layers)
        return self.classifier(self.head(fused))

    def bonafide_prob(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=-1)[:, self.bonafide_index]


class UnifiedSASV(nn.Module):
    """Frozen W2V-BERT 2.0 + ASV branch + CM branch."""

    def __init__(self, config: Dict, frontend: Optional[W2VBertFrontend] = None):
        super().__init__()
        self.config = config
        self.frontend = frontend or W2VBertFrontend(config.get("backbone", DEFAULT_BACKBONE))
        self.asv = ASVBranch(**config["asv"])
        self.cm = CMBranch(**config["cm"])

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def forward(self, waveforms: Optional[torch.Tensor] = None,
                features: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """(B, N) normalized 16 kHz waveforms (or precomputed W2V-BERT input features)
        -> normalized ASV embedding, CM logits and P(bona fide)."""
        hidden = self.frontend.project(waveforms, features)
        asv_emb = self.asv(self.frontend, hidden)
        cm_logits = self.cm(self.frontend, hidden)
        return {
            "asv_embedding": F.normalize(asv_emb, p=2, dim=1),
            "cm_logits": cm_logits,
            "bonafide_prob": self.cm.bonafide_prob(cm_logits),
        }

    # ------------------------------------------------------------------ #
    # Serialization (only the trained parameters; the backbone is loaded from the Hub)
    # ------------------------------------------------------------------ #
    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("frontend.")}

    def save_pretrained(self, out_dir: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, CONFIG_NAME), "w") as f:
            json.dump(self.config, f, indent=2)
        state = {k: v.detach().cpu().contiguous() for k, v in self.trainable_state_dict().items()}
        save_file(state, os.path.join(out_dir, WEIGHTS_NAME), metadata={"format": "pt"})

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str,
        subfolder: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        frontend: Optional[W2VBertFrontend] = None,
    ) -> "UnifiedSASV":
        """Load from a local directory or a Hugging Face repo (e.g. ``areffarhadi/unified-SASV``, subfolder ``spoofceleb``)."""
        from safetensors.torch import load_file

        local = os.path.join(path_or_repo, subfolder) if subfolder else path_or_repo
        if is_local_checkpoint(local):
            cfg_path, w_path = os.path.join(local, CONFIG_NAME), os.path.join(local, WEIGHTS_NAME)
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(path_or_repo, CONFIG_NAME, subfolder=subfolder)
            w_path = hf_hub_download(path_or_repo, WEIGHTS_NAME, subfolder=subfolder)
        with open(cfg_path) as f:
            config = json.load(f)
        model = cls(config, frontend=frontend)
        missing, unexpected = model.load_state_dict(load_file(w_path), strict=False)
        missing = [k for k in missing if not k.startswith("frontend.")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return model.to(device).eval()


def count_parameters(modules: Iterable[nn.Module]) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
