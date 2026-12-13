"""Batched extraction of ASV embeddings and CM bona fide probabilities."""

from typing import Dict, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .audio import NUM_SAMPLES, load_audio


class AudioFiles(Dataset):
    def __init__(self, paths: Sequence[str], num_samples: int = NUM_SAMPLES):
        self.paths, self.num_samples = list(paths), num_samples

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_audio(self.paths[i], self.num_samples)


class FeatureCollate:
    """Computes W2V-BERT log-mel features inside DataLoader workers."""

    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def __call__(self, batch):
        audio = [w.numpy().astype(np.float32) for w in batch]
        return self.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")["input_features"]


@torch.no_grad()
def extract(model, paths: Sequence[str], batch_size: int = 32, num_workers: int = 4,
            desc: str = "extract") -> Dict[str, np.ndarray]:
    """Run a :class:`usasv.UnifiedSASV` over audio files.

    Returns ``asv_embedding`` (N, E), L2-normalized, and ``bonafide_prob`` (N,).
    """
    model.eval()
    loader = DataLoader(
        AudioFiles(paths, model.config.get("num_samples", NUM_SAMPLES)),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=FeatureCollate(model.frontend.feature_extractor), pin_memory=True,
    )
    embs, probs = [], []
    for feats in tqdm(loader, desc=desc, dynamic_ncols=True):
        out = model(features=feats)
        embs.append(out["asv_embedding"].float().cpu().numpy())
        probs.append(out["bonafide_prob"].float().cpu().numpy())
    return {
        "asv_embedding": np.concatenate(embs) if embs else np.zeros((0, model.asv.head.embedding_dim), np.float32),
        "bonafide_prob": np.concatenate(probs) if probs else np.zeros((0,), np.float32),
    }


def shard(items: Sequence[str], shard_id: int, num_shards: int):
    return list(items)[shard_id::num_shards]


def extract_to_cache(model, keys: Sequence[str], paths: Sequence[str], cache_dir: str,
                     shard_id: int = 0, num_shards: int = 1, batch_size: int = 32, num_workers: int = 4) -> str:
    """Extract one shard of utterances and save ``<cache_dir>/shard_{id}_of_{n}.npz``."""
    import os

    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, f"shard_{shard_id}_of_{num_shards}.npz")
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping")
        return out_path
    k = shard(keys, shard_id, num_shards)
    p = shard(paths, shard_id, num_shards)
    res = extract(model, p, batch_size, num_workers, desc=f"shard {shard_id + 1}/{num_shards}")
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, keys=np.array(k), asv_embedding=res["asv_embedding"], bonafide_prob=res["bonafide_prob"])
    os.replace(tmp, out_path)
    return out_path


def load_cache(cache_dir: str, num_shards: int):
    """Merge all shards -> (key -> row index, embeddings (N, E), bona fide probabilities (N,))."""
    import os

    keys, embs, probs = [], [], []
    for i in range(num_shards):
        path = os.path.join(cache_dir, f"shard_{i}_of_{num_shards}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing {path}: run the extraction for shard {i} first")
        d = np.load(path)
        keys.extend(d["keys"].tolist())
        embs.append(d["asv_embedding"])
        probs.append(d["bonafide_prob"])
    return {k: i for i, k in enumerate(keys)}, np.concatenate(embs), np.concatenate(probs)
