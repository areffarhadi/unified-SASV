"""Helpers shared by ``train_asv.py`` and ``train_cm.py``."""

import json
import logging
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch


def validation_eer(target_scores, nontarget_scores) -> float:
    """EER in % used for model selection (higher score = target / bona fide).

    Sweeps every distinct score as a threshold (accept if score >= threshold)
    and returns (FAR + FRR) / 2 at the threshold where |FAR - FRR| is smallest.
    This is the definition the released models were selected with. It equals
    :func:`usasv.metrics.compute_eer` on untied scores and stays well defined
    when many CM posteriors saturate at exactly 1.0.
    """
    tar = np.sort(np.asarray(target_scores, dtype=float))
    non = np.sort(np.asarray(nontarget_scores, dtype=float))
    if tar.size == 0 or non.size == 0:
        return 100.0
    thr = np.unique(np.concatenate((tar, non)))
    far = (non.size - np.searchsorted(non, thr, side="left")) / non.size
    frr = np.searchsorted(tar, thr, side="left") / tar.size
    i = int(np.argmin(np.abs(far - frr)))
    return float(100.0 * (far[i] + frr[i]) / 2)


def setup_logging(out_dir: str, filename: str = "train.log") -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out_dir, filename))):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def save_args(args, out_dir: str) -> None:
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


def save_branch(path: str, branch_name: str, config: Dict, branch: torch.nn.Module, epoch: int,
                metric: float) -> None:
    """Branch checkpoint read by ``tools/build_checkpoint.py``."""
    state = {k: v.detach().cpu() for k, v in branch.state_dict().items()}
    torch.save({"branch": branch_name, "config": config, "state_dict": state, "epoch": epoch, "metric": metric},
               path)


def load_resume(path: str, config: Dict) -> Optional[Dict]:
    """Load ``last.pt`` for ``--resume`` (None if it does not exist)."""
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config"] != config:
        raise ValueError(f"{path} was written with a different branch config:\n{ckpt['config']}\nvs\n{config}")
    return ckpt
