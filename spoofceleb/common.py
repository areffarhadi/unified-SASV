"""Run directory, logging and checkpoint helpers shared by ``train_asv.py`` and ``train_cm.py``.

Files written to ``--out_dir``:

* ``args.json``        command-line arguments of the (latest) run
* ``train.log``        training log (appended on ``--resume``)
* ``metrics.jsonl``    one JSON line per validated epoch
* ``best_branch.pt``   ``{"branch", "config", "state_dict", "epoch", "metric"}`` of the best epoch;
                       input to ``tools/build_checkpoint.py``
* ``last.pt``          full training state of the last epoch, used by ``--resume``
"""

import json
import logging
import os
import random
import sys
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

BEST_NAME = "best_branch.pt"
LAST_NAME = "last.pt"


def setup_run(args) -> logging.Logger:
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(args.out_dir, "train.log"))):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    return logger


def cpu_state(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def save_best_branch(out_dir: str, branch: str, config: Dict, module: nn.Module, epoch: int, metric: float) -> None:
    torch.save({"branch": branch, "config": config, "state_dict": cpu_state(module), "epoch": epoch,
                "metric": metric}, os.path.join(out_dir, BEST_NAME))


def save_last(out_dir: str, state: Dict) -> None:
    tmp = os.path.join(out_dir, LAST_NAME + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(out_dir, LAST_NAME))


def load_last(out_dir: str) -> Optional[Dict]:
    path = os.path.join(out_dir, LAST_NAME)
    return torch.load(path, map_location="cpu", weights_only=False) if os.path.isfile(path) else None


def log_metrics(out_dir: str, record: Dict) -> None:
    with open(os.path.join(out_dir, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
