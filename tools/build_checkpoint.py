"""Merge an ASV branch and a CM branch checkpoint into one unified SASV checkpoint.

The training scripts save each branch as ``{"branch", "config", "state_dict"}``.
This tool combines the two into ``config.json`` + ``model.safetensors``, which
``UnifiedSASV.from_pretrained`` loads.

    python tools/build_checkpoint.py \
        --asv exp/spoofceleb_asv/best_branch.pt \
        --cm  exp/spoofceleb_cm/best_branch.pt \
        --dataset spoofceleb --out checkpoints/spoofceleb
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from usasv.audio import NUM_SAMPLES  # noqa: E402
from usasv.model import UnifiedSASV  # noqa: E402


def load_branch(path: str, expected: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["branch"] == expected, f"{path} holds a '{ckpt['branch']}' branch, expected '{expected}'"
    return ckpt["config"], {f"{expected}.{k}": v for k, v in ckpt["state_dict"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asv", required=True, help="ASV branch checkpoint (best_branch.pt)")
    ap.add_argument("--cm", required=True, help="CM branch checkpoint (best_branch.pt)")
    ap.add_argument("--dataset", required=True, help="name stored in config.json, e.g. spoofceleb or asvspoof5")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--backbone", default="facebook/w2v-bert-2.0")
    args = ap.parse_args()

    asv_cfg, asv_sd = load_branch(args.asv, "asv")
    cm_cfg, cm_sd = load_branch(args.cm, "cm")
    config = {
        "model_type": "unified-sasv",
        "dataset": args.dataset,
        "backbone": args.backbone,
        "sample_rate": 16000,
        "num_samples": NUM_SAMPLES,
        "sasv_score": "sigmoid(cosine(enroll, test)) * P_bonafide(test)",
        "asv": asv_cfg,
        "cm": cm_cfg,
    }
    model = UnifiedSASV(config)
    missing, unexpected = model.load_state_dict({**asv_sd, **cm_sd}, strict=False)
    missing = [k for k in missing if not k.startswith("frontend.")]
    if missing or unexpected:
        raise RuntimeError(f"missing={missing} unexpected={unexpected}")
    model.save_pretrained(args.out)
    print(f"Saved unified checkpoint to {args.out}")


if __name__ == "__main__":
    main()
