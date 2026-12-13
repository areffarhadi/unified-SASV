"""Train the CM (bona fide vs spoof) branch of the Unified Shared Encoder on SpoofCeleb.

The frozen W2V-BERT 2.0 encoder runs every Conformer layer with the branch's
wavelet + regular prompts; cross-layer attention fuses the outputs of the
selected layers (default: all 24), and the attentive-pooling head (with DSU
feature-statistics augmentation during training) feeds a 2-class classifier.
Class 0 = bona fide (SpoofCeleb attack ``a00``), class 1 = spoof.

Loss: cross-entropy with class weights [10, 1] plus a variance regularizer on
the 256-d embedding (``variance_weight * max(0, 0.5 - mean_d Var_batch(emb_d))``)
that keeps the embedding from collapsing. Only the branch parameters are
optimized. After every epoch the bona fide posterior is scored on the full
SpoofCeleb development set; the lowest EER selects ``best_branch.pt``.

    python spoofceleb/train_cm.py --spoofceleb_dir /path/to/SpoofCeleb --out_dir exp/spoofceleb_cm
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofceleb.common import load_last, log_metrics, save_best_branch, save_last, setup_run  # noqa: E402
from spoofceleb.data import SpoofDataset, evenly_spaced_subset  # noqa: E402
from usasv.audio import NUM_SAMPLES  # noqa: E402
from usasv.frontend import DEFAULT_BACKBONE, W2VBertFrontend  # noqa: E402
from usasv.metrics import compute_eer  # noqa: E402
from usasv.model import CMBranch  # noqa: E402

BONAFIDE_INDEX = 0
VARIANCE_TARGET = 0.5


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--spoofceleb_dir", required=True,
                   help="SpoofCeleb root with flac/{train,development} and metadata/{train,development}.csv")
    g.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="samples per utterance (first ~4 s)")

    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default=DEFAULT_BACKBONE)
    g.add_argument("--num_prompt_tokens", type=int, default=6)
    g.add_argument("--num_wavelet_tokens", type=int, default=4)
    g.add_argument("--prompt_dropout", type=float, default=0.1, help="also the cross-layer attention dropout")
    g.add_argument("--layers_to_use", type=int, nargs="+", default=list(range(1, 25)),
                   help="1-based encoder layers fused by cross-layer attention (default: all 24)")
    g.add_argument("--crosslayer_heads", type=int, default=4)
    g.add_argument("--attn_heads", type=int, default=4, help="heads of the attentive temporal pooling")
    g.add_argument("--embedding_dim", type=int, default=256)
    g.add_argument("--adapter_bottleneck", type=int, default=128)
    g.add_argument("--head_dropout", type=float, default=0.2)
    g.add_argument("--use_dsu", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--dsu_p", type=float, default=0.5, help="probability of applying DSU to a batch")

    g = ap.add_argument_group("optimization")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--num_epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-4, help="AdamW, constant")
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--class_weights", type=float, nargs=2, default=[10.0, 1.0], metavar=("BONAFIDE", "SPOOF"))
    g.add_argument("--variance_weight", type=float, default=0.1)
    g.add_argument("--num_workers", type=int, default=4)

    g = ap.add_argument_group("run")
    g.add_argument("--out_dir", required=True)
    g.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    g.add_argument("--device", default="cuda")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--log_interval", type=int, default=500, help="batches between training log lines")
    g.add_argument("--limit_train_batches", type=int, default=None, help="quick test: batches per epoch")
    g.add_argument("--limit_val_items", type=int, default=None, help="quick test: development utterances")
    return ap.parse_args(argv)


def branch_config(args, num_layers: int = 24, hidden_size: int = 1024) -> dict:
    """Keyword arguments of :class:`usasv.model.CMBranch` (stored in the checkpoint)."""
    return dict(num_layers=num_layers, hidden_size=hidden_size, num_prompt_tokens=args.num_prompt_tokens,
                num_wavelet_tokens=args.num_wavelet_tokens, prompt_dropout=args.prompt_dropout,
                layers_to_use=list(args.layers_to_use), crosslayer_heads=args.crosslayer_heads,
                attn_heads=args.attn_heads, pooled_dim=256, embedding_dim=args.embedding_dim,
                adapter_bottleneck=args.adapter_bottleneck, head_dropout=args.head_dropout, use_dsu=args.use_dsu,
                dsu_p=args.dsu_p, bonafide_index=BONAFIDE_INDEX)


@torch.no_grad()
def validate(frontend, cm, loader, device, logger) -> float:
    """CM EER (%) of P(bona fide) on the development set."""
    cm.eval()
    scores, labels = [], []
    for wav, _, label in loader:
        scores.append(cm.bonafide_prob(cm(frontend, frontend.project(wav.to(device)))).cpu().numpy())
        labels.append(label.numpy())
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    bonafide, spoof = scores[labels == BONAFIDE_INDEX], scores[labels != BONAFIDE_INDEX]
    if len(bonafide) == 0 or len(spoof) == 0:
        logger.info("  development subset lacks bona fide or spoof utterances, EER undefined")
        return float("nan")
    logger.info(f"  P(bona fide): bona fide {bonafide.mean():.4f} +- {bonafide.std():.4f}, "
                f"spoof {spoof.mean():.4f} +- {spoof.std():.4f}")
    return 100.0 * compute_eer(bonafide, spoof)[0]


def main(argv=None):
    args = parse_args(argv)
    logger = setup_run(args)
    device = torch.device(args.device)

    # ---------------- data ----------------
    def split(name):
        return (os.path.join(args.spoofceleb_dir, "flac", name),
                os.path.join(args.spoofceleb_dir, "metadata", f"{name}.csv"))

    train_set = SpoofDataset(*split("train"), num_samples=args.num_samples)
    dev_set = evenly_spaced_subset(SpoofDataset(*split("development"), num_samples=args.num_samples),
                                   args.limit_val_items)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              drop_last=True)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    n_bona = sum(label == BONAFIDE_INDEX for _, label in train_set.items)
    logger.info(f"train: {len(train_set)} utts ({n_bona} bona fide, {len(train_set) - n_bona} spoof); "
                f"development: {len(dev_set)} utts")

    # ---------------- model ----------------
    frontend = W2VBertFrontend(args.backbone).to(device)
    config = branch_config(args, frontend.num_layers, frontend.hidden_size)
    cm = CMBranch(**config).to(device)
    optimizer = torch.optim.AdamW(cm.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = torch.tensor(args.class_weights, dtype=torch.float32, device=device)
    logger.info(f"CM branch config: {config}")
    logger.info(f"trainable parameters: {sum(p.numel() for p in cm.parameters()):,}")

    # the variance regularizer needs the embedding that feeds the classifier
    captured = {}
    cm.head.register_forward_hook(lambda module, inputs, output: captured.update(embedding=output))

    start_epoch, best_eer, best_epoch = 1, math.inf, 0
    if args.resume and (last := load_last(args.out_dir)) is not None:
        cm.load_state_dict(last["branch_state"])
        optimizer.load_state_dict(last["optimizer"])
        start_epoch, best_eer, best_epoch = last["epoch"] + 1, last["best_metric"], last["best_epoch"]
        logger.info(f"resumed from epoch {last['epoch']} (best development EER {best_eer:.4f}% @ {best_epoch})")

    # ---------------- training ----------------
    for epoch in range(start_epoch, args.num_epochs + 1):
        cm.train()
        frontend.train()  # the backbone itself stays in eval mode
        num_batches = len(train_loader) if args.limit_train_batches is None else min(args.limit_train_batches,
                                                                                     len(train_loader))
        total_loss, correct, seen, t0 = 0.0, 0, 0, time.time()
        for step, (wav, _, label) in enumerate(train_loader, 1):
            wav, label = wav.to(device, non_blocking=True), label.to(device, non_blocking=True)
            logits = cm(frontend, frontend.project(wav))
            ce = F.cross_entropy(logits, label, weight=class_weights)
            emb_var = captured.pop("embedding").var(dim=0).mean()
            var_loss = torch.clamp(VARIANCE_TARGET - emb_var, min=0.0)
            optimizer.zero_grad(set_to_none=True)
            (ce + args.variance_weight * var_loss).backward()
            torch.nn.utils.clip_grad_norm_(cm.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += ce.item() * label.size(0)
            correct += (logits.argmax(dim=1) == label).sum().item()
            seen += label.size(0)
            if step % args.log_interval == 0 or step == num_batches:
                logger.info(f"epoch {epoch} [{step}/{num_batches}] ce {ce.item():.4f} avg {total_loss / seen:.4f} "
                            f"var_loss {var_loss.item():.4f} emb_var {emb_var.item():.4f} "
                            f"acc {100 * correct / seen:.2f}% ({(time.time() - t0) / step:.2f} s/batch)")
            if step == num_batches:
                break
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_ce": total_loss / seen,
                  "train_acc": 100 * correct / seen}

        record["dev_eer"] = validate(frontend, cm, dev_loader, device, logger)
        logger.info(f"epoch {epoch} validation: SpoofCeleb dev CM EER {record['dev_eer']:.4f}%")
        if record["dev_eer"] < best_eer:
            best_eer, best_epoch = record["dev_eer"], epoch
            save_best_branch(args.out_dir, "cm", config, cm, epoch, best_eer)
            logger.info(f"  new best (CM EER {best_eer:.4f}%) -> best_branch.pt")
        record["time_min"] = (time.time() - t0) / 60
        log_metrics(args.out_dir, record)
        save_last(args.out_dir, {"epoch": epoch, "config": config, "branch_state": cm.state_dict(),
                                 "optimizer": optimizer.state_dict(), "best_metric": best_eer,
                                 "best_epoch": best_epoch})

    logger.info(f"done; best development CM EER {best_eer:.4f}% at epoch {best_epoch}")


if __name__ == "__main__":
    main()
