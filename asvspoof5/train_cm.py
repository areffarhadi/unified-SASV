"""Train the CM (spoofing countermeasure) branch of the unified model on ASVspoof5.

Frozen W2V-BERT 2.0 + CM branch (wavelet prompts on every layer, cross-layer
attention over all 24 layers, multi-head attentive pooling head with DSU),
trained as a bona fide (class 1) vs spoof (class 0) classifier on every
utterance of ASVspoof5.train.tsv with cross-entropy plus a small embedding
variance regularizer. Training audio: RawBoost (algo 4), then codec
augmentation, then the first ``audio_len`` samples (repeated if shorter) and
mean/variance normalization.

After every epoch the bona fide posterior softmax(logits)[:, 1] is scored on
ASVspoof5.dev.track_1.tsv and the epoch with the lowest EER is written to
``<out_dir>/best_branch.pt`` (with ``bonafide_index = 1`` in its config).

    python asvspoof5/train_cm.py \
        --train_audio $DATA/flac_T --train_protocol $DATA/ASVspoof5.train.tsv \
        --dev_audio $DATA/flac_D --dev_protocol $DATA/ASVspoof5.dev.track_1.tsv \
        --codec_aug_dir $DATA/flac_T_codec_aug --out_dir exp/asvspoof5_cm
"""

import argparse
import itertools
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from usasv.frontend import DEFAULT_BACKBONE, W2VBertFrontend  # noqa: E402
from usasv.model import CMBranch  # noqa: E402

from common import load_resume, save_args, save_branch, setup_logging, validation_eer  # noqa: E402
from data import CM_LABELS, ASVspoof5Audio, TrainAugmentation, cm_items, even_subset  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--train_audio", required=True, help="ASVspoof5 training audio (flac_T)")
    g.add_argument("--train_protocol", required=True, help="ASVspoof5.train.tsv")
    g.add_argument("--dev_audio", required=True, help="ASVspoof5 development audio (flac_D)")
    g.add_argument("--dev_protocol", required=True, help="ASVspoof5.dev.track_1.tsv")
    g.add_argument("--out_dir", required=True)
    g.add_argument("--audio_len", type=int, default=64600, help="samples per utterance (~4 s)")
    g = ap.add_argument_group("augmentation")
    g.add_argument("--rawboost_algo", type=int, default=4, help="RawBoost algorithm (0 = off)")
    g.add_argument("--codec_aug_prob", type=float, default=0.35, help="codec augmentation probability (0 = off)")
    g.add_argument("--codec_aug_dir", default=None,
                   help="offline Speex files written by prepare_codec_augmentation.py")
    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default=DEFAULT_BACKBONE)
    g.add_argument("--num_prompt_tokens", type=int, default=6)
    g.add_argument("--num_wavelet_tokens", type=int, default=4)
    g.add_argument("--prompt_dropout", type=float, default=0.1, help="also used in the cross-layer attention")
    g.add_argument("--layers_to_use", type=int, nargs="+", default=list(range(1, 25)),
                   help="backbone layers (1-based) fused by the cross-layer attention")
    g.add_argument("--crosslayer_heads", type=int, default=4)
    g.add_argument("--attn_heads", type=int, default=4, help="heads of the attentive pooling")
    g.add_argument("--pooled_dim", type=int, default=256)
    g.add_argument("--embedding_dim", type=int, default=256)
    g.add_argument("--adapter_bottleneck", type=int, default=128)
    g.add_argument("--head_dropout", type=float, default=0.2)
    g.add_argument("--no_dsu", action="store_true", help="disable DSU feature-statistics augmentation")
    g.add_argument("--dsu_p", type=float, default=0.5, help="probability of applying DSU to a batch")
    g = ap.add_argument_group("optimization")
    g.add_argument("--variance_weight", type=float, default=0.1,
                   help="weight of max(0, 0.5 - mean embedding variance) added to the cross-entropy")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--num_epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-4, help="AdamW; cosine decay to --min_lr over num_epochs")
    g.add_argument("--min_lr", type=float, default=1e-6)
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--grad_clip", type=float, default=1.0, help="max gradient L2 norm")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--seed", type=int, default=None, help="optional RNG seed (unset for the released model)")
    g.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    g.add_argument("--log_every", type=int, default=500, help="log every N training batches")
    g = ap.add_argument_group("quick tests")
    g.add_argument("--limit_train_batches", type=int, default=None, help="train on at most N batches per epoch")
    g.add_argument("--limit_val_items", type=int, default=None, help="validate on N evenly spaced dev utterances")
    return ap.parse_args()


def branch_config(args, num_layers: int = 24, hidden_size: int = 1024) -> dict:
    """Keyword arguments of :class:`usasv.model.CMBranch` (stored in best_branch.pt)."""
    return dict(num_layers=num_layers, hidden_size=hidden_size, num_prompt_tokens=args.num_prompt_tokens,
                num_wavelet_tokens=args.num_wavelet_tokens, prompt_dropout=args.prompt_dropout,
                layers_to_use=list(args.layers_to_use), crosslayer_heads=args.crosslayer_heads,
                attn_heads=args.attn_heads, pooled_dim=args.pooled_dim, embedding_dim=args.embedding_dim,
                adapter_bottleneck=args.adapter_bottleneck, head_dropout=args.head_dropout,
                use_dsu=not args.no_dsu, dsu_p=args.dsu_p, bonafide_index=CM_LABELS["bonafide"])


def forward_with_embedding(frontend, branch, hidden):
    """CMBranch.forward that also returns the embedding fed to the classifier."""
    layers = frontend.run_layers(hidden, branch.prompts, branch.layer_indices)
    fused, _ = branch.layer_fusion(layers)
    emb = branch.head(fused)
    return emb, branch.classifier(emb)


@torch.no_grad()
def validate(frontend, branch, loader, device, log):
    """Dev EER (%) of the bona fide posterior, and accuracy (%)."""
    branch.eval()
    scores, preds, labels = [], [], []
    for wav, y in loader:
        logits = branch(frontend, frontend.project(wav.to(device)))
        scores.append(branch.bonafide_prob(logits).cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(y.numpy())
    scores, preds, labels = np.concatenate(scores), np.concatenate(preds), np.concatenate(labels)
    bona = labels == CM_LABELS["bonafide"]
    eer = validation_eer(scores[bona], scores[~bona])
    acc = 100.0 * np.mean(preds == labels)
    log.info(f"  dev: {int(bona.sum())} bona fide / {int((~bona).sum())} spoof, EER {eer:.4f}%, acc {acc:.2f}%")
    return eer, acc


def main():
    args = parse_args()
    log = setup_logging(args.out_dir)
    save_args(args, args.out_dir)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ---------------- data ----------------
    train_items = cm_items(args.train_protocol, args.train_audio)
    dev_items = even_subset(cm_items(args.dev_protocol, args.dev_audio), args.limit_val_items)
    augment = TrainAugmentation(args.rawboost_algo, args.codec_aug_prob, args.codec_aug_dir)
    train_loader = DataLoader(ASVspoof5Audio(train_items, args.train_audio, args.audio_len, augment),
                              batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                              pin_memory=True)
    dev_loader = DataLoader(ASVspoof5Audio(dev_items, args.dev_audio, args.audio_len),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
    n_bona = sum(y for _, y in train_items)
    log.info(f"train: {len(train_items)} utterances ({n_bona} bona fide, {len(train_items) - n_bona} spoof); "
             f"dev: {len(dev_items)} utterances")
    log.info(f"augmentation: {augment.describe()}")
    if args.codec_aug_prob > 0 and not args.codec_aug_dir:
        log.warning("WARNING: no --codec_aug_dir; the released model also used the offline Speex files")

    # ---------------- model ----------------
    frontend = W2VBertFrontend(args.backbone).to(device)
    config = branch_config(args, frontend.num_layers, frontend.hidden_size)
    branch = CMBranch(**config).to(device)
    params = [p for p in branch.parameters() if p.requires_grad]
    assert not any(p.requires_grad for p in frontend.parameters())  # the backbone is never optimized
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.min_lr)
    log.info(f"CM branch config: {config}")
    log.info(f"trainable parameters: {sum(p.numel() for p in params):,}")

    start_epoch, best_eer, best_epoch = 1, float("inf"), 0
    last_path, best_path = os.path.join(args.out_dir, "last.pt"), os.path.join(args.out_dir, "best_branch.pt")
    if args.resume:
        ckpt = load_resume(last_path, config)
        if ckpt is not None:
            branch.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch, best_eer, best_epoch = ckpt["epoch"] + 1, ckpt["best_metric"], ckpt["best_epoch"]
            log.info(f"resumed from {last_path} (epoch {ckpt['epoch']}, best EER {best_eer:.4f}% @ {best_epoch})")

    # ---------------- training ----------------
    num_batches = len(train_loader) if not args.limit_train_batches else min(args.limit_train_batches,
                                                                              len(train_loader))
    for epoch in range(start_epoch, args.num_epochs + 1):
        branch.train()
        lr = optimizer.param_groups[0]["lr"]
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for step, (wav, labels) in enumerate(itertools.islice(train_loader, num_batches), 1):
            wav, labels = wav.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            emb, logits = forward_with_embedding(frontend, branch, frontend.project(wav))
            ce = F.cross_entropy(logits, labels)
            var_penalty = torch.clamp(0.5 - emb.var(dim=0).mean(), min=0.0)
            loss = ce + args.variance_weight * var_penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)
            optimizer.step()

            loss_sum += ce.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.numel()
            if step % args.log_every == 0 or step == num_batches:
                log.info(f"epoch {epoch} [{step}/{num_batches}] ce {ce.item():.4f} (avg {loss_sum / step:.4f}) "
                         f"var_penalty {var_penalty.item():.4f} acc {100 * correct / seen:.2f}% lr {lr:.2e} "
                         f"{(time.time() - t0) / step:.2f}s/batch")
        scheduler.step()
        train_loss, train_acc, train_time = loss_sum / num_batches, 100 * correct / seen, time.time() - t0

        t1 = time.time()
        eer, acc = validate(frontend, branch, dev_loader, device, log)
        if eer < best_eer:
            best_eer, best_epoch = eer, epoch
            save_branch(best_path, "cm", config, branch, epoch, eer)
        torch.save({"epoch": epoch, "config": config, "state_dict": branch.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "best_metric": best_eer, "best_epoch": best_epoch}, last_path)
        log.info(f"epoch {epoch}: train ce {train_loss:.4f} acc {train_acc:.2f}% ({train_time:.0f}s) | "
                 f"dev EER {eer:.4f}% acc {acc:.2f}% ({time.time() - t1:.0f}s) | "
                 f"best {best_eer:.4f}% @ epoch {best_epoch}")

    log.info(f"done: best dev EER {best_eer:.4f}% at epoch {best_epoch} -> {best_path}")


if __name__ == "__main__":
    main()
