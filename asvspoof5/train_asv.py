"""Train the ASV branch of the unified model on ASVspoof5.

Frozen W2V-BERT 2.0 + ASV branch (wavelet prompts + MHFA head), trained with
ArcFace over the speakers of the bona fide utterances in ASVspoof5.train.tsv.
Training audio: RawBoost (algo 4), then codec augmentation, then the first
``audio_len`` samples (repeated if shorter) and mean/variance normalization.

After every epoch the branch is scored on the bona fide trials (target +
non-target) of the Track 2 development protocol: the enrollment model is the
re-normalized mean of the three L2-normalized enrollment embeddings, the score
is the cosine similarity, and the epoch with the lowest EER is written to
``<out_dir>/best_branch.pt``.

    python asvspoof5/train_asv.py \
        --train_audio $DATA/flac_T --train_protocol $DATA/ASVspoof5.train.tsv \
        --dev_audio $DATA/flac_D \
        --dev_enroll $DATA/ASVspoof5.dev.track_2.enroll.tsv \
        --dev_trial $DATA/ASVspoof5.dev.track_2.trial.tsv \
        --codec_aug_dir $DATA/flac_T_codec_aug --out_dir exp/asvspoof5_asv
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
from usasv.losses import ArcFaceLoss  # noqa: E402
from usasv.model import ASVBranch  # noqa: E402

from common import load_resume, save_args, save_branch, setup_logging, validation_eer  # noqa: E402
from data import (ASVspoof5Audio, TrainAugmentation, asv_train_items, even_subset,  # noqa: E402
                  read_bonafide_trials, read_enrollment)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--train_audio", required=True, help="ASVspoof5 training audio (flac_T)")
    g.add_argument("--train_protocol", required=True, help="ASVspoof5.train.tsv (bona fide rows are used)")
    g.add_argument("--dev_audio", required=True, help="ASVspoof5 development audio (flac_D)")
    g.add_argument("--dev_enroll", required=True, help="ASVspoof5.dev.track_2.enroll.tsv")
    g.add_argument("--dev_trial", required=True, help="ASVspoof5.dev.track_2.trial.tsv")
    g.add_argument("--out_dir", required=True)
    g.add_argument("--audio_len", type=int, default=64600, help="samples per utterance (~4 s)")
    g = ap.add_argument_group("augmentation")
    g.add_argument("--rawboost_algo", type=int, default=4, help="RawBoost algorithm (0 = off)")
    g.add_argument("--codec_aug_prob", type=float, default=0.35, help="codec augmentation probability (0 = off)")
    g.add_argument("--codec_aug_dir", default=None,
                   help="offline Speex files written by prepare_codec_augmentation.py")
    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default=DEFAULT_BACKBONE)
    g.add_argument("--num_prompt_tokens", type=int, default=15)
    g.add_argument("--num_wavelet_tokens", type=int, default=8)
    g.add_argument("--prompt_dropout", type=float, default=0.1)
    g.add_argument("--num_heads", type=int, default=8, help="MHFA heads")
    g.add_argument("--compression_dim", type=int, default=128, help="MHFA key/value compression")
    g.add_argument("--embedding_dim", type=int, default=256)
    g.add_argument("--adapter_bottleneck", type=int, default=128)
    g.add_argument("--head_dropout", type=float, default=0.1)
    g.add_argument("--arcface_margin", type=float, default=0.3)
    g.add_argument("--arcface_scale", type=float, default=30.0)
    g = ap.add_argument_group("optimization")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--num_epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-4, help="AdamW; cosine decay to lr/100 over num_epochs")
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--grad_clip", type=float, default=1.0, help="max gradient L2 norm")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--seed", type=int, default=None, help="optional RNG seed (unset for the released model)")
    g.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    g.add_argument("--log_every", type=int, default=200, help="log every N training batches")
    g = ap.add_argument_group("quick tests")
    g.add_argument("--limit_train_batches", type=int, default=None, help="train on at most N batches per epoch")
    g.add_argument("--limit_val_items", type=int, default=None, help="validate on N evenly spaced dev trials")
    return ap.parse_args()


def branch_config(args, num_layers: int = 24, hidden_size: int = 1024) -> dict:
    """Keyword arguments of :class:`usasv.model.ASVBranch` (stored in best_branch.pt)."""
    return dict(num_layers=num_layers, hidden_size=hidden_size, num_prompt_tokens=args.num_prompt_tokens,
                num_wavelet_tokens=args.num_wavelet_tokens, prompt_dropout=args.prompt_dropout,
                num_heads=args.num_heads, compression_dim=args.compression_dim, embedding_dim=args.embedding_dim,
                adapter_bottleneck=args.adapter_bottleneck, head_dropout=args.head_dropout)


@torch.no_grad()
def embed(frontend, branch, utts, audio_dir, args, device):
    """{utterance id: L2-normalized embedding (float32 numpy)}."""
    loader = DataLoader(ASVspoof5Audio([(u, u) for u in utts], audio_dir, args.audio_len),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    out = {}
    for wav, ids in loader:
        emb = F.normalize(branch(frontend, frontend.project(wav.to(device))), p=2, dim=1)
        out.update(zip(ids, emb.cpu().numpy()))
    return out


def validate(frontend, branch, enrollment, trials, args, device, log):
    """Track 2 dev EER (%) on bona fide target / non-target trials."""
    branch.eval()
    trials = [t for t in trials if t[0] in enrollment]
    speakers = sorted({spk for spk, _, _ in trials})
    enroll_utts = sorted({u for spk in speakers for u in enrollment[spk]})
    test_utts = sorted({utt for _, utt, _ in trials})
    emb = embed(frontend, branch, enroll_utts + test_utts, args.dev_audio, args, device)

    models = {}
    for spk in speakers:
        centroid = np.mean([emb[u] for u in enrollment[spk]], axis=0)
        models[spk] = centroid / (np.linalg.norm(centroid) + 1e-8)
    scores = np.array([np.dot(models[spk], emb[utt]) for spk, utt, _ in trials])
    is_target = np.array([t for _, _, t in trials], dtype=bool)
    eer = validation_eer(scores[is_target], scores[~is_target])
    log.info(f"  dev: {len(speakers)} speakers, {len(enroll_utts)} enrollment + {len(test_utts)} test utts, "
             f"{int(is_target.sum())} target / {int((~is_target).sum())} non-target trials, EER {eer:.4f}%")
    return eer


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
    train_items, speakers = asv_train_items(args.train_protocol, args.train_audio)
    augment = TrainAugmentation(args.rawboost_algo, args.codec_aug_prob, args.codec_aug_dir)
    train_loader = DataLoader(ASVspoof5Audio(train_items, args.train_audio, args.audio_len, augment),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=True)
    enrollment = read_enrollment(args.dev_enroll)
    dev_trials = even_subset(read_bonafide_trials(args.dev_trial), args.limit_val_items)
    log.info(f"train: {len(train_items)} bona fide utterances, {len(speakers)} speakers")
    log.info(f"augmentation: {augment.describe()}")
    if args.codec_aug_prob > 0 and not args.codec_aug_dir:
        log.warning("WARNING: no --codec_aug_dir; the released model also used the offline Speex files")

    # ---------------- model ----------------
    frontend = W2VBertFrontend(args.backbone).to(device)
    config = branch_config(args, frontend.num_layers, frontend.hidden_size)
    branch = ASVBranch(**config).to(device)
    arcface = ArcFaceLoss(args.embedding_dim, len(speakers), scale=args.arcface_scale,
                          margin=args.arcface_margin).to(device)
    params = [p for p in itertools.chain(branch.parameters(), arcface.parameters()) if p.requires_grad]
    assert not any(p.requires_grad for p in frontend.parameters())  # the backbone is never optimized
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.lr * 0.01)
    log.info(f"ASV branch config: {config}")
    log.info(f"trainable parameters: {sum(p.numel() for p in params):,} "
             f"(branch {sum(p.numel() for p in branch.parameters()):,}, ArcFace {arcface.weight.numel():,})")

    start_epoch, best_eer, best_epoch = 1, float("inf"), 0
    last_path, best_path = os.path.join(args.out_dir, "last.pt"), os.path.join(args.out_dir, "best_branch.pt")
    if args.resume:
        ckpt = load_resume(last_path, config)
        if ckpt is not None:
            branch.load_state_dict(ckpt["state_dict"])
            arcface.load_state_dict(ckpt["arcface"])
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
            # embeddings are L2-normalized before ArcFace (which normalizes again)
            emb = F.normalize(branch(frontend, frontend.project(wav)), p=2, dim=1)
            loss, logits = arcface(emb, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)
            optimizer.step()

            loss_sum += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.numel()
            if step % args.log_every == 0 or step == num_batches:
                log.info(f"epoch {epoch} [{step}/{num_batches}] loss {loss.item():.4f} "
                         f"(avg {loss_sum / step:.4f}) acc {100 * correct / seen:.2f}% lr {lr:.2e} "
                         f"{(time.time() - t0) / step:.2f}s/batch")
        scheduler.step()
        train_loss, train_acc, train_time = loss_sum / num_batches, 100 * correct / seen, time.time() - t0

        t1 = time.time()
        eer = validate(frontend, branch, enrollment, dev_trials, args, device, log)
        if eer < best_eer:
            best_eer, best_epoch = eer, epoch
            save_branch(best_path, "asv", config, branch, epoch, eer)
        torch.save({"epoch": epoch, "config": config, "state_dict": branch.state_dict(),
                    "arcface": arcface.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best_metric": best_eer, "best_epoch": best_epoch},
                   last_path)
        log.info(f"epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.2f}% ({train_time:.0f}s) | "
                 f"dev EER {eer:.4f}% ({time.time() - t1:.0f}s) | best {best_eer:.4f}% @ epoch {best_epoch}")

    log.info(f"done: best dev EER {best_eer:.4f}% at epoch {best_epoch} -> {best_path}")


if __name__ == "__main__":
    main()
