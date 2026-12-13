"""Train the ASV branch of the Unified Shared Encoder on VoxCeleb2 + SpoofCeleb.

The frozen W2V-BERT 2.0 encoder runs every Conformer layer with the branch's
wavelet + regular prompts; the layer-fused MHFA head maps all 24 layer outputs
to a 256-d speaker embedding, trained with ArcFace over the speakers of
VoxCeleb2 (dev + test) and the bona fide part of SpoofCeleb train (SpoofCeleb speaker
indices follow the VoxCeleb2 ones). Only the prompts, the head and the ArcFace
weights are optimized.

Validation after every epoch:

* SpoofCeleb development (bona fide only): cosine scores of up to 100k
  utterance pairs drawn with a fixed seed; this EER selects ``best_branch.pt``.
* VoxCeleb1-O (optional, reported only): Kaldi ``wav.scp`` + trials (only the
  utterances of the trial list are embedded).

    python spoofceleb/train_asv.py --spoofceleb_dir /path/to/SpoofCeleb \
        --vox2_dir /path/to/voxceleb2/wav --vox2_csv data/spoofceleb/vox2_train.csv \
        --vox1_wav_scp data/spoofceleb/vox1_wav.scp --vox1_trials data/spoofceleb/vox1_O_cleaned.kaldi \
        --out_dir exp/spoofceleb_asv
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofceleb.common import load_last, log_metrics, save_best_branch, save_last, setup_run  # noqa: E402
from spoofceleb.data import (GaussianNoise, SpeakerDataset, WavScpDataset, evenly_spaced_subset,  # noqa: E402
                             read_trials, sample_pairs)
from usasv.audio import NUM_SAMPLES  # noqa: E402
from usasv.frontend import DEFAULT_BACKBONE, W2VBertFrontend  # noqa: E402
from usasv.losses import ArcFaceLoss  # noqa: E402
from usasv.metrics import compute_eer  # noqa: E402
from usasv.model import ASVBranch  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--spoofceleb_dir", required=True,
                   help="SpoofCeleb root with flac/{train,development} and metadata/{train,development}.csv")
    g.add_argument("--vox2_dir", required=True, help="VoxCeleb2 WAV root (paths in --vox2_csv are relative to it)")
    g.add_argument("--vox2_csv", required=True, help="VoxCeleb2 list from prepare_voxceleb.py")
    g.add_argument("--vox1_wav_scp", help="VoxCeleb1 wav.scp from prepare_voxceleb.py (optional validation)")
    g.add_argument("--vox1_trials", help="VoxCeleb1 Kaldi trials from prepare_voxceleb.py (optional validation)")
    g.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="samples per utterance (first ~4 s)")
    g.add_argument("--noise_aug", action=argparse.BooleanOptionalAction, default=True,
                   help="Gaussian-noise augmentation of training utterances (see data.GaussianNoise)")
    g.add_argument("--max_val_pairs", type=int, default=100000, help="SpoofCeleb validation pairs")

    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default=DEFAULT_BACKBONE)
    g.add_argument("--num_prompt_tokens", type=int, default=6)
    g.add_argument("--num_wavelet_tokens", type=int, default=4)
    g.add_argument("--prompt_dropout", type=float, default=0.1)
    g.add_argument("--num_heads", type=int, default=8, help="MHFA attention heads")
    g.add_argument("--compression_dim", type=int, default=128, help="MHFA key/value compression")
    g.add_argument("--embedding_dim", type=int, default=256)
    g.add_argument("--adapter_bottleneck", type=int, default=128)
    g.add_argument("--head_dropout", type=float, default=0.1)
    g.add_argument("--arcface_margin", type=float, default=0.3)
    g.add_argument("--arcface_scale", type=float, default=30.0)

    g = ap.add_argument_group("optimization")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--num_epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-4, help="AdamW; cosine annealing to lr/100 over --num_epochs")
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--val_interval", type=int, default=1, help="validate every N epochs")

    g = ap.add_argument_group("run")
    g.add_argument("--out_dir", required=True)
    g.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    g.add_argument("--device", default="cuda")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--log_interval", type=int, default=500, help="batches between training log lines")
    g.add_argument("--limit_train_batches", type=int, default=None, help="quick test: batches per epoch")
    g.add_argument("--limit_val_items", type=int, default=None, help="quick test: utterances per validation set")
    return ap.parse_args(argv)


def branch_config(args, num_layers: int = 24, hidden_size: int = 1024) -> dict:
    """Keyword arguments of :class:`usasv.model.ASVBranch` (stored in the checkpoint)."""
    return dict(num_layers=num_layers, hidden_size=hidden_size, num_prompt_tokens=args.num_prompt_tokens,
                num_wavelet_tokens=args.num_wavelet_tokens, prompt_dropout=args.prompt_dropout,
                num_heads=args.num_heads, compression_dim=args.compression_dim, embedding_dim=args.embedding_dim,
                adapter_bottleneck=args.adapter_bottleneck, head_dropout=args.head_dropout)


@torch.no_grad()
def embed(frontend, asv, loader, device):
    """-> (utterance ids, L2-normalized embeddings (N, E), remaining batch fields)."""
    asv.eval()
    ids, embs, extra = [], [], []
    for wav, batch_ids, *rest in loader:
        emb = asv(frontend, frontend.project(wav.to(device)))
        embs.append(F.normalize(emb, p=2, dim=1).cpu().numpy())
        ids.extend(batch_ids)
        extra.extend(rest[0].tolist() if rest else [])
    return ids, np.concatenate(embs), extra


def eer_percent(target, nontarget, logger, name) -> float:
    if len(target) == 0 or len(nontarget) == 0:
        logger.info(f"  {name}: no target or no non-target scores, EER undefined")
        return float("nan")
    return 100.0 * compute_eer(target, nontarget)[0]


def validate_spoofceleb(frontend, asv, loader, device, max_pairs, logger) -> float:
    _, emb, speakers = embed(frontend, asv, loader, device)
    i, j = sample_pairs(len(emb), max_pairs)
    scores = np.sum(emb[i] * emb[j], axis=1)
    same = np.asarray(speakers)[i] == np.asarray(speakers)[j]
    return eer_percent(scores[same], scores[~same], logger, "SpoofCeleb dev")


def validate_voxceleb1(frontend, asv, loader, trials, device, logger) -> float:
    ids, emb, _ = embed(frontend, asv, loader, device)
    index = {k: n for n, k in enumerate(ids)}
    tar, non = [], []
    for enroll, test, is_target in trials:
        if enroll in index and test in index:
            (tar if is_target else non).append(float(emb[index[enroll]] @ emb[index[test]]))
    return eer_percent(np.array(tar), np.array(non), logger, "VoxCeleb1")


def main(argv=None):
    args = parse_args(argv)
    logger = setup_run(args)
    device = torch.device(args.device)

    # ---------------- data ----------------
    augment = GaussianNoise() if args.noise_aug else None
    vox2 = SpeakerDataset(args.vox2_dir, args.vox2_csv, args.num_samples, augment)
    spoofceleb = SpeakerDataset(os.path.join(args.spoofceleb_dir, "flac", "train"),
                                os.path.join(args.spoofceleb_dir, "metadata", "train.csv"),
                                args.num_samples, augment, speaker_offset=vox2.num_speakers)
    num_speakers = vox2.num_speakers + spoofceleb.num_speakers
    train_set = ConcatDataset([vox2, spoofceleb])
    logger.info(f"train: VoxCeleb2 {len(vox2)} utts / {vox2.num_speakers} spk + SpoofCeleb bona fide "
                f"{len(spoofceleb)} utts / {spoofceleb.num_speakers} spk = {len(train_set)} utts / {num_speakers} spk")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kw)
    dev_set = evenly_spaced_subset(SpeakerDataset(os.path.join(args.spoofceleb_dir, "flac", "development"),
                                                  os.path.join(args.spoofceleb_dir, "metadata", "development.csv"),
                                                  args.num_samples), args.limit_val_items)
    dev_loader = DataLoader(dev_set, shuffle=False, **loader_kw)
    logger.info(f"validation: SpoofCeleb dev {len(dev_set)} bona fide utts")
    vox1_loader = vox1_trials = None
    if args.vox1_wav_scp and args.vox1_trials:
        vox1_trials = read_trials(args.vox1_trials)
        trial_utts = {utt for enroll, test, _ in vox1_trials for utt in (enroll, test)}
        vox1_set = evenly_spaced_subset(WavScpDataset(args.vox1_wav_scp, args.num_samples, keep=trial_utts),
                                        args.limit_val_items)
        vox1_loader = DataLoader(vox1_set, shuffle=False, **loader_kw)
        logger.info(f"validation: VoxCeleb1 {len(vox1_set)} utts, {len(vox1_trials)} trials")

    # ---------------- model ----------------
    frontend = W2VBertFrontend(args.backbone).to(device)
    config = branch_config(args, frontend.num_layers, frontend.hidden_size)
    asv = ASVBranch(**config).to(device)
    arcface = ArcFaceLoss(args.embedding_dim, num_speakers, args.arcface_scale, args.arcface_margin).to(device)
    params = list(asv.parameters()) + list(arcface.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.lr * 0.01)
    logger.info(f"ASV branch config: {config}")
    logger.info(f"trainable parameters: branch {sum(p.numel() for p in asv.parameters()):,} "
                f"+ ArcFace {sum(p.numel() for p in arcface.parameters()):,}")

    start_epoch, best_eer, best_epoch = 1, math.inf, 0
    if args.resume and (last := load_last(args.out_dir)) is not None:
        if last["num_speakers"] != num_speakers:
            raise ValueError(f"last.pt has {last['num_speakers']} speakers, data has {num_speakers}")
        asv.load_state_dict(last["branch_state"])
        arcface.load_state_dict(last["arcface_state"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        start_epoch, best_eer, best_epoch = last["epoch"] + 1, last["best_metric"], last["best_epoch"]
        logger.info(f"resumed from epoch {last['epoch']} (best SpoofCeleb dev EER {best_eer:.4f}% @ {best_epoch})")

    # ---------------- training ----------------
    for epoch in range(start_epoch, args.num_epochs + 1):
        asv.train()
        frontend.train()  # the backbone itself stays in eval mode
        lr = optimizer.param_groups[0]["lr"]
        num_batches = len(train_loader) if args.limit_train_batches is None else min(args.limit_train_batches,
                                                                                     len(train_loader))
        total_loss, correct, seen, t0 = 0.0, 0, 0, time.time()
        for step, (wav, _, speaker) in enumerate(train_loader, 1):
            wav, speaker = wav.to(device, non_blocking=True), speaker.to(device, non_blocking=True)
            loss, logits = arcface(asv(frontend, frontend.project(wav)), speaker)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()

            total_loss += loss.item() * speaker.size(0)
            correct += (logits.argmax(dim=1) == speaker).sum().item()
            seen += speaker.size(0)
            if step % args.log_interval == 0 or step == num_batches:
                logger.info(f"epoch {epoch} [{step}/{num_batches}] loss {loss.item():.4f} "
                            f"avg {total_loss / seen:.4f} acc {100 * correct / seen:.2f}% lr {lr:.2e} "
                            f"({(time.time() - t0) / step:.2f} s/batch)")
            if step == num_batches:
                break
        scheduler.step()
        record = {"epoch": epoch, "lr": lr, "train_loss": total_loss / seen, "train_acc": 100 * correct / seen}

        if epoch % args.val_interval == 0:
            record["spoofceleb_dev_eer"] = validate_spoofceleb(frontend, asv, dev_loader, device,
                                                               args.max_val_pairs, logger)
            if vox1_loader is not None:
                record["voxceleb1_eer"] = validate_voxceleb1(frontend, asv, vox1_loader, vox1_trials, device, logger)
            logger.info(f"epoch {epoch} validation: SpoofCeleb dev EER {record['spoofceleb_dev_eer']:.4f}%"
                        + (f", VoxCeleb1 EER {record['voxceleb1_eer']:.4f}%" if "voxceleb1_eer" in record else ""))
            if record["spoofceleb_dev_eer"] < best_eer:
                best_eer, best_epoch = record["spoofceleb_dev_eer"], epoch
                save_best_branch(args.out_dir, "asv", config, asv, epoch, best_eer)
                logger.info(f"  new best (SpoofCeleb dev EER {best_eer:.4f}%) -> best_branch.pt")
        record["time_min"] = (time.time() - t0) / 60
        log_metrics(args.out_dir, record)
        save_last(args.out_dir, {"epoch": epoch, "config": config, "num_speakers": num_speakers,
                                 "branch_state": asv.state_dict(), "arcface_state": arcface.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                 "best_metric": best_eer, "best_epoch": best_epoch})

    logger.info(f"done; best SpoofCeleb dev EER {best_eer:.4f}% at epoch {best_epoch}")


if __name__ == "__main__":
    main()
