"""SASV evaluation of a unified checkpoint on SpoofCeleb.

Every trial of the official SASV protocol (enroll, test, label) is scored as

    s_ASV  = cosine(e_enroll, e_test)            (ASV branch)
    s_CM   = P(bona fide | test)                 (CM branch)
    s_SASV = sigmoid(s_ASV) * s_CM

and the script reports SASV-EER, SV-EER (target vs non-target), SPF-EER
(target vs spoof), min a-DCF and CM-EER. CM-EER is computed per utterance over
``--cm_list`` (default: metadata/evaluation.csv); pass ``--cm_list none`` to
compute it over the unique test utterances of the trial protocol instead.

Extraction can be split over several GPUs/processes with --num_shards and
--shard_id (stage ``extract``), followed by a single ``score`` stage; see
run_eval.sh. With the defaults everything runs in one process.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from usasv import UnifiedSASV  # noqa: E402
from usasv.fusion import sasv_score  # noqa: E402
from usasv.inference import extract_to_cache, load_cache  # noqa: E402
from usasv.model import is_local_checkpoint  # noqa: E402
from usasv.metrics import cm_eer, sasv_metrics  # noqa: E402


def read_trials(path):
    """SpoofCeleb SASV protocol CSV: enroll_file,test_file,label (target|nontarget|spoof)."""
    trials = []
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] in ("enroll_file", "enrollment"):
                continue
            trials.append((row[0], row[1], row[2].strip()))
    return trials


def read_cm_list(path):
    """SpoofCeleb metadata CSV: file,speaker,attack (attack a00 = bona fide)."""
    with open(path) as f:
        return [(r["file"], "bonafide" if r["attack"] == "a00" else "spoof") for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="areffarhadi/unified-SASV",
                    help="local checkpoint dir, or a Hugging Face repo id")
    ap.add_argument("--subfolder", default="spoofceleb", help="subfolder inside a Hugging Face repo")
    ap.add_argument("--data_root", "--spoofceleb_dir", dest="data_root", required=True, help="SpoofCeleb root containing flac/, metadata/, protocol/")
    ap.add_argument("--split", default="evaluation", choices=["development", "evaluation"])
    ap.add_argument("--protocol", default=None,
                    help="trial CSV (default: <data_root>/protocol/sasv_<split>_evaluation_protocol.csv)")
    ap.add_argument("--cm_list", default=None,
                    help="utterance list for CM-EER (default: <data_root>/metadata/<split>.csv; 'none' = trial test files)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "extract", "score"])
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    audio_dir = os.path.join(args.data_root, "flac", args.split)
    protocol = args.protocol or os.path.join(args.data_root, "protocol", f"sasv_{args.split}_evaluation_protocol.csv")
    trials = read_trials(protocol)
    cm_items = None
    if (args.cm_list or "").lower() != "none":
        cm_items = read_cm_list(args.cm_list or os.path.join(args.data_root, "metadata", f"{args.split}.csv"))

    files = {f for e, t, _ in trials for f in (e, t)}
    if cm_items:
        files |= {f for f, _ in cm_items}
    files = sorted(files)
    cache_dir = os.path.join(args.out_dir, "cache")

    if args.stage in ("all", "extract"):
        model = UnifiedSASV.from_pretrained(args.model, subfolder=None if is_local_checkpoint(args.model) else args.subfolder,
                                            device=args.device)
        shard_ids = range(args.num_shards) if args.stage == "all" else [args.shard_id]
        for sid in shard_ids:
            extract_to_cache(model, files, [os.path.join(audio_dir, f) for f in files], cache_dir,
                             sid, args.num_shards, args.batch_size, args.num_workers)
        if args.stage == "extract":
            return

    index, emb, prob = load_cache(cache_dir, args.num_shards)
    e_idx = np.array([index[e] for e, _, _ in trials])
    t_idx = np.array([index[t] for _, t, _ in trials])
    labels = np.array([lab for _, _, lab in trials])
    asv = np.einsum("ij,ij->i", emb[e_idx], emb[t_idx])
    cm = prob[t_idx]
    sasv = sasv_score(asv, cm)

    metrics = sasv_metrics(sasv, asv, cm, labels)
    if cm_items:
        cm_scores = np.array([prob[index[f]] for f, _ in cm_items])
        cm_labels = np.array([lab for _, lab in cm_items])
        metrics["cm_eer"] = cm_eer(cm_scores[cm_labels == "bonafide"], cm_scores[cm_labels == "spoof"])
        metrics["cm_eer_list"] = "metadata"
    else:
        test_files = sorted({t for _, t, _ in trials})
        test_lab = {t: ("spoof" if lab == "spoof" else "bonafide") for _, t, lab in trials}
        s = np.array([prob[index[t]] for t in test_files])
        l = np.array([test_lab[t] for t in test_files])
        metrics["cm_eer"] = cm_eer(s[l == "bonafide"], s[l == "spoof"])
        metrics["cm_eer_list"] = "trial test utterances"

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "sasv_scores.tsv"), "w") as f:
        f.write("enroll\ttest\tlabel\tasv_score\tcm_score\tsasv_score\n")
        for (e, t, lab), a, c, s in zip(trials, asv, cm, sasv):
            f.write(f"{e}\t{t}\t{lab}\t{a:.6f}\t{c:.6f}\t{s:.6f}\n")
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"SpoofCeleb {args.split}: {metrics['num_target']} target / {metrics['num_nontarget']} non-target / "
          f"{metrics['num_spoof']} spoof trials")
    print(f"  SASV-EER  {metrics['sasv_eer']:.3f} %")
    print(f"  SV-EER    {metrics['sv_eer']:.3f} %")
    print(f"  SPF-EER   {metrics['spf_eer']:.3f} %")
    print(f"  CM-EER    {metrics['cm_eer']:.3f} %  ({metrics['cm_eer_list']})")
    print(f"  min a-DCF {metrics['min_a_dcf']:.4f}")


if __name__ == "__main__":
    main()
