"""SASV evaluation of a unified checkpoint on ASVspoof5 Track 2.

Each trial (speaker, test utterance, label) is scored against the speaker's
enrollment utterances:

    s_ASV  = mean_i cosine(e_enroll_i, e_test)   (ASV branch)
    s_CM   = P(bona fide | test)                 (CM branch)
    s_SASV = sigmoid(s_ASV) * s_CM

and the script reports min a-DCF, SASV-EER, SV-EER (target vs non-target),
SPF-EER (target vs spoof) and CM-EER (CM score of the test utterance of every
trial, bona fide vs spoof).

The evaluation set has ~500k unique utterances: split the extraction over
GPUs with --num_shards/--shard_id (stage ``extract``) and run the ``score``
stage once all shards exist; see run_eval.sh.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from usasv import UnifiedSASV  # noqa: E402
from usasv.fusion import sasv_score  # noqa: E402
from usasv.inference import extract_to_cache, load_cache  # noqa: E402
from usasv.model import is_local_checkpoint  # noqa: E402
from usasv.metrics import cm_eer, sasv_metrics  # noqa: E402


def read_enroll(path):
    """ASVspoof5.<split>.track_2.enroll.tsv: <speaker> <utt1,utt2,...>"""
    enroll = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                enroll[parts[0]] = parts[1].split(",")
    return enroll


def read_trials(path):
    """ASVspoof5.<split>.track_2.trial.tsv: <speaker> <test utt> <gender> <attack|bonafide> <target|nontarget|spoof>"""
    trials = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5:
                trials.append((parts[0], parts[1], parts[3], parts[4]))
    return trials


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="areffarhadi/unified-SASV",
                    help="local checkpoint dir, or a Hugging Face repo id")
    ap.add_argument("--subfolder", default="asvspoof5", help="subfolder inside a Hugging Face repo")
    ap.add_argument("--audio_dir", required=True, help="directory with <utt>.flac (e.g. flac_E_eval)")
    ap.add_argument("--enroll", required=True, help="ASVspoof5.<split>.track_2.enroll.tsv")
    ap.add_argument("--trials", required=True, help="ASVspoof5.<split>.track_2.trial.tsv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "extract", "score"])
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    enroll = read_enroll(args.enroll)
    trials = read_trials(args.trials)
    utts = sorted({u for spk, *_ in trials for u in enroll[spk]} | {t for _, t, _, _ in trials})
    cache_dir = os.path.join(args.out_dir, "cache")

    if args.stage in ("all", "extract"):
        model = UnifiedSASV.from_pretrained(args.model, subfolder=None if is_local_checkpoint(args.model) else args.subfolder,
                                            device=args.device)
        shard_ids = range(args.num_shards) if args.stage == "all" else [args.shard_id]
        for sid in shard_ids:
            extract_to_cache(model, utts, [os.path.join(args.audio_dir, u + ".flac") for u in utts], cache_dir,
                             sid, args.num_shards, args.batch_size, args.num_workers)
        if args.stage == "extract":
            return

    index, emb, prob = load_cache(cache_dir, args.num_shards)
    # one averaged-cosine scorer per speaker: mean_i <e_i, t> = <mean_i e_i, t>
    spk_mean = {spk: emb[[index[u] for u in us]].mean(axis=0) for spk, us in enroll.items()
                if all(u in index for u in us)}
    by_spk = defaultdict(list)
    for i, (spk, _, _, _) in enumerate(trials):
        by_spk[spk].append(i)
    asv = np.zeros(len(trials))
    t_idx = np.array([index[t] for _, t, _, _ in trials])
    for spk, rows in by_spk.items():
        asv[rows] = emb[t_idx[rows]] @ spk_mean[spk]
    cm = prob[t_idx]
    sasv = sasv_score(asv, cm)
    labels = np.array([lab for *_, lab in trials])

    metrics = sasv_metrics(sasv, asv, cm, labels)
    metrics["cm_eer"] = cm_eer(cm[labels != "spoof"], cm[labels == "spoof"])

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "sasv_scores.tsv"), "w") as f:
        f.write("speaker\ttest\tattack\tlabel\tasv_score\tcm_score\tsasv_score\n")
        for (spk, t, att, lab), a, c, s in zip(trials, asv, cm, sasv):
            f.write(f"{spk}\t{t}\t{att}\t{lab}\t{a:.6f}\t{c:.6f}\t{s:.6f}\n")
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"ASVspoof5 Track 2: {metrics['num_target']} target / {metrics['num_nontarget']} non-target / "
          f"{metrics['num_spoof']} spoof trials")
    print(f"  min a-DCF {metrics['min_a_dcf']:.4f}")
    print(f"  SASV-EER  {metrics['sasv_eer']:.3f} %")
    print(f"  SV-EER    {metrics['sv_eer']:.3f} %")
    print(f"  SPF-EER   {metrics['spf_eer']:.3f} %")
    print(f"  CM-EER    {metrics['cm_eer']:.3f} %")


if __name__ == "__main__":
    main()
