"""EER and min a-DCF (architecture-agnostic DCF, Shim et al., Odyssey 2024)."""

from typing import Dict, Tuple

import numpy as np

# Cost model used for SpoofCeleb (WildSpoof) and ASVspoof5 SASV evaluation
A_DCF_PARAMS = dict(c_miss=1.0, c_fa_non=10.0, c_fa_spf=10.0, p_tar=0.9405, p_non=0.0095, p_spf=0.05)


def compute_eer(target_scores, nontarget_scores) -> Tuple[float, float]:
    """Return (EER in [0, 1], threshold). Higher score = target."""
    tar = np.asarray(target_scores, dtype=float)
    non = np.asarray(nontarget_scores, dtype=float)
    scores = np.concatenate((tar, non))
    labels = np.concatenate((np.ones(tar.size), np.zeros(non.size)))
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    tar_sums = np.cumsum(labels)
    non_sums = non.size - (np.arange(1, scores.size + 1) - tar_sums)
    frr = np.concatenate(([0.0], tar_sums / tar.size))
    far = np.concatenate(([1.0], non_sums / non.size))
    thr = np.concatenate(([scores[order[0]] - 0.001], scores[order]))
    i = int(np.argmin(np.abs(frr - far)))
    return float(np.mean((frr[i], far[i]))), float(thr[i])


def compute_min_a_dcf(target, nontarget, spoof, c_miss=1.0, c_fa_non=10.0, c_fa_spf=10.0,
                      p_tar=0.9405, p_non=0.0095, p_spf=0.05) -> Tuple[float, float]:
    """Return (normalized min a-DCF, threshold)."""
    tar = np.sort(np.asarray(target, dtype=float))
    non = np.sort(np.asarray(nontarget, dtype=float))
    spf = np.sort(np.asarray(spoof, dtype=float))
    thr = np.unique(np.concatenate((tar, non, spf)))
    p_miss = np.searchsorted(tar, thr, side="left") / tar.size
    p_fa_non = (non.size - np.searchsorted(non, thr, side="left")) / non.size
    p_fa_spf = (spf.size - np.searchsorted(spf, thr, side="left")) / spf.size
    dcf = c_miss * p_tar * p_miss + c_fa_non * p_non * p_fa_non + c_fa_spf * p_spf * p_fa_spf
    default = min(c_miss * p_tar, c_fa_non * p_non + c_fa_spf * p_spf)
    i = int(np.argmin(dcf))
    return float(dcf[i] / default), float(thr[i])


def sasv_metrics(sasv, asv, cm, labels) -> Dict[str, float]:
    """All SASV metrics from per-trial scores.

    ``labels`` holds 'target', 'nontarget' or 'spoof' per trial; ``cm`` is the
    bona fide probability of the test utterance. EERs are returned in %.
    """
    labels = np.asarray(labels)
    sasv, asv, cm = (np.asarray(x, dtype=float) for x in (sasv, asv, cm))
    tar, non, spf = labels == "target", labels == "nontarget", labels == "spoof"
    return {
        "sasv_eer": 100 * compute_eer(sasv[tar], sasv[non | spf])[0],
        "sv_eer": 100 * compute_eer(asv[tar], asv[non])[0],
        "spf_eer": 100 * compute_eer(sasv[tar], sasv[spf])[0],
        "min_a_dcf": compute_min_a_dcf(sasv[tar], sasv[non], sasv[spf], **A_DCF_PARAMS)[0],
        "num_target": int(tar.sum()),
        "num_nontarget": int(non.sum()),
        "num_spoof": int(spf.sum()),
    }


def cm_eer(bonafide_scores, spoof_scores) -> float:
    """CM EER in %."""
    return 100 * compute_eer(bonafide_scores, spoof_scores)[0]
