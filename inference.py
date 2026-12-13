"""Score one SASV trial with a released checkpoint.

    python inference.py --checkpoint spoofceleb --enroll enroll1.flac [enroll2.flac ...] --test test.flac
    python inference.py --checkpoint asvspoof5  --enroll e1.flac e2.flac e3.flac --test test.flac

``--checkpoint`` is ``spoofceleb`` or ``asvspoof5`` (downloaded from the
Hugging Face Hub, repo ``areffarhadi/unified-SASV``) or a local directory with
config.json and model.safetensors. With several enrollment files the ASV score
is the mean cosine similarity over them.

Output: ASV score (cosine), CM score (P(bona fide) of the test utterance) and
SASV score = sigmoid(ASV) * CM. Higher means "accept".
"""

import argparse

import torch

from usasv import UnifiedSASV, load_audio, sasv_score
from usasv.model import is_local_checkpoint

HF_REPO = "areffarhadi/unified-SASV"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="spoofceleb", help="spoofceleb | asvspoof5 | local checkpoint dir")
    ap.add_argument("--enroll", nargs="+", required=True, help="enrollment audio file(s)")
    ap.add_argument("--test", required=True, help="test audio file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if is_local_checkpoint(args.checkpoint):
        model = UnifiedSASV.from_pretrained(args.checkpoint, device=args.device)
    else:
        model = UnifiedSASV.from_pretrained(HF_REPO, subfolder=args.checkpoint, device=args.device)

    n = model.config.get("num_samples")
    wavs = torch.stack([load_audio(p, n) for p in args.enroll + [args.test]]).to(args.device)
    with torch.no_grad():
        out = model(wavs)
    emb = out["asv_embedding"]
    asv = (emb[:-1] @ emb[-1]).mean()
    cm = out["bonafide_prob"][-1]
    sasv = sasv_score(asv, cm)

    print(f"ASV  score (cosine)        : {asv.item():.4f}")
    print(f"CM   score (P bona fide)   : {cm.item():.4f}")
    print(f"SASV score (sigmoid*P_bona): {sasv.item():.4f}")


if __name__ == "__main__":
    main()
