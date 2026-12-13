"""Prepare the VoxCeleb lists used by ``train_asv.py``.

* ``--vox2_dir``: VoxCeleb2 audio as 16 kHz WAV in ``<speaker>/<session>/<utt>.wav``; the
  released checkpoint used the dev and test speakers together (6,112 speakers) in one root
  -> ``<out_dir>/vox2_train.csv`` (``file,speaker,attack``; paths relative to
  ``--vox2_dir``, attack ``a00`` = bona fide), sorted by speaker and path.
* ``--vox1_dir``: VoxCeleb1 audio in ``<speaker>/<session>/<utt>.wav``
  -> ``<out_dir>/vox1_wav.scp`` (``<speaker>/<session>/<utt>.wav <absolute path>``).
* ``--vox1_trials``: official VoxCeleb1 trial list (``<1|0> <enroll> <test>``, e.g.
  the cleaned VoxCeleb1-O list ``veri_test2.txt``)
  -> ``<out_dir>/vox1_O_cleaned.kaldi`` (``<enroll> <test> target|nontarget``).

    python spoofceleb/prepare_voxceleb.py --vox2_dir /path/to/voxceleb2/wav \
        --vox1_dir /path/to/voxceleb1/wav --vox1_trials /path/to/voxceleb1/veri_test2.txt \
        --out_dir data/spoofceleb
"""

import argparse
import csv
import os
from pathlib import Path


def utterances(root: str):
    """Sorted relative paths ``<speaker>/<session>/<utt>.wav`` under ``root``."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(p.relative_to(root).as_posix() for p in root.glob("*/*/*.wav"))


def write_vox2_csv(vox2_dir: str, out_csv: str) -> None:
    rows = sorted(((rel, rel.split("/")[0], "a00") for rel in utterances(vox2_dir)), key=lambda r: (r[1], r[0]))
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker", "attack"])
        writer.writerows(rows)
    print(f"{out_csv}: {len(rows)} utterances, {len({r[1] for r in rows})} speakers")


def write_vox1_wav_scp(vox1_dir: str, out_scp: str) -> None:
    rels = utterances(vox1_dir)
    with open(out_scp, "w") as f:
        for rel in rels:
            f.write(f"{rel} {os.path.abspath(os.path.join(vox1_dir, rel))}\n")
    print(f"{out_scp}: {len(rels)} utterances")


def write_vox1_trials(trials_txt: str, out_trials: str) -> None:
    n = 0
    with open(trials_txt) as fin, open(out_trials, "w") as fout:
        for line in fin:
            parts = line.split()
            if len(parts) != 3:
                continue
            label, enroll, test = parts
            fout.write(f"{enroll} {test} {'target' if label == '1' else 'nontarget'}\n")
            n += 1
    print(f"{out_trials}: {n} trials")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vox2_dir", help="VoxCeleb2 WAV root (<speaker>/<session>/<utt>.wav), dev + test speakers")
    ap.add_argument("--vox1_dir", help="VoxCeleb1 WAV root (<speaker>/<session>/<utt>.wav)")
    ap.add_argument("--vox1_trials", help="official VoxCeleb1 trial list, e.g. veri_test2.txt (VoxCeleb1-O cleaned)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if not (args.vox2_dir or args.vox1_dir or args.vox1_trials):
        ap.error("nothing to do: give --vox2_dir, --vox1_dir and/or --vox1_trials")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.vox2_dir:
        write_vox2_csv(args.vox2_dir, os.path.join(args.out_dir, "vox2_train.csv"))
    if args.vox1_dir:
        write_vox1_wav_scp(args.vox1_dir, os.path.join(args.out_dir, "vox1_wav.scp"))
    if args.vox1_trials:
        write_vox1_trials(args.vox1_trials, os.path.join(args.out_dir, "vox1_O_cleaned.kaldi"))


if __name__ == "__main__":
    main()
