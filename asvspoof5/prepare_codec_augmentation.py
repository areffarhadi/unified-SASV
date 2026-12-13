"""Write the offline Speex copies of the ASVspoof5 training audio used by codec augmentation.

Every file listed in the training protocol is encoded and decoded with Speex
through ffmpeg and saved as 16 kHz FLAC:

    <output_dir>/speex_wb_q{0,2,5,8}/<FILE_ID>.flac   wideband:   resampled to 16 kHz, Speex quality 0/2/5/8
    <output_dir>/speex_nb_q{0,2,5,8}/<FILE_ID>.flac   narrowband: resampled to 8 kHz,  Speex quality 0/2/5/8

(8 conditions x 182,357 files for the full training set). Requires an
``ffmpeg`` binary built with ``libspeex``. Existing outputs are skipped, so
the script can be re-run after an interruption.

    python asvspoof5/prepare_codec_augmentation.py \
        --audio_dir $DATA/flac_T --protocol $DATA/ASVspoof5.train.tsv \
        --output_dir $DATA/flac_T_codec_aug --num_workers 16
"""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

QUALITIES = (0, 2, 5, 8)
BANDS = {"wb": 16000, "nb": 8000}  # Speex mode -> encoder sample rate


def speex_round_trip(src: str, dst: str, quality: int, sample_rate: int) -> None:
    """src -> Speex (``sample_rate``, ``quality``) -> 16 kHz mono FLAC ``dst``."""
    encode = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", str(sample_rate), "-ac", "1",
              "-c:a", "libspeex", "-quality", str(quality), "-f", "ogg", "pipe:1"]
    decode = ["ffmpeg", "-y", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", dst]
    enc = subprocess.Popen(encode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    dec = subprocess.Popen(decode, stdin=enc.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    enc.stdout.close()
    try:
        _, err = dec.communicate(timeout=60)
        enc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        enc.kill()
        dec.kill()
        raise RuntimeError("ffmpeg timed out")
    if dec.returncode != 0:
        raise RuntimeError(err.decode().strip())


def run(tasks, num_workers: int, desc: str) -> int:
    failed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(speex_round_trip, *t): t for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc, unit="file"):
            try:
                fut.result()
            except Exception as e:  # keep going; a re-run retries failed files
                failed += 1
                dst = futures[fut][1]
                if os.path.exists(dst):
                    os.unlink(dst)
                print(f"failed: {futures[fut][0]}: {e}", file=sys.stderr)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio_dir", required=True, help="ASVspoof5 training audio (flac_T)")
    ap.add_argument("--protocol", required=True, help="ASVspoof5.train.tsv (all listed files are processed)")
    ap.add_argument("--output_dir", required=True, help="e.g. flac_T_codec_aug (pass it as --codec_aug_dir)")
    ap.add_argument("--num_workers", type=int, default=8, help="parallel ffmpeg pipelines")
    ap.add_argument("--limit", type=int, default=None, help="only the first N protocol files (for testing)")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found (it must be built with libspeex)")

    with open(args.protocol) as f:
        ids = [p[1] for p in (line.split() for line in f) if len(p) >= 2]
    files = [(i, os.path.join(args.audio_dir, f"{i}.flac")) for i in ids[:args.limit]]
    files = [(i, path) for i, path in files if os.path.exists(path)]
    print(f"{len(files)} input files")

    failed = 0
    for band, sample_rate in BANDS.items():
        for q in QUALITIES:
            name = f"speex_{band}_q{q}"
            out_dir = os.path.join(args.output_dir, name)
            os.makedirs(out_dir, exist_ok=True)
            tasks = [(path, os.path.join(out_dir, f"{i}.flac"), q, sample_rate) for i, path in files
                     if not os.path.exists(os.path.join(out_dir, f"{i}.flac"))]
            print(f"{name}: {len(files) - len(tasks)} done, {len(tasks)} to process")
            failed += run(tasks, args.num_workers, name)
    if failed:
        sys.exit(f"{failed} files failed; re-run to retry them")


if __name__ == "__main__":
    main()
