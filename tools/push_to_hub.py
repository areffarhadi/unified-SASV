"""Upload unified checkpoints (and a model card) to a Hugging Face model repo.

    huggingface-cli login            # or set HF_TOKEN
    python tools/push_to_hub.py --repo_id <user>/unified-SASV --folder hf_release/

``--folder`` should contain one sub-directory per checkpoint (each with
config.json + model.safetensors) and optionally a README.md model card.
"""

import argparse

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo_id", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--message", default="Upload unified SASV checkpoints")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=args.folder,
                      commit_message=args.message, ignore_patterns=["*.tmp*", ".*"])
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
