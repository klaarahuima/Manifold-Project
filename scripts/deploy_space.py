"""
Uploads the web demo to a Hugging Face Space.
Log in first with `huggingface-cli login` (or set HF_TOKEN).

    python scripts/deploy_space.py --repo-id <user>/<space-name>
"""
import argparse
import os

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="app")
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    # the Space keeps its own README.md (it holds the Space settings), so don't overwrite it
    api.upload_folder(folder_path=args.folder, repo_id=args.repo_id, repo_type="space",
                      ignore_patterns=["README.md"])
    print(f"uploaded {args.folder}/ to https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
