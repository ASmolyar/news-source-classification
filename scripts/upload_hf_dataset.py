"""Upload the cleaned headlines dataset to a Hugging Face Dataset repo.

Requires HF_TOKEN env var or `hf auth login` first.

Usage:
    HF_USER=ASmolyar uv run python scripts/upload_hf_dataset.py

Creates / updates dataset at: <HF_USER>/cis5190-fox-nbc-headlines
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parent.parent
DATASET_FILES = [
    "data/cleaned/headlines.parquet",
    "data/cleaned/headlines_topics.parquet",
    "data/cleaned/neutral.parquet",
    "data/splits/random_train.parquet",
    "data/splits/random_val.parquet",
]

README = "Fox vs NBC headlines for CIS 5190 Track B.\n"


def main() -> None:
    user = os.environ.get("HF_USER")
    if not user:
        sys.exit("Set HF_USER (e.g. HF_USER=ASmolyar)")
    repo_id = f"{user}/cis5190-fox-nbc-headlines"

    api = HfApi()
    create_repo(repo_id, repo_type="dataset", exist_ok=True, private=False)

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(README)
        tmp = f.name
    api.upload_file(path_or_fileobj=tmp, path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    os.unlink(tmp)
    print("uploaded README.md")

    for rel in DATASET_FILES:
        p = ROOT / rel
        if not p.exists():
            print(f"skip (missing): {rel}")
            continue
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=rel.split("/")[-1],
            repo_id=repo_id,
            repo_type="dataset",
        )
        print(f"uploaded {p.name}")

    api.update_repo_settings(repo_id=repo_id, repo_type="dataset", gated="manual")
    print("dataset gated (manual approval)")

    print(f"\ndone. Dataset: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
