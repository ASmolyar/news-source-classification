"""Phase 2 — fine-tune DistilBERT locally (Mac MPS / CUDA / CPU). All-augmented config.

Trains on the all-augmented training set (provided 3,805 ∪ homepage scrape ∪
sitemap scrape, random 80/20). This is one of three leaderboard candidates;
10c_train_distilbert_recent_only is the lead candidate; 10b is the analytical
control. Final leaderboard pick is decided in 14b_compare_recent_only.

Hyperparams: 3 epochs, lr 2e-5, batch 32, max_length 64. Expect ~5-15 min on
M-series MPS, faster on CUDA.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.train_local import train_distilbert_local


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(lio.split_path("random_train")))
    ap.add_argument("--val", default=str(lio.split_path("random_val")))
    ap.add_argument("--out-dir", default="distilbert_all_augmented")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    summary = train_distilbert_local(
        train_path=Path(args.train),
        val_path=Path(args.val),
        out_dir_name=args.out_dir,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    lio.save_result("07_train_distilbert", summary)
    acc = summary["metrics"].get("eval_accuracy")
    print(f"07_train_distilbert | acc={acc:.4f} ckpt={summary['checkpoint_dir']} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
