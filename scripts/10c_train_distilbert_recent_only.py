"""Phase 3 — fine-tune DistilBERT on recent-only data (≥ 2025-01-20). Lead leaderboard candidate.

Tests H6: does training on the recent zeitgeist match or beat the all-augmented
model on the held-out current slice, despite far less training data? If yes,
this becomes the leaderboard submission.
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
    ap.add_argument("--train", default=str(lio.split_path("recent_only_train")))
    ap.add_argument("--val", default=str(lio.split_path("recent_only_val")))
    ap.add_argument("--out-dir", default="distilbert_recent_only")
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
    lio.save_result("10c_train_distilbert_recent_only", summary)
    acc = summary["metrics"].get("eval_accuracy")
    print(f"10c_train_distilbert_recent_only | acc={acc:.4f} ckpt={summary['checkpoint_dir']} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
