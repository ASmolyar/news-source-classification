"""Phase 3 — fine-tune DistilBERT on pre-cutoff data only (analytical model).

Training data: headlines dated < 2023-10-07 (chrono_pre slice). Internal 90/10
random val for sanity; the headline number is chrono_post evaluated by 08.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.train_local import train_distilbert_local


def _ensure_pre_cutoff_splits() -> tuple[Path, Path]:
    """Derive an internal 90/10 random split inside the pre-cutoff slice."""
    pre = lio.load_parquet(lio.split_path("chrono_pre"))
    rng = np.random.default_rng(0)
    idx = np.arange(len(pre))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(pre) * 0.1)))
    val_idx = set(idx[:n_val].tolist())
    pre = pre.copy().reset_index(drop=True)
    pre["split_pre_cutoff"] = ["val" if i in val_idx else "train" for i in range(len(pre))]
    train_path = lio.split_path("pre_cutoff_train")
    val_path = lio.split_path("pre_cutoff_val")
    lio.save_parquet(pre[pre["split_pre_cutoff"] == "train"], train_path)
    lio.save_parquet(pre[pre["split_pre_cutoff"] == "val"], val_path)
    return train_path, val_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="distilbert_pre_cutoff")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_path, val_path = _ensure_pre_cutoff_splits()
    summary = train_distilbert_local(
        train_path=train_path,
        val_path=val_path,
        out_dir_name=args.out_dir,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    lio.save_result("10b_train_distilbert_pre_cutoff", summary)
    acc = summary["metrics"].get("eval_accuracy")
    print(f"10b_train_distilbert_pre_cutoff | acc={acc:.4f} ckpt={summary['checkpoint_dir']} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
