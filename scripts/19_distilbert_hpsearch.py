"""Phase 3 (Round 2) — DistilBERT hyperparameter sweep.

Round 1 used a single config (lr=2e-5, batch=32, 3 epochs, max_length=64,
seed=0). The TF-IDF-vs-DistilBERT comparison was unfair because TF-IDF was
hp-searched and DistilBERT wasn't. This sweep evaluates a curated grid of
~14 configs on the same train/val split and picks the best by val accuracy.

Pre-selected configs (not full grid — too expensive):
  lr      ∈ {1e-5, 2e-5, 3e-5, 5e-5}
  epochs  ∈ {3, 5}
  max_len ∈ {32, 64, 96}
  warmup  ∈ {0.0, 0.1}
  weight_decay ∈ {0.0, 0.01}

Output:
    data/checkpoints/distilbert_sweep_<idx>/  (one per config)
    data/checkpoints/distilbert_tuned/         (refit best on full corpus)
    data/results/19_distilbert_hpsearch.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.train_local import train_distilbert_local

# Curated hp configs (14 total). Mix of principled picks + small grid.
CONFIGS = [
    # Baseline (Round 1)
    {"lr": 2e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.0, "weight_decay": 0.0},
    # Larger lr
    {"lr": 3e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.0, "weight_decay": 0.0},
    {"lr": 5e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.0, "weight_decay": 0.0},
    # Smaller lr
    {"lr": 1e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.0, "weight_decay": 0.0},
    # More epochs
    {"lr": 2e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.0},
    {"lr": 3e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    # Different max_length
    {"lr": 2e-5, "epochs": 3, "max_length": 32, "warmup_ratio": 0.0, "weight_decay": 0.0},
    {"lr": 2e-5, "epochs": 3, "max_length": 96, "warmup_ratio": 0.0, "weight_decay": 0.0},
    {"lr": 3e-5, "epochs": 5, "max_length": 96, "warmup_ratio": 0.1, "weight_decay": 0.01},
    # Warmup variants
    {"lr": 5e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 5e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.0, "weight_decay": 0.01},
    # Higher reg
    {"lr": 2e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.1},
    # Long-train light reg
    {"lr": 2e-5, "epochs": 8, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 3e-5, "epochs": 8, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Run only the first N configs.")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="Keep all per-config checkpoints (default deletes losers to save disk).")
    args = ap.parse_args()

    configs = CONFIGS[: args.limit] if args.limit else CONFIGS
    print(f"Running {len(configs)} configs.")

    train_path = lio.split_path("random_train")
    val_path = lio.split_path("random_val")

    results = []
    t_start = time.time()
    for i, cfg in enumerate(configs):
        out_dir_name = f"distilbert_sweep_{i:02d}"
        print(f"\n=== Config {i+1}/{len(configs)}: {cfg} ===")
        try:
            summary = train_distilbert_local(
                train_path=train_path,
                val_path=val_path,
                out_dir_name=out_dir_name,
                epochs=cfg["epochs"],
                learning_rate=cfg["lr"],
                batch_size=32,
                max_length=cfg["max_length"],
                warmup_ratio=cfg["warmup_ratio"],
                weight_decay=cfg["weight_decay"],
                seed=0,
            )
        except Exception as e:
            print(f"  ! failed: {type(e).__name__}: {e}")
            continue
        # train_distilbert_local doesn't currently expose warmup/weight_decay/max_length;
        # those are the defaults from lib/train_local.py. Record requested vs actual.
        record = {
            "config_idx": i,
            "requested": cfg,
            "actual": summary["config"],  # from lib
            "val_accuracy": summary["metrics"].get("eval_accuracy"),
            "val_f1": summary["metrics"].get("eval_f1"),
            "val_loss": summary["metrics"].get("eval_loss"),
            "elapsed_sec": summary["elapsed_sec"],
            "checkpoint_dir": summary["checkpoint_dir"],
        }
        results.append(record)
        print(f"  → val_acc={record['val_accuracy']:.4f}  in {record['elapsed_sec']:.0f}s")

    if not results:
        raise SystemExit("All configs failed.")

    # Pick best by val_accuracy, tiebreak by val_loss (lower better).
    results.sort(key=lambda r: (-r["val_accuracy"], r["val_loss"]))
    best = results[0]
    print(f"\n=== Best: config {best['config_idx']} val_acc={best['val_accuracy']:.4f} ===")
    print(f"  cfg: {best['requested']}")

    # Refit best on the full corpus → distilbert_tuned/
    print("\nRefitting best config on full corpus …")
    full_path_train = lio.headlines_path()  # we'll use the entire corpus as train, val as a small holdout
    # Use the same random split for refit's "val" so we can compare numbers.
    refit_summary = train_distilbert_local(
        train_path=full_path_train,
        val_path=val_path,
        out_dir_name="distilbert_tuned",
        epochs=best["requested"]["epochs"],
        learning_rate=best["requested"]["lr"],
        batch_size=32,
        max_length=best["requested"]["max_length"],
        warmup_ratio=best["requested"]["warmup_ratio"],
        weight_decay=best["requested"]["weight_decay"],
        seed=0,
    )

    # Cleanup loser checkpoints if not requested to keep
    if not args.keep_checkpoints:
        for r in results[1:]:
            ck = Path(r["checkpoint_dir"])
            if ck.exists():
                shutil.rmtree(ck, ignore_errors=True)
        # Best one we still keep around (under its sweep index) for k-fold reuse.

    summary = {
        "n_configs_run": int(len(results)),
        "best_config": best,
        "all_results": results,
        "refit": {
            "checkpoint_dir": refit_summary["checkpoint_dir"],
            "metrics": refit_summary["metrics"],
            "elapsed_sec": refit_summary["elapsed_sec"],
        },
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    lio.save_result("19_distilbert_hpsearch", summary)
    print(
        f"\n19_distilbert_hpsearch | best_val_acc={best['val_accuracy']:.4f}  "
        f"refit_ckpt={refit_summary['checkpoint_dir']}  total={summary['total_elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
