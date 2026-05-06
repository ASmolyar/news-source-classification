"""Phase 3 (Round 2) — DeBERTa-v3-base training.

DistilBERT is a 2019 model. DeBERTa-v3-base is widely reported as ~2-4pp
better than DistilBERT on text classification benchmarks (better
disentangled-attention encoder, better small-data behavior). Direct swap of
`base_model` in `lib.train_local.train_distilbert_local`.

Mini-sweep over (lr, epochs) since DeBERTa is bigger and the global hp
landscape isn't necessarily transferable from DistilBERT's sweep.

Output:
    data/checkpoints/deberta_sweep_<idx>/
    data/checkpoints/deberta_tuned/
    data/results/20_deberta_train.json
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.train_local import train_distilbert_local

BASE_MODEL = "roberta-base"  # Originally tried microsoft/deberta-v3-base, hit a sentencepiece issue with transformers 5.x. RoBERTa uses BPE, no spm dependency.

CONFIGS = [
    {"lr": 1e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 2e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 3e-5, "epochs": 3, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 2e-5, "epochs": 5, "max_length": 64, "warmup_ratio": 0.1, "weight_decay": 0.01},
    {"lr": 3e-5, "epochs": 5, "max_length": 96, "warmup_ratio": 0.1, "weight_decay": 0.01},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    configs = CONFIGS[: args.limit] if args.limit else CONFIGS

    train_path = lio.split_path("random_train")
    val_path = lio.split_path("random_val")

    print(f"Running {len(configs)} DeBERTa configs (base={BASE_MODEL}).")

    results = []
    t_start = time.time()
    for i, cfg in enumerate(configs):
        out_dir = f"deberta_sweep_{i:02d}"
        print(f"\n=== Config {i+1}/{len(configs)}: {cfg} ===")
        try:
            summary = train_distilbert_local(
                train_path=train_path,
                val_path=val_path,
                out_dir_name=out_dir,
                epochs=cfg["epochs"],
                learning_rate=cfg["lr"],
                batch_size=16,  # DeBERTa is bigger; halve batch size for MPS memory
                max_length=cfg["max_length"],
                warmup_ratio=cfg["warmup_ratio"],
                weight_decay=cfg["weight_decay"],
                seed=0,
                base_model=BASE_MODEL,
            )
        except Exception as e:
            print(f"  ! failed: {type(e).__name__}: {e}")
            continue
        record = {
            "config_idx": i,
            "requested": cfg,
            "actual": summary["config"],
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

    results.sort(key=lambda r: (-r["val_accuracy"], r["val_loss"]))
    best = results[0]
    print(f"\n=== Best: config {best['config_idx']} val_acc={best['val_accuracy']:.4f} ===")

    print("\nRefitting best config on full corpus …")
    refit_summary = train_distilbert_local(
        train_path=lio.headlines_path(),
        val_path=val_path,
        out_dir_name="deberta_tuned",
        epochs=best["requested"]["epochs"],
        learning_rate=best["requested"]["lr"],
        batch_size=16,
        max_length=best["requested"]["max_length"],
        warmup_ratio=best["requested"]["warmup_ratio"],
        weight_decay=best["requested"]["weight_decay"],
        seed=0,
        base_model=BASE_MODEL,
    )

    # Free disk: drop loser checkpoints
    for r in results[1:]:
        ck = Path(r["checkpoint_dir"])
        if ck.exists():
            shutil.rmtree(ck, ignore_errors=True)

    summary = {
        "base_model": BASE_MODEL,
        "n_configs_run": len(results),
        "best_config": best,
        "all_results": results,
        "refit": {
            "checkpoint_dir": refit_summary["checkpoint_dir"],
            "metrics": refit_summary["metrics"],
            "elapsed_sec": refit_summary["elapsed_sec"],
        },
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    lio.save_result("20_deberta_train", summary)
    print(
        f"\n20_deberta_train | best_val_acc={best['val_accuracy']:.4f}  "
        f"refit_ckpt={refit_summary['checkpoint_dir']}  total={summary['total_elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
