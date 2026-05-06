"""Phase 3 — head-to-head: all-data vs recent-only DistilBERT on recent_only_val.

Tests H6: does training on the recent zeitgeist (≥ 2025-01-20) match or beat
the all-data model on a held-out slice of recent headlines, despite far less
training data? If the recent-only model wins, that's evidence that current-
era topical mix dominates corpus-size advantage for this task.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block

MAX_LEN = 64


def _resolve_ckpt(ckpt: Path) -> Path:
    if (ckpt / "config.json").exists():
        return ckpt
    inner = ckpt / "checkpoint"
    if (inner / "config.json").exists():
        return inner
    raise SystemExit(f"No HF checkpoint in {ckpt}")


def _eval(ckpt_dir: Path, df: pd.DataFrame) -> dict:
    ckpt = _resolve_ckpt(ckpt_dir)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(df), 64):
            batch = df["headline"].tolist()[i : i + 64]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits
            preds.extend(logits.argmax(-1).cpu().numpy().tolist())
    rep = report_block(df["label"].values, np.array(preds))
    rep["n_train"] = None  # filled in by caller
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-data-ckpt", default=str(lio.checkpoint_dir("distilbert_all_augmented")))
    ap.add_argument("--recent-only-ckpt", default=str(lio.checkpoint_dir("distilbert_recent_only")))
    ap.add_argument("--eval", default=str(lio.split_path("recent_only_val")))
    args = ap.parse_args()

    eval_df = lio.load_parquet(Path(args.eval))
    print(f"Comparing on {len(eval_df)} recent_only_val rows")

    all_rep = _eval(Path(args.all_data_ckpt), eval_df)
    recent_rep = _eval(Path(args.recent_only_ckpt), eval_df)

    summary = {
        "n_eval": int(len(eval_df)),
        "all_data": all_rep,
        "recent_only": recent_rep,
        "delta_recent_minus_all_data": recent_rep["accuracy"] - all_rep["accuracy"],
    }
    lio.save_result("14b_compare_recent_only", summary)
    print(
        f"14b_compare_recent_only | all_data_acc={all_rep['accuracy']:.4f} "
        f"recent_only_acc={recent_rep['accuracy']:.4f} "
        f"Δ={summary['delta_recent_minus_all_data']:+.4f}"
    )


if __name__ == "__main__":
    main()
