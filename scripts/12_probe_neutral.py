"""Phase 3 — neutral-source probe with val-entropy calibration baseline.

Score the all-data DistilBERT on:
    (a) the random_val (in-distribution Fox/NBC headlines), and
    (b) data/cleaned/neutral.parquet (AP + BBC headlines, never trained on).

Compute prediction-entropy distributions for both. The headline finding is
the **contrast** between (a) and (b), not absolute neutral entropy — wire-
service register is OOD by construction, so a high neutral entropy on its
own is uninterpretable.

Outputs:
    data/results/12_probe_neutral.json     # summary stats
    data/results/12_probe_neutral/         # raw probs + entropies for figures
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
from lib.metrics import entropy

MAX_LEN = 64


def _resolve_ckpt(ckpt: Path) -> Path:
    if (ckpt / "config.json").exists():
        return ckpt
    inner = ckpt / "checkpoint"
    if (inner / "config.json").exists():
        return inner
    raise SystemExit(f"No HF checkpoint in {ckpt}")


def _predict_probs(model, tokenizer, headlines: list[str], device: str, batch_size: int = 64) -> np.ndarray:
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i : i + batch_size]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def _entropy_stats(ent: np.ndarray) -> dict:
    return {
        "mean": float(ent.mean()),
        "median": float(np.median(ent)),
        "std": float(ent.std()),
        "p10": float(np.percentile(ent, 10)),
        "p90": float(np.percentile(ent, 90)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(lio.checkpoint_dir("distilbert_all_data")))
    ap.add_argument("--val", default=str(lio.split_path("random_val")))
    ap.add_argument("--neutral", default=str(lio.neutral_path()))
    args = ap.parse_args()

    ckpt = _resolve_ckpt(Path(args.checkpoint))
    print(f"Loading {ckpt}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    val_df = lio.load_parquet(Path(args.val))
    neutral_df = lio.load_parquet(Path(args.neutral))

    val_probs = _predict_probs(model, tokenizer, val_df["headline"].tolist(), device)
    neutral_probs = _predict_probs(model, tokenizer, neutral_df["headline"].tolist(), device)

    val_ent = entropy(val_probs)
    neutral_ent = entropy(neutral_probs)

    # Neutral skew: fraction predicted as Fox.
    neutral_pred_fox = float((neutral_probs.argmax(1) == 1).mean())

    out_dir = lio.RESULTS / "12_probe_neutral"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "val.npz", probs=val_probs, entropy=val_ent, headlines=np.array(val_df["headline"].tolist(), dtype=object))
    np.savez(out_dir / "neutral.npz", probs=neutral_probs, entropy=neutral_ent, headlines=np.array(neutral_df["headline"].tolist(), dtype=object))

    summary = {
        "checkpoint": str(ckpt),
        "n_val": int(len(val_df)),
        "n_neutral": int(len(neutral_df)),
        "val_entropy": _entropy_stats(val_ent),
        "neutral_entropy": _entropy_stats(neutral_ent),
        "entropy_contrast_mean": float(neutral_ent.mean() - val_ent.mean()),
        "neutral_fraction_predicted_fox": neutral_pred_fox,
    }
    lio.save_result("12_probe_neutral", summary)
    print(
        f"12_probe_neutral | val_H={summary['val_entropy']['mean']:.3f} "
        f"neutral_H={summary['neutral_entropy']['mean']:.3f} "
        f"contrast={summary['entropy_contrast_mean']:+.3f} "
        f"neutral_fox_share={neutral_pred_fox:.2f}"
    )


if __name__ == "__main__":
    main()
