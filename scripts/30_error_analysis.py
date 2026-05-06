"""Phase 3 (Round 3) — error analysis on the tuned DistilBERT.

Where do the 17% of mis-classifications cluster? Stratify by:
  - source (fox/nbc — confusion matrix)
  - headline length (token-count bins)
  - topic (from 11_label_topics)
  - date / provenance (course / sitemap / homepage; pre/post cutoffs)
  - confidence (softmax max prob)

Also dumps the top confidently-wrong examples for qualitative review.

Run AFTER the DistilBERT sweep (uses distilbert_sweep_<best_idx>/).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

MAX_LEN = 64


def _resolve_best_distilbert() -> Path:
    res = lio.RESULTS / "19_distilbert_hpsearch.json"
    if res.exists():
        d = json.loads(res.read_text())
        idx = d["best_config"]["config_idx"]
        ck = lio.checkpoint_dir(f"distilbert_sweep_{idx:02d}")
        if (ck / "config.json").exists():
            return ck
    # Fallback
    fb = lio.checkpoint_dir("distilbert_all_augmented")
    return fb


def _predict(ckpt: Path, headlines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), 64):
            batch = headlines[i : i + 64]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    p = np.concatenate(probs, axis=0)
    preds = p.argmax(1)
    return p, preds


def _bucket_length(n: int) -> str:
    if n <= 6:
        return "≤6"
    if n <= 9:
        return "7-9"
    if n <= 12:
        return "10-12"
    if n <= 15:
        return "13-15"
    return "16+"


def _bucket_year(d: str | None) -> str:
    if not isinstance(d, str) or len(d) < 4:
        return "unknown"
    return d[:4]


def main() -> None:
    val = lio.load_parquet(lio.split_path("random_val")).reset_index(drop=True)
    print(f"Loaded {len(val)} val rows")

    ckpt = _resolve_best_distilbert()
    print(f"Using checkpoint: {ckpt}")

    probs, preds = _predict(ckpt, val["headline"].tolist())
    val["pred"] = preds
    val["correct"] = (val["pred"] == val["label"]).astype(int)
    val["confidence"] = probs.max(axis=1)
    val["prob_fox"] = probs[:, 1]

    # Optional: join topics if labeled
    topics_path = lio.CLEANED / "headlines_topics.parquet"
    if topics_path.exists():
        topics = lio.load_parquet(topics_path)[["url", "topic"]].drop_duplicates("url")
        val = val.merge(topics, on="url", how="left")
    else:
        val["topic"] = None

    val["len_tokens"] = val["headline"].str.split().str.len()
    val["len_bucket"] = val["len_tokens"].map(_bucket_length)
    val["year"] = val["date"].astype("string").str[:4].fillna("unknown")

    overall_acc = float(val["correct"].mean())
    n = int(len(val))
    print(f"\noverall accuracy: {overall_acc:.4f}  (n={n})")

    summary: dict = {"overall_accuracy": overall_acc, "n": n, "checkpoint": str(ckpt), "stratifications": {}}

    # 1. Confusion matrix
    cm = pd.crosstab(val["label"], val["pred"], rownames=["true"], colnames=["pred"], margins=True)
    print(f"\nconfusion matrix:\n{cm}")
    summary["confusion_matrix"] = cm.to_dict()

    def _stratify(col: str) -> None:
        g = val.groupby(col, dropna=False).agg(
            n=("correct", "size"),
            acc=("correct", "mean"),
            conf=("confidence", "mean"),
        ).reset_index()
        g = g[g["n"] >= 10].sort_values("acc")
        print(f"\n=== by {col} ===")
        for _, r in g.iterrows():
            print(f"  {str(r[col]):<22} n={int(r['n']):<4d} acc={r['acc']:.3f} conf={r['conf']:.3f}")
        summary["stratifications"][col] = {
            str(r[col]): {"n": int(r["n"]), "acc": float(r["acc"]), "mean_conf": float(r["conf"])}
            for _, r in g.iterrows()
        }

    for col in ["source", "len_bucket", "topic", "provenance", "year"]:
        _stratify(col)

    # 2. Confidence-vs-correct
    print(f"\n=== confidence distribution ===")
    for label, mask in [("correct", val["correct"] == 1), ("wrong", val["correct"] == 0)]:
        c = val.loc[mask, "confidence"]
        print(f"  {label:<8} n={len(c):<4d} mean={c.mean():.3f} median={c.median():.3f} q25={c.quantile(0.25):.3f} q75={c.quantile(0.75):.3f}")
    summary["confidence_stats"] = {
        "correct": {
            "mean": float(val.loc[val.correct == 1, "confidence"].mean()),
            "median": float(val.loc[val.correct == 1, "confidence"].median()),
        },
        "wrong": {
            "mean": float(val.loc[val.correct == 0, "confidence"].mean()),
            "median": float(val.loc[val.correct == 0, "confidence"].median()),
        },
    }

    # 3. High-confidence WRONG predictions
    wrong = val[val["correct"] == 0].sort_values("confidence", ascending=False)
    print(f"\n=== top 25 confidently-WRONG predictions ===")
    show_cols = ["confidence", "label", "pred", "source", "topic", "len_tokens", "headline"]
    for _, r in wrong.head(25).iterrows():
        truth = "fox" if r["label"] == 1 else "nbc"
        guess = "fox" if r["pred"] == 1 else "nbc"
        print(f"  conf={r['confidence']:.3f} truth={truth} pred={guess} topic={str(r.get('topic','-'))[:14]:<14} len={r['len_tokens']:<3} | {r['headline'][:90]}")
    summary["confident_wrong_samples"] = wrong.head(25)[show_cols].to_dict(orient="records")

    # 4. Low-confidence (model unsure) RIGHT predictions
    right_unsure = val[val["correct"] == 1].sort_values("confidence").head(15)
    print(f"\n=== bottom 15 unsure-but-RIGHT predictions ===")
    for _, r in right_unsure.iterrows():
        truth = "fox" if r["label"] == 1 else "nbc"
        print(f"  conf={r['confidence']:.3f} truth={truth} | {r['headline'][:100]}")

    lio.save_result("30_error_analysis", summary)
    print(f"\n30_error_analysis | overall acc {overall_acc:.4f}, results saved")


if __name__ == "__main__":
    main()
