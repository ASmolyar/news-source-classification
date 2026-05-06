"""Phase 3 (Round 2) — 5-fold CV on the best LinearSVC + DistilBERT + DeBERTa.

The single-split val (n=1368) had an apparent val/CV gap (0.811 vs 0.753 in
the search). This script gives the *honest* accuracy estimate as
mean ± std across 5 folds, replacing single-split val numbers as the
headline.

Run AFTER scripts 18 (sklearn search), 19 (DistilBERT sweep), 20 (DeBERTa).

For each model:
  - sklearn TF-IDF + LinearSVC (cheap, ~1 min total)
  - DistilBERT with best hp from script 19 (5 retrains, ~5 min total on MPS)
  - DeBERTa with best hp from script 20 (5 retrains, ~10-15 min on MPS)

Output:
    data/results/21_kfold_cv.json
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import bootstrap_accuracy_ci
from lib.train_local import train_distilbert_local


def _load_best_sklearn_params() -> tuple[str, dict]:
    res_path = lio.RESULTS / "18_hyperparam_search.json"
    if not res_path.exists():
        raise SystemExit("Run script 18 first (sklearn hp search).")
    res = json.loads(res_path.read_text())
    kind = res["best_kind"]
    params = res["by_classifier"][kind]["best_params"]
    cleaned = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            try:
                cleaned[k] = tuple(int(x.strip()) for x in v.strip("()").split(","))
            except ValueError:
                cleaned[k] = v
        else:
            cleaned[k] = v
    return kind, cleaned


def _build_sklearn_pipeline(kind: str, params: dict) -> Pipeline:
    clf = LinearSVC(max_iter=4000, random_state=0) if kind == "svc" else LogisticRegression(max_iter=4000, random_state=0)
    pipe = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(lowercase=True, analyzer="word", sublinear_tf=True)),
                        ("char", TfidfVectorizer(lowercase=False, analyzer="char_wb", sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", clf),
        ]
    )
    pipe.set_params(**params)
    return pipe


def _kfold_sklearn(headlines: list[str], y: np.ndarray, kind: str, params: dict, n_splits: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    accs: list[float] = []
    for fold, (tr, va) in enumerate(skf.split(headlines, y)):
        pipe = _build_sklearn_pipeline(kind, params)
        pipe.fit([headlines[i] for i in tr], y[tr])
        preds = pipe.predict([headlines[i] for i in va])
        acc = float((preds == y[va]).mean())
        accs.append(acc)
        print(f"    fold {fold}: acc={acc:.4f}  n_val={len(va)}")
    return {
        "fold_accuracies": accs,
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs, ddof=1)),
        "n_splits": n_splits,
    }


def _kfold_transformer(
    df: pd.DataFrame,
    *,
    base_model: str,
    cfg: dict,
    out_dir_prefix: str,
    n_splits: int = 5,
    batch_size: int = 32,
) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    accs: list[float] = []
    for fold, (tr, va) in enumerate(skf.split(df["headline"].values, df["label"].values)):
        train_df = df.iloc[tr]
        val_df = df.iloc[va]
        train_path = lio.SPLITS / f"_kfold_train_{fold}.parquet"
        val_path = lio.SPLITS / f"_kfold_val_{fold}.parquet"
        lio.save_parquet(train_df, train_path)
        lio.save_parquet(val_df, val_path)
        out_dir_name = f"_kfold_{out_dir_prefix}_{fold}"
        try:
            summary = train_distilbert_local(
                train_path=train_path,
                val_path=val_path,
                out_dir_name=out_dir_name,
                epochs=cfg["epochs"],
                learning_rate=cfg["lr"],
                batch_size=batch_size,
                max_length=cfg["max_length"],
                warmup_ratio=cfg["warmup_ratio"],
                weight_decay=cfg["weight_decay"],
                seed=0,
                base_model=base_model,
            )
            acc = summary["metrics"].get("eval_accuracy")
            print(f"    fold {fold}: acc={acc:.4f}  n_val={len(va)}")
            accs.append(float(acc))
        finally:
            # Cleanup checkpoint to save disk
            ck = lio.CHECKPOINTS / out_dir_name
            if ck.exists():
                shutil.rmtree(ck, ignore_errors=True)
            train_path.unlink(missing_ok=True)
            val_path.unlink(missing_ok=True)
    return {
        "fold_accuracies": accs,
        "mean": float(np.mean(accs)) if accs else 0.0,
        "std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "n_splits": n_splits,
    }


def main() -> None:
    df = lio.load_parquet(lio.headlines_path()).reset_index(drop=True)

    out: dict = {"n_total": int(len(df))}
    t_start = time.time()

    # 1. sklearn
    print("\n=== TF-IDF (LinearSVC, search-best) ===")
    kind, params = _load_best_sklearn_params()
    out["sklearn"] = _kfold_sklearn(df["headline"].tolist(), df["label"].values, kind, params)
    print(f"  mean={out['sklearn']['mean']:.4f}  std={out['sklearn']['std']:.4f}")

    # 2. DistilBERT
    res19 = lio.RESULTS / "19_distilbert_hpsearch.json"
    if res19.exists():
        print("\n=== DistilBERT (sweep-best) ===")
        cfg = json.loads(res19.read_text())["best_config"]["requested"]
        out["distilbert"] = _kfold_transformer(
            df, base_model="distilbert-base-uncased", cfg=cfg, out_dir_prefix="distilbert", batch_size=32
        )
        print(f"  mean={out['distilbert']['mean']:.4f}  std={out['distilbert']['std']:.4f}")
    else:
        print("\n  skipped DistilBERT k-fold: 19_distilbert_hpsearch.json missing")

    # 3. DeBERTa
    res20 = lio.RESULTS / "20_deberta_train.json"
    if res20.exists():
        print("\n=== DeBERTa (sweep-best) ===")
        cfg = json.loads(res20.read_text())["best_config"]["requested"]
        out["deberta"] = _kfold_transformer(
            df, base_model="microsoft/deberta-v3-base", cfg=cfg, out_dir_prefix="deberta", batch_size=16
        )
        print(f"  mean={out['deberta']['mean']:.4f}  std={out['deberta']['std']:.4f}")
    else:
        print("\n  skipped DeBERTa k-fold: 20_deberta_train.json missing")

    out["total_elapsed_sec"] = round(time.time() - t_start, 1)
    lio.save_result("21_kfold_cv", out)
    print(f"\n21_kfold_cv done in {out['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
