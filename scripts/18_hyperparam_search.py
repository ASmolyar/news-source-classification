"""Randomized hyperparameter search for the leaderboard pipeline.

Search space:
  * Vectorizers: word TF-IDF (1-1 / 1-2 / 1-3 grams) and char TF-IDF (2-4 / 3-5 / 3-6 / 4-6).
    Both: min_df, max_features, sublinear_tf, lowercase.
  * Classifier: Logistic Regression (C in {.1, .5, 1, 2, 5, 10}, class_weight in {None, "balanced"})
    OR LinearSVC (same C grid, class_weight in {None, "balanced"}).

We use RandomizedSearchCV with 3-fold CV on rand_train, scored by accuracy.
After the search, refit the best config on rand_train, evaluate on the
held-out rand_val, and (if it beats the existing 17_train pipeline)
re-train the best config on the full corpus and overwrite submission/tfidf_lr.pkl.

Outputs:
    data/results/18_hyperparam_search.json
    submission/tfidf_lr.pkl  (overwritten only if improved)
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block

OUT_DIR = lio.ROOT / "submission"


def _build_pipeline(clf_kind: str = "logreg") -> Pipeline:
    """Skeleton pipeline; the search overrides hyperparams."""
    if clf_kind == "logreg":
        clf = LogisticRegression(max_iter=4000, random_state=0)
    elif clf_kind == "svc":
        clf = LinearSVC(max_iter=4000, random_state=0)
    else:
        raise ValueError(clf_kind)

    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                lowercase=True, analyzer="word", sublinear_tf=True
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                lowercase=False, analyzer="char_wb", sublinear_tf=True
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", clf),
        ]
    )


def _param_dist(clf_kind: str) -> dict:
    word_ngrams = [(1, 1), (1, 2), (1, 3)]
    char_ngrams = [(2, 4), (3, 5), (3, 6), (4, 6)]
    base = {
        "features__word__ngram_range": word_ngrams,
        "features__word__min_df": [1, 2, 3, 5],
        "features__word__max_features": [10000, 20000, 40000, 80000, None],
        "features__word__sublinear_tf": [True, False],
        "features__char__ngram_range": char_ngrams,
        "features__char__min_df": [1, 2, 3, 5],
        "features__char__max_features": [20000, 40000, 60000, 100000, None],
        "features__char__sublinear_tf": [True, False],
    }
    if clf_kind == "logreg":
        base.update(
            {
                "clf__C": loguniform(0.05, 20),
                "clf__class_weight": [None, "balanced"],
                "clf__solver": ["liblinear", "saga"],
            }
        )
    else:  # svc
        base.update(
            {
                "clf__C": loguniform(0.05, 20),
                "clf__class_weight": [None, "balanced"],
            }
        )
    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=60, help="Random configs per classifier kind.")
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline-acc", type=float, default=0.796, help="Replace current submission only if best > this.")
    args = ap.parse_args()

    df = lio.load_parquet(lio.headlines_path())
    train_df = df[df["split_random"] == "train"]
    val_df = df[df["split_random"] == "val"]
    X_train = train_df["headline"].tolist()
    y_train = train_df["label"].values
    X_val = val_df["headline"].tolist()
    y_val = val_df["label"].values

    print(f"Search corpus: train={len(X_train)} val={len(X_val)} | n_iter={args.n_iter} cv={args.cv}")

    summaries = {}
    best_overall = {"score": -1.0, "kind": None, "params": None}

    for clf_kind in ("logreg", "svc"):
        print(f"\n=== {clf_kind} ===")
        pipe = _build_pipeline(clf_kind)
        params = _param_dist(clf_kind)
        search = RandomizedSearchCV(
            pipe,
            param_distributions=params,
            n_iter=args.n_iter,
            cv=args.cv,
            scoring="accuracy",
            n_jobs=args.n_jobs,
            random_state=args.seed,
            error_score=0.0,
            verbose=1,
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - t0
        cv_score = float(search.best_score_)

        # Held-out val
        val_preds = search.best_estimator_.predict(X_val)
        val_rep = report_block(y_val, val_preds)

        summaries[clf_kind] = {
            "cv_best_score": cv_score,
            "val_eval": val_rep,
            "best_params": {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v) for k, v in search.best_params_.items()},
            "n_configs_tried": int(args.n_iter),
            "elapsed_sec": round(elapsed, 1),
        }
        print(f"  cv={cv_score:.4f}  val_acc={val_rep['accuracy']:.4f}  in {elapsed:.0f}s")
        for k, v in search.best_params_.items():
            print(f"    {k}: {v}")

        if val_rep["accuracy"] > best_overall["score"]:
            best_overall = {"score": float(val_rep["accuracy"]), "kind": clf_kind, "estimator": search.best_estimator_, "params": search.best_params_}

    print(f"\n=== Best overall: {best_overall['kind']} val_acc={best_overall['score']:.4f} (baseline {args.baseline_acc:.4f}) ===")

    summary = {
        "baseline_acc": args.baseline_acc,
        "best_kind": best_overall["kind"],
        "best_val_acc": best_overall["score"],
        "improved": bool(best_overall["score"] > args.baseline_acc),
        "by_classifier": summaries,
    }

    if best_overall["score"] > args.baseline_acc:
        # Refit on full corpus.
        full_X = df["headline"].tolist()
        full_y = df["label"].values
        best = best_overall["estimator"]
        # Re-build with the same params and refit on full data.
        clf_kind = best_overall["kind"]
        pipe = _build_pipeline(clf_kind)
        pipe.set_params(**best_overall["params"])
        pipe.fit(full_X, full_y)

        OUT_DIR.mkdir(exist_ok=True)
        with open(OUT_DIR / "tfidf_lr.pkl", "wb") as f:
            pickle.dump(pipe, f)
        print(f"  → saved refit pipeline to {OUT_DIR / 'tfidf_lr.pkl'}")
        summary["refit_full_corpus_n"] = int(len(full_X))
        summary["pipeline_replaced"] = True
    else:
        summary["pipeline_replaced"] = False
        print(f"  → no improvement; left existing submission/tfidf_lr.pkl in place")

    lio.save_result("18_hyperparam_search", summary)


if __name__ == "__main__":
    main()
