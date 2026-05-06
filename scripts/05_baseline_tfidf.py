"""Phase 1 — TF-IDF (word) + Logistic Regression baseline.

Reproduces the staff baseline (~66%) and reports the same model on:
  * random val (all-data model)
  * post-cutoff chrono val (using a model trained only on pre-cutoff data)

This is the first leaderboard entry.

Writes data/results/05_baseline_tfidf.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block


def _make_pipeline(max_features: int = 100) -> Pipeline:
    """Match the staff-baseline configuration: 100 word features, LR."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", max_features=max_features)),
            ("clf", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )


def _fit_eval(train_df, eval_dfs: dict[str, pd.DataFrame], max_features: int) -> dict:
    pipe = _make_pipeline(max_features=max_features)
    pipe.fit(train_df["headline"].tolist(), train_df["label"].values)
    out = {"train_size": int(len(train_df)), "max_features": max_features, "evals": {}}
    for name, edf in eval_dfs.items():
        if len(edf) == 0:
            out["evals"][name] = {"skipped": True, "reason": "empty"}
            continue
        preds = pipe.predict(edf["headline"].tolist())
        out["evals"][name] = report_block(edf["label"].values, preds)
    return out


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())

    rand_train = df[df["split_random"] == "train"]
    rand_val = df[df["split_random"] == "val"]
    chrono_pre = df[df["split_chrono"] == "pre_cutoff"]
    chrono_post = df[df["split_chrono"] == "post_cutoff"]

    # Staff-baseline replica: trained on all-data random train, evaluated on
    # random val. Expect ~66% accuracy.
    staff_replica = _fit_eval(
        rand_train,
        {"random_val": rand_val},
        max_features=100,
    )

    # Honest temporal-generalization measurement: trained on pre-cutoff only,
    # evaluated on post-cutoff held-out.
    chrono_eval = _fit_eval(
        chrono_pre,
        {"chrono_post": chrono_post},
        max_features=100,
    )

    # Stronger settings (higher max_features), still word TF-IDF + LR — for
    # comparison on the leaderboard.
    stronger = _fit_eval(
        rand_train,
        {"random_val": rand_val},
        max_features=20000,
    )

    summary = {
        "staff_replica_100feat": staff_replica,
        "pre_cutoff_train_chrono_post_eval": chrono_eval,
        "tuned_20k_features": stronger,
    }
    lio.save_result("05_baseline_tfidf", summary)

    a_rand = staff_replica["evals"]["random_val"]["accuracy"]
    a_chrono = chrono_eval["evals"]["chrono_post"]["accuracy"] if not chrono_eval["evals"]["chrono_post"].get("skipped") else None
    a_tuned = stronger["evals"]["random_val"]["accuracy"]
    print(
        f"05_baseline_tfidf | staff_replica(rand_val)={a_rand:.4f} "
        f"pre_cutoff→post(chrono)={a_chrono if a_chrono is None else f'{a_chrono:.4f}'} "
        f"tuned_20k(rand_val)={a_tuned:.4f}"
    )


if __name__ == "__main__":
    main()
