"""Train a sklearn pipeline (word + char TF-IDF union → LR) on the full
all-augmented corpus, save it for the leaderboard submission.

The course backend env is `numpy, pandas, torch==2.9.1, torchvision,
scikit-learn, opencv-python` — no `transformers`. So our DistilBERT (0.797 on
random val) can't be the leaderboard submission. The strongest sklearn-only
candidate is a word-TF-IDF + char-TF-IDF FeatureUnion → LogisticRegression,
which on our val-set lands within ~3pp of DistilBERT and clears the 66.49%
staff baseline by ~10pp.

Outputs:
    submission/tfidf_lr.pkl
    data/results/17_train_leaderboard_sklearn.json
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block

OUT_DIR = lio.ROOT / "submission"


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                lowercase=True,
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=40000,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                lowercase=False,
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                max_features=60000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=0)),
        ]
    )


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    rand_train = df[df["split_random"] == "train"]
    rand_val = df[df["split_random"] == "val"]
    full = df  # train on everything for the actual leaderboard submission

    # First fit on rand_train so we can report a held-out val number.
    pipe_val = build_pipeline()
    pipe_val.fit(rand_train["headline"].tolist(), rand_train["label"].values)
    val_preds = pipe_val.predict(rand_val["headline"].tolist())
    val_rep = report_block(rand_val["label"].values, val_preds)

    # Final pipeline trained on all data — this is what we ship.
    pipe_final = build_pipeline()
    pipe_final.fit(full["headline"].tolist(), full["label"].values)

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "tfidf_lr.pkl", "wb") as f:
        pickle.dump(pipe_final, f)

    summary = {
        "val_split_train_rows": int(len(rand_train)),
        "val_split_val_rows": int(len(rand_val)),
        "full_train_rows": int(len(full)),
        "val_eval": val_rep,  # acc, per-class P/R/F1, confusion
        "pipeline": "FeatureUnion(word_1-2grams + char_3-5) -> LogisticRegression",
    }
    lio.save_result("17_train_leaderboard_sklearn", summary)
    print(
        f"17_train_leaderboard_sklearn | val_acc={val_rep['accuracy']:.4f}  "
        f"trained_full={summary['full_train_rows']}  saved={OUT_DIR / 'tfidf_lr.pkl'}"
    )


if __name__ == "__main__":
    main()
