"""Phase 2 — char n-gram (3–5) TF-IDF + Logistic Regression.

Pulls double duty in this project:

  1. As a leaderboard step (often beats the staff word-TFIDF baseline by a lot).
  2. As a clean stylistic instrument for the exploratory analysis. Char n-grams
     strip semantic word identity but retain morphology, casing, and
     punctuation. If char-only LR comes within a few points of DistilBERT, that's
     evidence of meaningful style signal independent of named entities (lower
     bound on stylistic capacity — see Probe 2 in README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=False,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=60000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=0)),
        ]
    )


def _fit_eval(train_df, eval_dfs: dict[str, pd.DataFrame]) -> dict:
    pipe = _make_pipeline()
    pipe.fit(train_df["headline"].tolist(), train_df["label"].values)
    out = {"train_size": int(len(train_df)), "evals": {}}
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

    all_data = _fit_eval(rand_train, {"random_val": rand_val})
    chrono = _fit_eval(chrono_pre, {"chrono_post": chrono_post})

    summary = {
        "all_data": all_data,
        "pre_cutoff_train_chrono_post_eval": chrono,
    }
    lio.save_result("06_baseline_char", summary)

    a_rand = all_data["evals"]["random_val"]["accuracy"]
    a_chr = chrono["evals"]["chrono_post"]
    a_chr_v = a_chr["accuracy"] if not a_chr.get("skipped") else None
    print(
        f"06_baseline_char | char(rand_val)={a_rand:.4f} "
        f"char(pre_cutoff→post)={a_chr_v if a_chr_v is None else f'{a_chr_v:.4f}'}"
    )


if __name__ == "__main__":
    main()
