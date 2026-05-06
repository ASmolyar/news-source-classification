"""Phase 1 — derive splits from headlines.parquet.

Three split universes:

  * Random 80/20: split_random ∈ {train, val}. Used by the all-data model.
  * Chronological: split_chrono ∈ {pre_cutoff, post_cutoff}, cutoff = 2023-10-07.
    The pre-cutoff slice is used to train the analytical model; the post-cutoff
    slice is the chrono val held-out.
  * Recent-only: a boolean is_recent_only flag, cutoff = 2025-01-20. Used to
    derive the bonus probe model's training set + a held-out slice.

Writes:
    data/cleaned/headlines.parquet (overwritten with split columns)
    data/splits/random_train.parquet, random_val.parquet
    data/splits/chrono_pre.parquet, chrono_post.parquet
    data/splits/recent_only_train.parquet, recent_only_val.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.splits import chrono_split, coverage_summary, random_split, recent_only_mask


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    df = random_split(df, frac_train=0.8, seed=0)
    df = chrono_split(df)
    df["is_recent_only"] = recent_only_mask(df)

    lio.save_parquet(df, lio.headlines_path())

    # Random splits
    lio.save_parquet(df[df["split_random"] == "train"], lio.split_path("random_train"))
    lio.save_parquet(df[df["split_random"] == "val"], lio.split_path("random_val"))

    # Chrono slices
    lio.save_parquet(df[df["split_chrono"] == "pre_cutoff"], lio.split_path("chrono_pre"))
    lio.save_parquet(df[df["split_chrono"] == "post_cutoff"], lio.split_path("chrono_post"))

    # Recent-only: split into train/val within the recent slice (90/10).
    recent = df[df["is_recent_only"]].copy().reset_index(drop=True)
    if len(recent) > 0:
        rng = np.random.default_rng(0)
        idx = np.arange(len(recent))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(recent) * 0.1)))
        val_idx = set(idx[:n_val].tolist())
        recent["split_recent"] = ["val" if i in val_idx else "train" for i in range(len(recent))]
        lio.save_parquet(recent[recent["split_recent"] == "train"], lio.split_path("recent_only_train"))
        lio.save_parquet(recent[recent["split_recent"] == "val"], lio.split_path("recent_only_val"))

    summary = {
        "coverage": coverage_summary(df),
        "random_train": int((df["split_random"] == "train").sum()),
        "random_val": int((df["split_random"] == "val").sum()),
        "chrono_pre": int((df["split_chrono"] == "pre_cutoff").sum()),
        "chrono_post": int((df["split_chrono"] == "post_cutoff").sum()),
        "recent_only_total": int(df["is_recent_only"].sum()),
    }
    lio.save_result("04_split", summary)

    cov = summary["coverage"]
    print(
        f"04_split | rand={summary['random_train']}/{summary['random_val']} "
        f"chrono={summary['chrono_pre']}/{summary['chrono_post']} "
        f"recent={summary['recent_only_total']} | "
        f"dates={cov['rows_with_date']}/{cov['total_rows']} "
        f"({cov['earliest']} to {cov['latest']})"
    )


if __name__ == "__main__":
    main()
