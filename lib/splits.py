from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .io import CHRONO_CUTOFF, RECENT_ONLY_CUTOFF


def random_split(df: pd.DataFrame, frac_train: float = 0.8, seed: int = 0) -> pd.DataFrame:
    """Add a column 'split_random' ∈ {'train', 'val'}."""
    out = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n = len(out)
    n_val = int(round(n * (1.0 - frac_train)))
    idx = np.arange(n)
    rng.shuffle(idx)
    val_idx = set(idx[:n_val].tolist())
    out["split_random"] = ["val" if i in val_idx else "train" for i in range(n)]
    return out


def chrono_split(df: pd.DataFrame, cutoff: datetime = CHRONO_CUTOFF) -> pd.DataFrame:
    """Add a column 'split_chrono' ∈ {'pre_cutoff', 'post_cutoff'}.

    Rows missing dates are placed in 'pre_cutoff' so they're always available for
    training-on-pre-cutoff models. Adjust if needed after looking at the data.
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"], utc=True, errors="coerce", format="ISO8601")
    out["split_chrono"] = np.where(
        dates >= pd.Timestamp(cutoff), "post_cutoff", "pre_cutoff"
    )
    return out


def recent_only_mask(df: pd.DataFrame, cutoff: datetime = RECENT_ONLY_CUTOFF) -> pd.Series:
    """Boolean mask: True if the headline date is on/after the recent-only cutoff."""
    dates = pd.to_datetime(df["date"], utc=True, errors="coerce", format="ISO8601")
    return dates >= pd.Timestamp(cutoff)


def coverage_summary(df: pd.DataFrame) -> dict:
    """Quick stats on the date coverage of the corpus."""
    dates = pd.to_datetime(df["date"], utc=True, errors="coerce", format="ISO8601")
    return {
        "total_rows": int(len(df)),
        "rows_with_date": int(dates.notna().sum()),
        "rows_without_date": int(dates.isna().sum()),
        "earliest": str(dates.min()) if dates.notna().any() else None,
        "latest": str(dates.max()) if dates.notna().any() else None,
        "pre_cutoff_count": int((dates < pd.Timestamp(CHRONO_CUTOFF)).sum()),
        "post_cutoff_count": int((dates >= pd.Timestamp(CHRONO_CUTOFF)).sum()),
        "recent_only_count": int((dates >= pd.Timestamp(RECENT_ONLY_CUTOFF)).sum()),
    }
