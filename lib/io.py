from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEANED = DATA / "cleaned"
SPLITS = DATA / "splits"
CHECKPOINTS = DATA / "checkpoints"
FIGURES = DATA / "figures"
RESULTS = DATA / "results"
HTML_CACHE = RAW / "html_cache"

INPUT_DATASET = RAW / "dataset.csv"

CHRONO_CUTOFF = datetime(2023, 10, 7, tzinfo=timezone.utc)
RECENT_ONLY_CUTOFF = datetime(2025, 1, 20, tzinfo=timezone.utc)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
            n += 1
    return n


def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def save_result(name: str, payload: dict) -> Path:
    """Persist one result blob per script (e.g. '05_baseline_tfidf')."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.json"
    with out.open("w") as f:
        json.dump(payload, f, indent=2, default=str)
    return out


def load_result(name: str) -> dict:
    with (RESULTS / f"{name}.json").open() as f:
        return json.load(f)


def headlines_path() -> Path:
    return CLEANED / "headlines.parquet"


def neutral_path() -> Path:
    return CLEANED / "neutral.parquet"


def split_path(name: str) -> Path:
    """name e.g. 'random_train', 'chrono_val', 'recent_only_train'."""
    return SPLITS / f"{name}.parquet"


def checkpoint_dir(name: str) -> Path:
    """name e.g. 'distilbert_all_data'."""
    p = CHECKPOINTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
