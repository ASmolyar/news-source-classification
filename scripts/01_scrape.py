"""Phase 1 — load Fox+NBC URLs, fetch HTML (cached), extract headline + date.

Reads `data/raw/dataset.csv` (course-provided URL list — drop it in by hand).
The CSV may already have a `headline` column from prior scraping; if so we
skip re-fetching for those rows but still hit the network once per URL to
extract a publish date for the chronological split, since the date isn't in
the CSV by default.

Writes `data/raw/fox.jsonl` and `data/raw/nbc.jsonl`. Each row:
    {url, source, headline, date, status, error}

Usage:
    python scripts/01_scrape.py                     # full run
    python scripts/01_scrape.py --limit 50          # smoke test
    python scripts/01_scrape.py --workers 8         # tune concurrency
    python scripts/01_scrape.py --skip-network      # only use cached HTML
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.scraping import fetch_url
from lib.text import extract_date, extract_headline, normalize_headline, source_from_url


def _process_one(row: dict, *, skip_network: bool) -> dict:
    url = row["url"]
    source = source_from_url(url) or row.get("source")
    pre_existing = normalize_headline(row.get("headline") or "")

    fetch = fetch_url(url, cache_only=skip_network)
    html = fetch.html
    headline = pre_existing or (extract_headline(html, source) if html else None)
    date = extract_date(html or "", url) if (html or url) else None

    return {
        "url": url,
        "source": source,
        "headline": headline,
        "date": date.isoformat() if date else None,
        "status": fetch.status,
        "cached": fetch.cached,
        "error": fetch.error,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(lio.INPUT_DATASET))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-network", action="store_true")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(
            f"Input dataset not found at {inp}.\n"
            "Place the course-provided URL CSV there. Expected columns: 'url'; "
            "optional: 'headline', 'source'."
        )

    df = pd.read_csv(inp)
    if "url" not in df.columns:
        raise SystemExit(f"CSV at {inp} has no 'url' column. Got: {list(df.columns)}")
    if args.limit:
        df = df.head(args.limit)

    rows = df.to_dict(orient="records")
    print(f"Processing {len(rows)} URLs from {inp} (workers={args.workers}, skip_network={args.skip_network})")

    out_rows: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_one, r, skip_network=args.skip_network): r for r in rows}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="scrape"):
            out_rows.append(fut.result())

    fox = [r for r in out_rows if r["source"] == "fox"]
    nbc = [r for r in out_rows if r["source"] == "nbc"]
    other = [r for r in out_rows if r["source"] not in ("fox", "nbc")]

    n_fox = lio.save_jsonl(lio.RAW / "fox.jsonl", fox)
    n_nbc = lio.save_jsonl(lio.RAW / "nbc.jsonl", nbc)

    n_with_headline = sum(1 for r in out_rows if r["headline"])
    n_with_date = sum(1 for r in out_rows if r["date"])
    n_failed = sum(1 for r in out_rows if r["status"] == 0 and r["error"])

    summary = {
        "input": str(inp),
        "total_urls": len(rows),
        "fox": n_fox,
        "nbc": n_nbc,
        "other_source": len(other),
        "with_headline": n_with_headline,
        "with_date": n_with_date,
        "fetch_failed": n_failed,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    lio.save_result("01_scrape", summary)
    print(
        f"01_scrape | fox={n_fox} nbc={n_nbc} headlines={n_with_headline}/"
        f"{len(rows)} dates={n_with_date}/{len(rows)} failed={n_failed} "
        f"in {summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
