"""Phase 1 — scrape ~100 AP + ~100 BBC headlines for the neutral probe.

Used in Phase 3 only (Probe 4: neutral-source probe). Never trained on.
Crawls each outlet's homepage + a few topic pages and extracts visible
<h1>/<h2>/<h3> elements that look like headlines.

Originally planned for AP + Reuters; Reuters returns 401 to scrapers, so we
fall back to BBC (similar wire-service register) per the plan's risk note.

Writes `data/raw/neutral.jsonl`.

Usage:
    python scripts/02_scrape_neutral.py
    python scripts/02_scrape_neutral.py --target-per-source 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.scraping import fetch_url
from lib.text import is_valid_headline, normalize_headline

# Section pages are more headline-rich than homepages alone.
SOURCES = {
    "ap": [
        "https://apnews.com/",
        "https://apnews.com/hub/politics",
        "https://apnews.com/hub/us-news",
        "https://apnews.com/hub/world-news",
        "https://apnews.com/hub/business",
        "https://apnews.com/hub/health",
    ],
    "bbc": [
        "https://www.bbc.com/news",
        "https://www.bbc.com/news/world",
        "https://www.bbc.com/news/world/us_and_canada",
        "https://www.bbc.com/news/politics",
        "https://www.bbc.com/news/business",
        "https://www.bbc.com/news/health",
    ],
}


def _extract_headlines_from_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    candidates: list[str] = []
    for tag in soup.find_all(["h1", "h2", "h3"]):
        text = normalize_headline(tag.get_text(" ", strip=True))
        if is_valid_headline(text):
            candidates.append(text)
    return candidates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-source", type=int, default=100)
    args = ap.parse_args()

    rows: list[dict] = []
    seen: set[str] = set()
    t0 = time.time()

    for source, urls in SOURCES.items():
        kept = 0
        for url in urls:
            if kept >= args.target_per_source:
                break
            r = fetch_url(url)
            if not r.html:
                print(f"  ! {source}: failed {url} ({r.error})")
                continue
            for h in _extract_headlines_from_html(r.html):
                key = h.lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"source": source, "headline": h, "page": url})
                kept += 1
                if kept >= args.target_per_source:
                    break
        print(f"  {source}: {kept} headlines")

    n = lio.save_jsonl(lio.RAW / "neutral.jsonl", rows)
    summary = {
        "total_neutral": n,
        "by_source": {s: sum(1 for r in rows if r["source"] == s) for s in SOURCES},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    lio.save_result("02_scrape_neutral", summary)
    by_source = " ".join(f"{s}={c}" for s, c in summary["by_source"].items())
    print(f"02_scrape_neutral | total={n} {by_source}")


if __name__ == "__main__":
    main()
