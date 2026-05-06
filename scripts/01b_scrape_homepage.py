"""Phase 1 (augmentation) — crawl Fox + NBC homepages and topic pages for current headlines.

The course's hidden test set is freshly-scraped post-deadline, so the eval
distribution ≈ the current news cycle. We scrape current headlines directly
from each outlet to match. Every row is tagged with provenance =
'homepage_scrape_<YYYY-MM-DD>' so the augmentation can be ablated.

Two-stage: (1) fetch each seed page and harvest in-domain article links;
(2) fetch each unique article URL, extract headline + date.

Outputs:
    data/raw/homepage_fox.jsonl
    data/raw/homepage_nbc.jsonl
    data/results/01b_scrape_homepage.json
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.parse import urlparse, urljoin

from bs4 import BeautifulSoup
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.scraping import fetch_url
from lib.text import extract_date, extract_headline, normalize_headline, source_from_url

# Seed pages: homepages + topic pages. Wide enough to cover ~all of each
# outlet's editorial categories.
SEED_PAGES: dict[str, list[str]] = {
    "fox": [
        "https://www.foxnews.com/",
        "https://www.foxnews.com/politics",
        "https://www.foxnews.com/us",
        "https://www.foxnews.com/world",
        "https://www.foxnews.com/opinion",
        "https://www.foxnews.com/media",
        "https://www.foxnews.com/entertainment",
        "https://www.foxnews.com/sports",
        "https://www.foxnews.com/lifestyle",
        "https://www.foxnews.com/health",
        "https://www.foxnews.com/tech",
        "https://www.foxnews.com/science",
        "https://www.foxnews.com/travel",
        "https://www.foxnews.com/food-drink",
        "https://www.foxnews.com/auto",
    ],
    "nbc": [
        "https://www.nbcnews.com/",
        "https://www.nbcnews.com/politics",
        "https://www.nbcnews.com/us-news",
        "https://www.nbcnews.com/world",
        "https://www.nbcnews.com/business",
        "https://www.nbcnews.com/health",
        "https://www.nbcnews.com/tech",
        "https://www.nbcnews.com/science",
        "https://www.nbcnews.com/sports",
        "https://www.nbcnews.com/pop-culture",
        "https://www.nbcnews.com/news/world",
        "https://www.nbcnews.com/news/us-news",
    ],
}

# URL patterns to drop (not articles).
_FOX_DROP_PREFIXES = (
    "/category/",
    "/person/",
    "/author/",
    "/tag/",
    "/video/",
    "/shows/",
    "/podcasts/",
    "/about/",
    "/contact/",
    "/newsletters",
    "/account/",
)
_NBC_DROP_PREFIXES = (
    "/author/",
    "/tag/",
    "/video/",
    "/shows/",
    "/podcasts/",
    "/about/",
    "/contact/",
    "/newsletters",
    "/profile/",
)


def _is_article_url(source: str, url: str) -> bool:
    if source != source_from_url(url):
        return False
    p = urlparse(url)
    path = p.path or ""
    if not path or path == "/":
        return False
    # Drop fragment-only / query-only links to seed pages.
    if path in {f"/{seg.strip('/')}" for src_seeds in SEED_PAGES.values() for seg in [urlparse(s).path for s in src_seeds]}:
        return False
    if source == "fox":
        if any(path.startswith(p_) for p_ in _FOX_DROP_PREFIXES):
            return False
        # Article paths are at least /<category>/<slug>
        return len([s for s in path.strip("/").split("/") if s]) >= 2
    if source == "nbc":
        if any(path.startswith(p_) for p_ in _NBC_DROP_PREFIXES):
            return False
        # NBC articles typically end in -rcna<digits> or -ncna<digits>, but new
        # patterns exist too — fall back to multi-segment + non-trivial slug.
        if "rcna" in path or "ncna" in path:
            return True
        segs = [s for s in path.strip("/").split("/") if s]
        return len(segs) >= 3 and len(segs[-1]) > 20  # long-ish final slug
    return False


def _harvest_article_urls(source: str, seed_url: str) -> set[str]:
    r = fetch_url(seed_url)
    if not r.html:
        return set()
    soup = BeautifulSoup(r.html, "lxml")
    found: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        absurl = urljoin(seed_url, href)
        # Strip query/fragment to dedupe
        clean = absurl.split("#", 1)[0].split("?", 1)[0]
        if _is_article_url(source, clean):
            found.add(clean)
    return found


def _process_article(url: str) -> dict | None:
    source = source_from_url(url)
    if not source:
        return None
    r = fetch_url(url)
    if not r.html:
        return None
    headline = extract_headline(r.html, source)
    if not headline:
        return None
    d = extract_date(r.html, url)
    return {
        "url": url,
        "source": source,
        "headline": normalize_headline(headline),
        "date": d.isoformat() if d else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit-per-source", type=int, default=None, help="Cap article fetches per outlet.")
    args = ap.parse_args()

    today = date.today().isoformat()
    provenance = f"homepage_scrape_{today}"
    print(f"Provenance tag: {provenance}")

    all_rows: dict[str, list[dict]] = {"fox": [], "nbc": []}

    for source, seeds in SEED_PAGES.items():
        print(f"\n=== {source.upper()} ===")
        # Phase 1: harvest article URLs from seed pages.
        article_urls: set[str] = set()
        for seed in seeds:
            urls = _harvest_article_urls(source, seed)
            print(f"  {seed}: {len(urls)} candidate articles")
            article_urls.update(urls)
        print(f"  unique candidates: {len(article_urls)}")

        if args.limit_per_source:
            article_urls = set(list(article_urls)[: args.limit_per_source])

        # Phase 2: fetch each article in parallel.
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_process_article, u): u for u in article_urls}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{source} articles"):
                row = fut.result()
                if row:
                    row["provenance"] = provenance
                    all_rows[source].append(row)

    # Dedupe by url within each source.
    for source in all_rows:
        seen: set[str] = set()
        kept: list[dict] = []
        for r in all_rows[source]:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            kept.append(r)
        all_rows[source] = kept

    n_fox = lio.save_jsonl(lio.RAW / "homepage_fox.jsonl", all_rows["fox"])
    n_nbc = lio.save_jsonl(lio.RAW / "homepage_nbc.jsonl", all_rows["nbc"])

    fox_dates = sum(1 for r in all_rows["fox"] if r["date"])
    nbc_dates = sum(1 for r in all_rows["nbc"] if r["date"])

    summary = {
        "provenance": provenance,
        "fox": n_fox,
        "fox_with_date": fox_dates,
        "nbc": n_nbc,
        "nbc_with_date": nbc_dates,
    }
    lio.save_result("01b_scrape_homepage", summary)
    print(
        f"\n01b_scrape_homepage | fox={n_fox} ({fox_dates} dated)  "
        f"nbc={n_nbc} ({nbc_dates} dated)"
    )


if __name__ == "__main__":
    main()
