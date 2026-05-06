"""Phase 1 (augmentation, scaled) — pull recent article URLs from XML sitemaps.

The topic-page crawl in 01b only yields ~200 articles per outlet because
homepages and topic pages show overlapping recent content. This script reads
each outlet's XML sitemaps to discover thousands of recent article URLs, then
fetches each one to extract headline + date.

Sources:
    Fox  https://www.foxnews.com/sitemap.xml?type=articles[&page=N]
         Pages are reverse-chronological. Page 1 alone is ~10K URLs covering
         ~3 months. We walk pages 1..N until lastmod < cutoff.

    NBC  https://www.nbcnews.com/sitemap/nbcnews/sitemap-YYYY-MM-article.xml
         One sub-sitemap per month from 2025-01 onward (named explicitly in
         the master index).

Output (tagged with provenance = "sitemap_scrape_<YYYY-MM-DD>"):
    data/raw/sitemap_fox.jsonl
    data/raw/sitemap_nbc.jsonl
    data/results/01c_scrape_sitemaps.json

Existing URLs already present in fox.jsonl / nbc.jsonl / homepage_*.jsonl
are skipped so we don't re-fetch.

Usage:
    python scripts/01c_scrape_sitemaps.py
    python scripts/01c_scrape_sitemaps.py --limit-per-source 500    # smoke test
    python scripts/01c_scrape_sitemaps.py --cutoff 2025-01-20
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.scraping import fetch_url
from lib.text import extract_date, extract_headline, normalize_headline, source_from_url

FOX_INDEX = "https://www.foxnews.com/sitemap.xml"
FOX_ARTICLES_PAGE = "https://www.foxnews.com/sitemap.xml?type=articles&page={n}"
NBC_INDEX = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"


def _parse_lastmod(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def _load_sitemap_urls(url: str) -> list[tuple[str, datetime | None]]:
    """Fetch a sitemap.xml and return list of (loc, lastmod) tuples."""
    r = fetch_url(url, use_cache=False)  # always fresh — sitemaps change
    if not r.html:
        return []
    soup = BeautifulSoup(r.html, "lxml-xml")
    out: list[tuple[str, datetime | None]] = []
    for u in soup.find_all("url"):
        loc = u.find("loc")
        lastmod = u.find("lastmod")
        if loc:
            out.append((loc.get_text(), _parse_lastmod(lastmod.get_text() if lastmod else None)))
    return out


def _list_fox_urls(cutoff: datetime, max_pages: int = 30) -> list[tuple[str, datetime | None]]:
    """Walk Fox article-sitemap pages 1..max_pages, stop when entries fall below cutoff."""
    collected: list[tuple[str, datetime | None]] = []
    for n in range(1, max_pages + 1):
        url = FOX_ARTICLES_PAGE.format(n=n)
        page = _load_sitemap_urls(url)
        if not page:
            break
        kept = [(loc, lm) for loc, lm in page if lm is None or lm >= cutoff]
        collected.extend(kept)
        # Stop if every entry on this page is older than cutoff.
        with_date = [lm for _, lm in page if lm is not None]
        if with_date and max(with_date) < cutoff:
            break
        print(f"  fox page {n:>2d}: kept {len(kept)}/{len(page)}  (running total {len(collected)})")
    return collected


def _list_nbc_urls(cutoff: datetime) -> list[tuple[str, datetime | None]]:
    """Read NBC sitemap-index, find monthly article sitemaps ≥ cutoff."""
    r = fetch_url(NBC_INDEX, use_cache=False)
    if not r.html:
        return []
    soup = BeautifulSoup(r.html, "lxml-xml")
    sub_locs: list[str] = []
    for s in soup.find_all("sitemap"):
        loc = s.find("loc")
        if loc and "article" in loc.get_text():
            sub_locs.append(loc.get_text())

    # Parse year-month out of the URL (sitemap-2026-05-article.xml).
    cutoff_ym = (cutoff.year, cutoff.month)
    in_range = []
    for u in sub_locs:
        # extract ...-YYYY-MM-article.xml
        try:
            tail = u.rstrip(".xml")
            parts = tail.split("-")
            year = int(parts[-3])
            month = int(parts[-2])
        except (ValueError, IndexError):
            continue
        if (year, month) >= cutoff_ym:
            in_range.append(u)

    in_range.sort()
    print(f"  nbc monthly sub-sitemaps in range: {len(in_range)}")
    collected: list[tuple[str, datetime | None]] = []
    for sub in in_range:
        page = _load_sitemap_urls(sub)
        kept = [(loc, lm) for loc, lm in page if lm is None or lm >= cutoff]
        print(f"  nbc {sub.split('/')[-1]}: kept {len(kept)}/{len(page)}")
        collected.extend(kept)
    return collected


def _looks_like_article(url: str) -> bool:
    src = source_from_url(url)
    if not src:
        return False
    low = url.lower()
    if any(s in low for s in ("/video/", "/videos/", "/podcasts/", "/podcast/", "/shows/", "/select/")):
        return False
    return True


def _existing_urls() -> set[str]:
    seen: set[str] = set()
    for name in ("fox.jsonl", "nbc.jsonl", "homepage_fox.jsonl", "homepage_nbc.jsonl"):
        p = lio.RAW / name
        if p.exists():
            for r in lio.load_jsonl(p):
                if r.get("url"):
                    seen.add(r["url"])
    return seen


def _fetch_article(url: str, lastmod: datetime | None) -> dict | None:
    src = source_from_url(url)
    if not src:
        return None
    r = fetch_url(url)
    if not r.html:
        return None
    headline = extract_headline(r.html, src)
    if not headline:
        return None
    d = extract_date(r.html, url) or lastmod  # fall back to sitemap lastmod
    return {
        "url": url,
        "source": src,
        "headline": normalize_headline(headline),
        "date": d.isoformat() if d else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2025-01-20", help="ISO date; only sitemap entries ≥ this are fetched.")
    ap.add_argument("--limit-per-source", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--fox-max-pages", type=int, default=30)
    args = ap.parse_args()

    cutoff = datetime.fromisoformat(args.cutoff).replace(tzinfo=timezone.utc)
    today = date.today().isoformat()
    provenance = f"sitemap_scrape_{today}"
    print(f"Cutoff: {cutoff.isoformat()}  Provenance: {provenance}  Limit/source: {args.limit_per_source}")

    seen = _existing_urls()
    print(f"Existing URLs to skip: {len(seen)}")

    print("\n=== FOX sitemap walk ===")
    fox_urls = _list_fox_urls(cutoff, max_pages=args.fox_max_pages)
    fox_urls = [(u, lm) for u, lm in fox_urls if _looks_like_article(u) and u not in seen]
    # Dedupe by URL, keep newest lastmod
    fox_dedup: dict[str, datetime | None] = {}
    for u, lm in fox_urls:
        prev = fox_dedup.get(u)
        if prev is None or (lm and (prev is None or lm > prev)):
            fox_dedup[u] = lm
    fox_unique = list(fox_dedup.items())
    fox_unique.sort(key=lambda kv: kv[1] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    fox_unique = fox_unique[: args.limit_per_source]
    print(f"  fox unique candidates: {len(fox_unique)}")

    print("\n=== NBC sitemap walk ===")
    nbc_urls = _list_nbc_urls(cutoff)
    nbc_urls = [(u, lm) for u, lm in nbc_urls if _looks_like_article(u) and u not in seen]
    nbc_dedup: dict[str, datetime | None] = {}
    for u, lm in nbc_urls:
        prev = nbc_dedup.get(u)
        if prev is None or (lm and (prev is None or lm > prev)):
            nbc_dedup[u] = lm
    nbc_unique = list(nbc_dedup.items())
    nbc_unique.sort(key=lambda kv: kv[1] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    nbc_unique = nbc_unique[: args.limit_per_source]
    print(f"  nbc unique candidates: {len(nbc_unique)}")

    print("\n=== Fetch articles ===")
    t0 = time.time()
    rows_fox: list[dict] = []
    rows_nbc: list[dict] = []
    all_candidates = [("fox", u, lm) for u, lm in fox_unique] + [("nbc", u, lm) for u, lm in nbc_unique]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_article, u, lm): (src, u) for src, u, lm in all_candidates}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="sitemap fetch"):
            src, u = futs[fut]
            row = fut.result()
            if row is None:
                continue
            row["provenance"] = provenance
            (rows_fox if src == "fox" else rows_nbc).append(row)

    n_fox = lio.save_jsonl(lio.RAW / "sitemap_fox.jsonl", rows_fox)
    n_nbc = lio.save_jsonl(lio.RAW / "sitemap_nbc.jsonl", rows_nbc)

    fox_dated = sum(1 for r in rows_fox if r["date"])
    nbc_dated = sum(1 for r in rows_nbc if r["date"])
    summary = {
        "cutoff": cutoff.isoformat(),
        "provenance": provenance,
        "fox_candidates": len(fox_unique),
        "nbc_candidates": len(nbc_unique),
        "fox_kept": n_fox,
        "fox_with_date": fox_dated,
        "nbc_kept": n_nbc,
        "nbc_with_date": nbc_dated,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    lio.save_result("01c_scrape_sitemaps", summary)
    print(
        f"\n01c_scrape_sitemaps | fox={n_fox} ({fox_dated} dated)  "
        f"nbc={n_nbc} ({nbc_dated} dated)  in {summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
