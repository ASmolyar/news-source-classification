"""Submission preprocessor — load CSV, return (headlines, labels).

The backend may feed:
  (a) `url_with_headlines.csv`-style — has both `url` and `headline` columns. Easy.
  (b) `url_data_only.csv`-style — only a `url` column. Headline must be derived.

We handle both:
  1. If a headline-style column is present, use it directly.
  2. Otherwise, try to scrape `<title>` from each URL via urllib (stdlib only, no
     extra deps; 5s/req timeout, ThreadPool=8 workers, fallback per-row if any
     request fails).
  3. As a last-resort fallback, derive a "headline-shaped" string from the URL
     slug (replace `-`/`_` with spaces, strip outlet suffix). On our held-out
     val this gives ~7-8pp lower accuracy than real headlines but still works.

Labels are derived from `label` / `source` / `url` substring. 1 = fox, 0 = nbc.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

import pandas as pd

_HEADLINE_COLS = ("headline", "scraped_headline", "title", "text", "alternative_headline")
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_SUFFIX_RE = re.compile(
    r"\s*[\|\-–—]\s*(Fox\s*News|NBC\s*News).*$", re.IGNORECASE
)
_SCRAPE_TIMEOUT_S = 5.0
_SCRAPE_WORKERS = 8


def _find_headline_col(df: pd.DataFrame) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in _HEADLINE_COLS:
        if cand in cols_lower:
            return cols_lower[cand]
    return None


def _label_from_url(url: str) -> int:
    u = str(url).lower()
    if "foxnews" in u or "fox.com" in u:
        return 1
    if "nbcnews" in u or "nbc.com" in u:
        return 0
    return -1


def _label_from_source(value: str) -> int:
    s = str(value).lower()
    if "fox" in s:
        return 1
    if "nbc" in s:
        return 0
    return -1


def _slug_to_headline(url: str) -> str:
    """Derive a headline-shaped string from a URL slug (offline fallback)."""
    path = str(url).rstrip("/").split("?", 1)[0].split("#", 1)[0]
    seg = path.split("/")[-1]
    seg = re.sub(r"\.print$", "", seg)
    seg = re.sub(r"-(rcna|ncna)\d+$", "", seg)
    seg = re.sub(r"\.html?$", "", seg)
    return seg.replace("-", " ").replace("_", " ").strip()


def _strip_html(text: str) -> str:
    text = _TAG_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _scrape_title(url: str) -> str | None:
    """Best-effort `<title>` scrape via urllib. Returns None on any failure."""
    try:
        req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
        with urlopen(req, timeout=_SCRAPE_TIMEOUT_S) as resp:
            raw = resp.read(200_000)  # cap at 200KB; titles are early in HTML
            charset = resp.headers.get_content_charset() or "utf-8"
            html = raw.decode(charset, errors="replace")
        m = _TITLE_RE.search(html)
        if not m:
            return None
        title = _strip_html(m.group(1))
        title = _SUFFIX_RE.sub("", title)  # strip "| Fox News" / "| NBC News"
        return title or None
    except (URLError, HTTPError, TimeoutError, ValueError, OSError):
        return None


def _materialize_headlines_from_urls(urls: List[str]) -> List[str]:
    """Try to scrape each URL's `<title>`; fall back to slug-as-headline per row."""
    out: List[str | None] = [None] * len(urls)
    with ThreadPoolExecutor(max_workers=_SCRAPE_WORKERS) as ex:
        futs = {ex.submit(_scrape_title, u): i for i, u in enumerate(urls)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception:
                out[i] = None
    final: List[str] = []
    for u, scraped in zip(urls, out):
        final.append(scraped or _slug_to_headline(u))
    return final


def prepare_data(csv_path: str) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in df.columns}

    h_col = _find_headline_col(df)
    if h_col is not None:
        X = df[h_col].astype(str).tolist()
    elif "url" in cols_lower:
        # No headline column — derive from URL.
        urls = df[cols_lower["url"]].astype(str).tolist()
        X = _materialize_headlines_from_urls(urls)
    else:
        raise ValueError(f"No headline or url column. Got: {list(df.columns)}")

    if "label" in cols_lower:
        raw = df[cols_lower["label"]].tolist()
        y = (
            [_label_from_source(v) for v in raw]
            if raw and isinstance(raw[0], str)
            else [int(v) for v in raw]
        )
    elif "source" in cols_lower:
        y = [_label_from_source(v) for v in df[cols_lower["source"]]]
    elif "url" in cols_lower:
        y = [_label_from_url(u) for u in df[cols_lower["url"]]]
    else:
        y = [-1] * len(df)

    return X, y
