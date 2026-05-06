from __future__ import annotations

import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup

# Outlet suffixes that leak the source label.
_SUFFIX_PATTERNS = [
    re.compile(r"\s*[\|\-–—]\s*Fox\s*News\s*$", re.IGNORECASE),
    re.compile(r"\s*[\|\-–—]\s*NBC\s*News\s*$", re.IGNORECASE),
]

_FOX_DATE_RE = re.compile(r"/(\d{4})/(\d{2})/(\d{2})/")  # e.g. /2024/04/15/
_NBC_DATE_RE = re.compile(r"/ncna(\d+)|/rcna(\d+)")  # NBC slug ID, no embedded date
_GENERIC_DATE_RE = re.compile(r"(\d{4})[/-](\d{2})[/-](\d{2})")


def normalize_headline(text: str) -> str:
    """Strip outlet suffixes, HTML tags, and collapse whitespace."""
    if text is None:
        return ""
    s = str(text)
    for pat in _SUFFIX_PATTERNS:
        s = pat.sub("", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def is_valid_headline(text: str, min_tokens: int = 3, max_tokens: int = 30) -> bool:
    if not text:
        return False
    tokens = text.split()
    return min_tokens <= len(tokens) <= max_tokens


def clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)


def extract_headline(html: str, source: str) -> str | None:
    """Best-effort headline extraction from raw article HTML."""
    soup = BeautifulSoup(html, "lxml")
    if source == "fox":
        h = soup.find("h1", class_="headline")
        if h:
            return normalize_headline(h.get_text(" ", strip=True))
        og = soup.find("meta", property="og:title")
        if og and og.get("content"):
            return normalize_headline(og["content"])
    if source == "nbc":
        h = soup.find("h1")
        if h:
            return normalize_headline(h.get_text(" ", strip=True))
        og = soup.find("meta", property="og:title")
        if og and og.get("content"):
            return normalize_headline(og["content"])
    # Generic fallback
    if soup.title and soup.title.string:
        return normalize_headline(soup.title.string)
    return None


def extract_date(html: str, url: str) -> datetime | None:
    """Try URL slug first, then <meta property='article:published_time'>."""
    # URL slug (Fox)
    m = _FOX_DATE_RE.search(url)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
        except ValueError:
            pass
    # Generic date in URL (some NBC URLs)
    m = _GENERIC_DATE_RE.search(url)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
        except ValueError:
            pass
    # HTML meta + <time datetime> + ld+json (Fox uses <time>; NBC uses meta).
    if html:
        soup = BeautifulSoup(html, "lxml")
        for prop in ("article:published_time", "article:published", "datePublished", "date"):
            tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
            if tag and tag.get("content"):
                d = _parse_iso(tag["content"])
                if d:
                    return d
        for tm in soup.find_all("time"):
            if tm.get("datetime"):
                d = _parse_iso(tm["datetime"])
                if d:
                    return d
        # Fallback: ld+json datePublished
        import json as _json

        for s in soup.find_all("script", type="application/ld+json"):
            try:
                payload = _json.loads(s.string or "{}")
            except (ValueError, TypeError):
                continue
            for item in payload if isinstance(payload, list) else [payload]:
                if not isinstance(item, dict):
                    continue
                for k in ("datePublished", "dateCreated"):
                    if k in item:
                        d = _parse_iso(item[k])
                        if d:
                            return d
    return None


def _parse_iso(value: str) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def source_from_url(url: str) -> str | None:
    u = (url or "").lower()
    if "foxnews" in u or "fox.com" in u:
        return "fox"
    if "nbcnews" in u or "nbc.com" in u:
        return "nbc"
    return None
