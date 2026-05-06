from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .io import HTML_CACHE

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)


@dataclass
class FetchResult:
    url: str
    status: int
    html: str | None
    cached: bool
    error: str | None = None


def _cache_path(url: str) -> Path:
    h = hashlib.sha256(url.encode()).hexdigest()[:24]
    return HTML_CACHE / f"{h}.html"


def fetch_url(
    url: str,
    *,
    timeout: float = 20.0,
    retries: int = 2,
    use_cache: bool = True,
    cache_only: bool = False,
) -> FetchResult:
    """Fetch a URL, caching the body to disk. Returns FetchResult.

    cache_only=True: never make a network call; return cached or 0/None.
    """
    HTML_CACHE.mkdir(parents=True, exist_ok=True)
    cp = _cache_path(url)

    if use_cache and cp.exists():
        return FetchResult(url=url, status=200, html=cp.read_text(errors="replace"), cached=True)

    if cache_only:
        return FetchResult(url=url, status=0, html=None, cached=False, error="cache_miss")

    last_err: str | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
                timeout=timeout,
                allow_redirects=True,
            )
            if 200 <= resp.status_code < 300:
                cp.write_text(resp.text, errors="replace")
                return FetchResult(url=url, status=resp.status_code, html=resp.text, cached=False)
            last_err = f"http_{resp.status_code}"
        except requests.RequestException as e:
            last_err = type(e).__name__
        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))

    return FetchResult(url=url, status=0, html=None, cached=False, error=last_err)
