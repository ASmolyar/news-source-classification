"""Phase 1 — clean + dedupe Fox/NBC headlines (course + homepage scrape) into a parquet.

Reads:
    data/raw/fox.jsonl, nbc.jsonl                     (course-provided URLs)
    data/raw/homepage_fox.jsonl, homepage_nbc.jsonl   (current homepage scrape — optional)
    data/raw/neutral.jsonl                            (AP + BBC for the neutral probe)

Writes:
    data/cleaned/headlines.parquet
        columns: url, source, label, headline, date, provenance
    data/cleaned/neutral.parquet
        columns: source, headline, page

label: 1 = fox, 0 = nbc.
provenance: 'course_dataset' or 'homepage_scrape_<YYYY-MM-DD>'
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.text import is_valid_headline, normalize_headline


def _load_optional(name: str, default_provenance: str | None = None) -> list[dict]:
    p = lio.RAW / name
    if not p.exists():
        return []
    rows = lio.load_jsonl(p)
    if default_provenance:
        for r in rows:
            r.setdefault("provenance", default_provenance)
    return rows


def main() -> None:
    course_fox = _load_optional("fox.jsonl", default_provenance="course_dataset")
    course_nbc = _load_optional("nbc.jsonl", default_provenance="course_dataset")
    home_fox = _load_optional("homepage_fox.jsonl")  # already tagged
    home_nbc = _load_optional("homepage_nbc.jsonl")
    site_fox = _load_optional("sitemap_fox.jsonl")
    site_nbc = _load_optional("sitemap_nbc.jsonl")

    if not any([course_fox, course_nbc, home_fox, home_nbc, site_fox, site_nbc]):
        raise SystemExit(
            "No raw headlines found. Run 01_scrape.py / 01b_scrape_homepage.py / 01c_scrape_sitemaps.py first."
        )

    rows = course_fox + course_nbc + home_fox + home_nbc + site_fox + site_nbc

    cleaned: list[dict] = []
    seen_text: set[str] = set()
    n_dropped_invalid = 0
    n_dropped_dupe = 0

    for r in rows:
        h = normalize_headline(r.get("headline") or "")
        if not is_valid_headline(h):
            n_dropped_invalid += 1
            continue
        key = h.lower()
        if key in seen_text:
            n_dropped_dupe += 1
            continue
        seen_text.add(key)
        cleaned.append(
            {
                "url": r.get("url"),
                "source": r["source"],
                "label": 1 if r["source"] == "fox" else 0,
                "headline": h,
                "date": r.get("date"),
                "provenance": r.get("provenance", "unknown"),
            }
        )

    df = pd.DataFrame(cleaned)
    lio.save_parquet(df, lio.headlines_path())

    # Neutral
    neutral_path = lio.RAW / "neutral.jsonl"
    n_neutral = 0
    if neutral_path.exists():
        neutral_rows = lio.load_jsonl(neutral_path)
        ndf = pd.DataFrame(neutral_rows)
        ndf["headline"] = ndf["headline"].apply(normalize_headline)
        ndf = ndf[ndf["headline"].apply(is_valid_headline)].drop_duplicates("headline")
        lio.save_parquet(ndf, lio.neutral_path())
        n_neutral = len(ndf)

    by_provenance = df["provenance"].value_counts().to_dict()
    summary = {
        "total_kept": int(len(df)),
        "fox": int((df["source"] == "fox").sum()),
        "nbc": int((df["source"] == "nbc").sum()),
        "with_date": int(df["date"].notna().sum()),
        "without_date": int(df["date"].isna().sum()),
        "by_provenance": {k: int(v) for k, v in by_provenance.items()},
        "dropped_invalid": n_dropped_invalid,
        "dropped_duplicate": n_dropped_dupe,
        "neutral_kept": n_neutral,
    }
    lio.save_result("03_clean", summary)
    prov_str = " ".join(f"{k}={v}" for k, v in by_provenance.items())
    print(
        f"03_clean | kept={summary['total_kept']} "
        f"(fox={summary['fox']} nbc={summary['nbc']}) "
        f"with_date={summary['with_date']} | provenance: {prov_str} | "
        f"neutral={summary['neutral_kept']} dropped_invalid={n_dropped_invalid} dedupe={n_dropped_dupe}"
    )


if __name__ == "__main__":
    main()
