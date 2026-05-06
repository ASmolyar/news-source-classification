"""Phase 3 — assign a fixed-taxonomy topic label to every headline via claude-haiku-4-5.

Cost: ~6,800 headlines × ~150 input + ~10 output tokens ≈ ~$1 on Haiku 4.5.

Outputs:
    data/cleaned/headlines_topics.parquet  (headlines.parquet + 'topic' column)
    data/results/11_label_topics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

TAXONOMY = [
    "politics",
    "foreign-policy",
    "crime",
    "health",
    "business",
    "entertainment",
    "sports",
    "science",
    "lifestyle",
    "other",
]

SYSTEM = (
    "You assign a single topic label to a news headline. "
    "Choose exactly one from this taxonomy: "
    f"{', '.join(TAXONOMY)}. "
    "Use 'foreign-policy' for international affairs, conflicts, diplomacy. "
    "Use 'politics' for US domestic politics. "
    "Use 'lifestyle' for human-interest, food, travel, advice. "
    "Use 'other' only if no category fits."
)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string", "enum": TAXONOMY},
    },
    "required": ["topic"],
    "additionalProperties": False,
}


def _classify_one(client, headline: str, model: str) -> str:
    resp = client.messages.create(
        model=model,
        max_tokens=64,
        system=[{
            "type": "text",
            "text": SYSTEM,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{"role": "user", "content": headline}],
        output_config={
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    )
    text = next((b.text for b in resp.content if b.type == "text"), "")
    payload = json.loads(text)
    topic = (payload.get("topic") or "other").lower().strip()
    return topic if topic in TAXONOMY else "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    load_dotenv(lio.ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set. Add it to .env.")
    import anthropic

    client = anthropic.Anthropic()

    df = lio.load_parquet(lio.headlines_path())
    if args.limit:
        df = df.head(args.limit).copy()

    print(f"Labeling {len(df)} headlines with {args.model} ({args.workers} workers)")
    t0 = time.time()
    headlines = df["headline"].tolist()
    topics: list[str | None] = [None] * len(headlines)

    n_failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_classify_one, client, h, args.model): i
            for i, h in enumerate(headlines)
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="topics"):
            i = futs[fut]
            try:
                topics[i] = fut.result()
            except Exception as e:
                topics[i] = "other"
                n_failed += 1
                if n_failed <= 5:
                    print(f"  ! row {i} failed: {type(e).__name__}: {str(e)[:200]}")

    df_t = df.copy()
    df_t["topic"] = topics
    lio.save_parquet(df_t, lio.CLEANED / "headlines_topics.parquet")

    counts = df_t["topic"].value_counts().to_dict()
    summary = {
        "total": int(len(df_t)),
        "model": args.model,
        "n_failed": n_failed,
        "topic_counts": {k: int(v) for k, v in counts.items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    lio.save_result("11_label_topics", summary)
    print(
        f"11_label_topics | total={summary['total']} failed={n_failed} "
        f"top topics={list(counts.items())[:5]}  in {summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
