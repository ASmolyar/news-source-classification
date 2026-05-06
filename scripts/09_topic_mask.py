"""Phase 3 — apply topic-masking ablation to headlines.

For each headline, replace tokens that are either NER-recognized entities or
standalone PROPN tokens with [MASK]. The drop in accuracy from the all-data
DistilBERT to the topic-masked DistilBERT is an **upper bound** on topic
contribution — masking removes editorial-emphasis-of-topic too, not just topic
itself.

Two-pass implementation: spacy NER fails on title-case tokens at position 0
(e.g. "Trump" tagged as NOUN at sentence start). We work around it by first
aggregating, across the whole corpus, any token spacy *ever* tagged as PROPN
or as part of an entity span. Pass 2 masks any occurrence of those tokens —
catches sentence-start proper nouns the per-doc tagger missed.

Outputs:
    data/cleaned/headlines_topic_masked.parquet
    data/splits/random_train_masked.parquet
    data/splits/random_val_masked.parquet
    data/results/09_topic_mask.json (with sample before/after pairs)

Usage:
    python -m spacy download en_core_web_md     # one-time (sm also accepted)
    python scripts/09_topic_mask.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

MASK = "[MASK]"


def _is_propn_like(tok) -> bool:
    return tok.ent_type_ != "" or tok.pos_ == "PROPN"


def _load_spacy():
    for name in ("en_core_web_md", "en_core_web_sm"):
        try:
            return spacy.load(name, disable=["lemmatizer"]), name
        except OSError:
            continue
    raise SystemExit(
        "No spacy model found. Run: python -m spacy download en_core_web_md"
    )


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    nlp, model_name = _load_spacy()
    print(f"Loaded spacy model: {model_name}")

    headlines = df["headline"].tolist()

    # Pass 1: tag everything, collect (a) per-row tag info and (b) global set of
    # tokens spacy ever flagged as PROPN-like. Catches sentence-start proper
    # nouns the per-doc tagger missed.
    print(f"Tagging {len(headlines)} headlines …")
    rows_tags: list[list[tuple[str, bool]]] = []  # per row: list of (text, is_propn_like)
    global_propn: set[str] = set()
    for doc in tqdm(nlp.pipe(headlines, batch_size=256), total=len(headlines), desc="tag"):
        toks: list[tuple[str, bool]] = []
        for tok in doc:
            if tok.is_space:
                continue
            propn = _is_propn_like(tok)
            toks.append((tok.text, propn))
            if propn and tok.is_alpha:
                global_propn.add(tok.text)
        rows_tags.append(toks)

    # Pass 2: mask tokens that are PROPN-like *here* OR that appear in the
    # global set anywhere in the corpus.
    masked: list[str] = []
    for toks in rows_tags:
        out: list[str] = []
        for text, propn in toks:
            if propn or text in global_propn:
                out.append(MASK)
            else:
                out.append(text)
        masked.append(" ".join(out))

    df_m = df.copy()
    df_m["headline"] = masked
    lio.save_parquet(df_m, lio.CLEANED / "headlines_topic_masked.parquet")

    # Mirror the existing splits onto the masked text.
    train_m = df_m[df_m["split_random"] == "train"]
    val_m = df_m[df_m["split_random"] == "val"]
    lio.save_parquet(train_m, lio.split_path("random_train_masked"))
    lio.save_parquet(val_m, lio.split_path("random_val_masked"))

    # Sample 50 before/after pairs for sanity check.
    sample_idx = df.sample(min(50, len(df)), random_state=0).index
    samples = [
        {"original": df.loc[i, "headline"], "masked": df_m.loc[i, "headline"]}
        for i in sample_idx
    ]

    summary = {
        "total": int(len(df_m)),
        "mask_token": MASK,
        "spacy_model": model_name,
        "n_train": int(len(train_m)),
        "n_val": int(len(val_m)),
        "global_propn_size": len(global_propn),
        "fraction_token_masked": round(
            sum(s["masked"].count(MASK) for s in samples)
            / max(1, sum(len(s["original"].split()) for s in samples)),
            3,
        ),
        "samples": samples,
    }
    lio.save_result("09_topic_mask", summary)
    print(f"09_topic_mask | total={summary['total']} train={summary['n_train']} val={summary['n_val']}")
    print("Sample pairs (first 5):")
    for s in samples[:5]:
        print(f"  ORIG : {s['original']}")
        print(f"  MASK : {s['masked']}")


if __name__ == "__main__":
    main()
