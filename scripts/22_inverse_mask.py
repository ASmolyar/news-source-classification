"""Phase 3 (Round 2) — inverse-mask probe (style-only / content-removed model).

Companion to 09_topic_mask. While 09 masks PROPN/NER (removing topic content
to set an *upper bound* on topic contribution), this script does the inverse:
mask everything *except* PROPN/NER (removing surface content to keep only
named entities). Training DistilBERT on this gives a lower bound on the
"content-only" signal.

Together with 09:
- topic-mask (09): A_topic-masked. Drop = upper bound on topic contribution.
- inverse-mask (22): A_inverse-masked. The accuracy floor when only content
  words remain.

If A_inverse-masked is high (close to A_0), the model is largely riding on
named-entity / topic signal. If low, surface form / function words contribute
substantially.

Pre-step (re-tag if needed): we re-run spacy tagging once and apply both
masks symmetrically.

Output:
    data/cleaned/headlines_inverse_masked.parquet
    data/splits/random_train_inverse_masked.parquet
    data/splits/random_val_inverse_masked.parquet
    data/checkpoints/distilbert_inverse_masked/
    data/results/22_inverse_mask.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.train_local import train_distilbert_local

MASK = "[MASK]"


def _is_propn_like(tok) -> bool:
    return tok.ent_type_ != "" or tok.pos_ == "PROPN"


def _load_spacy():
    for name in ("en_core_web_md", "en_core_web_sm"):
        try:
            return spacy.load(name, disable=["lemmatizer"]), name
        except OSError:
            continue
    raise SystemExit("No spacy model. Run: python -m spacy download en_core_web_md")


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    nlp, model_name = _load_spacy()
    print(f"Loaded spacy model: {model_name}")
    print(f"Tagging {len(df)} headlines …")

    headlines = df["headline"].tolist()
    rows_tags: list[list[tuple[str, bool]]] = []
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

    # INVERSE: keep PROPN-like (or in global_propn), mask everything else.
    masked: list[str] = []
    for toks in rows_tags:
        out: list[str] = []
        for text, propn in toks:
            if propn or text in global_propn:
                out.append(text)
            else:
                out.append(MASK)
        masked.append(" ".join(out))

    df_m = df.copy()
    df_m["headline"] = masked
    lio.save_parquet(df_m, lio.CLEANED / "headlines_inverse_masked.parquet")
    train_m = df_m[df_m["split_random"] == "train"]
    val_m = df_m[df_m["split_random"] == "val"]
    lio.save_parquet(train_m, lio.split_path("random_train_inverse_masked"))
    lio.save_parquet(val_m, lio.split_path("random_val_inverse_masked"))

    sample_idx = df.sample(min(5, len(df)), random_state=0).index
    print("Sample inverse-masked pairs:")
    for i in sample_idx:
        print(f"  ORIG: {df.loc[i, 'headline']}")
        print(f"  INV : {df_m.loc[i, 'headline']}")

    # Train DistilBERT on this
    print("\nTraining DistilBERT on inverse-masked corpus …")
    summary = train_distilbert_local(
        train_path=lio.split_path("random_train_inverse_masked"),
        val_path=lio.split_path("random_val_inverse_masked"),
        out_dir_name="distilbert_inverse_masked",
        epochs=3,
        learning_rate=2e-5,
        batch_size=32,
        max_length=64,
        seed=0,
    )

    out = {
        "spacy_model": model_name,
        "global_propn_size": len(global_propn),
        "n_train": int(len(train_m)),
        "n_val": int(len(val_m)),
        "training": {
            "checkpoint_dir": summary["checkpoint_dir"],
            "metrics": summary["metrics"],
            "elapsed_sec": summary["elapsed_sec"],
        },
    }
    lio.save_result("22_inverse_mask", out)
    print(
        f"\n22_inverse_mask | val_acc={summary['metrics'].get('eval_accuracy'):.4f}  "
        f"ckpt={summary['checkpoint_dir']}"
    )


if __name__ == "__main__":
    main()
