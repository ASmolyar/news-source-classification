"""Phase 3 (Round 2) — adversarial paraphrase probe.

Use Claude Haiku 4.5 to paraphrase a sample of random_val headlines,
preserving meaning + outlet identity but rewriting surface form. Then score
each model on the paraphrases. The drop from original→paraphrase accuracy
measures *brittleness to surface-form changes*.

If the drop is large (≥10pp), the model is largely riding on surface
n-grams / specific tokens. If small (<3pp), the model is generalizing
across surface variants and the signal lives at the topic/concept level.

Output:
    data/results/27_adversarial_paraphrase.json
    data/cleaned/paraphrased_val.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import bootstrap_accuracy_ci, report_block

PARAPHRASE_PROMPT = (
    "Paraphrase this news headline. Preserve the meaning and the outlet's "
    "editorial framing/register, but rewrite the surface form: change word "
    "choice, sentence structure, and (where natural) word order. Do NOT change "
    "named entities (people, places, organizations) — keep those intact. "
    "Output only the paraphrased headline, nothing else."
)


def _paraphrase_one(client, model: str, headline: str) -> str:
    resp = client.messages.create(
        model=model,
        max_tokens=128,
        system=PARAPHRASE_PROMPT,
        messages=[{"role": "user", "content": headline}],
    )
    text = next((b.text for b in resp.content if b.type == "text"), "").strip()
    # Strip surrounding quotes if Claude added them.
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text or headline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="Paraphrase sample size from random_val.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="claude-haiku-4-5")
    args = ap.parse_args()

    load_dotenv(lio.ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set.")
    import anthropic

    client = anthropic.Anthropic()

    val = lio.load_parquet(lio.split_path("random_val"))
    sample = val.sample(args.n, random_state=0).reset_index(drop=True)
    print(f"Paraphrasing {len(sample)} val headlines with {args.model}, {args.workers} workers …")

    paraphrased: list[str | None] = [None] * len(sample)
    n_failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_paraphrase_one, client, args.model, h): i for i, h in enumerate(sample["headline"].tolist())}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="paraphrase"):
            i = futs[fut]
            try:
                paraphrased[i] = fut.result()
            except Exception as e:
                paraphrased[i] = sample.loc[i, "headline"]
                n_failed += 1

    sample["paraphrased"] = paraphrased
    lio.save_parquet(sample, lio.CLEANED / "paraphrased_val.parquet")
    print(f"  paraphrasing done in {time.time() - t0:.0f}s, {n_failed} failures")

    # Show a few examples
    print("\nSample pairs:")
    for _, r in sample.head(3).iterrows():
        print(f"  ORIG       [{['nbc', 'fox'][int(r.label)]}]: {r['headline']}")
        print(f"  PARAPHRASE       : {r['paraphrased']}")

    # Score each available model on (a) original headlines and (b) paraphrases.
    summary = {"n_sample": int(len(sample)), "n_failed": n_failed, "by_model": {}}
    y_true = sample["label"].values

    # 1. Tuned TF-IDF (honest, refit on rand_train) — re-load via 26's logic
    res_path = lio.RESULTS / "18_hyperparam_search.json"
    if res_path.exists():
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.svm import LinearSVC

        res = json.loads(res_path.read_text())
        best_kind = res.get("best_kind")
        best_params = res.get("by_classifier", {}).get(best_kind, {}).get("best_params") or {}
        if best_params:
            cleaned = {}
            for k, v in best_params.items():
                if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
                    try:
                        cleaned[k] = tuple(int(x.strip()) for x in v.strip("()").split(","))
                    except ValueError:
                        cleaned[k] = v
                else:
                    cleaned[k] = v
            clf = LinearSVC(max_iter=4000, random_state=0) if best_kind == "svc" else LogisticRegression(max_iter=4000, random_state=0)
            pipe = Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            [
                                ("word", TfidfVectorizer(lowercase=True, analyzer="word", sublinear_tf=True)),
                                ("char", TfidfVectorizer(lowercase=False, analyzer="char_wb", sublinear_tf=True)),
                            ]
                        ),
                    ),
                    ("clf", clf),
                ]
            )
            pipe.set_params(**cleaned)
            train = lio.load_parquet(lio.split_path("random_train"))
            pipe.fit(train["headline"].tolist(), train["label"].values)
            orig_preds = pipe.predict(sample["headline"].tolist())
            para_preds = pipe.predict(sample["paraphrased"].tolist())
            summary["by_model"]["tuned_tfidf_linsvc"] = {
                "original": report_block(y_true, orig_preds),
                "paraphrased": report_block(y_true, para_preds),
                "drop": float(report_block(y_true, orig_preds)["accuracy"] - report_block(y_true, para_preds)["accuracy"]),
            }
            print(
                f"  tuned_tfidf      orig={summary['by_model']['tuned_tfidf_linsvc']['original']['accuracy']:.4f}  "
                f"para={summary['by_model']['tuned_tfidf_linsvc']['paraphrased']['accuracy']:.4f}  "
                f"drop={summary['by_model']['tuned_tfidf_linsvc']['drop']:+.4f}"
            )

    # 2. DistilBERT (all-augmented) — load checkpoint and predict
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        ckpt = lio.checkpoint_dir("distilbert_all_augmented")
        if (ckpt / "config.json").exists():
            tok = AutoTokenizer.from_pretrained(ckpt)
            mdl = AutoModelForSequenceClassification.from_pretrained(ckpt)
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            mdl = mdl.to(device).eval()
            with torch.no_grad():
                def _predict(texts):
                    preds = []
                    for i in range(0, len(texts), 64):
                        batch = texts[i : i + 64]
                        toks = tok(batch, truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
                        logits = mdl(**toks).logits
                        preds.extend(logits.argmax(-1).cpu().numpy().tolist())
                    return np.array(preds)

                orig_preds = _predict(sample["headline"].tolist())
                para_preds = _predict(sample["paraphrased"].tolist())
            summary["by_model"]["distilbert_all_augmented"] = {
                "original": report_block(y_true, orig_preds),
                "paraphrased": report_block(y_true, para_preds),
                "drop": float(report_block(y_true, orig_preds)["accuracy"] - report_block(y_true, para_preds)["accuracy"]),
            }
            print(
                f"  distilbert       orig={summary['by_model']['distilbert_all_augmented']['original']['accuracy']:.4f}  "
                f"para={summary['by_model']['distilbert_all_augmented']['paraphrased']['accuracy']:.4f}  "
                f"drop={summary['by_model']['distilbert_all_augmented']['drop']:+.4f}"
            )
    except Exception as e:
        print(f"  ! distilbert skipped: {type(e).__name__}: {e}")

    summary["model"] = args.model
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    lio.save_result("27_adversarial_paraphrase", summary)


if __name__ == "__main__":
    main()
