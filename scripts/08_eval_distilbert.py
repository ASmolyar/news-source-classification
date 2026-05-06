"""Phase 2 — local evaluation of a downloaded DistilBERT checkpoint.

Loads the checkpoint dir (e.g. data/checkpoints/distilbert_all_data/) and
scores it on a parquet of {headline, label}. Persists per-example softmax
probabilities — needed by the entropy probes in Phase 3.

Default behavior: evaluate the all-data model on random val. Note: the
all-data model is *not* meaningful on chrono_post (leakage). For honest
chrono evaluation, run this script against the pre-cutoff checkpoint with
--eval data/splits/chrono_post.parquet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import entropy, expected_calibration_error, report_block

MAX_LEN = 64


def _predict(model, tokenizer, headlines: list[str], batch_size: int = 64) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i : i + batch_size]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def _eval_one(model, tokenizer, df: pd.DataFrame, name: str, out_dir: Path) -> dict:
    headlines = df["headline"].tolist()
    labels = df["label"].values
    probs = _predict(model, tokenizer, headlines)
    preds = probs.argmax(axis=1)
    rep = report_block(labels, preds)
    rep["entropy_mean"] = float(entropy(probs).mean())
    rep["entropy_std"] = float(entropy(probs).std())
    rep["ece"] = expected_calibration_error(probs, labels)

    # Persist probs for downstream probes
    np.savez(
        out_dir / f"probs_{name}.npz",
        probs=probs,
        labels=labels,
        urls=df["url"].values if "url" in df.columns else np.array([""] * len(df)),
        headlines=np.array(headlines, dtype=object),
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(lio.checkpoint_dir("distilbert_all_data")))
    ap.add_argument(
        "--evals",
        nargs="+",
        default=[f"random_val:{lio.split_path('random_val')}"],
        help="name:path pairs, e.g. random_val:data/splits/random_val.parquet",
    )
    ap.add_argument("--name", default="08_eval_distilbert")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not (ckpt / "config.json").exists():
        # Try the inner dir structure that the train tarball produces.
        inner = ckpt / "checkpoint"
        if (inner / "config.json").exists():
            ckpt = inner
        else:
            raise SystemExit(f"No HuggingFace checkpoint found in {args.checkpoint}.")

    print(f"Loading checkpoint from {ckpt}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)

    out_dir = lio.RESULTS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"checkpoint": str(ckpt), "evals": {}}
    for spec in args.evals:
        if ":" not in spec:
            raise SystemExit(f"--evals expected name:path, got {spec}")
        name, path = spec.split(":", 1)
        df = lio.load_parquet(Path(path))
        print(f"  eval {name}: {len(df)} rows")
        rep = _eval_one(model, tokenizer, df, name, out_dir)
        summary["evals"][name] = rep
        print(f"    accuracy={rep['accuracy']:.4f}  entropy_mean={rep['entropy_mean']:.4f}  ece={rep['ece']:.4f}")

    lio.save_result(args.name, summary)
    print(f"{args.name} done. Probs saved under {out_dir}/")


if __name__ == "__main__":
    main()
