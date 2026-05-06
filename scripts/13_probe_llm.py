"""Phase 3 — prompted-LLM probe (5-shot claude-haiku-4-5 classifier).

Two questions:
    1. Does the LLM's accuracy on val match DistilBERT's?
    2. Does the LLM also collapse on neutral headlines, or does its world
       knowledge of outlet style let it hold? An LLM that has read the open
       web has stronger style priors than our trained classifier; a divergence
       between LLM and DistilBERT on neutral headlines is informative about
       what each is using.

Cost: 500 val + ~60 neutral ≈ ~$0.10 on Haiku 4.5.
"""

from __future__ import annotations

import argparse
import json
import os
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
from lib.metrics import entropy, report_block

SYSTEM = (
    "You classify a US news headline as published by Fox News or NBC News. "
    "Output a source label and your probability that the headline is from Fox News."
)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "source": {"type": "string", "enum": ["fox", "nbc"]},
        "prob_fox": {"type": "number"},
    },
    "required": ["source", "prob_fox"],
    "additionalProperties": False,
}


def _build_few_shot_messages(train_df: pd.DataFrame, n_per_class: int = 5) -> list[dict]:
    """Build the few-shot prefix as user/assistant message pairs.

    The last assistant block carries the cache_control breakpoint, so caching
    extends from system → through the entire few-shot prefix. Per-call user
    messages appended after this prefix benefit from the cache.
    """
    fox = train_df[train_df["label"] == 1].sample(n_per_class, random_state=0)
    nbc = train_df[train_df["label"] == 0].sample(n_per_class, random_state=0)
    shots = pd.concat([fox, nbc]).sample(frac=1, random_state=0).reset_index(drop=True)

    msgs: list[dict] = []
    last = len(shots) - 1
    for i, (_, row) in enumerate(shots.iterrows()):
        target = "fox" if int(row["label"]) == 1 else "nbc"
        prob_fox = 0.95 if target == "fox" else 0.05
        msgs.append({"role": "user", "content": row["headline"]})
        assistant_content = json.dumps({"source": target, "prob_fox": prob_fox})
        if i == last:
            # Cache breakpoint on the last few-shot block extends caching to
            # the end of the few-shot prefix.
            msgs.append({"role": "assistant", "content": [{
                "type": "text",
                "text": assistant_content,
                "cache_control": {"type": "ephemeral"},
            }]})
        else:
            msgs.append({"role": "assistant", "content": assistant_content})
    return msgs


def _classify_one(client, model: str, base_messages: list[dict], headline: str) -> tuple[float, str]:
    msgs = base_messages + [{"role": "user", "content": headline}]
    resp = client.messages.create(
        model=model,
        max_tokens=64,
        system=[{
            "type": "text",
            "text": SYSTEM,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=msgs,
        output_config={
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    )
    text = next((b.text for b in resp.content if b.type == "text"), "")
    payload = json.loads(text)
    p_fox = float(payload.get("prob_fox", 0.5))
    p_fox = max(0.001, min(0.999, p_fox))
    src = str(payload.get("source", "fox" if p_fox >= 0.5 else "nbc")).lower()
    return p_fox, src


def _run_probe(client, model: str, base_msgs: list[dict], headlines: list[str], workers: int, label: str) -> np.ndarray:
    """Returns Nx2 prob array [P(nbc), P(fox)]."""
    probs = np.full((len(headlines), 2), 0.5, dtype=np.float64)
    n_failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_classify_one, client, model, base_msgs, h): i for i, h in enumerate(headlines)}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=label):
            i = futs[fut]
            try:
                p_fox, _ = fut.result()
            except Exception as e:
                n_failed += 1
                if n_failed <= 3:
                    print(f"  ! row {i} failed: {type(e).__name__}: {str(e)[:200]}")
                continue
            probs[i] = [1.0 - p_fox, p_fox]
    if n_failed:
        print(f"  {label}: {n_failed}/{len(headlines)} failed (defaulted to 0.5/0.5)")
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-sample", type=int, default=300)
    args = ap.parse_args()

    load_dotenv(lio.ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set. Add it to .env.")
    import anthropic

    client = anthropic.Anthropic()

    train_df = lio.load_parquet(lio.split_path("random_train"))
    val_df = lio.load_parquet(lio.split_path("random_val"))
    neutral_df = lio.load_parquet(lio.neutral_path())

    base_msgs = _build_few_shot_messages(train_df, n_per_class=5)

    if args.val_sample and args.val_sample < len(val_df):
        val_sample = val_df.sample(args.val_sample, random_state=0).reset_index(drop=True)
    else:
        val_sample = val_df.reset_index(drop=True)

    print(f"Probing {args.model}: val={len(val_sample)} neutral={len(neutral_df)}")
    t0 = time.time()
    val_probs = _run_probe(client, args.model, base_msgs, val_sample["headline"].tolist(), args.workers, "val")
    neutral_probs = _run_probe(client, args.model, base_msgs, neutral_df["headline"].tolist(), args.workers, "neutral")

    val_preds = val_probs.argmax(1)
    val_rep = report_block(val_sample["label"].values, val_preds)
    val_ent = entropy(val_probs)
    neutral_ent = entropy(neutral_probs)

    out_dir = lio.RESULTS / "13_probe_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "val.npz", probs=val_probs, entropy=val_ent, labels=val_sample["label"].values)
    np.savez(out_dir / "neutral.npz", probs=neutral_probs, entropy=neutral_ent)

    summary = {
        "model": args.model,
        "n_val": int(len(val_sample)),
        "n_neutral": int(len(neutral_df)),
        "val_accuracy": val_rep["accuracy"],
        "val_per_class": val_rep["per_class"],
        "val_entropy_mean": float(val_ent.mean()),
        "neutral_entropy_mean": float(neutral_ent.mean()),
        "entropy_contrast": float(neutral_ent.mean() - val_ent.mean()),
        "neutral_fraction_predicted_fox": float((neutral_probs.argmax(1) == 1).mean()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    lio.save_result("13_probe_llm", summary)
    print(
        f"13_probe_llm | val_acc={summary['val_accuracy']:.3f} "
        f"val_H={summary['val_entropy_mean']:.3f} "
        f"neutral_H={summary['neutral_entropy_mean']:.3f} "
        f"contrast={summary['entropy_contrast']:+.3f} "
        f"in {summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
