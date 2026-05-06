"""Phase 3 — per-topic confusion matrix for the all-data DistilBERT.

Joins the topic labels from 11_label_topics with the saved val probs from
12_probe_neutral. Reports per-topic accuracy + per-topic confusion. If
accuracy varies sharply by topic, the model is topic-driven (H5).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import accuracy, confusion


def main() -> None:
    val_npz = lio.RESULTS / "12_probe_neutral" / "val.npz"
    if not val_npz.exists():
        raise SystemExit(f"Missing {val_npz}. Run 12_probe_neutral.py first.")
    data = np.load(val_npz, allow_pickle=True)
    probs = data["probs"]
    headlines = list(data["headlines"])

    # Join probs to (headline, label, topic) via the headlines_topics parquet.
    topics_df = lio.load_parquet(lio.CLEANED / "headlines_topics.parquet")[["headline", "label", "topic"]]
    topics_by_headline = topics_df.set_index("headline").to_dict("index")

    rows = []
    for i, h in enumerate(headlines):
        meta = topics_by_headline.get(h)
        if not meta:
            continue
        rows.append({"headline": h, "label": int(meta["label"]), "topic": meta["topic"], "pred": int(probs[i].argmax())})
    if not rows:
        raise SystemExit("No topic-joined rows. Make sure 11_label_topics covers the val set.")

    df = pd.DataFrame(rows)
    overall = accuracy(df["label"].values, df["pred"].values)

    by_topic: dict[str, dict] = {}
    for topic, sub in df.groupby("topic"):
        cm = confusion(sub["label"].values, sub["pred"].values)
        by_topic[topic] = {
            "n": int(len(sub)),
            "accuracy": float(accuracy(sub["label"].values, sub["pred"].values)),
            "n_fox": int((sub["label"] == 1).sum()),
            "n_nbc": int((sub["label"] == 0).sum()),
            "confusion": cm,
        }

    accs = [(t, v["accuracy"], v["n"]) for t, v in by_topic.items() if v["n"] >= 10]
    summary = {
        "overall_val_accuracy": float(overall),
        "n_joined": int(len(df)),
        "by_topic": dict(sorted(by_topic.items(), key=lambda kv: -kv[1]["n"])),
        "accuracy_range": {
            "min": min((a for _, a, _ in accs), default=None),
            "max": max((a for _, a, _ in accs), default=None),
        },
    }
    lio.save_result("14_topic_stratify", summary)
    print(f"14_topic_stratify | overall_acc={overall:.3f}")
    for t, a, n in sorted(accs, key=lambda x: -x[2]):
        print(f"  {t:<16} n={n:<4d} acc={a:.3f}")


if __name__ == "__main__":
    main()
