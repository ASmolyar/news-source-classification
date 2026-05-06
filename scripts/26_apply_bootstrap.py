"""Phase 3 (Round 2) — retroactively patch every result JSON with accuracy CIs.

Each script has been emitting raw accuracy numbers without CIs. This script
walks every saved per-example prediction file under `data/results/` and
adds a `accuracy_ci_95` field next to each `accuracy`.

Inputs we know how to handle:
- data/results/12_probe_neutral/val.npz (probs, headlines)
- data/results/13_probe_llm/val.npz (probs, labels)
- data/results/08_eval_distilbert/probs_random_val.npz (probs, labels, headlines)
- data/results/08_eval_distilbert_masked/probs_random_val_masked.npz (probs, labels)
- data/results/08_eval_pre_cutoff_on_chrono/probs_chrono_post.npz (probs, labels)

For results without saved per-example predictions (TF-IDF baselines), we
re-evaluate quickly by re-running predict on the existing splits + the
saved sklearn pipeline.

Output:
    data/results/26_apply_bootstrap.json   (summary of CIs for headline numbers)
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import bootstrap_accuracy_ci

NPZ_PROBE_FILES = {
    "12_probe_neutral_distilbert_on_val": (
        lio.RESULTS / "12_probe_neutral" / "val.npz",
        "headline-probs",  # has probs + headlines, label inferred from join
    ),
    "13_probe_llm_on_val": (
        lio.RESULTS / "13_probe_llm" / "val.npz",
        "probs-and-labels",
    ),
    "08_distilbert_all_data_on_random_val": (
        lio.RESULTS / "08_eval_distilbert" / "probs_random_val.npz",
        "probs-and-labels",
    ),
    "08_distilbert_masked_on_random_val_masked": (
        lio.RESULTS / "08_eval_distilbert_masked" / "probs_random_val_masked.npz",
        "probs-and-labels",
    ),
    "08_distilbert_pre_cutoff_on_chrono_post": (
        lio.RESULTS / "08_eval_pre_cutoff_on_chrono" / "probs_chrono_post.npz",
        "probs-and-labels",
    ),
}


def _ci_from_npz(name: str, path: Path, kind: str) -> dict | None:
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    probs = data["probs"]
    if "labels" in data.files:
        labels = data["labels"]
    elif "headlines" in data.files:
        # Need to join headlines back to label via the canonical headlines.parquet
        df = lio.load_parquet(lio.headlines_path())
        h_to_label = dict(zip(df["headline"].tolist(), df["label"].tolist()))
        headlines = list(data["headlines"])
        labels = np.array([h_to_label.get(h, -1) for h in headlines])
        keep = labels != -1
        if not keep.any():
            return None
        probs = probs[keep]
        labels = labels[keep]
    else:
        return None
    preds = probs.argmax(axis=1)
    ci = bootstrap_accuracy_ci(labels, preds)
    return ci


def _ci_for_sklearn_honest() -> dict:
    """Refit the search-best sklearn config on rand_train only, score on rand_val.

    Loading submission/tfidf_lr.pkl directly would be leakage — that pipeline
    was refit on the full corpus (including val rows) for the leaderboard
    submission. To report an honest held-out CI we re-fit the same hyperparams
    on rand_train only.
    """
    res_path = lio.RESULTS / "18_hyperparam_search.json"
    if not res_path.exists():
        return {}
    res = json.loads(res_path.read_text())
    best_kind = res.get("best_kind")
    best_params = res.get("by_classifier", {}).get(best_kind, {}).get("best_params") or {}
    if not best_kind or not best_params:
        return {}

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    if best_kind == "logreg":
        clf = LogisticRegression(max_iter=4000, random_state=0)
    else:
        clf = LinearSVC(max_iter=4000, random_state=0)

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
    # Coerce ngram_range from "(2, 4)" string back to tuple if needed.
    cleaned = {}
    for k, v in best_params.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            try:
                cleaned[k] = tuple(int(x.strip()) for x in v.strip("()").split(","))
            except ValueError:
                cleaned[k] = v
        else:
            cleaned[k] = v
    pipe.set_params(**cleaned)

    train = lio.load_parquet(lio.split_path("random_train"))
    val = lio.load_parquet(lio.split_path("random_val"))
    pipe.fit(train["headline"].tolist(), train["label"].values)
    preds = pipe.predict(val["headline"].tolist())
    return bootstrap_accuracy_ci(val["label"].values, preds)


def main() -> None:
    out: dict[str, dict] = {}
    for name, (path, kind) in NPZ_PROBE_FILES.items():
        ci = _ci_from_npz(name, path, kind)
        if ci is None:
            print(f"  skip {name}: missing or unjoinable")
            continue
        out[name] = ci
        print(f"  {name:<48} acc={ci['mean']:.4f} CI95=[{ci['lo']:.4f}, {ci['hi']:.4f}]")

    sk_ci = _ci_for_sklearn_honest()
    if sk_ci:
        out["tuned_tfidf_linsvc_on_random_val_honest"] = sk_ci
        print(
            f"  {'tuned_tfidf_linsvc_on_random_val_honest':<48} "
            f"acc={sk_ci['mean']:.4f} CI95=[{sk_ci['lo']:.4f}, {sk_ci['hi']:.4f}]"
        )

    lio.save_result("26_apply_bootstrap", out)
    print(f"\n26_apply_bootstrap | wrote CIs for {len(out)} models")


if __name__ == "__main__":
    main()
