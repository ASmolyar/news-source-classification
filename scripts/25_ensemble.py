"""Phase 3 (Round 2) — ensemble across model families.

Combine predictions from {tuned TF-IDF + LinearSVC, best DistilBERT,
best DeBERTa} on the held-out random_val:
- soft-vote: average probabilities (LinearSVC calibrated via Platt scaling)
- hard-vote: majority class

Reports per-model accuracy + ensemble accuracies + bootstrap CIs. The
question: do model families make complementary errors, or are they
correlated (same examples wrong)?

Output:
    data/results/25_ensemble.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import bootstrap_accuracy_ci, report_block


def _load_sklearn_best_calibrated() -> Pipeline | None:
    res_path = lio.RESULTS / "18_hyperparam_search.json"
    if not res_path.exists():
        return None
    res = json.loads(res_path.read_text())
    kind = res["best_kind"]
    params = res["by_classifier"][kind]["best_params"]
    cleaned = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            try:
                cleaned[k] = tuple(int(x.strip()) for x in v.strip("()").split(","))
            except ValueError:
                cleaned[k] = v
        else:
            cleaned[k] = v
    if kind == "svc":
        # Wrap LinearSVC in CalibratedClassifierCV to get proba via Platt scaling.
        # The inner LinearSVC is reached via "clf__estimator__<param>".
        clf = CalibratedClassifierCV(LinearSVC(max_iter=4000, random_state=0), cv=3)
        clf_params = {k.replace("clf__", "clf__estimator__"): v for k, v in cleaned.items() if k.startswith("clf__")}
    else:
        clf = LogisticRegression(max_iter=4000, random_state=0)
        clf_params = {k: v for k, v in cleaned.items() if k.startswith("clf__")}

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
    feature_params = {k: v for k, v in cleaned.items() if k.startswith("features__")}
    pipe.set_params(**feature_params, **clf_params)

    train = lio.load_parquet(lio.split_path("random_train"))
    pipe.fit(train["headline"].tolist(), train["label"].values)
    return pipe


def _transformer_probs(ckpt_dir: Path, headlines: list[str], max_length: int = 64, batch_size: int = 32) -> np.ndarray | None:
    if not (ckpt_dir / "config.json").exists():
        return None
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    mdl = mdl.to(device).eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i : i + batch_size]
            toks = tok(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
            logits = mdl(**toks).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            out.append(probs)
    return np.concatenate(out, axis=0)


def main() -> None:
    val = lio.load_parquet(lio.split_path("random_val"))
    headlines = val["headline"].tolist()
    y_val = val["label"].values

    print("Loading per-model predictions on random_val …")
    by_model_probs: dict[str, np.ndarray] = {}

    pipe = _load_sklearn_best_calibrated()
    if pipe is not None:
        sk_probs = pipe.predict_proba(headlines)
        by_model_probs["tuned_tfidf"] = sk_probs

    # IMPORTANT: distilbert_tuned/ was refit on the FULL corpus including
    # random_val rows — using it for ensemble eval on random_val is leakage.
    # Use the best held-out sweep checkpoint instead (trained on rand_train only).
    res19 = lio.RESULTS / "19_distilbert_hpsearch.json"
    distilbert_ckpt = None
    if res19.exists():
        sweep_data = json.loads(res19.read_text())
        best_idx = sweep_data["best_config"]["config_idx"]
        distilbert_ckpt = lio.checkpoint_dir(f"distilbert_sweep_{best_idx:02d}")
    if not distilbert_ckpt or not (distilbert_ckpt / "config.json").exists():
        distilbert_ckpt = lio.checkpoint_dir("distilbert_all_augmented")
    print(f"  using DistilBERT checkpoint: {distilbert_ckpt}")
    db_probs = _transformer_probs(distilbert_ckpt, headlines)
    if db_probs is not None:
        by_model_probs["distilbert"] = db_probs

    # Same leakage caveat as DistilBERT: prefer best non-leaky sweep checkpoint.
    res20 = lio.RESULTS / "20_deberta_train.json"
    deberta_ckpt = None
    if res20.exists():
        sweep_data = json.loads(res20.read_text())
        best_idx = sweep_data["best_config"]["config_idx"]
        deberta_ckpt = lio.checkpoint_dir(f"deberta_sweep_{best_idx:02d}")
    if not deberta_ckpt or not (deberta_ckpt / "config.json").exists():
        deberta_ckpt = lio.checkpoint_dir("deberta_tuned")
    if (deberta_ckpt / "config.json").exists():
        print(f"  using DeBERTa checkpoint: {deberta_ckpt}")
        de_probs = _transformer_probs(deberta_ckpt, headlines)
        if de_probs is not None:
            by_model_probs["deberta"] = de_probs

    print(f"\nLoaded {len(by_model_probs)} models: {list(by_model_probs.keys())}")

    summary: dict = {"n_val": int(len(headlines)), "by_model": {}, "ensemble": {}}

    for name, probs in by_model_probs.items():
        preds = probs.argmax(1)
        rep = report_block(y_val, preds)
        rep["accuracy_ci_95"] = bootstrap_accuracy_ci(y_val, preds)
        summary["by_model"][name] = rep
        print(f"  {name:<14} acc={rep['accuracy']:.4f}  CI=[{rep['accuracy_ci_95']['lo']:.4f}, {rep['accuracy_ci_95']['hi']:.4f}]")

    # Soft vote
    if len(by_model_probs) >= 2:
        avg = np.mean(list(by_model_probs.values()), axis=0)
        soft_preds = avg.argmax(1)
        soft_rep = report_block(y_val, soft_preds)
        soft_rep["accuracy_ci_95"] = bootstrap_accuracy_ci(y_val, soft_preds)
        summary["ensemble"]["soft_vote"] = soft_rep
        print(f"  soft_vote     acc={soft_rep['accuracy']:.4f}  CI=[{soft_rep['accuracy_ci_95']['lo']:.4f}, {soft_rep['accuracy_ci_95']['hi']:.4f}]")

        # Hard vote (majority)
        all_preds = np.stack([p.argmax(1) for p in by_model_probs.values()])
        hard_preds = (all_preds.sum(axis=0) > (len(by_model_probs) / 2)).astype(int)
        hard_rep = report_block(y_val, hard_preds)
        hard_rep["accuracy_ci_95"] = bootstrap_accuracy_ci(y_val, hard_preds)
        summary["ensemble"]["hard_vote"] = hard_rep
        print(f"  hard_vote     acc={hard_rep['accuracy']:.4f}  CI=[{hard_rep['accuracy_ci_95']['lo']:.4f}, {hard_rep['accuracy_ci_95']['hi']:.4f}]")

        # Error correlation: for each pair of models, fraction of val rows where both wrong
        pairs = list(by_model_probs.keys())
        all_correct = {n: (by_model_probs[n].argmax(1) == y_val) for n in pairs}
        error_corr = {}
        for i, a in enumerate(pairs):
            for b in pairs[i + 1 :]:
                both_wrong = (~all_correct[a]) & (~all_correct[b])
                a_wrong = ~all_correct[a]
                b_wrong = ~all_correct[b]
                # Jaccard of errors
                union = a_wrong | b_wrong
                jaccard = float(both_wrong.sum() / max(1, union.sum()))
                error_corr[f"{a}_vs_{b}"] = {
                    "both_wrong": int(both_wrong.sum()),
                    "a_only_wrong": int((a_wrong & ~b_wrong).sum()),
                    "b_only_wrong": int((b_wrong & ~a_wrong).sum()),
                    "jaccard": jaccard,
                }
        summary["error_correlation"] = error_corr

    lio.save_result("25_ensemble", summary)


if __name__ == "__main__":
    main()
