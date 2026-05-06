"""Phase 3 (Round 2) — trivial-feature floor.

Train sklearn classifiers on three trivial feature sets to anchor the
"what's the floor below which a model is just guessing" question:

  1. Length-only — token count + char count.
  2. Casing-only — fraction of ALL-CAPS tokens, fraction of title-case tokens,
     average word length, has_question_mark, has_exclamation.
  3. Punctuation-only — counts of {. , : ; ? ! - ' "} normalized by length.

For each, fit LR and LinearSVC; pick the better. Report random-val accuracy.

Useful contextually:
- If length-only gets ~0.55, the *purely structural* floor is established.
- If casing-only gets ~0.62, that's measurable style signal independent of words.
- Together they bound how much of the full-model signal could come from
  surface form vs lexical/topical content.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import report_block


def length_features(headlines: list[str]) -> np.ndarray:
    rows = []
    for h in headlines:
        toks = h.split()
        rows.append([
            len(toks),
            len(h),
            np.mean([len(t) for t in toks]) if toks else 0.0,
        ])
    return np.array(rows, dtype=np.float64)


def casing_features(headlines: list[str]) -> np.ndarray:
    rows = []
    for h in headlines:
        toks = h.split()
        n = max(1, len(toks))
        all_caps = sum(1 for t in toks if t.isalpha() and t == t.upper() and len(t) > 1)
        title_case = sum(1 for t in toks if t and t[0].isupper() and t[1:].islower())
        rows.append([
            all_caps / n,
            title_case / n,
            int("?" in h),
            int("!" in h),
            len(h),
            n,
        ])
    return np.array(rows, dtype=np.float64)


def punctuation_features(headlines: list[str]) -> np.ndarray:
    punct = ".,:;?!-'\""
    rows = []
    for h in headlines:
        L = max(1, len(h))
        cnts = [h.count(c) / L for c in punct]
        rows.append(cnts)
    return np.array(rows, dtype=np.float64)


FEATURE_BUILDERS = {
    "length_only": length_features,
    "casing_only": casing_features,
    "punctuation_only": punctuation_features,
}


def fit_and_score(name: str, X_train, y_train, X_val, y_val) -> dict:
    out = {"feature_set": name, "n_features": int(X_train.shape[1])}
    best = None
    for clf_name, clf in [
        ("logreg", LogisticRegression(max_iter=4000, random_state=0)),
        ("linsvc", LinearSVC(max_iter=4000, random_state=0)),
    ]:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xva = scaler.transform(X_val)
        clf.fit(Xtr, y_train)
        preds = clf.predict(Xva)
        rep = report_block(y_val, preds)
        rep["clf"] = clf_name
        if best is None or rep["accuracy"] > best["accuracy"]:
            best = rep
    out["best"] = best
    return out


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    train_df = df[df["split_random"] == "train"]
    val_df = df[df["split_random"] == "val"]
    train_h = train_df["headline"].tolist()
    val_h = val_df["headline"].tolist()
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    summary = {"n_train": int(len(train_h)), "n_val": int(len(val_h)), "by_feature_set": {}}
    print("Trivial-feature floors (random val):")
    for name, fn in FEATURE_BUILDERS.items():
        Xtr = fn(train_h)
        Xva = fn(val_h)
        out = fit_and_score(name, Xtr, y_train, Xva, y_val)
        summary["by_feature_set"][name] = out
        b = out["best"]
        print(f"  {name:<20} clf={b['clf']:<8} acc={b['accuracy']:.4f}  fox_f1={b['per_class']['fox']['f1']:.3f}")

    lio.save_result("23_trivial_features", summary)


if __name__ == "__main__":
    main()
