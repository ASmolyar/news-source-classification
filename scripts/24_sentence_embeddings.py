"""Phase 3 (Round 2) — sentence-embedding baseline.

Encode headlines with a pretrained sentence transformer
(`sentence-transformers/all-MiniLM-L6-v2`, 22M params, dense 384-d output),
then fit LR + LinearSVC on top. Tests whether semantic embeddings beat or
match lexical n-grams on this task.

The MiniLM encoder is frozen — we use its embeddings as features. This is
NOT the same as fine-tuning a sentence transformer; it's a "feature space"
test to see if semantic similarity captures the source-classification signal
differently from sparse n-grams.

Output:
    data/results/24_sentence_embeddings.json
    data/cleaned/sentence_embeddings.npy   # cached for reuse
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import bootstrap_accuracy_ci, report_block

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMB_PATH = lio.CLEANED / "sentence_embeddings.npy"


def _load_or_encode() -> np.ndarray:
    df = lio.load_parquet(lio.headlines_path())
    if EMB_PATH.exists():
        emb = np.load(EMB_PATH)
        if emb.shape[0] == len(df):
            print(f"Reusing cached embeddings: {emb.shape}")
            return emb
        print(f"Cached embeddings size mismatch ({emb.shape[0]} != {len(df)}), regenerating.")

    from sentence_transformers import SentenceTransformer

    print(f"Encoding {len(df)} headlines with {MODEL_NAME} …")
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(
        df["headline"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    np.save(EMB_PATH, emb)
    print(f"Saved {emb.shape} → {EMB_PATH}")
    return emb


def main() -> None:
    df = lio.load_parquet(lio.headlines_path())
    emb = _load_or_encode()

    train_mask = (df["split_random"] == "train").values
    val_mask = (df["split_random"] == "val").values

    X_train = emb[train_mask]
    X_val = emb[val_mask]
    y_train = df.loc[train_mask, "label"].values
    y_val = df.loc[val_mask, "label"].values

    print(f"\nTrain: {X_train.shape} val: {X_val.shape}")
    summary = {"model": MODEL_NAME, "emb_dim": int(emb.shape[1]), "by_clf": {}}
    for clf_name, clf in [
        ("logreg", LogisticRegression(max_iter=4000, C=1.0, random_state=0)),
        ("linsvc", LinearSVC(max_iter=4000, C=1.0, random_state=0)),
    ]:
        clf.fit(X_train, y_train)
        preds = clf.predict(X_val)
        rep = report_block(y_val, preds)
        rep["accuracy_ci_95"] = bootstrap_accuracy_ci(y_val, preds)
        summary["by_clf"][clf_name] = rep
        print(
            f"  {clf_name}: acc={rep['accuracy']:.4f} "
            f"[{rep['accuracy_ci_95']['lo']:.4f}, {rep['accuracy_ci_95']['hi']:.4f}]"
        )

    lio.save_result("24_sentence_embeddings", summary)


if __name__ == "__main__":
    main()
