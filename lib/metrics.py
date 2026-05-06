from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def per_class_prf1(y_true, y_pred, labels=(0, 1), names=("nbc", "fox")) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    return {
        names[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(support[i]),
        }
        for i in range(len(labels))
    }


def confusion(y_true, y_pred, labels=(0, 1)) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return cm.astype(int).tolist()


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-row Shannon entropy of a softmax distribution. probs shape (N, K)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """ECE for binary or multi-class softmax. probs shape (N, K)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc = accuracies[mask].mean()
        ece += (mask.sum() / n) * abs(avg_conf - avg_acc)
    return float(ece)


def report_block(y_true, y_pred, names=("nbc", "fox")) -> dict:
    """A standard reporting payload: accuracy, per-class PRF1, confusion."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "per_class": per_class_prf1(y_true, y_pred, labels=(0, 1), names=names),
        "confusion": confusion(y_true, y_pred, labels=(0, 1)),
        "n": int(len(y_true)),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=list(names), zero_division=0
        ),
    }


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Mean squared error between predicted probabilities and one-hot labels.

    For a binary task, BS = (1/N) Σ_i Σ_k (p_{i,k} - y_{i,k})^2.
    Always in [0, 2]; lower is better. A perfect classifier scores 0.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    n, k = probs.shape
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def reliability_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Bin predictions by max-class confidence; report mean confidence and
    accuracy per bin (the inputs to a reliability diagram).

    Returns:
        {
          "bin_edges": [...n_bins+1 edges...],
          "bin_counts": [...],
          "bin_mean_conf": [...],
          "bin_accuracy": [...],
        }
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts = np.zeros(n_bins, dtype=np.int64)
    mean_conf = np.zeros(n_bins, dtype=np.float64)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        counts[i] = int(mask.sum())
        if counts[i] > 0:
            mean_conf[i] = float(confs[mask].mean())
            bin_acc[i] = float(correct[mask].mean())
    return {
        "bin_edges": edges.tolist(),
        "bin_counts": counts.tolist(),
        "bin_mean_conf": mean_conf.tolist(),
        "bin_accuracy": bin_acc.tolist(),
    }


def bootstrap_accuracy_ci(
    y_true,
    y_pred,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile-bootstrap 95% CI for accuracy.

    Returns:
        {"mean": <observed accuracy>, "lo": <2.5%ile>, "hi": <97.5%ile>, "n_resamples": N}
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n_resamples": int(n_resamples)}

    correct = (y_true == y_pred).astype(np.float64)
    rng = np.random.default_rng(seed)
    accs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        accs[i] = correct[idx].mean()
    lo = float(np.percentile(accs, 100 * (alpha / 2)))
    hi = float(np.percentile(accs, 100 * (1 - alpha / 2)))
    return {
        "mean": float(correct.mean()),
        "lo": lo,
        "hi": hi,
        "n_resamples": int(n_resamples),
        "alpha": float(alpha),
    }
