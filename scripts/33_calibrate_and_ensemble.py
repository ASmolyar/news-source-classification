"""Build a calibrated ensemble submission (TF-IDF + RoBERTa, temperature-scaled soft-vote).

Round 3 EDA found:
  - TF-IDF ↔ RoBERTa Jaccard error overlap = 0.28 (most disjoint pair we have)
  - Both models are miscalibrated (ECE 0.10-0.15)

Plan:
  1. Refit search-best TF-IDF (LinearSVC + Platt-calibrated for proba) on rand_train
  2. Load best RoBERTa from script 20
  3. Temperature-scale both on rand_val (fit T to minimize NLL)
  4. Average probs at inference time → soft-vote prediction
  5. Bundle: model.pt = {state_dict (RoBERTa), extras (pickled TF-IDF + temperatures)}
     Eval extracts state_dict for RoBERTa; our model.py reads model.pt directly to get extras.

Output:
    submission_ensemble.zip
    data/results/33_calibrate_and_ensemble.json   (val accuracies, T values, before/after calibration)
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import brier_score, expected_calibration_error, report_block

MAX_LEN = 64


# ---------------------------------------------------------------------------
# Component fitting
# ---------------------------------------------------------------------------


def _build_calibrated_tfidf() -> Pipeline:
    """Search-best sklearn pipeline, with LinearSVC wrapped in CalibratedClassifierCV
    so it produces predict_proba. Refit on rand_train only (no leakage)."""
    res = json.loads((lio.RESULTS / "18_hyperparam_search.json").read_text())
    kind = res["best_kind"]
    params = res["by_classifier"][kind]["best_params"]
    cleaned: dict = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            try:
                cleaned[k] = tuple(int(x.strip()) for x in v.strip("()").split(","))
            except ValueError:
                cleaned[k] = v
        else:
            cleaned[k] = v

    if kind == "svc":
        clf = CalibratedClassifierCV(LinearSVC(max_iter=4000, random_state=0), cv=3)
        clf_params = {k.replace("clf__", "clf__estimator__"): v for k, v in cleaned.items() if k.startswith("clf__")}
    else:
        clf = LogisticRegression(max_iter=4000, random_state=0)
        clf_params = {k: v for k, v in cleaned.items() if k.startswith("clf__")}
    feature_params = {k: v for k, v in cleaned.items() if k.startswith("features__")}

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
    pipe.set_params(**feature_params, **clf_params)
    train = lio.load_parquet(lio.split_path("random_train"))
    pipe.fit(train["headline"].tolist(), train["label"].values)
    return pipe


def _resolve_best_roberta() -> Path:
    res = lio.RESULTS / "20_deberta_train.json"
    d = json.loads(res.read_text())
    idx = d["best_config"]["config_idx"]
    ck = lio.checkpoint_dir(f"deberta_sweep_{idx:02d}")
    if not (ck / "config.json").exists():
        raise SystemExit(f"Best RoBERTa missing at {ck}")
    return ck


def _roberta_logits_and_probs(ckpt: Path, headlines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), 32):
            batch = headlines[i : i + 32]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits.cpu().numpy()
            all_logits.append(logits)
    L = np.concatenate(all_logits, axis=0)
    P = np.exp(L - L.max(axis=1, keepdims=True))
    P = P / P.sum(axis=1, keepdims=True)
    return L, P


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit single-scalar T to minimize NLL on (logits, y). LBFGS, grid fallback."""
    L = torch.tensor(logits, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long)
    T = torch.tensor(1.0, requires_grad=True)
    optimizer = torch.optim.LBFGS([T], lr=0.1, max_iter=100)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(L / T.clamp_min(0.05), Y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(T.detach().clamp(0.05, 10).item())


def apply_T_to_logits(logits: np.ndarray, T: float) -> np.ndarray:
    L = logits / T
    P = np.exp(L - L.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Submission packaging
# ---------------------------------------------------------------------------


MODEL_PY = '''"""Submission model — RoBERTa + TF-IDF temperature-scaled soft-vote ensemble.

The eval backend's load path: torch.load(model.pt) → load_state_dict on `self.model`.
We pack EXTRAS (TF-IDF pickle + temperatures) into model.pt's top-level dict. The
backend's _load_state_into_target ignores non-tensor fields (filters by type+shape).
Our model.py separately re-reads model.pt to extract extras at instantiation time.

Round 3 findings: TF-IDF ↔ RoBERTa Jaccard error overlap = 0.28 (most disjoint pair).
Both models temperature-calibrated on rand_val before soft-voting.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Iterable, List

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_MODEL = "roberta-base"
MAX_LEN = 64
CKPT_PATH = Path(__file__).resolve().parent / "model.pt"


def _softmax_with_T(logits: np.ndarray, T: float) -> np.ndarray:
    L = logits / max(T, 0.05)
    P = np.exp(L - L.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)


class Model(nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
        self.model.eval()

        # Defaults; overridden by extras in model.pt if present
        self._tfidf = None
        self._T_rb = 1.0
        self._T_tf = 1.0
        try:
            ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "extras" in ckpt:
                ex = ckpt["extras"]
                self._T_rb = float(ex.get("T_roberta", 1.0))
                self._T_tf = float(ex.get("T_tfidf", 1.0))
                if "tfidf_pickle" in ex:
                    self._tfidf = pickle.loads(ex["tfidf_pickle"])
        except Exception:
            pass

    def eval(self) -> "Model":
        self.model.eval()
        return self

    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) for x in batch]

        # RoBERTa probs (temperature-scaled)
        device = next(self.model.parameters()).device
        with torch.no_grad():
            toks = self.tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits_rb = self.model(**toks).logits.cpu().numpy()
        probs_rb = _softmax_with_T(logits_rb, self._T_rb)

        # TF-IDF probs (already Platt-calibrated; T scales further)
        if self._tfidf is not None:
            try:
                proba_tf = self._tfidf.predict_proba(texts)
                # Apply T by softmax on log-probs
                log_p = np.log(np.clip(proba_tf, 1e-12, 1.0))
                probs_tf = _softmax_with_T(log_p, self._T_tf)
            except Exception:
                probs_tf = None
        else:
            probs_tf = None

        if probs_tf is not None:
            probs = (probs_rb + probs_tf) / 2.0
        else:
            probs = probs_rb
        return probs.argmax(axis=1).tolist()


def get_model() -> Model:
    return Model()
'''


def main() -> None:
    val = lio.load_parquet(lio.split_path("random_val"))
    val_h = val["headline"].tolist()
    y_val = val["label"].values

    print("=== Step 1: refit calibrated TF-IDF on rand_train ===")
    tfidf = _build_calibrated_tfidf()

    print("\n=== Step 2: load best RoBERTa, get logits on val ===")
    rb_ckpt = _resolve_best_roberta()
    print(f"  ckpt: {rb_ckpt}")
    rb_logits, rb_probs_raw = _roberta_logits_and_probs(rb_ckpt, val_h)

    print("\n=== Step 3: TF-IDF probs on val (Platt-calibrated) ===")
    tf_proba_raw = tfidf.predict_proba(val_h)
    # Build pseudo-logits as log of proba for temp scaling
    tf_logits = np.log(np.clip(tf_proba_raw, 1e-12, 1.0))

    print("\n=== Step 4: fit temperatures on val (single-scalar NLL minimization) ===")
    T_rb = fit_temperature(rb_logits, y_val)
    T_tf = fit_temperature(tf_logits, y_val)
    print(f"  T_roberta = {T_rb:.4f}")
    print(f"  T_tfidf   = {T_tf:.4f}")

    # Apply temperatures
    rb_probs_cal = apply_T_to_logits(rb_logits, T_rb)
    tf_probs_cal = apply_T_to_logits(tf_logits, T_tf)
    ensemble_probs = (rb_probs_cal + tf_probs_cal) / 2.0
    ens_preds = ensemble_probs.argmax(1)

    print("\n=== Step 5: report calibration improvement on val ===")
    diags = {}
    for name, raw, cal in [("roberta", rb_probs_raw, rb_probs_cal), ("tfidf", tf_proba_raw, tf_probs_cal)]:
        diags[name] = {
            "ece_before": float(expected_calibration_error(raw, y_val)),
            "ece_after":  float(expected_calibration_error(cal, y_val)),
            "brier_before": float(brier_score(raw, y_val)),
            "brier_after":  float(brier_score(cal, y_val)),
            "acc_before": float((raw.argmax(1) == y_val).mean()),
            "acc_after":  float((cal.argmax(1) == y_val).mean()),
        }
        d = diags[name]
        print(
            f"  {name}: ECE {d['ece_before']:.3f}→{d['ece_after']:.3f}  "
            f"Brier {d['brier_before']:.3f}→{d['brier_after']:.3f}  "
            f"acc {d['acc_before']:.4f}→{d['acc_after']:.4f}"
        )

    ens_rep = report_block(y_val, ens_preds)
    ens_rep["ece"] = float(expected_calibration_error(ensemble_probs, y_val))
    ens_rep["brier"] = float(brier_score(ensemble_probs, y_val))
    print(f"  ensemble (T-scaled soft-vote) acc={ens_rep['accuracy']:.4f}  ECE={ens_rep['ece']:.3f}  Brier={ens_rep['brier']:.3f}")

    print("\n=== Step 6: bundle submission_ensemble.zip ===")
    out = lio.ROOT / "submission_ensemble.zip"
    if out.exists():
        out.unlink()

    # Pack model.pt with extras
    rb_model = AutoModelForSequenceClassification.from_pretrained(rb_ckpt)
    state_dict = rb_model.state_dict()

    tfidf_pickle_bytes = pickle.dumps(tfidf, protocol=pickle.HIGHEST_PROTOCOL)
    extras = {
        "T_roberta": T_rb,
        "T_tfidf": T_tf,
        "tfidf_pickle": tfidf_pickle_bytes,
    }
    bundle = {"state_dict": state_dict, "extras": extras}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "model.py").write_text(MODEL_PY)
        shutil.copy(lio.ROOT / "submission" / "preprocess.py", td_p / "preprocess.py")
        torch.save(bundle, td_p / "model.pt")
        (td_p / "README.txt").write_text(
            "Submission: temperature-calibrated ensemble of RoBERTa-base + TF-IDF (LinearSVC, Platt-calibrated).\n"
            f"T_roberta={T_rb:.4f}  T_tfidf={T_tf:.4f}\n"
            f"Val acc (ensemble): {ens_rep['accuracy']:.4f}  ECE={ens_rep['ece']:.3f}  Brier={ens_rep['brier']:.3f}\n"
        )
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in td_p.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(td_p))
    size_mb = out.stat().st_size / 1e6
    print(f"  wrote {out} ({size_mb:.1f} MB)")

    summary = {
        "T_roberta": T_rb,
        "T_tfidf": T_tf,
        "calibration_diagnostics": diags,
        "ensemble_val": ens_rep,
        "ensemble_zip": str(out),
        "ensemble_zip_mb": round(size_mb, 1),
    }
    lio.save_result("33_calibrate_and_ensemble", summary)
    print(f"\n33_calibrate_and_ensemble | done")


if __name__ == "__main__":
    main()
