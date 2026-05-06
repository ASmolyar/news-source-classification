"""Submission model — RoBERTa + TF-IDF temperature-scaled soft-vote ensemble.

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
