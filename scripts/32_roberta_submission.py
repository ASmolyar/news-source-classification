"""Build the RoBERTa-base leaderboard submission.

Round 3 EDA found that RoBERTa has lower Brier score (0.269) than DistilBERT
(0.316) and is better-calibrated (ECE 0.104 vs 0.153) — same val accuracy.
This script bundles the best RoBERTa from the script-20 sweep.

Output:
    submission_roberta.zip
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

MODEL_PY = '''"""Submission model — fine-tuned RoBERTa-base for binary headline classification.

Loads the public `roberta-base` architecture; the evaluator overlays trained
weights from model.pt via load_state_dict.

Trained on the full 6,840-row augmented Fox/NBC corpus.
Best val acc: 0.834 (3-config mini-sweep, lr=2e-5, 3ep, warmup=0.1, wd=0.01).
"""

from __future__ import annotations

from typing import Any, Iterable, List

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_MODEL = "roberta-base"
MAX_LEN = 64


class Model(nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=2
        )
        self.model.eval()

    def eval(self) -> "Model":
        self.model.eval()
        return self

    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) for x in batch]
        device = next(self.model.parameters()).device
        with torch.no_grad():
            toks = self.tokenizer(
                texts,
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = self.model(**toks).logits
            return logits.argmax(dim=-1).cpu().tolist()


def get_model() -> Model:
    return Model()
'''


def main() -> None:
    # Find the best RoBERTa checkpoint
    res = lio.RESULTS / "20_deberta_train.json"
    if not res.exists():
        raise SystemExit("Run 20_deberta_train.py first.")
    d = json.loads(res.read_text())
    best_idx = d["best_config"]["config_idx"]
    ckpt = lio.checkpoint_dir(f"deberta_sweep_{best_idx:02d}")
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"Best RoBERTa checkpoint missing at {ckpt}")
    print(f"Using RoBERTa checkpoint: {ckpt}")
    print(f"Val acc on rand_val: {d['best_config']['val_accuracy']:.4f}")

    out = lio.ROOT / "submission_roberta.zip"
    if out.exists():
        out.unlink()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "model.py").write_text(MODEL_PY)
        shutil.copy(lio.ROOT / "submission" / "preprocess.py", td_p / "preprocess.py")

        model = AutoModelForSequenceClassification.from_pretrained(ckpt)
        torch.save(model.state_dict(), td_p / "model.pt")

        (td_p / "README.txt").write_text(
            "Submission: RoBERTa-base fine-tuned on Fox/NBC headlines.\n"
            "Best held-out val acc: 0.834.\n"
            f"Best config: {d['best_config']['requested']}\n"
            "Round 3 EDA: ECE=0.104, Brier=0.269 — better-calibrated than DistilBERT.\n"
        )

        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in td_p.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(td_p))

    size_mb = out.stat().st_size / 1e6
    print(f"32_roberta_submission | wrote {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
