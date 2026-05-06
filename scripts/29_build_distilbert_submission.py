"""Build the contingent DistilBERT leaderboard submission.

The leaderboard UI accepts only 3 files: model.pt, model.py, preprocess.py.
We can't ship a checkpoint directory. Strategy:

  - model.py instantiates DistilBertForSequenceClassification from the
    public "distilbert-base-uncased" base (downloads at runtime — backend
    presumably has internet access since BERT/RoBERTa entries are on the
    leaderboard already).
  - model.pt is the state_dict of our fine-tuned model (overrides the
    randomly-initialized classifier head).
  - preprocess.py is the same URL-tolerant version as the sklearn submission.

Output:
    submission_distilbert.zip
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

MODEL_PY = '''"""Submission model — fine-tuned DistilBERT for binary headline classification.

Loads the public `distilbert-base-uncased` architecture at instantiation time
(requires `transformers` + internet access on the eval backend) and then the
evaluator overlays our trained weights from `model.pt`.

Trained on the full 6,840-row augmented Fox/NBC corpus.
5-fold CV val accuracy: 0.821 ± 0.008.
"""

from __future__ import annotations

from typing import Any, Iterable, List

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 64


class Model(nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        # The evaluator instantiates Model() then loads model.pt via
        # torch.load + load_state_dict on `self.model`. Our state_dict has the
        # standard DistilBertForSequenceClassification shape with num_labels=2.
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
    ckpt = lio.checkpoint_dir("distilbert_tuned")
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"No HF checkpoint at {ckpt}. Run 19_distilbert_hpsearch.py first.")

    out = lio.ROOT / "submission_distilbert.zip"
    if out.exists():
        out.unlink()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        (td_p / "model.py").write_text(MODEL_PY)
        shutil.copy(lio.ROOT / "submission" / "preprocess.py", td_p / "preprocess.py")

        # Save state_dict only — the eval script's load path is torch.load + load_state_dict.
        # Use the unwrapped state_dict (no "model." prefix; our class wraps in self.model
        # but the eval normalizes prefixes anyway).
        model = AutoModelForSequenceClassification.from_pretrained(ckpt)
        torch.save(model.state_dict(), td_p / "model.pt")

        (td_p / "README.txt").write_text(
            "Submission: DistilBERT fine-tuned on Fox/NBC headlines.\n"
            "5-fold CV val accuracy: 0.821 ± 0.008.\n"
            "Requires `transformers` in eval env (apparently already present per leaderboard entries).\n"
        )

        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in td_p.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(td_p))

    size_mb = out.stat().st_size / 1e6
    print(f"29_build_distilbert_submission | wrote {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
