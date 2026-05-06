"""Phase 4 — bundle the submission: dataset + best checkpoint + inference.py.

Writes ./submission.zip with:
    headlines.parquet         — cleaned dataset with provenance
    checkpoints/<best>/...    — best DistilBERT (default: all-data)
    inference.py              — single-function classifier
    README.txt                — short reproducibility note + run command
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio

INFERENCE_PY = '''"""Single-function classifier for the submission.

Usage:
    from inference import classify
    classify("Trump signs new executive order on tariffs")
    # -> {"source": "fox" or "nbc", "prob_fox": 0.93, "prob_nbc": 0.07}
"""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CKPT = Path(__file__).parent / "checkpoint"

_tokenizer = None
_model = None


def _ensure_loaded():
    global _tokenizer, _model
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(CKPT)
        _model = AutoModelForSequenceClassification.from_pretrained(CKPT)
        _model.eval()


def classify(headline: str) -> dict:
    _ensure_loaded()
    toks = _tokenizer(headline, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        logits = _model(**toks).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    label = "fox" if probs[1] >= probs[0] else "nbc"
    return {"source": label, "prob_nbc": float(probs[0]), "prob_fox": float(probs[1])}


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py <headline>")
        raise SystemExit(1)
    print(classify(sys.argv[1]))
'''

README_TXT = """News Source Classification — submission bundle.

Reproduce:
    pip install -r requirements.txt
    python inference.py "<a news headline>"

Files:
    headlines.parquet   — cleaned scraped corpus (Fox + NBC) with provenance
    checkpoint/         — fine-tuned DistilBERT
    inference.py        — single-function classifier (label, prob_nbc, prob_fox)
    requirements.txt    — minimum runtime deps
"""

REQUIREMENTS_TXT = """torch>=2.4
transformers>=4.45
"""


def _resolve_ckpt(ckpt: Path) -> Path:
    if (ckpt / "config.json").exists():
        return ckpt
    inner = ckpt / "checkpoint"
    if (inner / "config.json").exists():
        return inner
    raise SystemExit(f"No HF checkpoint in {ckpt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(lio.checkpoint_dir("distilbert_all_augmented")))
    ap.add_argument("--out", default=str(lio.ROOT / "submission.zip"))
    args = ap.parse_args()

    ckpt = _resolve_ckpt(Path(args.checkpoint))
    headlines = lio.headlines_path()
    if not headlines.exists():
        raise SystemExit(f"Missing {headlines}. Run 03_clean.py first.")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # checkpoint/
        ckpt_dest = td_p / "checkpoint"
        shutil.copytree(ckpt, ckpt_dest)
        # dataset
        shutil.copy(headlines, td_p / "headlines.parquet")
        # inference + meta
        (td_p / "inference.py").write_text(INFERENCE_PY)
        (td_p / "README.txt").write_text(README_TXT)
        (td_p / "requirements.txt").write_text(REQUIREMENTS_TXT)

        out = Path(args.out)
        if out.exists():
            out.unlink()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in td_p.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(td_p))
        size_mb = out.stat().st_size / 1e6
        print(f"16_make_submission | wrote {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
