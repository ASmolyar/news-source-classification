"""Local DistilBERT fine-tuning (Mac MPS / CUDA / CPU).

Drop-in replacement for the Replicate-based pipeline. ~5–15 min per run on
M-series MPS for ~4K headlines × 3 epochs. No external services, no Docker,
no checkpoint download — everything writes to data/checkpoints/<name>/.

Reused by 07_train_distilbert.py, 10_train_distilbert_masked.py,
10b_train_distilbert_pre_cutoff.py, 10c_train_distilbert_recent_only.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from . import io as lio

BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 64


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(path: Path) -> Dataset:
    df = pd.read_parquet(path)
    if "headline" not in df.columns or "label" not in df.columns:
        raise SystemExit(f"{path} must have 'headline' and 'label' columns")
    return Dataset.from_pandas(df[["headline", "label"]].reset_index(drop=True))


def _tokenize(ds: Dataset, tokenizer, max_length: int = MAX_LEN) -> Dataset:
    def fn(batch):
        return tokenizer(batch["headline"], truncation=True, max_length=max_length)

    return ds.map(fn, batched=True)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f}


def train_distilbert_local(
    *,
    train_path: Path,
    val_path: Path,
    out_dir_name: str,
    epochs: int = 3,
    learning_rate: float = 2e-5,
    batch_size: int = 32,
    max_length: int = MAX_LEN,
    warmup_ratio: float = 0.0,
    weight_decay: float = 0.0,
    seed: int = 0,
    base_model: str = BASE_MODEL,
) -> dict:
    """Fine-tune a HuggingFace transformer for sequence classification.

    Default `base_model` is DistilBERT-base-uncased; pass any other string
    accepted by `AutoModelForSequenceClassification.from_pretrained` to swap
    architectures (e.g. "microsoft/deberta-v3-base").

    Returns a summary dict with checkpoint path, final eval metrics, runtime.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()
    print(f"  device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    train_ds = _tokenize(_load(train_path), tokenizer, max_length=max_length)
    val_ds = _tokenize(_load(val_path), tokenizer, max_length=max_length)

    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)

    out_dir = lio.checkpoint_dir(out_dir_name)
    log_dir = out_dir / "trainer"

    args = TrainingArguments(
        output_dir=str(log_dir),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        seed=seed,
        report_to=[],
        # MPS hates fp16; use bf16 on CUDA only.
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
    )

    t0 = time.time()
    trainer.train()
    metrics = trainer.evaluate()
    elapsed = time.time() - t0

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    return {
        "checkpoint_dir": str(out_dir),
        "device": device,
        "base_model": base_model,
        "config": {"epochs": epochs, "lr": learning_rate, "batch_size": batch_size, "seed": seed, "max_length": MAX_LEN},
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
        "elapsed_sec": round(elapsed, 1),
    }
