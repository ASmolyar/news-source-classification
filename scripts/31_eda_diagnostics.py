"""Phase 3 (Round 3) — EDA Diagnostics Sweep.

Single-script diagnostics covering five axes (calibration, architecture,
representation, feature, data quality). Generates structured JSON + figures
with NO retraining.

Outputs:
    data/results/31_eda_diagnostics.json
    data/figures/fig_logit_magnitudes.png
    data/figures/fig_reliability.png
    data/figures/fig_error_overlap.png
    data/figures/fig_umap_embeddings.png
    data/figures/fig_length_dist.png
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio
from lib.metrics import brier_score, expected_calibration_error, reliability_bins

MAX_LEN = 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_best_distilbert() -> Path:
    res = lio.RESULTS / "19_distilbert_hpsearch.json"
    if res.exists():
        d = json.loads(res.read_text())
        idx = d["best_config"]["config_idx"]
        ck = lio.checkpoint_dir(f"distilbert_sweep_{idx:02d}")
        if (ck / "config.json").exists():
            return ck
    return lio.checkpoint_dir("distilbert_all_augmented")


def _resolve_best_roberta() -> Path | None:
    res = lio.RESULTS / "20_deberta_train.json"
    if res.exists():
        d = json.loads(res.read_text())
        idx = d["best_config"]["config_idx"]
        ck = lio.checkpoint_dir(f"deberta_sweep_{idx:02d}")
        if (ck / "config.json").exists():
            return ck
    return None


def _load_sklearn_pipeline_refit_on_train() -> Pipeline:
    """Refit best sklearn config on rand_train only (avoid the leaky submission pkl)."""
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
        clf = LinearSVC(max_iter=4000, random_state=0)
    else:
        clf = LogisticRegression(max_iter=4000, random_state=0)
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
    pipe.set_params(**cleaned)
    train = lio.load_parquet(lio.split_path("random_train"))
    pipe.fit(train["headline"].tolist(), train["label"].values)
    return pipe


def _transformer_inference(ckpt: Path, headlines: list[str], return_logits: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run inference; returns (probs, preds, logits_or_None)."""
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    all_probs: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), 64):
            batch = headlines[i : i + 64]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            logits = model(**toks).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            if return_logits:
                all_logits.append(logits.cpu().numpy())
    p = np.concatenate(all_probs, axis=0)
    preds = p.argmax(1)
    lg = np.concatenate(all_logits, axis=0) if return_logits else None
    return p, preds, lg


def _save(fig, name: str) -> None:
    out = lio.FIGURES / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


# ---------------------------------------------------------------------------
# Diagnostic 1 — Per-layer weight L2 norms
# ---------------------------------------------------------------------------


def diag_weight_norms(ckpts: dict[str, Path]) -> dict:
    out: dict = {}
    for name, ckpt in ckpts.items():
        if not (ckpt / "config.json").exists():
            continue
        model = AutoModelForSequenceClassification.from_pretrained(ckpt)
        norms: dict[str, float] = {}
        for n, p in model.named_parameters():
            norms[n] = float(p.detach().norm().item())
        # Aggregate by top-level module
        agg: dict[str, float] = {}
        for n, v in norms.items():
            top = n.split(".", 2)[0] + "." + n.split(".", 2)[1] if "." in n else n
            agg[top] = float(np.sqrt(agg.get(top, 0.0) ** 2 + v ** 2))
        max_per_layer = sorted(norms.items(), key=lambda kv: -kv[1])[:10]
        out[name] = {
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "global_l2": float(np.sqrt(sum(v ** 2 for v in norms.values()))),
            "max_layer_norms": [{"layer": k, "l2": v} for k, v in max_per_layer],
            "module_l2": agg,
        }
    return out


# ---------------------------------------------------------------------------
# Diagnostic 2 — Pre-softmax logit magnitude histogram
# ---------------------------------------------------------------------------


def diag_logit_magnitudes(logits_per_model: dict[str, np.ndarray]) -> dict:
    out: dict = {}
    fig, axes = plt.subplots(1, len(logits_per_model), figsize=(5 * len(logits_per_model), 4), squeeze=False)
    for i, (name, lg) in enumerate(logits_per_model.items()):
        ax = axes[0][i]
        max_abs = np.max(np.abs(lg), axis=1)
        ax.hist(max_abs, bins=40, color="#36c", edgecolor="black", linewidth=0.3)
        ax.set_title(f"{name}\nmax|logit| (val)")
        ax.set_xlabel("|logit|")
        ax.set_ylabel("count")
        out[name] = {
            "mean_max_abs": float(max_abs.mean()),
            "median_max_abs": float(np.median(max_abs)),
            "p99_max_abs": float(np.percentile(max_abs, 99)),
            "max_max_abs": float(max_abs.max()),
            "logit_diff_mean": float(np.abs(lg[:, 1] - lg[:, 0]).mean()),
        }
    _save(fig, "fig_logit_magnitudes.png")
    return out


# ---------------------------------------------------------------------------
# Diagnostic 3 + 4 — Reliability + Brier
# ---------------------------------------------------------------------------


def diag_reliability_and_brier(probs_per_model: dict[str, np.ndarray], y_val: np.ndarray) -> dict:
    out: dict = {}
    fig, axes = plt.subplots(1, len(probs_per_model), figsize=(5 * len(probs_per_model), 4.5), squeeze=False)
    for i, (name, probs) in enumerate(probs_per_model.items()):
        bins = reliability_bins(probs, y_val, n_bins=10)
        ece = expected_calibration_error(probs, y_val)
        bs = brier_score(probs, y_val)
        ax = axes[0][i]
        # Diagonal (perfect calibration)
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8, label="perfect")
        # Reliability curve (only bins with samples)
        bc = np.array(bins["bin_counts"])
        mc = np.array(bins["bin_mean_conf"])
        ba = np.array(bins["bin_accuracy"])
        mask = bc > 0
        ax.plot(mc[mask], ba[mask], "o-", color="#36c", label="model")
        ax.set_title(f"{name}\nECE={ece:.3f}  Brier={bs:.3f}")
        ax.set_xlabel("mean confidence in bin")
        ax.set_ylabel("accuracy in bin")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        out[name] = {"ece": ece, "brier": bs, "bins": bins}
    _save(fig, "fig_reliability.png")
    return out


# ---------------------------------------------------------------------------
# Diagnostic 5 — Cross-model error overlap
# ---------------------------------------------------------------------------


def diag_error_overlap(preds_per_model: dict[str, np.ndarray], y_val: np.ndarray) -> dict:
    names = list(preds_per_model.keys())
    out_matrix: dict = {}
    n = len(names)
    overlap = np.zeros((n, n), dtype=np.float64)
    error_sets = {k: (v != y_val) for k, v in preds_per_model.items()}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            ea, eb = error_sets[a], error_sets[b]
            inter = int((ea & eb).sum())
            union = int((ea | eb).sum())
            overlap[i, j] = inter / max(1, union)
            if i < j:
                out_matrix[f"{a}_vs_{b}"] = {
                    "both_wrong": inter,
                    "a_only_wrong": int((ea & ~eb).sum()),
                    "b_only_wrong": int((~ea & eb).sum()),
                    "jaccard": float(overlap[i, j]),
                }
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(overlap, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{overlap[i,j]:.2f}", ha="center", va="center", color="white" if overlap[i,j] < 0.5 else "black", fontsize=10)
    ax.set_title("Pairwise error-set Jaccard\n(1.0 = identical errors, 0.0 = disjoint)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "fig_error_overlap.png")
    return {"jaccard_matrix": overlap.tolist(), "names": names, "pairs": out_matrix}


# ---------------------------------------------------------------------------
# Diagnostic 6 — Top discriminative TF-IDF features
# ---------------------------------------------------------------------------


def diag_tfidf_top_features(pipe: Pipeline, top_n: int = 30) -> dict:
    fu: FeatureUnion = pipe.named_steps["features"]
    clf = pipe.named_steps["clf"]
    coef = clf.coef_[0]  # shape (n_features,)
    word_vec: TfidfVectorizer = fu.transformer_list[0][1]
    char_vec: TfidfVectorizer = fu.transformer_list[1][1]
    word_names = word_vec.get_feature_names_out().tolist()
    char_names = char_vec.get_feature_names_out().tolist()
    all_names = ["word::" + w for w in word_names] + ["char::" + c for c in char_names]
    if len(all_names) != len(coef):
        return {"error": f"feature/coef shape mismatch: {len(all_names)} vs {len(coef)}"}
    pairs = list(zip(all_names, coef.tolist()))
    pairs.sort(key=lambda kv: kv[1])
    most_nbc = pairs[:top_n]  # most negative
    most_fox = pairs[-top_n:][::-1]  # most positive
    leak_words = {"fox", "nbc", "foxnews", "nbcnews", "fox news", "nbc news"}
    leak_in_top: list[str] = []
    for n, _ in most_fox + most_nbc:
        token = n.split("::", 1)[1].lower()
        if any(lw in token for lw in leak_words):
            leak_in_top.append(n)
    return {
        "top_fox_features": [{"feature": n, "coef": v} for n, v in most_fox],
        "top_nbc_features": [{"feature": n, "coef": v} for n, v in most_nbc],
        "leak_features_in_top60": leak_in_top,
        "n_total_features": len(all_names),
    }


# ---------------------------------------------------------------------------
# Diagnostic 7 — UMAP of [CLS] embeddings
# ---------------------------------------------------------------------------


def _extract_cls_embeddings(ckpt: Path, headlines: list[str]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, output_hidden_states=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(headlines), 64):
            batch = headlines[i : i + 64]
            toks = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            outputs = model(**toks)
            hs = outputs.hidden_states[-1]  # last hidden state
            cls = hs[:, 0, :].cpu().numpy()  # [CLS] token
            out.append(cls)
    return np.concatenate(out, axis=0)


def diag_umap_embeddings(ckpt: Path, val: pd.DataFrame, preds: np.ndarray) -> dict:
    import umap

    print("  extracting [CLS] embeddings …")
    emb = _extract_cls_embeddings(ckpt, val["headline"].tolist())
    print(f"  embedding shape: {emb.shape}")
    reducer = umap.UMAP(n_components=2, random_state=0, n_neighbors=15, min_dist=0.1, metric="cosine")
    xy = reducer.fit_transform(emb)
    correct = (preds == val["label"].values)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Panel 1: correct vs wrong
    ax = axes[0]
    ax.scatter(xy[correct, 0], xy[correct, 1], s=8, alpha=0.4, color="#5c8", label=f"correct (n={int(correct.sum())})")
    ax.scatter(xy[~correct, 0], xy[~correct, 1], s=14, alpha=0.7, color="#c63", label=f"wrong (n={int((~correct).sum())})")
    ax.set_title("UMAP of DistilBERT [CLS] (val)\nerrors highlighted")
    ax.legend(loc="best", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    # Panel 2: by topic if available
    ax = axes[1]
    if "topic" in val.columns and val["topic"].notna().any():
        topics = val["topic"].fillna("none").values
        unique_topics = sorted(set(topics))
        cmap = plt.get_cmap("tab10")
        for i, t in enumerate(unique_topics):
            mask = topics == t
            ax.scatter(xy[mask, 0], xy[mask, 1], s=10, alpha=0.6, color=cmap(i % 10), label=f"{t} (n={int(mask.sum())})")
        ax.set_title("UMAP colored by topic")
        ax.legend(fontsize=7, loc="best", ncol=2)
    else:
        # Fallback: color by source
        labels = val["label"].values
        ax.scatter(xy[labels == 0, 0], xy[labels == 0, 1], s=8, alpha=0.6, color="#36c", label="NBC")
        ax.scatter(xy[labels == 1, 0], xy[labels == 1, 1], s=8, alpha=0.6, color="#c63", label="Fox")
        ax.set_title("UMAP colored by source")
        ax.legend()
    ax.set_xticks([]); ax.set_yticks([])
    _save(fig, "fig_umap_embeddings.png")

    # Quantify: error fraction in error-rich UMAP regions
    return {
        "n_val": len(val),
        "n_correct": int(correct.sum()),
        "n_wrong": int((~correct).sum()),
        "error_frac": float((~correct).mean()),
        "umap_params": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"},
    }


# ---------------------------------------------------------------------------
# Diagnostic 8 — Outlier / boilerplate detection in training data
# ---------------------------------------------------------------------------


_BOILERPLATE_PATTERNS = [
    r"^closed captioning\b",
    r"^live (election|results|updates|stream|coverage)",
    r"^\d{4} (election|primary|results|polls?)",
    r"^(election|primary|polls?) results.*\d{4}",
    r"^(?:\w+\s+){0,3}live (?:results|election)",
    r"^.*(?:swap mini game|mini game|widget|sponsored)",
    r"^breaking:?\s*$",
    r"^(?:photos|videos|gallery): ",
]


def diag_outliers(df: pd.DataFrame) -> dict:
    headlines = df["headline"].astype(str)
    flagged: list[dict] = []

    # 1. Near-duplicates (after stripping case/punct)
    norm = headlines.str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    counts = norm.value_counts()
    duplicate_groups = counts[counts >= 2]
    n_dup_rows = int(duplicate_groups.sum() - len(duplicate_groups))  # extra rows beyond first

    # 2. Boilerplate patterns
    boiler_mask = pd.Series(False, index=df.index)
    for pat in _BOILERPLATE_PATTERNS:
        boiler_mask |= norm.str.match(pat, na=False)
    boiler_rows = df[boiler_mask]
    for _, r in boiler_rows.head(50).iterrows():
        flagged.append({"why": "boilerplate", "label": int(r["label"]), "headline": r["headline"]})

    # 3. Length outliers (very short or very long)
    lens = headlines.str.split().str.len()
    short_mask = lens <= 4
    long_mask = lens >= 25
    for _, r in df[short_mask].head(20).iterrows():
        flagged.append({"why": "very_short", "label": int(r["label"]), "headline": r["headline"]})
    for _, r in df[long_mask].head(20).iterrows():
        flagged.append({"why": "very_long", "label": int(r["label"]), "headline": r["headline"]})

    return {
        "n_total": int(len(df)),
        "n_near_duplicates_extra": n_dup_rows,
        "n_boilerplate_matches": int(boiler_mask.sum()),
        "n_very_short": int(short_mask.sum()),
        "n_very_long": int(long_mask.sum()),
        "boilerplate_pct": round(100 * float(boiler_mask.mean()), 3),
        "samples": flagged,
    }


# ---------------------------------------------------------------------------
# Diagnostic 9 — Length × source distribution (train vs val)
# ---------------------------------------------------------------------------


def diag_length_dist(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    train_lens = train["headline"].astype(str).str.split().str.len()
    val_lens = val["headline"].astype(str).str.split().str.len()

    # KS test by source
    ks: dict = {}
    for src in [0, 1]:
        tr = train_lens[train["label"].values == src]
        va = val_lens[val["label"].values == src]
        st = stats.ks_2samp(tr, va)
        ks["nbc" if src == 0 else "fox"] = {"ks_stat": float(st.statistic), "p_value": float(st.pvalue)}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(2, 30) - 0.5
    for ax, src, name in zip(axes, [0, 1], ["NBC", "Fox"]):
        ax.hist(train_lens[train["label"].values == src], bins=bins, alpha=0.6, label="train", color="#36c", density=True)
        ax.hist(val_lens[val["label"].values == src], bins=bins, alpha=0.6, label="val", color="#c63", density=True)
        ax.set_title(f"{name}  (KS p={ks['nbc' if src == 0 else 'fox']['p_value']:.3f})")
        ax.set_xlabel("token count")
        ax.set_ylabel("density")
        ax.legend()
    _save(fig, "fig_length_dist.png")
    return {
        "train_mean_len": float(train_lens.mean()),
        "val_mean_len": float(val_lens.mean()),
        "ks_by_source": ks,
    }


# ---------------------------------------------------------------------------
# Diagnostic 10 — Token frequency drift across years
# ---------------------------------------------------------------------------


_STOPLIST = {
    "the", "a", "an", "of", "to", "in", "and", "is", "for", "on", "as", "with",
    "after", "by", "be", "are", "his", "her", "she", "he", "they", "i", "it",
    "from", "at", "or", "this", "that", "but", "not", "was", "were", "has",
    "have", "had", "will", "would", "can", "could", "should", "may", "might",
    "their", "its", "what", "who", "when", "where", "why", "how", "than",
}


def diag_token_drift(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["year"] = df["date"].astype("string").str[:4]
    by_year_class_top: dict = {}
    for year in sorted(df["year"].dropna().unique()):
        sub = df[df["year"] == year]
        if len(sub) < 50:
            continue
        per_class_tops: dict = {}
        for cls, name in [(0, "nbc"), (1, "fox")]:
            cls_rows = sub[sub["label"] == cls]["headline"].astype(str).str.lower().str.split()
            tokens: list[str] = []
            for h in cls_rows:
                tokens.extend(t for t in h if len(t) > 2 and t.isalpha() and t not in _STOPLIST)
            counter = Counter(tokens)
            per_class_tops[name] = [{"token": t, "count": c} for t, c in counter.most_common(15)]
        by_year_class_top[year] = {"n_rows": int(len(sub)), "tops": per_class_tops}
    return by_year_class_top


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    full_df = lio.load_parquet(lio.headlines_path()).reset_index(drop=True)
    train_df = full_df[full_df["split_random"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["split_random"] == "val"].reset_index(drop=True)
    print(f"train={len(train_df)}  val={len(val_df)}")

    # Optional topic join
    topics_path = lio.CLEANED / "headlines_topics.parquet"
    if topics_path.exists():
        topics = lio.load_parquet(topics_path)[["url", "topic"]].drop_duplicates("url")
        val_df = val_df.merge(topics, on="url", how="left")

    out: dict = {"n_train": int(len(train_df)), "n_val": int(len(val_df))}

    distilbert_ckpt = _resolve_best_distilbert()
    roberta_ckpt = _resolve_best_roberta()
    print(f"DistilBERT: {distilbert_ckpt}")
    print(f"RoBERTa:    {roberta_ckpt}")

    print("\n[1/10] weight norms")
    out["1_weight_norms"] = diag_weight_norms({"distilbert": distilbert_ckpt, **({"roberta": roberta_ckpt} if roberta_ckpt else {})})

    print("\n[2/10] inference + logits")
    db_probs, db_preds, db_logits = _transformer_inference(distilbert_ckpt, val_df["headline"].tolist())
    if roberta_ckpt:
        rb_probs, rb_preds, rb_logits = _transformer_inference(roberta_ckpt, val_df["headline"].tolist())
    else:
        rb_probs = rb_preds = rb_logits = None

    out["2_logit_magnitudes"] = diag_logit_magnitudes(
        {"distilbert": db_logits, **({"roberta": rb_logits} if rb_logits is not None else {})}
    )

    print("\n[3-4/10] reliability + brier")
    sk_pipe = _load_sklearn_pipeline_refit_on_train()
    if hasattr(sk_pipe.named_steps["clf"], "predict_proba"):
        sk_probs = sk_pipe.predict_proba(val_df["headline"].tolist())
    else:
        # LinearSVC: derive pseudo-probs via softmax over decision_function
        df_scores = sk_pipe.decision_function(val_df["headline"].tolist())
        if df_scores.ndim == 1:
            sk_probs = np.column_stack([-df_scores, df_scores])
            sk_probs = np.exp(sk_probs - sk_probs.max(axis=1, keepdims=True))
            sk_probs = sk_probs / sk_probs.sum(axis=1, keepdims=True)
        else:
            sk_probs = np.exp(df_scores - df_scores.max(axis=1, keepdims=True))
            sk_probs = sk_probs / sk_probs.sum(axis=1, keepdims=True)
    sk_preds = sk_probs.argmax(1)

    probs_per = {"tuned_tfidf": sk_probs, "distilbert": db_probs}
    if rb_probs is not None:
        probs_per["roberta"] = rb_probs
    out["3_4_calibration"] = diag_reliability_and_brier(probs_per, val_df["label"].values)

    print("\n[5/10] error overlap")
    preds_per = {"tuned_tfidf": sk_preds, "distilbert": db_preds}
    if rb_preds is not None:
        preds_per["roberta"] = rb_preds
    out["5_error_overlap"] = diag_error_overlap(preds_per, val_df["label"].values)

    print("\n[6/10] tf-idf top features")
    out["6_tfidf_features"] = diag_tfidf_top_features(sk_pipe)

    print("\n[7/10] UMAP embeddings")
    try:
        out["7_umap"] = diag_umap_embeddings(distilbert_ckpt, val_df, db_preds)
    except Exception as e:
        out["7_umap"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"  ! umap failed: {e}")

    print("\n[8/10] outlier detection on training data")
    out["8_outliers"] = diag_outliers(train_df)

    print("\n[9/10] length × source distribution")
    out["9_length_dist"] = diag_length_dist(train_df, val_df)

    print("\n[10/10] token drift across years")
    out["10_token_drift"] = diag_token_drift(full_df)

    lio.save_result("31_eda_diagnostics", out)
    print(f"\n31_eda_diagnostics | done")


if __name__ == "__main__":
    main()
