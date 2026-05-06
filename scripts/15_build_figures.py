"""Phase 3 — build all report figures from the JSON/NPZ artifacts.

Each figure tolerates missing inputs (logs a warning, skips). This lets the
script run incrementally as the upstream phases finish.

Outputs PNGs to data/figures/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import io as lio


def _load_result(name: str) -> dict | None:
    p = lio.RESULTS / f"{name}.json"
    if not p.exists():
        print(f"  skip: missing {p}")
        return None
    import json

    return json.loads(p.read_text())


def _save(fig, name: str) -> None:
    out = lio.FIGURES / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out}")


def fig_model_progression() -> None:
    """Line/bar of accuracy across {TF-IDF-word, TF-IDF-char, DistilBERT}."""
    tfidf = _load_result("05_baseline_tfidf")
    char = _load_result("06_baseline_char")
    bert = _load_result("08_eval_distilbert")
    if not (tfidf and char):
        return

    rows = [
        ("TF-IDF word\n(staff baseline, 100 feat)", tfidf["staff_replica_100feat"]["evals"]["random_val"]["accuracy"]),
        ("TF-IDF word\n(20k feat)", tfidf["tuned_20k_features"]["evals"]["random_val"]["accuracy"]),
        ("TF-IDF char 3–5", char["all_data"]["evals"]["random_val"]["accuracy"]),
    ]
    if bert and "evals" in bert and "random_val" in bert["evals"]:
        rows.append(("DistilBERT\n(all-data)", bert["evals"]["random_val"]["accuracy"]))

    labels = [r[0] for r in rows]
    accs = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, accs, color=["#888", "#888", "#5c8", "#36c"][: len(rows)])
    ax.set_ylabel("Random val accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Model progression — random val accuracy")
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center", fontsize=9)
    _save(fig, "fig_model_progression.png")


def fig_split_gap() -> None:
    """Random val vs chrono val for the pre-cutoff DistilBERT (and the TF-IDFs)."""
    tfidf = _load_result("05_baseline_tfidf")
    char = _load_result("06_baseline_char")
    if not (tfidf and char):
        return
    pairs = []
    for name, data in [("TF-IDF word", tfidf), ("TF-IDF char", char)]:
        rand = data.get("staff_replica_100feat" if name == "TF-IDF word" else "all_data", {}).get("evals", {}).get("random_val", {}).get("accuracy")
        chrono = data.get("pre_cutoff_train_chrono_post_eval", {}).get("evals", {}).get("chrono_post", {}).get("accuracy")
        if rand is None or chrono is None:
            continue
        pairs.append((name, rand, chrono))
    if not pairs:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(pairs))
    w = 0.35
    ax.bar(x - w / 2, [p[1] for p in pairs], w, label="Random val", color="#36c")
    ax.bar(x + w / 2, [p[2] for p in pairs], w, label="Chrono val (pre→post)", color="#c63")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Temporal-generalization gap (random vs chronological val)")
    ax.legend()
    _save(fig, "fig_split_gap.png")


def fig_topic_mask_drop() -> None:
    """A0 vs A_topic-masked accuracy."""
    bert = _load_result("08_eval_distilbert")
    masked = _load_result("08_eval_distilbert_masked")  # if generated
    if not (bert and masked):
        return
    a0 = bert["evals"].get("random_val", {}).get("accuracy")
    a1 = masked["evals"].get("random_val_masked", {}).get("accuracy")
    if a0 is None or a1 is None:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["A₀ (raw)", "A_topic-masked"], [a0, a1], color=["#36c", "#c63"])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Random val accuracy")
    ax.set_title(f"Topic-mask ablation (drop = {a0 - a1:+.3f})")
    for i, v in enumerate([a0, a1]):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center")
    _save(fig, "fig_topic_mask_drop.png")


def fig_neutral_entropy() -> None:
    """Entropy histograms (val vs neutral) for DistilBERT and LLM."""
    bert_dir = lio.RESULTS / "12_probe_neutral"
    llm_dir = lio.RESULTS / "13_probe_llm"
    have_bert = (bert_dir / "val.npz").exists() and (bert_dir / "neutral.npz").exists()
    have_llm = (llm_dir / "val.npz").exists() and (llm_dir / "neutral.npz").exists()
    if not (have_bert or have_llm):
        return

    fig, axes = plt.subplots(1, 2 if (have_bert and have_llm) else 1, figsize=(10, 4), squeeze=False)
    panels = []
    if have_bert:
        panels.append(("DistilBERT (all-data)", np.load(bert_dir / "val.npz")["entropy"], np.load(bert_dir / "neutral.npz")["entropy"]))
    if have_llm:
        panels.append(("LLM (gpt-4o-mini, 5-shot)", np.load(llm_dir / "val.npz")["entropy"], np.load(llm_dir / "neutral.npz")["entropy"]))

    for i, (title, val_h, neu_h) in enumerate(panels):
        ax = axes[0][i]
        bins = np.linspace(0, np.log(2), 30)
        ax.hist(val_h, bins=bins, alpha=0.6, label=f"val (μ={val_h.mean():.2f})", color="#36c")
        ax.hist(neu_h, bins=bins, alpha=0.6, label=f"neutral (μ={neu_h.mean():.2f})", color="#c63")
        ax.set_xlabel("Prediction entropy (nats)")
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.legend()
    _save(fig, "fig_neutral_entropy.png")


def fig_per_topic_confusion() -> None:
    data = _load_result("14_topic_stratify")
    if not data or "by_topic" not in data:
        return
    rows = [(t, v["accuracy"], v["n"]) for t, v in data["by_topic"].items() if v["n"] >= 10]
    if not rows:
        return
    rows.sort(key=lambda r: -r[2])
    topics = [r[0] for r in rows]
    accs = [r[1] for r in rows]
    counts = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(topics, accs, color="#36c")
    overall = data.get("overall_val_accuracy")
    if overall is not None:
        ax.axvline(overall, color="black", linestyle="--", linewidth=1, label=f"overall={overall:.3f}")
        ax.legend()
    for b, a, n in zip(bars, accs, counts):
        ax.text(a + 0.005, b.get_y() + b.get_height() / 2, f"{a:.2f} (n={n})", va="center", fontsize=9)
    ax.set_xlabel("Per-topic accuracy")
    ax.set_xlim(0.5, 1.0)
    ax.set_title("Per-topic accuracy on random val (DistilBERT all-data)")
    _save(fig, "fig_per_topic_confusion.png")


def fig_recent_only_comparison() -> None:
    data = _load_result("14b_compare_recent_only")
    if not data:
        return
    a_all = data["all_data"]["accuracy"]
    a_rec = data["recent_only"]["accuracy"]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["All-data", "Recent-only"], [a_all, a_rec], color=["#36c", "#5c8"])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Accuracy on recent_only_val (≥ 2025-01-20)")
    ax.set_title(f"Zeitgeist vs corpus size  (Δ = {a_rec - a_all:+.3f})")
    for b, a in zip(bars, [a_all, a_rec]):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center")
    _save(fig, "fig_recent_only_comparison.png")


def fig_paraphrase_drop() -> None:
    data = _load_result("27_adversarial_paraphrase")
    if not data or "by_model" not in data:
        return
    items = list(data["by_model"].items())
    if not items:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(items))
    w = 0.35
    orig = [m[1]["original"]["accuracy"] for m in items]
    para = [m[1]["paraphrased"]["accuracy"] for m in items]
    ax.bar(x - w / 2, orig, w, label="Original headlines", color="#36c")
    ax.bar(x + w / 2, para, w, label="Paraphrased", color="#c63")
    for i, (xi, o, p) in enumerate(zip(x, orig, para)):
        ax.text(xi - w / 2, o + 0.005, f"{o:.2f}", ha="center", fontsize=9)
        ax.text(xi + w / 2, p + 0.005, f"{p:.2f}", ha="center", fontsize=9)
        ax.text(xi, max(o, p) + 0.04, f"Δ {p - o:+.2f}", ha="center", fontsize=9, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0].replace("_", " ") for m in items], fontsize=9)
    ax.set_ylim(0.5, 0.95)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Adversarial paraphrase robustness (n={data['n_sample']})")
    ax.legend()
    _save(fig, "fig_paraphrase_drop.png")


def fig_trivial_floor() -> None:
    data = _load_result("23_trivial_features")
    if not data:
        return
    rows = []
    for name, payload in data["by_feature_set"].items():
        rows.append((name, payload["best"]["accuracy"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = [r[0].replace("_", " ") for r in rows]
    accs = [r[1] for r in rows]
    bars = ax.barh(names, accs, color="#888")
    # Reference lines: chance, staff baseline, full model
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6, label="chance (0.50)")
    ax.axvline(0.616, color="#c63", linestyle="--", linewidth=0.8, label="staff TF-IDF (0.616)")
    ax.axvline(0.811, color="#5c8", linestyle="--", linewidth=0.8, label="tuned TF-IDF (0.811)")
    for b, a in zip(bars, accs):
        ax.text(a + 0.005, b.get_y() + b.get_height() / 2, f"{a:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.45, 0.85)
    ax.set_xlabel("Random val accuracy")
    ax.set_title("Trivial-feature floor")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig_trivial_floor.png")


def fig_cis_summary() -> None:
    data = _load_result("26_apply_bootstrap")
    if not data:
        return
    rows = sorted(data.items(), key=lambda kv: kv[1].get("mean", 0))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    names = [r[0].replace("_", " ")[:50] for r in rows]
    means = [r[1]["mean"] for r in rows]
    los = [r[1]["mean"] - r[1]["lo"] for r in rows]
    his = [r[1]["hi"] - r[1]["mean"] for r in rows]
    ax.errorbar(means, np.arange(len(rows)), xerr=[los, his], fmt="o", capsize=4)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("Accuracy (95% CI)")
    ax.set_title("Bootstrap CIs across models")
    _save(fig, "fig_cis_summary.png")


def fig_ensemble() -> None:
    data = _load_result("25_ensemble")
    if not data or "by_model" not in data:
        return
    rows = []
    for name, rep in data["by_model"].items():
        rows.append((name, rep["accuracy"], rep.get("accuracy_ci_95", {})))
    for vote, rep in data.get("ensemble", {}).items():
        rows.append((vote, rep["accuracy"], rep.get("accuracy_ci_95", {})))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [r[0].replace("_", " ") for r in rows]
    accs = [r[1] for r in rows]
    los = [r[1] - r[2].get("lo", r[1]) for r in rows]
    his = [r[2].get("hi", r[1]) - r[1] for r in rows]
    bars = ax.bar(names, accs, color=["#888"] * (len(rows) - 2) + ["#36c", "#c63"], yerr=[los, his], capsize=4)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.7, 0.9)
    ax.set_ylabel("Random val accuracy (95% CI)")
    ax.set_title("Ensemble vs single models")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    _save(fig, "fig_ensemble.png")


def fig_inverse_mask() -> None:
    topic = _load_result("08_eval_distilbert_masked")
    inverse = _load_result("22_inverse_mask")
    raw = _load_result("08_eval_distilbert")
    if not (topic and inverse and raw):
        return
    a0 = raw["evals"].get("random_val", {}).get("accuracy")
    a_topic = topic["evals"].get("random_val_masked", {}).get("accuracy")
    a_inv = inverse.get("training", {}).get("metrics", {}).get("eval_accuracy")
    if not all([a0, a_topic, a_inv]):
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["A₀\n(raw)", "A_topic-masked\n(content removed)", "A_inverse-masked\n(only PROPN/NER)"],
        [a0, a_topic, a_inv],
        color=["#36c", "#c63", "#5c8"],
    )
    for b, a in zip(bars, [a0, a_topic, a_inv]):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Random val accuracy")
    ax.set_title("Symmetric mask probes (DistilBERT)")
    _save(fig, "fig_inverse_mask.png")


def main() -> None:
    lio.FIGURES.mkdir(parents=True, exist_ok=True)
    print("Building figures …")
    for fn in [
        fig_model_progression,
        fig_split_gap,
        fig_topic_mask_drop,
        fig_neutral_entropy,
        fig_per_topic_confusion,
        fig_recent_only_comparison,
        fig_paraphrase_drop,
        fig_trivial_floor,
        fig_cis_summary,
        fig_ensemble,
        fig_inverse_mask,
    ]:
        try:
            fn()
        except Exception as e:
            print(f"  ! {fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()
