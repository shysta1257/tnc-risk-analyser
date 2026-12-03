"""Per-label precision / recall / F1 chart from a saved results JSON.

Reads the file written by save_results (e.g. results/baseline.json), so no
model is retrained. Works for any model scored by src.evaluate.

Usage:
    python -m src.plot_results                      # baseline
    python -m src.plot_results results/x.json out.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DEFAULT_IN = "results/baseline.json"
DEFAULT_OUT = "results/figures/baseline_per_label.png"
COLORS = {"Precision": "#9bb7d9", "Recall": "#5d8cc4", "F1": "#1f4e8c"}


def per_label_frame(results: dict) -> pd.DataFrame:
    """Long table (label, metric, score), labels sorted by F1, best first."""
    rows = results["unfair_labels"]["per_label"]
    order = sorted(rows, key=lambda n: rows[n]["f1"], reverse=True)
    return pd.DataFrame([
        {"label": f"{n} (n={rows[n]['support']})", "metric": m.capitalize() if m != "f1" else "F1",
         "score": rows[n][m]}
        for n in order for m in ("precision", "recall", "f1")
    ])


def plot_per_label(results: dict, path: str | Path, title: str) -> None:
    df = per_label_frame(results)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=df, x="score", y="label", hue="metric", palette=COLORS, ax=ax)
    macro = results["unfair_labels"]["macro"]["f1"]
    ax.axvline(macro, color="#c0392b", linestyle="--", linewidth=1, label=f"Macro-F1 ({macro:.2f})")
    ax.set(xlim=(0, 1), xlabel="Score", ylabel="", title=title)
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    sns.despine()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    with open(src) as f:
        res = json.load(f)
    name = res.get("model", "model").replace("_", " + ").replace("tfidf", "TF-IDF").replace("logreg", "LogReg")
    plot_per_label(res, out, f"{name}: per-label scores on the {res.get('split', '')} split")
    print(f"Saved {out}")
