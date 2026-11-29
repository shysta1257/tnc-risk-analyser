"""Exploratory data analysis of UNFAIR-ToS.

Writes figures to results/figures/ and statistics to results/eda/.

Usage:
    python -m src.eda
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import label_names, load_unfair_tos

FIG_DIR = Path("results/figures")
STATS_DIR = Path("results/eda")
FAIR = "Fair (no label)"


def label_counts(ds) -> pd.DataFrame:
    """Count sentences per label in each split.

    A sentence can have several labels, so label counts can add up to more
    than the number of sentences. Sentences with no label are counted as fair.
    """
    names = label_names(ds)
    rows = {}
    for split, data in ds.items():
        counts = {name: 0 for name in names}
        counts[FAIR] = 0
        for labels in data["labels"]:
            if not labels:
                counts[FAIR] += 1
            for i in labels:
                counts[names[i]] += 1
        rows[split] = counts
    df = pd.DataFrame(rows)[["train", "validation", "test"]]
    df["total"] = df.sum(axis=1)
    return df.sort_values("total", ascending=False)


def plot_label_counts(counts: pd.DataFrame, n_unfair: int, path: Path) -> None:
    """Bar chart of unfair-label counts, with fair sentences reported in the title."""
    unfair = counts.drop(index=FAIR)["total"]
    total_sentences = counts.loc[FAIR, "total"] + n_unfair
    fair_pct = 100 * counts.loc[FAIR, "total"] / total_sentences

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=unfair.values, y=unfair.index, ax=ax, color="#3b6ea8")
    for i, v in enumerate(unfair.values):
        ax.text(v + 5, i, str(v), va="center", fontsize=9)
    ax.set_xlabel("Number of sentences (all splits)")
    ax.set_ylabel("")
    ax.set_title(
        f"UNFAIR-ToS: unfair clause types\n"
        f"({fair_pct:.1f}% of {total_sentences:,} sentences are fair and not shown)"
    )
    sns.despine()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def count_unfair_sentences(ds) -> int:
    """Number of sentences with at least one unfair label."""
    return sum(1 for data in ds.values() for labels in data["labels"] if labels)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_unfair_tos()
    counts = label_counts(ds)
    n_unfair = count_unfair_sentences(ds)

    print("Sentences per label:\n")
    print(counts.to_string())
    total = counts.loc[FAIR, "total"] + n_unfair
    print(f"\nUnfair sentences: {n_unfair} of {total} "
          f"({100 * n_unfair / total:.1f}%)")

    counts.to_csv(STATS_DIR / "label_counts.csv")
    with open(STATS_DIR / "summary.json", "w") as f:
        json.dump({"total_sentences": int(total),
                   "unfair_sentences": int(n_unfair)}, f, indent=2)
    plot_label_counts(counts, n_unfair, FIG_DIR / "label_distribution.png")
    print(f"\nSaved {FIG_DIR / 'label_distribution.png'}")
