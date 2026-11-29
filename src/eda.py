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


TOKENIZER = "nlpaueb/legal-bert-base-uncased"
MAX_LENGTH_CANDIDATES = (64, 128, 256, 512)


def sentence_lengths(ds) -> pd.DataFrame:
    """One row per sentence: split, fair/unfair, length in words and in LegalBERT tokens.

    Token length is what matters for transformers: inputs longer than the
    model's max_length get truncated, so we pick max_length from this data.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER, cache_dir="data/hf_cache")
    rows = []
    for split, data in ds.items():
        texts = list(data["text"])  # datasets returns a lazy Column; tokenizer needs a list
        enc = tok(texts, add_special_tokens=True)["input_ids"]
        for text, labels, ids in zip(data["text"], data["labels"], enc):
            rows.append({
                "split": split,
                "unfair": bool(labels),
                "words": len(text.split()),
                "tokens": len(ids),
            })
    return pd.DataFrame(rows)


def coverage_table(lengths: pd.DataFrame) -> pd.DataFrame:
    """Share of sentences that fit (are not truncated) at each candidate max_length."""
    return pd.DataFrame({
        "max_length": MAX_LENGTH_CANDIDATES,
        "pct_all_fit": [100 * (lengths["tokens"] <= m).mean() for m in MAX_LENGTH_CANDIDATES],
        "pct_unfair_fit": [100 * (lengths.loc[lengths["unfair"], "tokens"] <= m).mean()
                           for m in MAX_LENGTH_CANDIDATES],
    }).round(2)


def plot_lengths(lengths: pd.DataFrame, path: Path) -> None:
    """Histogram of token lengths for fair vs unfair sentences (density, so the
    much smaller unfair group stays visible)."""
    df = lengths.assign(group=lengths["unfair"].map({True: "Unfair", False: "Fair"}))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=df, x="tokens", hue="group", stat="density", common_norm=False,
                 bins=60, binrange=(0, 300), element="step", ax=ax,
                 palette={"Fair": "#9aa5b1", "Unfair": "#c0392b"})
    for m in (128, 256):
        ax.axvline(m, ls="--", lw=1, color="black")
        ax.text(m + 3, ax.get_ylim()[1] * 0.9, f"max_length={m}", fontsize=9)
    ax.set_xlabel("Sentence length (LegalBERT tokens, clipped at 300)")
    ax.set_title("UNFAIR-ToS: sentence length, fair vs unfair")
    sns.despine()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


SEED = 42
EXAMPLES_PER_LABEL = 3


def label_examples(ds, k: int = EXAMPLES_PER_LABEL, seed: int = SEED) -> dict[str, list[str]]:
    """Pick k example sentences per label from the training split.

    Prefers sentences with only that one label (clearest illustration) and
    under 60 words (readable), sampled with a fixed seed so the output is
    reproducible.
    """
    import random

    rng = random.Random(seed)
    names = label_names(ds)
    train = ds["train"]
    texts, all_labels = list(train["text"]), list(train["labels"])
    examples = {}
    for i, name in enumerate(names):
        pool = [t.strip() for t, ls in zip(texts, all_labels)
                if ls == [i] and len(t.split()) < 60]
        examples[name] = rng.sample(pool, min(k, len(pool)))
    return examples


def write_examples_markdown(examples: dict[str, list[str]], path: Path) -> None:
    lines = ["# UNFAIR-ToS: example clauses per label",
             "",
             f"{EXAMPLES_PER_LABEL} single-label training sentences per label, "
             f"sampled with seed {SEED} by `python -m src.eda`.",
             ""]
    for name, sents in examples.items():
        lines.append(f"## {name}")
        lines.append("")
        lines += [f"- {s}" for s in sents]
        lines.append("")
    path.write_text("\n".join(lines))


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

    # --- Sentence lengths -------------------------------------------------
    lengths = sentence_lengths(ds)
    stats = lengths.groupby("unfair")[["words", "tokens"]].describe(
        percentiles=[0.5, 0.95, 0.99]).T.round(1)
    stats.columns = ["fair", "unfair"]
    coverage = coverage_table(lengths)

    print("\nSentence length (words / LegalBERT tokens):\n")
    print(stats.to_string())
    print("\nShare of sentences that fit without truncation:\n")
    print(coverage.to_string(index=False))

    stats.to_csv(STATS_DIR / "length_stats.csv")
    coverage.to_csv(STATS_DIR / "max_length_coverage.csv", index=False)
    plot_lengths(lengths, FIG_DIR / "sentence_lengths.png")
    print(f"\nSaved {FIG_DIR / 'sentence_lengths.png'}")

    # --- Example clauses per label -----------------------------------------
    examples = label_examples(ds)
    write_examples_markdown(examples, STATS_DIR / "label_examples.md")
    print(f"Saved {STATS_DIR / 'label_examples.md'}")
