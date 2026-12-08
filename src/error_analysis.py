"""Error analysis of LegalBERT (seed 42) on the test split.

Counts, per clause type, false positives (flagged but not unfair, or a different
type) and false negatives (missed), how many false positives were fair
sentences vs. a mix-up with another unfair type, and which types get confused
with each other. Writes the numbers plus example sentences to
results/error_analysis.json and a mix-up heatmap to results/figures/.

Usage:
    python -m src.error_analysis
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.analyze import Analyser
from src.data import label_names, load_unfair_tos
from src.evaluate import to_multi_hot

OUT = Path("results/error_analysis.json")
FIG = Path("results/figures/legalbert_confusions.png")
N_EXAMPLES = 5


def analyse_errors(texts, y, pred, probs, names) -> dict:
    fair_true = y.sum(1) == 0
    report = {}
    for j, n in enumerate(names):
        fp = np.where((pred[:, j] == 1) & (y[:, j] == 0))[0]
        fn = np.where((pred[:, j] == 0) & (y[:, j] == 1))[0]
        fp = fp[np.argsort(-probs[fp, j])]       # most confident mistakes first
        fn = fn[np.argsort(probs[fn, j])]
        report[n] = {
            "support": int(y[:, j].sum()),
            "false_positives": len(fp),
            "fp_on_fair_sentences": int(fair_true[fp].sum()),
            "false_negatives": len(fn),
            "fp_examples": [{"text": texts[i], "confidence": round(float(probs[i, j]), 3),
                             "gold": [names[k] for k in np.where(y[i])[0]]} for i in fp[:N_EXAMPLES]],
            "fn_examples": [{"text": texts[i], "confidence": round(float(probs[i, j]), 3),
                             "predicted": [names[k] for k in np.where(pred[i])[0]]} for i in fn[:N_EXAMPLES]],
        }
    # mixups[a, b]: sentences whose gold has a (and not b) but the model predicted b (and not a)
    mix = np.zeros((len(names), len(names)), dtype=int)
    for a in range(len(names)):
        for b in range(len(names)):
            if a != b:
                mix[a, b] = int(((y[:, a] == 1) & (y[:, b] == 0) & (pred[:, b] == 1) & (pred[:, a] == 0)).sum())
    return {"per_label": report, "mixups": mix.tolist(),
            "fair_flagged": int(((pred.sum(1) > 0) & fair_true).sum()),
            "unfair_missed_entirely": int(((pred.sum(1) == 0) & ~fair_true).sum()),
            "n_fair": int(fair_true.sum()), "n_unfair": int((~fair_true).sum())}


def plot_mixups(mix, names, path):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(np.array(mix), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set(xlabel="Predicted instead", ylabel="Gold type",
           title="LegalBERT: which clause types get mixed up (test split)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ds = load_unfair_tos()
    names = label_names(ds)
    texts = list(ds["test"]["text"])
    y = to_multi_hot(ds["test"]["labels"], len(names))
    an = Analyser()
    assert an.names == names
    probs = an.probs(texts).numpy()
    pred = (probs >= an.thresholds.numpy()).astype(int)
    res = analyse_errors(texts, y, pred, probs, names)
    OUT.write_text(json.dumps(res, indent=2))
    plot_mixups(res["mixups"], names, FIG)
    print(f"Fair sentences flagged: {res['fair_flagged']}/{res['n_fair']}, "
          f"unfair sentences missed entirely: {res['unfair_missed_entirely']}/{res['n_unfair']}")
    for n, r in res["per_label"].items():
        print(f"{n:25s} support {r['support']:3d}  FP {r['false_positives']:3d} "
              f"(on fair {r['fp_on_fair_sentences']:3d})  FN {r['false_negatives']:3d}")
    print(f"Saved {OUT} and {FIG}")
