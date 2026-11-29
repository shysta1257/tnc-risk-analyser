"""Shared evaluation for every model (baseline, transformers, LLMs).

All models are scored by this one module so the comparison is fair.

Inputs are multi-hot matrices of shape (n_sentences, n_labels): row i,
column j is 1 if sentence i has label j. A row of zeros means "fair".

Two views are reported:
  * the 8 unfair labels only (main numbers: how well do we find unfair clauses?)
  * the 8 labels plus an extra "Fair" column, set when a row has no label.
    This follows the LexGLUE convention for UNFAIR-ToS, so our numbers can
    be compared with published results.

Usage (self-check on a toy example):
    python -m src.evaluate
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support

FAIR = "Fair (no label)"


def to_multi_hot(label_lists, n_labels: int) -> np.ndarray:
    """Turn [[0, 3], [], [7]] into a 0/1 matrix of shape (n_sentences, n_labels)."""
    y = np.zeros((len(label_lists), n_labels), dtype=int)
    for i, labels in enumerate(label_lists):
        y[i, list(labels)] = 1
    return y


def add_fair_column(y: np.ndarray) -> np.ndarray:
    """Append a column that is 1 when the row has no unfair label."""
    fair = (y.sum(axis=1) == 0).astype(int)
    return np.hstack([y, fair[:, None]])


def _scores(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0)
    per_label = {
        name: {"precision": float(p[j]), "recall": float(r[j]),
               "f1": float(f1[j]), "support": int(support[j])}
        for j, name in enumerate(names)
    }
    summary = {}
    for avg in ("macro", "micro"):
        ap, ar, af, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0)
        summary[avg] = {"precision": float(ap), "recall": float(ar), "f1": float(af)}
    return {"per_label": per_label, **summary}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]) -> dict:
    """Score multi-hot predictions. Returns a JSON-serialisable dict.

    Keys:
      unfair_labels: per-label and macro/micro scores on the 8 unfair labels
      with_fair:     the same with the extra "Fair" column (LexGLUE style)
      confusion:     per-label [[TN, FP], [FN, TP]] counts on the unfair labels
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if y_true.shape[1] != len(label_names):
        raise ValueError(f"{y_true.shape[1]} label columns but {len(label_names)} names")

    confusion = multilabel_confusion_matrix(y_true, y_pred)
    return {
        "n_sentences": int(y_true.shape[0]),
        "unfair_labels": _scores(y_true, y_pred, label_names),
        "with_fair": _scores(add_fair_column(y_true), add_fair_column(y_pred),
                             label_names + [FAIR]),
        "confusion": {name: confusion[j].tolist() for j, name in enumerate(label_names)},
    }


def format_report(results: dict) -> str:
    """Readable table of per-label scores plus the averages."""
    lines = [f"{'Label':<26}{'Prec':>7}{'Rec':>7}{'F1':>7}{'Support':>9}"]
    for name, s in results["unfair_labels"]["per_label"].items():
        lines.append(f"{name:<26}{s['precision']:>7.3f}{s['recall']:>7.3f}"
                     f"{s['f1']:>7.3f}{s['support']:>9}")
    lines.append("-" * 56)
    for view, title in (("unfair_labels", "Unfair labels only"), ("with_fair", "With Fair (LexGLUE)")):
        r = results[view]
        lines.append(f"{title:<26}macro-F1 {r['macro']['f1']:.3f}   micro-F1 {r['micro']['f1']:.3f}")
    return "\n".join(lines)


def save_results(results: dict, path: str | Path, **metadata) -> None:
    """Write results (plus metadata such as model name, seed, split) to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({**metadata, **results}, f, indent=2)


if __name__ == "__main__":
    # Toy check: 3 labels, 4 sentences. Numbers are easy to verify by hand.
    names = ["A", "B", "C"]
    y_true = to_multi_hot([[0], [1], [], [0, 2]], 3)
    y_pred = to_multi_hot([[0], [], [], [0]], 3)
    res = evaluate(y_true, y_pred, names)
    print(format_report(res))

    a = res["unfair_labels"]["per_label"]["A"]
    assert (a["precision"], a["recall"], a["f1"]) == (1.0, 1.0, 1.0)
    assert res["unfair_labels"]["per_label"]["B"]["recall"] == 0.0
    # micro over A,B,C: TP=2, FP=0, FN=2 -> P=1, R=0.5, F1=2/3
    assert abs(res["unfair_labels"]["micro"]["f1"] - 2 / 3) < 1e-9
    # Fair column: true [0,0,1,0], pred [0,1,1,0] -> P=0.5, R=1
    fair = res["with_fair"]["per_label"][FAIR]
    assert (fair["precision"], fair["recall"]) == (0.5, 1.0)
    print("\nSelf-check passed.")
