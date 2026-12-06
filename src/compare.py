"""Compare models on the test split: mean ± std over seeds.

Reads results/baseline.json and every results/<model>_seed<N>.json, and writes
results/comparison.csv.

Usage:
    python -m src.compare
"""

import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path("results")


def load_runs() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        m = re.fullmatch(r"(.+)_seed(\d+)", path.stem)
        if not (m or path.stem == "baseline" or path.stem.startswith("llm_")):
            continue
        res = json.loads(path.read_text())
        row = {"model": m.group(1) if m else res.get("model", "tfidf_logreg"), "seed": int(m.group(2)) if m else None}
        macro = res["unfair_labels"]["macro"]
        row.update(macro_p=macro["precision"], macro_r=macro["recall"], macro_f1=macro["f1"])
        row.update({k: v["f1"] for k, v in res["unfair_labels"]["per_label"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in runs.columns if c not in ("model", "seed")]
    g = runs.groupby("model", sort=False)[metrics]
    mean, std = g.mean(), g.std().fillna(0)
    table = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
    table.insert(0, "seeds", g.size())
    return table.loc[mean["macro_f1"].sort_values(ascending=False).index]


if __name__ == "__main__":
    runs = load_runs()
    table = summarise(runs)
    table.to_csv(RESULTS / "comparison.csv")
    print(table.T.to_string())
