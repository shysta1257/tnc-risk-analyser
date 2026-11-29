# T&C Risk Analyser

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, deleting your account without notice, and so on).

This project builds a tool that reads the fine print for you:
- flags potentially unfair clauses and explains them in plain English
- gives an overall risk score, showing *which* clauses caused it
- suggests what you could push back on

It is also a research comparison: **does a fine-tuned legal model still beat a general-purpose LLM at spotting unfair clauses?** The clause types follow EU consumer law (Unfair Contract Terms Directive 93/13/EEC). See the [data card](DATA.md).

## Progress

| Phase | What | Status |
|---|---|---|
| 1 | Data exploration: loader, label and length analysis, [data card](DATA.md) | ✅ Done |
| 2 | Baseline: shared evaluation module, TF-IDF + Logistic Regression | 🔨 Evaluation module done, model next |
| 3 | Fine-tuned transformers: DistilBERT vs LegalBERT, 3 seeds | Planned |
| 4 | LLM comparison: zero-shot and few-shot on the same test set | Planned |
| 5 | Error analysis, explainability (SHAP), risk score design | Planned |
| 6 | App: Flask API + web page, local first, then deployed | Planned |
| 7 | Write-up: short paper-style report | Planned |

## What's built so far
- **`src/data.py`** loads UNFAIR-ToS (LexGLUE): 9,414 sentences from the terms of 50 online platforms, 8 types of unfair clause.
- **`src/eda.py`** produces label counts, sentence-length statistics, example clauses per label and figures (saved in `results/`).
- **`src/evaluate.py`** is one shared scorer for every model: per-label precision / recall / F1, macro and micro averages, and a LexGLUE-style view, so all comparisons are like for like.
- **[DATA.md](DATA.md)** explains each clause type in plain English, maps it to EU law, and lists the dataset's limitations.

## Findings so far
- Only **11%** of sentences are unfair, so accuracy is meaningless. Models are judged on per-label and macro F1.
- Labels are very imbalanced (Limitation of liability 296 examples, Arbitration 44) and some sentences have several labels, so this is multi-label classification.
- **99.5%** of unfair clauses fit in 256 tokens, so the transformers will use `max_length = 256`.

![Label distribution](results/figures/label_distribution.png)

## Project structure
```
src/        data loading, analysis, evaluation (models come next)
results/    figures and statistics produced by the scripts
DATA.md     data card
configs/    experiment configs (Phase 3)
notebooks/  error analysis (Phase 5)
app/        Flask API and web page (Phase 6)
tests/      pytest tests
report/     write-up (Phase 7)
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce
```bash
python -m src.data       # download the dataset and print examples
python -m src.eda        # statistics and figures into results/
python -m src.evaluate   # self-check of the evaluation module
```

*Not legal advice.*
