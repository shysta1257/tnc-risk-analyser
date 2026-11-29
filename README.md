# T&C Risk Analyser

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, broad data sharing, and so on).

This project is my attempt at a tool that reads the fine print for you:
- flags risky or unfair clauses and explains them in plain English
- gives an overall risk score, showing *which* clauses caused it
- suggests what you could push back on, and whether it's worth accepting

## Status
- ✅ Phase 1, data exploration: dataset loader, label and length analysis, [data card](DATA.md)
- ⏳ Phase 2, baseline model: evaluation module ✅, TF-IDF + logistic regression next
- ⏳ Phase 3, transformer models (DistilBERT, LegalBERT)
- ⏳ Phase 4, LLM comparison
- ⏳ Phase 5, analysis and explainability
- ⏳ Phase 6, app
- ⏳ Phase 7, write-up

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
