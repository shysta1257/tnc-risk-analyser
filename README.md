# T&C Risk Analyser

Most of us click "I agree" on terms of service and privacy policies without reading them. This tool reads the fine print for you: it flags potentially unfair clauses, explains them in plain English and gives an overall risk score.

## Done
- ✅ Phase 1: dataset loading and exploration ([data card](DATA.md))
- ✅ Phase 2: shared evaluation module

## Left
- Phase 2: baseline model (TF-IDF + Logistic Regression)
- Phase 3: fine-tuned transformers (DistilBERT, LegalBERT)
- Phase 4: LLM comparison
- Phase 5: error analysis, explainability, risk score
- Phase 6: app (Flask API + web page)
- Phase 7: write-up

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.data       # download the dataset
python -m src.eda        # statistics and figures into results/
python -m src.evaluate   # self-check of the evaluation module
```

*Not legal advice.*
