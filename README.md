# T&C Risk Analyzer

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, broad data sharing, and so on).

This project is my attempt at a tool that reads the fine print for you:
- flags risky or unfair clauses and explains them in plain English
- gives an overall risk score, showing *which* clauses caused it
- suggests what you could push back on, and whether it's worth accepting

## Plan
1. **Baseline model:** fine-tune a small transformer (DistilBERT / LegalBERT) on the UNFAIR-ToS dataset (LexGLUE) to classify unfair clause types
2. **LLM comparison:** compare it with a zero-shot / few-shot LLM on the same test set (precision / recall per clause type)
3. **App:** paste or upload a policy, then get highlighted clauses, a risk score and advice

## Status
🚧 Just started, work in progress.

*Not legal advice.*

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
