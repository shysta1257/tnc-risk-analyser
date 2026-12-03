# T&C Risk Analyser

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, deleting your account without notice). The idea: paste in a policy, and the tool flags the risky clauses, explains them in plain English and gives an overall risk score.

## Plan
1. **Data exploration:** load the UNFAIR-ToS dataset (LexGLUE) and study its 8 unfair clause types ✅ loader, analysis and [data card](DATA.md) done
2. **Baseline:** TF-IDF + logistic regression, scored by one shared evaluation module ✅ baseline scored on validation and test, per-label chart done
3. **Fine-tuned transformers:** DistilBERT vs LegalBERT, to see if legal pretraining helps
4. **LLM comparison:** zero-shot / few-shot LLM on the same test set (precision / recall per clause type)
5. **Analysis:** error analysis, which words triggered each flag, and the risk score
6. **App:** paste or upload a policy, then get highlighted clauses, a risk score and advice
7. **Write-up:** short paper-style report

## Status
The dataset is explored and the TF-IDF + logistic regression baseline is trained, scored on the test split and charted per label, so phase 2 is complete. Next up: a YAML-driven fine-tuning script for the transformers.

*Not legal advice.*
