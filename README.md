# T&C Risk Analyser

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, deleting your account without notice). The idea: paste in a policy, and the tool flags the risky clauses, explains them in plain English and gives an overall risk score.

## Plan
1. **Data exploration:** load the UNFAIR-ToS dataset (LexGLUE) and study its 8 unfair clause types ✅ loader, analysis and [data card](DATA.md) done
2. **Baseline:** TF-IDF + logistic regression, scored by one shared evaluation module ✅ baseline scored on validation and test, per-label chart done
3. **Fine-tuned transformers:** DistilBERT vs LegalBERT, to see if legal pretraining helps ✅ both models trained on three seeds and compared
4. **LLM comparison:** zero-shot / few-shot LLM on the same test set (precision / recall per clause type) ✅ zero/few-shot Claude script built, run pending
5. **Analysis:** error analysis, which words triggered each flag, and the risk score ✅ error analysis, trigger words (Captum), risk score and plain-English explanations done
6. **App:** paste or upload a policy, then get highlighted clauses, a risk score and advice ✅ Flask app with saved history
7. **Write-up:** short paper-style report ✅ draft written, LLM results to add

## Status
Everything except the Claude run is built: fine-tuned LegalBERT and DistilBERT, error analysis, word-level explanations, a 0-100 risk score, a Flask web app that highlights risky clauses and keeps a history, tests, and a LaTeX report draft. Next up: running the Claude zero/few-shot comparison on the test set and adding it to the report.

*Not legal advice.*
