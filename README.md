# T&C Risk Analyser

Most of us click "I agree" on terms of service, privacy policies and cookie banners without reading them, and some of those clauses can hurt you later (forced arbitration, the company changing terms whenever it wants, deleting your account without notice). The idea: paste in a policy, and the tool flags the risky clauses, explains them in plain English and gives an overall risk score.

## Plan
1. **Data exploration:** load the UNFAIR-ToS dataset (LexGLUE) and study its 8 unfair clause types ✅ loader, analysis and [data card](DATA.md) done
2. **Baseline:** TF-IDF + logistic regression, scored by one shared evaluation module ✅ done: test macro-F1 0.69 on the 8 unfair labels (0.72 LexGLUE-style with Fair), [per-label chart](results/figures/baseline_per_label.png)
3. **Fine-tuned transformers:** DistilBERT vs LegalBERT, to see if legal pretraining helps
4. **LLM comparison:** zero-shot / few-shot LLM on the same test set (precision / recall per clause type)
5. **Analysis:** error analysis, which words triggered each flag, and the risk score
6. **App:** paste or upload a policy, then get highlighted clauses, a risk score and advice
7. **Write-up:** short paper-style report

## Status
Phases 1 and 2 are done. The TF-IDF + logistic regression baseline reaches 0.69 macro-F1 on the test split. Recall is high (0.74–1.00) but precision is low, worst on Content removal (0.31), so the baseline over-flags. Next up: fine-tuning DistilBERT and LegalBERT (phase 3).

![Baseline per-label scores](results/figures/baseline_per_label.png)

*Not legal advice.*
