# Data card: UNFAIR-ToS

## Source
- **Dataset:** UNFAIR-ToS, as distributed in the LexGLUE benchmark (`coastalcph/lex_glue`, config `unfair_tos` on Hugging Face).
- **Origin:** the CLAUDETTE project (Lippi et al., 2019, *"CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service"*, Artificial Intelligence and Law). Annotations were made by legal experts against EU consumer law.
- **Benchmark:** Chalkidis et al., 2022, *"LexGLUE: A Benchmark Dataset for Legal Language Understanding in English"*, ACL.
- **Loaded by:** `src/data.py` (downloaded on first run into `data/`, not committed).

## Contents
- 9,414 English sentences from the Terms of Service of 50 online platforms (e.g. YouTube, Yahoo, Spotify, Tinder, Zynga).
- Splits: train 5,532 / validation 2,275 / test 1,607 (official LexGLUE splits; we never tune on test).
- **Task:** multi-label classification. Each sentence has zero or more of 8 labels. Zero labels = fair.
- Text is lowercased and pre-tokenised (spaces around punctuation, e.g. `does n't`).

## Labels and their EU-law basis

The references are to the **Unfair Contract Terms Directive 93/13/EEC** (Annex = indicative list of terms that may be unfair) and related EU instruments. A label means *potentially* unfair: whether a term is actually unfair is decided case by case.

| # | Label | Plain English | EU-law hook |
|---|---|---|---|
| 0 | Limitation of liability | "We are not responsible if things go wrong", or liability is capped (often at what you paid). | Dir. 93/13, Annex 1(a)–(b): excluding or limiting the trader's liability or the consumer's rights on non-performance. |
| 1 | Unilateral termination | They can close or suspend your account whenever they want, without notice or reason. | Dir. 93/13, Annex 1(f)–(g): trader may terminate at its discretion / without reasonable notice. |
| 2 | Unilateral change | They can change the terms or the service whenever they want. | Dir. 93/13, Annex 1(j)–(k): altering terms or the service unilaterally without a valid reason stated in the contract. |
| 3 | Content removal | They can delete your content (or username) at their discretion. | Digital Services Act (Reg. 2022/2065), Art. 14 and 17: restrictions must be stated clearly and users must get a statement of reasons. |
| 4 | Contract by using | Simply visiting or using the service counts as accepting the terms. | Dir. 93/13, Annex 1(i): binding the consumer to terms they had no real opportunity to read before the contract. |
| 5 | Choice of law | The contract is governed by a foreign law (often California's). | Rome I Regulation (593/2008), Art. 6: a consumer cannot lose the protection of the mandatory law of their country of residence. |
| 6 | Jurisdiction | Disputes must go to a specific (usually foreign) court. | Brussels I bis Regulation (1215/2012), Art. 18–19: consumers can sue in their own country; prior jurisdiction clauses are restricted. Also Dir. 93/13, Annex 1(q). |
| 7 | Arbitration | You give up going to court; disputes go to private arbitration, often with a class-action waiver. | Dir. 93/13, Annex 1(q): excluding or hindering the consumer's right to take legal action, in particular by requiring arbitration. |

Example sentences per label: [results/eda/label_examples.md](results/eda/label_examples.md).

## Key statistics (from `python -m src.eda`)

| Property | Value | Consequence for modelling |
|---|---|---|
| Unfair sentences | 1,032 of 9,414 (11.0%) | Accuracy is misleading; report per-label and macro F1. |
| Most / least frequent label | Limitation of liability 296 / Arbitration 44 (7 in test) | Rare-label scores are noisy; use class weights, per-label thresholds and several seeds. |
| Multi-label sentences | 1,137 label occurrences on 1,032 unfair sentences | Use a sigmoid per label (multi-label), not softmax. |
| Median length (LegalBERT tokens) | fair 31, unfair 38 | Unfair clauses are longer; length alone is a weak signal. |
| Unfair sentences that fit in 256 tokens | 99.5% | Use `max_length = 256`. |

Figures: [label distribution](results/figures/label_distribution.png), [sentence lengths](results/figures/sentence_lengths.png).

## Limitations
- **Sentence-level labels lose context.** Some sentences are fragments of a longer list (e.g. a "Limitation of liability" item that only makes sense with the clause before it).
- **Old, mostly US-drafted documents.** The ToS predate the GDPR (2018) and the DSA, so current policies may phrase things differently. Planned check: test on recent policies (Phase 5).
- **English only.** Generalisation to other EU languages is untested.
- **Binary per label.** The original CLAUDETTE annotation distinguishes "potentially" from "clearly" unfair; LexGLUE drops this, so the risk score cannot use it directly.
- **Not legal advice.** Labels mark clauses worth a closer look, not legal conclusions.
