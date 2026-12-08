"""Which words made the model flag a sentence? (Captum integrated gradients)

For a sentence and one clause type, integrated gradients measure how much each
token pushed that type's logit up compared with an all-padding input. Word
pieces are merged back into whole words and the top words are returned.

Usage:
    python -m src.explain "We may terminate your account at any time."
"""

import sys

import torch
from captum.attr import LayerIntegratedGradients

from src.analyze import Analyser


def word_attributions(an: Analyser, sentence: str, label: str, steps: int = 32) -> list[tuple[str, float]]:
    """(word, score) pairs in sentence order; scores sum-normalised to 1 in absolute value."""
    j = an.names.index(label)
    enc = an.tok(sentence, truncation=True, max_length=256, return_tensors="pt").to(an.device)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    baseline = torch.full_like(ids, an.tok.pad_token_id)
    baseline[0, 0], baseline[0, -1] = ids[0, 0], ids[0, -1]   # keep [CLS] and [SEP]

    def forward(input_ids, attention_mask):
        return an.model(input_ids=input_ids, attention_mask=attention_mask).logits[:, j]

    lig = LayerIntegratedGradients(forward, an.model.base_model.embeddings)
    attr = lig.attribute(ids, baselines=baseline, additional_forward_args=(mask,), n_steps=steps)
    scores = attr.sum(-1).squeeze(0).detach().float().cpu()

    words, current, total = [], None, 0.0
    for tok, s in zip(an.tok.convert_ids_to_tokens(ids[0]), scores.tolist()):
        if tok in an.tok.all_special_tokens:
            continue
        if tok.startswith("##") and current is not None:
            current = (current[0] + tok[2:], current[1] + s)
            words[-1] = current
        else:
            current = (tok, s)
            words.append(current)
    norm = sum(abs(s) for _, s in words) or 1.0
    return [(w, s / norm) for w, s in words]


def top_words(pairs, k: int = 5) -> list[str]:
    return [w for w, s in sorted(pairs, key=lambda p: -p[1]) if s > 0 and w.isalpha()][:k]


if __name__ == "__main__":
    sentence = " ".join(sys.argv[1:]) or "We may terminate your account at any time without notice."
    an = Analyser()
    probs = an.probs([sentence])[0]
    for j, name in enumerate(an.names):
        if probs[j] >= an.thresholds[j]:
            pairs = word_attributions(an, sentence, name)
            print(f"{name} ({probs[j]:.0%}): {', '.join(top_words(pairs))}")
