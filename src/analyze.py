"""Analyse a whole policy: flag risky clauses, explain them, give a risk score.

Splits the text into sentences, runs the fine-tuned LegalBERT checkpoint with the
per-label thresholds tuned on validation, and reports each flagged sentence with
a plain-English explanation and some advice.

Risk score (0-100): each clause type has a severity weight; a type counts once,
scaled by the model's highest confidence for it anywhere in the policy. The sum
is capped at 100: under 25 is Low, under 55 Medium, otherwise High.

Usage:
    python -m src.analyze policy.txt
    python -m src.analyze policy.txt --json
    cat policy.txt | python -m src.analyze -
"""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.finetune import pick_device

CHECKPOINT = "models/legalbert_seed42"
RESULTS = "results/legalbert_seed42.json"

# Plain-English meaning, what to do about it, and severity (out of 100).
CLAUSES = {
    "Arbitration": ("You can't take the company to court; disputes go to a private arbitrator, "
                    "often chosen by the company, and class actions are usually ruled out.",
                    "Look for an opt-out window (often 30 days) and use it if you can.", 25),
    "Unilateral change": ("The company can change these terms whenever it likes, and keeping on "
                          "using the service counts as agreeing.",
                          "Check whether they promise to notify you of changes.", 20),
    "Unilateral termination": ("The company can suspend or delete your account at any time, "
                               "possibly without a reason or warning.",
                               "Keep your own backup of anything important stored there.", 20),
    "Limitation of liability": ("If the service loses your data or causes you harm, the company "
                                "limits or refuses its responsibility to pay you back.",
                                "Don't rely on this service for anything you can't afford to lose.", 20),
    "Content removal": ("The company can remove or edit what you post or upload, at its discretion.",
                        "Keep copies of content you care about.", 15),
    "Jurisdiction": ("Any dispute has to be handled in a court the company picked, which may be "
                     "far from where you live.", "Note where that is before relying on the service.", 15),
    "Choice of law": ("Disputes are judged under the laws of a place the company chose, "
                      "not necessarily your own.", "Your local consumer protections may still apply.", 10),
    "Contract by using": ("Just using the site or app means you've accepted all these terms, "
                          "even if you never clicked 'I agree'.", "Read the terms before you start using it.", 10),
}
BANDS = [(25, "Low"), (55, "Medium"), (101, "High")]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n\s*\n|\n(?=\s*(?:\d+[.)]|[-*•]))", text)
    return [p.strip() for p in parts if len(p.strip().split()) >= 4]


class Analyser:
    def __init__(self, checkpoint=CHECKPOINT, results=RESULTS):
        self.device = pick_device()
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(self.device).eval()
        th = json.loads(Path(results).read_text())["thresholds"]
        self.names = list(th)
        self.thresholds = torch.tensor([th[n] for n in self.names])

    @torch.no_grad()
    def probs(self, sentences, batch_size=32):
        out = []
        for i in range(0, len(sentences), batch_size):
            enc = self.tok(sentences[i:i + batch_size], truncation=True, max_length=256,
                           padding=True, return_tensors="pt").to(self.device)
            out.append(torch.sigmoid(self.model(**enc).logits).float().cpu())
        return torch.cat(out) if out else torch.zeros(0, len(self.names))

    def analyse(self, text: str, explain: bool = True) -> dict:
        from src.explain import top_words, word_attributions
        sentences = split_sentences(text)
        p = self.probs(sentences)
        flags, best = [], {}
        for s, row in zip(sentences, p):
            hits = [(n, float(row[j])) for j, n in enumerate(self.names) if row[j] >= self.thresholds[j]]
            if hits:
                flags.append({"sentence": s, "types": [
                    {"type": n, "confidence": round(c, 3), "meaning": CLAUSES[n][0], "advice": CLAUSES[n][1],
                     "key_words": top_words(word_attributions(self, s, n)) if explain else []}
                    for n, c in hits]})
                for n, c in hits:
                    best[n] = max(best.get(n, 0.0), c)
        score = min(100, round(sum(CLAUSES[n][2] * c for n, c in best.items())))
        level = next(label for cut, label in BANDS if score < cut)
        return {"risk_score": score, "risk_level": level, "sentences": len(sentences),
                "types_found": sorted(best, key=lambda n: -CLAUSES[n][2]), "flags": flags}


def print_report(r: dict) -> None:
    print(f"Risk score: {r['risk_score']}/100 ({r['risk_level']})")
    print(f"{len(r['flags'])} of {r['sentences']} sentences flagged\n")
    for f in r["flags"]:
        print(f"> {f['sentence']}")
        for t in f["types"]:
            print(f"  [{t['type']}, {t['confidence']:.0%}] {t['meaning']}\n    Tip: {t['advice']}")
            if t["key_words"]:
                print(f"    Triggered by: {', '.join(t['key_words'])}")
        print()
    print("Not legal advice.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="policy text file, or - for stdin")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    text = sys.stdin.read() if a.file == "-" else Path(a.file).read_text()
    res = Analyser().analyse(text)
    print(json.dumps(res, indent=2)) if a.json else print_report(res)
