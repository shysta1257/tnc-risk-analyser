"""Zero-shot / few-shot Claude on the UNFAIR-ToS test split.

Sentences are sent in batches; Claude returns, for each sentence, the list of
unfair clause types it contains (empty = fair), as schema-checked JSON. Answers
are cached in results/llm_cache/ so an interrupted run resumes where it stopped.
Scores go through the same evaluation module as every other model.

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.

Usage:
    python -m src.llm_classify --mode zero
    python -m src.llm_classify --mode few --shots 2
    python -m src.llm_classify --mode zero --limit 40   # quick check
"""

import argparse
import json
import random
from pathlib import Path

import anthropic

from src.data import label_names, load_unfair_tos
from src.evaluate import evaluate, format_report, save_results, to_multi_hot

MODEL = "claude-opus-5-5"
BATCH = 20

DEFINITIONS = {
    "Limitation of liability": "the provider limits or excludes its responsibility for losses or damage",
    "Unilateral termination": "the provider can suspend or close the account or service whenever it wants",
    "Unilateral change": "the provider can change the terms or service without the user's agreement",
    "Content removal": "the provider can delete or edit the user's content at its discretion",
    "Contract by using": "simply using the service counts as accepting the terms",
    "Choice of law": "a specific country's or state's law governs disputes",
    "Jurisdiction": "disputes must be brought in a specific court or place",
    "Arbitration": "disputes go to arbitration instead of a court",
}


def system_prompt(names, examples):
    lines = [
        "You label sentences from online terms of service with the potentially unfair clause types "
        "they contain, following the UNFAIR-ToS annotation scheme. Most sentences are fair: "
        "give an empty list unless a sentence clearly contains one of these types.",
        "",
        *[f"- {n}: {DEFINITIONS[n]}" for n in names],
    ]
    if examples:
        lines += ["", "Labelled examples:"]
        lines += [f'- "{t}" -> {json.dumps(l)}' for t, l in examples]
    return "\n".join(lines)


def schema(names):
    return {
        "type": "object",
        "properties": {"labels": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "integer"},
                           "types": {"type": "array", "items": {"type": "string", "enum": names}}},
            "required": ["id", "types"], "additionalProperties": False}}},
        "required": ["labels"], "additionalProperties": False,
    }


def few_shot_examples(ds, names, shots, seed=0):
    """`shots` examples per unfair type plus as many fair ones, from train."""
    rng = random.Random(seed)
    train = list(zip(ds["train"]["text"], ds["train"]["labels"]))
    picked = []
    for j, n in enumerate(names):
        pool = [(t, [n]) for t, l in train if l == [j]]
        picked += rng.sample(pool, shots)
    picked += rng.sample([(t, []) for t, l in train if not l], shots * 4)
    rng.shuffle(picked)
    return picked


def classify_batch(client, system, texts, names):
    body = "\n".join(f"{i}. {t}" for i, t in enumerate(texts))
    resp = client.beta.messages.create(
        model=MODEL, max_tokens=8000, system=system,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema(names)}},
        messages=[{"role": "user", "content": f"Label each numbered sentence.\n\n{body}"}],
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"stopped early: {resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    out = {d["id"]: d["types"] for d in json.loads(text)["labels"]}
    return [out.get(i, []) for i in range(len(texts))]


def run(mode, shots, limit):
    ds = load_unfair_tos()
    names = label_names(ds)
    texts, gold = list(ds["test"]["text"]), list(ds["test"]["labels"])
    if limit:
        texts, gold = texts[:limit], gold[:limit]

    examples = few_shot_examples(ds, names, shots) if mode == "few" else []
    system = system_prompt(names, examples)
    tag = "llm_zero_shot" if mode == "zero" else f"llm_few_shot_{shots}"
    cache = Path("results/llm_cache") / f"{tag}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["i"]] = r["types"]

    client = anthropic.Anthropic()
    todo = [i for i in range(len(texts)) if i not in done]
    for k in range(0, len(todo), BATCH):
        idx = todo[k:k + BATCH]
        preds = classify_batch(client, system, [texts[i] for i in idx], names)
        with cache.open("a") as f:
            for i, p in zip(idx, preds):
                done[i] = p
                f.write(json.dumps({"i": i, "types": p}) + "\n")
        print(f"{len(done)}/{len(texts)}")

    pred = [[names.index(t) for t in done[i]] for i in range(len(texts))]
    res = evaluate(to_multi_hot(gold, len(names)), to_multi_hot(pred, len(names)), names)
    print(f"\n{tag} ({MODEL}), test split\n{format_report(res)}")
    if not limit:
        save_results(res, f"results/{tag}.json", split="test", model=tag, llm=MODEL, shots=shots)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero", "few"], default="zero")
    ap.add_argument("--shots", type=int, default=2, help="examples per clause type (few-shot)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(a.mode, a.shots if a.mode == "few" else 0, a.limit)
