"""Fine-tune a transformer on UNFAIR-ToS, driven by a YAML config.

Multi-label: one sigmoid per label, trained with class-weighted BCE because
unfair clauses are rare. After training, one decision threshold per label is
tuned on validation, then applied unchanged to test. Both splits are scored
with the shared evaluation module.

The checkpoint from the epoch with the best validation macro-F1 is kept in
models/ (not committed). Scores go to results/<name>_seed<seed>.json.

Usage:
    python -m src.finetune --config configs/distilbert.yaml             # first seed in config
    python -m src.finetune --config configs/distilbert.yaml --seed 43
    python -m src.finetune --config configs/distilbert.yaml --limit 64  # quick smoke test
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from src.data import label_names, load_unfair_tos
from src.evaluate import evaluate, format_report, save_results, to_multi_hot

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pos_weights(y: np.ndarray, mode: str) -> torch.Tensor | None:
    """Per-label weight for positive examples: none, neg/pos, or its square root."""
    if mode == "none":
        return None
    pos = y.sum(axis=0).clip(min=1)
    w = (len(y) - pos) / pos
    return torch.tensor(np.sqrt(w) if mode == "sqrt" else w, dtype=torch.float)


def make_loader(tokenizer, texts, y, max_length, batch_size, shuffle, seed=0):
    enc = tokenizer(texts, truncation=True, max_length=max_length)
    items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
              "labels": y[i].astype(np.float32)} for i in range(len(texts))]
    collate = DataCollatorWithPadding(tokenizer)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out.append(torch.sigmoid(model(**batch).logits).float().cpu().numpy())
    return np.vstack(out)


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """For each label, the grid threshold with the best F1 on these examples."""
    best = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        f1s = []
        for t in THRESHOLD_GRID:
            pred = probs[:, j] >= t
            tp = (pred & (y_true[:, j] == 1)).sum()
            denom = pred.sum() + y_true[:, j].sum()
            f1s.append(2 * tp / denom if denom else 0.0)
        best[j] = THRESHOLD_GRID[int(np.argmax(f1s))]
    return best


def macro_f1(y_true, y_pred, names) -> float:
    return evaluate(y_true, y_pred, names)["unfair_labels"]["macro"]["f1"]


def run(cfg: dict, seed: int, limit: int | None = None) -> dict:
    set_seed(seed)
    device = pick_device()
    ds = load_unfair_tos()
    names = label_names(ds)
    n = len(names)

    def split(name):
        texts, labels = list(ds[name]["text"]), list(ds[name]["labels"])
        if limit:
            texts, labels = texts[:limit], labels[:limit]
        return texts, to_multi_hot(labels, n)

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = split("train"), split("validation"), split("test")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], num_labels=n, problem_type="multi_label_classification").to(device)

    bs, ml = cfg["batch_size"], cfg["max_length"]
    train_dl = make_loader(tokenizer, x_tr, y_tr, ml, bs, shuffle=True, seed=seed)
    val_dl = make_loader(tokenizer, x_va, y_va, ml, bs * 2, shuffle=False)
    test_dl = make_loader(tokenizer, x_te, y_te, ml, bs * 2, shuffle=False)

    w = pos_weights(y_tr, cfg["pos_weight"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=None if w is None else w.to(device))
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                              weight_decay=cfg["weight_decay"])
    steps = len(train_dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(optim, int(cfg["warmup_ratio"] * steps), steps)

    ckpt = Path("models") / f"{cfg['name']}_seed{seed}"
    best_f1, best_epoch, history = -1.0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        start, total = time.time(), 0.0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); sched.step(); optim.zero_grad()
            total += loss.item()

        probs = predict_proba(model, val_dl, device)
        f1 = macro_f1(y_va, (probs >= tune_thresholds(y_va, probs)).astype(int), names)
        history.append({"epoch": epoch, "train_loss": total / len(train_dl), "val_macro_f1": f1})
        print(f"epoch {epoch}: loss {total / len(train_dl):.4f}  val macro-F1 {f1:.3f}"
              f"  ({time.time() - start:.0f}s)")
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            model.save_pretrained(ckpt); tokenizer.save_pretrained(ckpt)

    # Reload the best epoch, tune thresholds on validation, apply them to test.
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    val_probs, test_probs = predict_proba(model, val_dl, device), predict_proba(model, test_dl, device)
    thresholds = tune_thresholds(y_va, val_probs)
    meta = dict(model=cfg["name"], hf_model=cfg["model"], seed=seed, best_epoch=best_epoch,
                thresholds=dict(zip(names, thresholds.tolist())), history=history, config=cfg)

    out = {}
    for name, y, probs in (("validation", y_va, val_probs), ("test", y_te, test_probs)):
        res = evaluate(y, (probs >= thresholds).astype(int), names)
        res["at_0.5"] = evaluate(y, (probs >= 0.5).astype(int), names)["unfair_labels"]["macro"]
        print(f"\n{cfg['name']} seed {seed}, {name} split (tuned thresholds)\n{format_report(res)}")
        out[name] = res

    if not limit:
        path = f"results/{cfg['name']}_seed{seed}.json"
        save_results(out["test"], path, split="test", validation=out["validation"], **meta)
        print(f"\nSaved {path} (checkpoint in {ckpt}/)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--limit", type=int, help="use only the first N examples per split (smoke test)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg, args.seed if args.seed is not None else cfg["seeds"][0], args.limit)
