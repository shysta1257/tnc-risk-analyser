"""Load the UNFAIR-ToS dataset (LexGLUE benchmark).

UNFAIR-ToS contains sentences from 50 online Terms of Service. Each sentence
has zero or more labels naming the type of potentially unfair clause it
contains. A sentence with no labels is considered fair.

Usage:
    python -m src.data
"""

from datasets import DatasetDict, load_dataset

DATASET_NAME = "coastalcph/lex_glue"
DATASET_CONFIG = "unfair_tos"
CACHE_DIR = "data/hf_cache"


def load_unfair_tos() -> DatasetDict:
    """Download (first run only) and return the train/validation/test splits."""
    return load_dataset(DATASET_NAME, DATASET_CONFIG, cache_dir=CACHE_DIR)


def label_names(ds: DatasetDict) -> list[str]:
    """Return the 8 unfair-clause label names, indexed by label id."""
    return ds["train"].features["labels"].feature.names


def describe_example(ds: DatasetDict, split: str, idx: int) -> str:
    """Return a readable description of one example: its text and labels."""
    example = ds[split][idx]
    names = label_names(ds)
    labels = [names[i] for i in example["labels"]] or ["(none: fair clause)"]
    return f"[{split} #{idx}]\nText:   {example['text'].strip()}\nLabels: {', '.join(labels)}"


def first_unfair_index(ds: DatasetDict, split: str = "train") -> int:
    """Return the index of the first example with at least one unfair label."""
    for i, labels in enumerate(ds[split]["labels"]):
        if labels:
            return i
    raise ValueError(f"No unfair clauses found in split {split!r}")


if __name__ == "__main__":
    ds = load_unfair_tos()

    print("Splits:")
    for split, data in ds.items():
        print(f"  {split:<10} {len(data):>5} sentences")

    print("\nLabels:")
    for i, name in enumerate(label_names(ds)):
        print(f"  {i}: {name}")

    print("\nExample of a fair clause:")
    print(describe_example(ds, "train", 0))

    print("\nExample of an unfair clause:")
    print(describe_example(ds, "train", first_unfair_index(ds)))
