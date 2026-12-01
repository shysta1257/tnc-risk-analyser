"""TF-IDF + one-vs-rest logistic regression baseline.

Trains on the train split and scores on validation with the shared
evaluation module. One binary classifier per unfair label, with
class_weight="balanced" because unfair clauses are rare (~11%).

Usage:
    python -m src.baseline
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.data import label_names, load_unfair_tos
from src.evaluate import evaluate, format_report, to_multi_hot

SEED = 42


def build_model(seed: int = SEED) -> Pipeline:
    """Word uni+bigram TF-IDF feeding one balanced logistic regression per label."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", OneVsRestClassifier(LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed))),
    ])


def split_xy(ds, split: str, n_labels: int):
    return list(ds[split]["text"]), to_multi_hot(ds[split]["labels"], n_labels)


if __name__ == "__main__":
    ds = load_unfair_tos()
    names = label_names(ds)
    x_train, y_train = split_xy(ds, "train", len(names))
    x_val, y_val = split_xy(ds, "validation", len(names))

    model = build_model().fit(x_train, y_train)
    results = evaluate(y_val, model.predict(x_val), names)
    print("TF-IDF + LogReg, validation split\n")
    print(format_report(results))
