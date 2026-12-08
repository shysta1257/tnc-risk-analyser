"""Fast tests: no model download, no training."""

import numpy as np
import pytest

from src.analyze import BANDS, CLAUSES, split_sentences
from src.evaluate import add_fair_column, evaluate, to_multi_hot
from src.finetune import pos_weights, tune_thresholds
from src.llm_classify import DEFINITIONS, schema

NAMES = ["A", "B", "C"]


def test_to_multi_hot():
    y = to_multi_hot([[0, 2], [], [1]], 3)
    assert y.tolist() == [[1, 0, 1], [0, 0, 0], [0, 1, 0]]


def test_fair_column():
    y = add_fair_column(np.array([[1, 0], [0, 0]]))
    assert y[:, -1].tolist() == [0, 1]


def test_evaluate_perfect_and_empty():
    y = to_multi_hot([[0], [1], [2], []], 3)
    assert evaluate(y, y, NAMES)["unfair_labels"]["macro"]["f1"] == pytest.approx(1.0)
    zero = evaluate(y, np.zeros_like(y), NAMES)["unfair_labels"]["macro"]
    assert zero["f1"] == 0 and zero["recall"] == 0


def test_tune_thresholds_separates_classes():
    y = np.array([[1], [1], [0], [0]])
    probs = np.array([[0.9], [0.7], [0.3], [0.1]])
    t = tune_thresholds(y, probs)[0]
    assert 0.3 < t <= 0.7


def test_pos_weights():
    y = np.array([[1, 0], [0, 0], [0, 0], [0, 1]])
    assert pos_weights(y, "none") is None
    assert pos_weights(y, "linear").tolist() == [3.0, 3.0]
    assert pos_weights(y, "sqrt")[0].item() == pytest.approx(3 ** 0.5)


def test_split_sentences_drops_fragments():
    s = split_sentences("We may end your account at any time. Hi. You agree to arbitration of disputes.")
    assert s == ["We may end your account at any time.", "You agree to arbitration of disputes."]


def test_explanations_cover_all_labels():
    assert set(CLAUSES) == set(DEFINITIONS)
    assert BANDS[-1][0] > 100


def test_llm_schema_restricts_labels():
    item = schema(NAMES)["properties"]["labels"]["items"]
    assert item["properties"]["types"]["items"]["enum"] == NAMES
