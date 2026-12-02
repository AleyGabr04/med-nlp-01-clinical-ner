import numpy as np
import pytest

from medtag.metrics import build_compute_metrics, entity_scores, to_tag_sequences

LABELS = ["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"]
X = -100


def test_to_tag_sequences_drops_masked_positions():
    preds = np.array([[0, 1, 4, 0, 2]])
    labels = np.array([[X, 1, X, 0, X]])
    true_tags, pred_tags = to_tag_sequences(preds, labels, LABELS)
    assert true_tags == [["B-Chemical", "O"]]
    assert pred_tags == [["B-Chemical", "O"]]


def test_perfect_predictions():
    tags = [["B-Chemical", "O", "B-Disease", "I-Disease"]]
    scores = entity_scores(tags, tags)
    assert scores["f1"] == 1.0
    assert scores["Chemical_f1"] == 1.0
    assert scores["Disease_f1"] == 1.0


def test_partial_span_is_an_error():
    true_tags = [["B-Disease", "I-Disease", "O", "B-Chemical"]]
    pred_tags = [["B-Disease", "O", "O", "B-Chemical"]]
    scores = entity_scores(true_tags, pred_tags)
    # Chemical correct; Disease span too short: 1 TP, 1 FP, 1 FN.
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)
    assert scores["Chemical_f1"] == 1.0
    assert scores["Disease_f1"] == 0.0


def test_wrong_type_is_an_error():
    scores = entity_scores([["B-Chemical", "O"]], [["B-Disease", "O"]])
    assert scores["f1"] == 0.0
    assert scores["Chemical_recall"] == 0.0
    assert scores["Disease_precision"] == 0.0


def test_compute_metrics_from_logits():
    labels = np.array([[X, 1, 0, 2, 3, X]])
    logits = np.eye(len(LABELS))[[0, 1, 0, 2, 0, 0]][None, :, :]  # misses I-Disease
    scores = build_compute_metrics(LABELS)((logits, labels))
    assert scores["Chemical_f1"] == 1.0
    assert scores["Disease_f1"] == 0.0
    assert scores["f1"] == pytest.approx(0.5)
