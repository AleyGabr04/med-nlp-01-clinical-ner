"""Entity-level NER metrics with seqeval."""

from collections.abc import Callable

import numpy as np
from seqeval.metrics import classification_report
from transformers import EvalPrediction

from medtag.preprocess import IGNORE_INDEX


def to_tag_sequences(
    predictions: np.ndarray, label_ids: np.ndarray, label_names: list[str]
) -> tuple[list[list[str]], list[list[str]]]:
    """Convert predicted and gold id arrays to tag-name lists, dropping masked positions."""
    true_tags, pred_tags = [], []
    for pred_row, label_row in zip(predictions, label_ids):
        keep = label_row != IGNORE_INDEX
        true_tags.append([label_names[i] for i in label_row[keep]])
        pred_tags.append([label_names[i] for i in pred_row[keep]])
    return true_tags, pred_tags


def entity_scores(true_tags: list[list[str]], pred_tags: list[list[str]]) -> dict[str, float]:
    """Overall (micro) and per-type entity precision, recall and F1."""
    report = classification_report(true_tags, pred_tags, output_dict=True, zero_division=0)
    overall = report["micro avg"]
    scores = {
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1-score"],
    }
    entity_types = [k for k in report if not k.endswith(" avg")]
    for ent_type in entity_types:
        scores[f"{ent_type}_precision"] = report[ent_type]["precision"]
        scores[f"{ent_type}_recall"] = report[ent_type]["recall"]
        scores[f"{ent_type}_f1"] = report[ent_type]["f1-score"]
    return {name: float(value) for name, value in scores.items()}


def build_compute_metrics(label_names: list[str]) -> Callable[[EvalPrediction], dict[str, float]]:
    """Return a `compute_metrics` function for the Hugging Face Trainer."""

    def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
        logits, label_ids = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return entity_scores(*to_tag_sequences(predictions, label_ids, label_names))

    return compute_metrics
