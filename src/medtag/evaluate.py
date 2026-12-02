"""Evaluate a trained model on the test split and export the worst errors.

Usage: python -m medtag.evaluate --model outputs/model/best [--config configs/config.yaml]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import DatasetDict
from seqeval.metrics import classification_report
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from medtag.config import DEFAULT_CONFIG_PATH, load_config
from medtag.data import extract_entities, get_label_names, load_bc5cdr
from medtag.metrics import to_tag_sequences
from medtag.preprocess import tokenize_dataset

logger = logging.getLogger(__name__)


def format_entities(tokens: list[str], spans: set[tuple[str, int, int]]) -> str:
    """Render spans as 'Type: words' joined by ' | ', in sentence order."""
    return " | ".join(f"{t}: {' '.join(tokens[s:e])}" for t, s, e in sorted(spans, key=lambda x: x[1]))


def worst_errors(
    sentences: list[list[str]],
    true_tags: list[list[str]],
    pred_tags: list[list[str]],
    n: int,
) -> pd.DataFrame:
    """Rank sentences by number of span errors (missed + spurious; a wrong type or boundary counts as both)."""
    rows = []
    for tokens, true_seq, pred_seq in zip(sentences, true_tags, pred_tags):
        gold, pred = set(extract_entities(true_seq)), set(extract_entities(pred_seq))
        missed, spurious = gold - pred, pred - gold
        if missed or spurious:
            rows.append(
                {
                    "sentence": " ".join(tokens),
                    "gold": format_entities(tokens, gold),
                    "predicted": format_entities(tokens, pred),
                    "missed": format_entities(tokens, missed),
                    "spurious": format_entities(tokens, spurious),
                    "n_errors": len(missed) + len(spurious),
                }
            )
    columns = ["sentence", "gold", "predicted", "missed", "spurious", "n_errors"]
    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values("n_errors", ascending=False, kind="stable").head(n).reset_index(drop=True)


def predict_test(cfg: dict, model_path: str) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    """Run the model on the test split; return word tokens with gold and predicted tags."""
    data_cfg = cfg["data"]
    label_names = get_label_names(data_cfg)
    test = load_bc5cdr(data_cfg)["test"]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    tokenized = tokenize_dataset(DatasetDict(test=test), tokenizer, data_cfg, cfg["model"]["max_length"])["test"]

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=cfg["train"]["output_dir"],
            per_device_eval_batch_size=cfg["train"]["eval_batch_size"],
            report_to="none",
        ),
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    output = trainer.predict(tokenized)
    true_tags, pred_tags = to_tag_sequences(np.argmax(output.predictions, axis=-1), output.label_ids, label_names)
    # Truncation can drop trailing words, so cut tokens to the length that was scored.
    sentences = [tokens[: len(tags)] for tokens, tags in zip(test[data_cfg["tokens_column"]], true_tags)]
    return sentences, true_tags, pred_tags


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face Hub id.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args()

    cfg = load_config(args.config)
    sentences, true_tags, pred_tags = predict_test(cfg, args.model)
    logger.info("Test report:\n%s", classification_report(true_tags, pred_tags, digits=4, zero_division=0))

    errors_path = Path(cfg["paths"]["errors_file"])
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    worst_errors(sentences, true_tags, pred_tags, cfg["paths"]["num_errors"]).to_csv(errors_path, index=False)
    logger.info("Saved worst errors to %s", errors_path)


if __name__ == "__main__":
    main()
