"""Fine-tune a token-classification model on BC5CDR.

Usage: python -m medtag.train --config configs/config.yaml [--push-to-hub]
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from medtag.config import DEFAULT_CONFIG_PATH, load_config
from medtag.data import get_label_names, load_bc5cdr
from medtag.metrics import build_compute_metrics
from medtag.preprocess import tokenize_dataset

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--model-checkpoint", help="Override model.checkpoint (e.g. a tiny model for smoke tests).")
    parser.add_argument("--output-dir", help="Override train.output_dir.")
    parser.add_argument("--epochs", type=float, help="Override train.num_epochs.")
    parser.add_argument("--max-train-samples", type=int, help="Train on the first N examples only.")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload model and tokenizer to model.hub_model_id.")
    parser.add_argument(
        "--ignore-mismatched-sizes",
        action="store_true",
        help="Replace a checkpoint's existing classifier head of a different size (e.g. tiny test models).",
    )
    return parser.parse_args()


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply CLI overrides on top of the loaded config."""
    if args.model_checkpoint:
        cfg["model"]["checkpoint"] = args.model_checkpoint
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["train"]["num_epochs"] = args.epochs
    return cfg


def build_training_args(train_cfg: dict) -> TrainingArguments:
    """TrainingArguments from the `train` config section."""
    return TrainingArguments(
        output_dir=train_cfg["output_dir"],
        learning_rate=train_cfg["learning_rate"],
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["eval_batch_size"],
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=train_cfg["warmup_ratio"],  # a float < 1 is read as a ratio of total steps
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        seed=train_cfg["seed"],
        report_to="none",
    )


def save_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
    logger.info("Saved metrics to %s", path)


def push_model(model_dir: str | Path, hub_model_id: str) -> None:
    """Upload a saved model and its tokenizer to the Hugging Face Hub."""
    AutoModelForTokenClassification.from_pretrained(model_dir).push_to_hub(hub_model_id)
    AutoTokenizer.from_pretrained(model_dir).push_to_hub(hub_model_id)
    logger.info("Pushed %s to %s", model_dir, hub_model_id)


def train(
    cfg: dict,
    max_train_samples: int | None = None,
    push_to_hub: bool = False,
    ignore_mismatched_sizes: bool = False,
) -> dict:
    """Train, keep the best epoch by validation F1, evaluate on test, and save everything."""
    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]
    set_seed(train_cfg["seed"])

    label_names = get_label_names(data_cfg)
    id2label = dict(enumerate(label_names))
    label2id = {label: i for i, label in id2label.items()}

    dsd = load_bc5cdr(data_cfg)
    if max_train_samples:
        dsd["train"] = dsd["train"].select(range(min(max_train_samples, len(dsd["train"]))))

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["checkpoint"])
    tokenized = tokenize_dataset(dsd, tokenizer, data_cfg, model_cfg["max_length"])

    model = AutoModelForTokenClassification.from_pretrained(
        model_cfg["checkpoint"],
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )

    trainer = Trainer(
        model=model,
        args=build_training_args(train_cfg),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=build_compute_metrics(label_names),
    )
    trainer.train()

    best_dir = Path(train_cfg["output_dir"]) / "best"
    trainer.save_model(best_dir)
    logger.info("Saved best model to %s", best_dir)

    metrics = {
        "validation": trainer.evaluate(tokenized["validation"], metric_key_prefix="validation"),
        "test": trainer.evaluate(tokenized["test"], metric_key_prefix="test"),
        "checkpoint": model_cfg["checkpoint"],
    }
    save_metrics(metrics, cfg["paths"]["metrics_file"])

    if push_to_hub:
        push_model(best_dir, model_cfg["hub_model_id"])

    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    metrics = train(cfg, args.max_train_samples, args.push_to_hub, args.ignore_mismatched_sizes)
    logger.info("Test F1: %.4f", metrics["test"]["test_f1"])


if __name__ == "__main__":
    main()
