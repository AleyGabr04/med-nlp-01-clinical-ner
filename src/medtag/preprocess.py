"""Tokenization and word-to-subword label alignment."""

import logging

from datasets import DatasetDict
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


def align_labels(word_ids: list[int | None], word_labels: list[int]) -> list[int]:
    """Give each word's label to its first subword; mask other subwords and special tokens."""
    labels = []
    previous = None
    for word_id in word_ids:
        if word_id is None or word_id == previous:
            labels.append(IGNORE_INDEX)
        else:
            labels.append(word_labels[word_id])
        previous = word_id
    return labels


def tokenize_and_align_labels(
    batch: dict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    tokens_column: str = "tokens",
    tags_column: str = "tags",
) -> dict:
    """Tokenize a batch of pre-split sentences and add aligned `labels`."""
    encodings = tokenizer(
        list(batch[tokens_column]),
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    encodings["labels"] = [
        align_labels(encodings.word_ids(i), tags) for i, tags in enumerate(batch[tags_column])
    ]
    return encodings


def tokenize_dataset(
    dsd: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    data_cfg: dict,
    max_length: int,
) -> DatasetDict:
    """Tokenize every split, keeping only model inputs and labels."""
    columns = next(iter(dsd.values())).column_names
    tokenized = dsd.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=columns,
        fn_kwargs={
            "tokenizer": tokenizer,
            "max_length": max_length,
            "tokens_column": data_cfg["tokens_column"],
            "tags_column": data_cfg["tags_column"],
        },
    )
    logger.info("Tokenized splits: %s", {k: len(v) for k, v in tokenized.items()})
    return tokenized
