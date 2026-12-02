import pytest

from medtag.config import load_config
from medtag.preprocess import IGNORE_INDEX, align_labels, tokenize_and_align_labels

X = IGNORE_INDEX


def test_first_subword_gets_label():
    # [CLS] nalox ##one reverses clon ##idine . [SEP]
    word_ids = [None, 0, 0, 1, 2, 2, 3, None]
    assert align_labels(word_ids, [1, 0, 1, 0]) == [X, 1, X, 0, 1, X, 0, X]


def test_multiword_entity_keeps_inside_tags():
    # [CLS] renal fail ##ure [SEP]
    word_ids = [None, 0, 1, 1, None]
    assert align_labels(word_ids, [2, 3]) == [X, 2, 3, X, X]


def test_truncated_words_are_dropped():
    # Word 2 was cut off by truncation, so it never appears in word_ids.
    word_ids = [None, 0, 1, None]
    assert align_labels(word_ids, [0, 1, 2]) == [X, 0, 1, X]


@pytest.fixture
def cached_tokenizer():
    transformers = pytest.importorskip("transformers")
    checkpoint = load_config()["model"]["checkpoint"]
    try:
        return transformers.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    except OSError:
        pytest.skip(f"{checkpoint} tokenizer not cached")


def test_real_tokenizer_alignment(cached_tokenizer):
    batch = {"tokens": [["Naloxone", "reverses", "clonidine", "."]], "tags": [[1, 0, 1, 0]]}
    enc = tokenize_and_align_labels(batch, cached_tokenizer, max_length=32)
    labels, word_ids = enc["labels"][0], enc.word_ids(0)

    assert len(labels) == len(enc["input_ids"][0])
    assert labels[0] == X and labels[-1] == X
    first_subword_labels = [
        label for i, label in enumerate(labels) if word_ids[i] is not None and word_ids[i] != word_ids[i - 1]
    ]
    assert first_subword_labels == [1, 0, 1, 0]
