import pytest

from medtag.predict import load_tagger, tag

TINY_MODEL = "hf-internal-testing/tiny-random-bert"


@pytest.fixture(scope="module")
def tagger():
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(TINY_MODEL, "config.json"), str):
        pytest.skip(f"{TINY_MODEL} not cached")
    return load_tagger(TINY_MODEL)


def test_tag_returns_spans_into_text(tagger):
    text = "Naloxone reverses the antihypertensive effect of clonidine."
    entities = tag(tagger, text)
    for ent in entities:
        assert set(ent) == {"text", "type", "start", "end", "score"}
        assert ent["text"] == text[ent["start"] : ent["end"]]
        assert isinstance(ent["score"], float)


def test_tag_empty_text(tagger):
    assert tag(tagger, "   ") == []
