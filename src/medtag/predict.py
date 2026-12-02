"""Tag diseases and chemicals in free text with a trained model."""

import logging

from transformers import Pipeline, pipeline

logger = logging.getLogger(__name__)


def load_tagger(model_path_or_hub_id: str) -> Pipeline:
    """Token-classification pipeline that merges subwords into whole entities."""
    logger.info("Loading tagger from %s", model_path_or_hub_id)
    return pipeline("token-classification", model=model_path_or_hub_id, aggregation_strategy="simple")


def tag(tagger: Pipeline, text: str) -> list[dict]:
    """Return entities as {"text", "type", "start", "end", "score"}, with character offsets into `text`."""
    if not text.strip():
        return []
    return [
        {
            # Slice the input instead of using the pipeline's `word`, which is lowercased and detokenized.
            "text": text[ent["start"] : ent["end"]],
            "type": ent["entity_group"],
            "start": int(ent["start"]),
            "end": int(ent["end"]),
            "score": float(ent["score"]),
        }
        for ent in tagger(text)
    ]
