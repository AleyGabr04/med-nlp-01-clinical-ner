"""MedTag Gradio demo: highlight diseases and chemicals in biomedical text."""

import os
from pathlib import Path

import gradio as gr

from medtag.config import load_config
from medtag.predict import load_tagger, tag

APP_DIR = Path(__file__).resolve().parent
# On the Space the config is uploaded next to this file; locally it lives in the repo.
CONFIG_PATH = APP_DIR / "config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = APP_DIR.parent / "configs" / "config.yaml"

cfg = load_config(CONFIG_PATH)
MODEL_ID = os.environ.get("MEDTAG_MODEL", cfg["model"]["hub_model_id"])
tagger = load_tagger(MODEL_ID)

DESCRIPTION = f"""
Tags **chemicals** and **diseases** in biomedical text. Model:
[{MODEL_ID}](https://huggingface.co/{MODEL_ID}), PubMedBERT fine-tuned on BC5CDR.

⚠️ Research demo only. Not a medical device and not medical advice.
"""


def highlight(text: str) -> dict:
    """Format tagged entities for gr.HighlightedText."""
    entities = [
        {"entity": ent["type"], "start": ent["start"], "end": ent["end"]} for ent in tag(tagger, text)
    ]
    return {"text": text, "entities": entities}


demo = gr.Interface(
    fn=highlight,
    inputs=gr.Textbox(label="Biomedical text", lines=5, placeholder="Paste a sentence or abstract..."),
    outputs=gr.HighlightedText(
        label="Entities",
        color_map={"Chemical": "#4c9be8", "Disease": "#e8744c"},
        show_legend=True,
    ),
    examples=cfg["app"]["examples"],
    title="MedTag: Chemical & Disease NER",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
