# MedTag

Named-entity recognition for **chemicals** and **diseases** in biomedical text.
MedTag fine-tunes PubMedBERT on the BC5CDR corpus, evaluates it at entity level,
and ships as a Gradio demo on Hugging Face Spaces.

- Model: [AleyGabr04/medtag-pubmedbert-bc5cdr](https://huggingface.co/AleyGabr04/medtag-pubmedbert-bc5cdr)
- Demo: [huggingface.co/spaces/AleyGabr04/medtag](https://huggingface.co/spaces/AleyGabr04/medtag)

## Problem

Biomedical literature mentions drugs and diseases constantly, often as
abbreviations, multi-word spans, or inflected forms ("cisplatin-induced
ototoxicity"). Finding these mentions is the first step for things like
adverse-event mining, literature search, and knowledge-graph construction.
MedTag treats it as token classification with IOB2 tags:

```
Naloxone   reverses  the  antihypertensive  effect  of  clonidine  .
B-Chemical O         O    O                 O       O   B-Chemical O
```

## Dataset

[BC5CDR](https://biocreative.bioinformatics.udel.edu/tasks/biocreative-v/track-3-cdr/)
(BioCreative V Chemical Disease Relation), 1,500 PubMed abstracts annotated
with chemical and disease mentions. The sentence-split IOB2 version
[`tner/bc5cdr`](https://huggingface.co/datasets/tner/bc5cdr) is used, pinned to
a fixed revision in `configs/config.yaml`.

| split      | sentences | tokens  | Chemical | Disease |
|------------|----------:|--------:|---------:|--------:|
| train      |     5,228 | 109,322 |    5,203 |   4,182 |
| validation |     5,330 | 108,958 |    5,347 |   4,244 |
| test       |     5,865 | 116,318 |    5,385 |   4,424 |

## Model

[`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)
(formerly PubMedBERT) is a BERT-base model pretrained from scratch on PubMed
abstracts and PMC full text, with an in-domain vocabulary. A linear
token-classification head sits on top.

- Each word's label goes to its first subword; the other subwords and special
  tokens are ignored in the loss (`-100`).
- `max_length=256` subword tokens. This truncates one validation sentence and
  nothing in train or test.
- The model is fine-tuned for 5 epochs (lr 5e-5, batch 16, warmup 10%, weight
  decay 0.01). The best epoch by validation entity F1 is kept.
- Metrics are entity-level ([seqeval](https://github.com/chakki-works/seqeval)):
  an entity counts as correct only if both its span and its type match exactly.

## Results

Test split, entity-level (from `outputs/metrics.json`, best of 5 epochs).

| entity type | precision | recall |    F1 |
|-------------|----------:|-------:|------:|
| Chemical    |     92.72 |  94.78 | 93.74 |
| Disease     |     82.84 |  88.58 | 85.61 |
| **overall** | **88.15** | **91.99** | **90.03** |

These match the published PubMedBERT results on BC5CDR (93.33 F1 for chemicals
and 85.62 for diseases, [Gu et al., 2021](https://arxiv.org/abs/2007.15779)).
That paper trains a separate model for each entity type, while MedTag tags both
types with one model.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"
pytest
```

All settings (dataset revision, checkpoint, hyperparameters, output paths,
Hub ids) live in `configs/config.yaml`.

## Training

**On Colab (recommended):** open `notebooks/02_train_colab.ipynb` with a GPU
runtime and add an `HF_TOKEN` secret with write access. The notebook trains,
shows metrics, runs error analysis, pushes the model to the Hub, and deploys
the Space.

**From the command line:**

```bash
python -m medtag.train --config configs/config.yaml               # full run (GPU)
python -m medtag.train --push-to-hub                              # also upload to model.hub_model_id

# CPU smoke test with a tiny random model
python -m medtag.train --model-checkpoint hf-internal-testing/tiny-random-bert \
    --ignore-mismatched-sizes --max-train-samples 32 --epochs 1 --output-dir outputs/smoke
```

Training saves the best model to `outputs/model/best` and validation and test
metrics to `outputs/metrics.json`.

## Evaluation

```bash
python -m medtag.evaluate --model outputs/model/best   # or a Hub id
```

This prints a per-type seqeval report for the test split and writes the 20
sentences with the most span errors (missed, spurious, wrong type or boundary)
to `outputs/errors.csv`.

## Inference

```python
from medtag.predict import load_tagger, tag

tagger = load_tagger("AleyGabr04/medtag-pubmedbert-bc5cdr")
tag(tagger, "Lithium carbonate caused nephrogenic diabetes insipidus.")
# [{'text': 'Lithium carbonate', 'type': 'Chemical', 'start': 0, 'end': 17, 'score': ...}, ...]
```

## Demo

![MedTag demo](docs/demo.gif)

```bash
pip install -e ".[app]"
python app/app.py                              # uses model.hub_model_id from the config
MEDTAG_MODEL=outputs/model/best python app/app.py   # or a local model
```

The `app/` folder is the Hugging Face Space. On deploy, the notebook uploads
it together with `configs/config.yaml`. The Space installs `medtag` from this
repository.

## Project structure

```
configs/config.yaml          all settings
src/medtag/
  config.py                  config loading
  data.py                    BC5CDR loading, stats, IOB2 span extraction
  preprocess.py              tokenization and label alignment
  metrics.py                 entity-level seqeval metrics for Trainer
  train.py                   training CLI
  evaluate.py                test-set report and error export CLI
  predict.py                 inference on free text
notebooks/
  01_explore_data.ipynb      dataset exploration
  02_train_colab.ipynb       Colab training, evaluation and deployment
app/                         Hugging Face Space (Gradio)
tests/                       pytest suite
```

## Limitations

- **Not for clinical use.** This is a research demo and gives no medical advice.
- **Domain:** trained on PubMed abstracts. Clinical notes, social media and
  patient-facing text look very different, so expect much lower accuracy there.
- **Two types only:** Chemical and Disease. Genes, procedures, dosages and
  anatomy are not tagged.
- **No normalization:** mentions are not linked to MeSH or other ontology IDs,
  and BC5CDR's relation annotations are not used.
- **Sentence-level training:** training examples are single sentences of up to
  256 subword tokens, and BERT's hard limit is 512. Split long documents into
  sentences or paragraphs before tagging.
- **Annotation conventions:** BC5CDR's span boundaries (e.g. whether
  "-induced" is included) are learned as-is and may not match other corpora.

## License

- **Code:** MIT, see [LICENSE](LICENSE).
- **Base model:** BiomedBERT is released under the MIT license.
- **Dataset:** BC5CDR was created for the BioCreative V challenge from PubMed
  abstracts. It is distributed for research use, and `tner/bc5cdr` lists its
  license as "other". Check the
  [BioCreative terms](https://biocreative.bioinformatics.udel.edu/) before any
  commercial use of the data or of models trained on it, and cite the original
  paper:

  > Li J, et al. *BioCreative V CDR task corpus: a resource for chemical disease
  > relation extraction.* Database (Oxford), 2016. doi:10.1093/database/baw068
