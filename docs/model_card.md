---
language: en
license: mit
library_name: transformers
pipeline_tag: token-classification
base_model: microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
datasets:
  - tner/bc5cdr
tags:
  - biomedical
  - ner
  - bc5cdr
  - pubmedbert
model-index:
  - name: medtag-pubmedbert-bc5cdr
    results:
      - task:
          type: token-classification
          name: Named Entity Recognition
        dataset:
          type: tner/bc5cdr
          name: BC5CDR
          split: test
        metrics:
          - type: precision
            value: 0.8815
          - type: recall
            value: 0.9199
          - type: f1
            value: 0.9003
---

# MedTag: PubMedBERT for chemical and disease NER

This model tags **chemical** and **disease** mentions in biomedical text,
such as PubMed abstracts. It is
[BiomedBERT (formerly PubMedBERT)](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)
fine-tuned for token classification on BC5CDR.

> **Not for clinical use.** This is a research model. Do not use it for
> diagnosis, treatment or any other medical decision.

- Code: [github.com/AleyGabr04/med-nlp-01-clinical-ner](https://github.com/AleyGabr04/med-nlp-01-clinical-ner)
- Demo: [huggingface.co/spaces/AleyGabr04/medtag](https://huggingface.co/spaces/AleyGabr04/medtag)

## Usage

```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="AleyGabr04/medtag-pubmedbert-bc5cdr",
    aggregation_strategy="simple",
)
ner("Lithium carbonate therapy was associated with nephrogenic diabetes insipidus.")
# [{'entity_group': 'Chemical', 'word': 'lithium carbonate', 'start': 0, 'end': 17, ...},
#  {'entity_group': 'Disease', 'word': 'nephrogenic diabetes insipidus', ...}]
```

The tokenizer is uncased, so `word` comes back lowercased. Use `start` and
`end` to slice the original text.

## Labels

IOB2 tags for two entity types:

| id | label      |
|---:|------------|
| 0  | O          |
| 1  | B-Chemical |
| 2  | B-Disease  |
| 3  | I-Disease  |
| 4  | I-Chemical |

## Training data

[BC5CDR](https://biocreative.bioinformatics.udel.edu/tasks/biocreative-v/track-3-cdr/)
(BioCreative V Chemical Disease Relation): 1,500 PubMed abstracts annotated
with chemical and disease mentions. The model uses the sentence-split IOB2
version [`tner/bc5cdr`](https://huggingface.co/datasets/tner/bc5cdr), pinned to
revision `564118257f090b2592b7b1607ec60f40948acf1c`.

| split      | sentences | Chemical | Disease |
|------------|----------:|---------:|--------:|
| train      |     5,228 |    5,203 |   4,182 |
| validation |     5,330 |    5,347 |   4,244 |
| test       |     5,865 |    5,385 |   4,424 |

## Training settings

| setting           | value  |
|-------------------|--------|
| epochs            | 5      |
| learning rate     | 5e-5   |
| batch size        | 16     |
| warmup ratio      | 0.1    |
| weight decay      | 0.01   |
| max length        | 256 subword tokens |
| seed              | 42     |

Each word's label goes to its first subword, and the other subwords are
ignored in the loss. The checkpoint kept is the epoch with the best validation
entity F1.

## Results

Entity-level precision, recall and F1 on the BC5CDR test split
([seqeval](https://github.com/chakki-works/seqeval)). An entity counts as
correct only when both its span and its type match exactly.

| entity type | precision | recall |    F1 |
|-------------|----------:|-------:|------:|
| Chemical    |     92.72 |  94.78 | 93.74 |
| Disease     |     82.84 |  88.58 | 85.61 |
| **overall** | **88.15** | **91.99** | **90.03** |

These match the published PubMedBERT results on BC5CDR (93.33 F1 for chemicals
and 85.62 for diseases, [Gu et al., 2021](https://arxiv.org/abs/2007.15779)).
That paper trains one model per entity type, while this model tags both.

## Limitations

- **Not for clinical use.** The model gives no medical advice and has not been
  validated for any clinical purpose.
- **Domain:** trained on PubMed abstracts. Accuracy will be much lower on
  clinical notes, social media or patient-facing text.
- **Two types only:** genes, procedures, dosages and anatomy are not tagged.
- **No normalization:** mentions are not linked to MeSH or other ontology IDs.
- **Length:** trained on single sentences. Split long documents into sentences
  or paragraphs before tagging.
- **Annotation conventions:** BC5CDR's span boundaries (e.g. whether
  "-induced" is included) are learned as-is and may differ from other corpora.

## License and citation

The model weights are released under the MIT license, the same license as the
base model. BC5CDR is distributed for research use. Check the
[BioCreative terms](https://biocreative.bioinformatics.udel.edu/) before any
commercial use, and cite the dataset:

> Li J, et al. *BioCreative V CDR task corpus: a resource for chemical disease
> relation extraction.* Database (Oxford), 2016. doi:10.1093/database/baw068
