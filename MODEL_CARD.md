---
license: apache-2.0
model_card_spec: "1.2"
pipeline_tag: image-text-to-text
base_model: ibm-granite/granite-docling-v2-500m
library_name: peft
language:
  - fr
  - en
date_published: 2026-12-12
---

# Granite Docling V2 500M with a LoRA adapter for handwritten lines

The test results below come from one recorded run of the tutorial notebook on a Colab T4 on 2026-12-13
(`docs/release-verification.md`), and `tools/validate_release_assets.py` checks each of them against that run's
`results.json`. In that run tuning lowered the character error rate on the 140 handwritten test lines, and the
retention check held on the drawn and the real test pages. The real test pages had been scored once before, in the
2026-12-12 run whose retention check failed, and the replay training was added after that result (see Decision
thresholds), so the page result is a second scoring of the same pages, not a first look. It is one run with one seed.

## Model details

#### Description

A LoRA adapter for IBM Granite Docling V2 500M (`ibm-granite/granite-docling-v2-500m` at revision
`5c755096c2bda47ca448794fb842f758dd959a58`). The base model converts a page image to DocLang, IBM's markup for
document structure. The adapter is trained to transcribe single handwritten lines of French, while a retention check
guards the base model's page conversion.

- **Adapter:** LoRA rank 16 on all 28 decoder layers, trained in float32 for at most 4 epochs at learning rate 1e-4,
  on 600 handwritten lines with 48 drawn pages and up to 24 real replay pages mixed in. A replay page's target is the
  frozen model's own output, so tuning holds real-page conversion where the untuned model has it. The epoch kept is the one with the lowest validation CER that passes the retention check; epoch 0 (no adapter) is
  never kept.
- **Base weights:** `model.safetensors`, 1,153,217,716 bytes, SHA-256
  `eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338`. The manifest lists 9 files, 1,166,755,289 bytes
  in all (`weights/granite-docling-v2-500m/dimer-base-manifest.json`).
- **Format:** `adapter_model.safetensors`, `adapter_config.json` and a manifest that records the base revision and
  weight digest, every file's size and digest, the training settings, the sample digest, the replay page ids with a
  digest of their targets, the metrics and the retention result. No pickle file is written or read.
- **Licence:** Apache-2.0 for the base model, this repository and the adapter. The Belfort lines are MIT.

## Immutable provenance

| Item | Pin |
|---|---|
| Base model | `ibm-granite/granite-docling-v2-500m` at `5c755096c2bda47ca448794fb842f758dd959a58` |
| Optional 2B model (inference only, off by default) | `ibm-granite/granite-docling-v2-2b` at `1188de9c73d1944d15bbd03ea8691fffe9d1ac09` |
| Handwritten lines | `Teklia/Belfort-line` parquet conversion at `c4a74bbd39f2df314752e7e6026649a39d365cbb`, 800 lines, seed 42 |
| Real pages | DocLayNet v1.2 at `0daf93102e2efce76c3e11a274a5e0d0969391d3`, 4 validation and 8 test pages, and 24 replay pages for training from other documents |
| Drawn pages | 72 pages from `build_rendered_pages()`, seed 42, pinned by `PAGES_DIGEST` |
| Runtime | `tutorials/requirements-colab.lock.txt`, hash-locked, Transformers 5.27.0, PEFT 0.22.0, torch 2.14.0 |

Every download is checked against a SHA-256 written in the code and refused when it differs. `docs/DATA.md` and
`docs/WEIGHTS.md` hold the details.

#### Intended Use and Limitations

###### Primary Intended Uses

Teaching and evaluation: the tutorial notebook shows how to adapt a document model to a new kind of input with a
bounded fine-tune, and how to check that the adaptation did not break what the model already did.

###### Primary Intended Users

Learners and practitioners in a DIMER workshop or working through the tutorial on their own, with a free Colab T4.

###### Out-of-scope use cases

- Transcribing records that matter to someone (legal, medical, archival) without a person checking every line.
- Full handwritten pages: the adapter is trained on single cropped lines.
- Languages and scripts other than the French cursive of the Belfort council minutes.
- Confidential data. Bring-your-own-data files are processed on Colab, inside the runtime; do not upload confidential
  data.
- Comparing models as a benchmark: one seeded split of 140 test lines is a tutorial measurement.

#### Factors

###### Groups

The lines come from the minutes of the municipal council of Belfort, France, in the 19th and 20th century, written by a
small number of clerks. Other hands, eras and languages are not represented.

###### Instrumentation

Line images are scans cropped by the dataset's authors. Drawn pages are rendered by Pillow with one open typeface on a
clean white background. Real pages are DocLayNet page images.

###### Environment

The recorded development run used a Colab Tesla T4 with CUDA 13.0 and Python 3.12.16. The notebook installs a managed
Python 3.12.12 and the hash-locked packages. Other GPUs, drivers and Python builds are not measured.

#### Metrics

###### Performance Measures

- **Lines:** character error rate (CER), word error rate (WER) and exact-match rate on the 140 test lines, for four
  rows: an empty output, a constant output, the frozen model and the adapted model.
- **Drawn pages:** word error rate against the exact DocLang, and counts of correct and extra headings and tables,
  where a table counts as correct with 90% of its cells equal, so a table can be counted correct with some numbers
  wrong.
- **Real pages:** word F1 against the PDF's own text layer. It ignores word order and layout, and the PDF text can differ
  from what the page shows.

###### Decision thresholds

The retention check compares each page with the adapter off and on. It passes when all four rules hold:

1. Drawn pages: the mean WER rises by at most 0.02, and no page by more than 0.25.
2. Drawn pages: no fewer correct and no more extra headings and tables than the frozen model.
3. Real pages: mean word F1 drops by at most 0.02, and no page by more than 0.05.
4. No page is newly truncated or newly unreadable by docling-core, and docling-core drops no more of the page's
   words when it reads the adapted output than when it reads the frozen one.

Rendered pages are cleaner than real scans, so passing the retention check shows that tuning did not break clean page
conversion, not that real documents are unaffected. Rule 3 replaced an earlier real-page rule on 2026-12-12, after the
validation run, and its limits were set from the 4 validation pages, so a pass on validation pages is not independent
evidence. The 8 real test pages are not a first look either: they were scored on 2026-12-12, in the run whose
retention check failed, and replay training was added because of that result. The replay pages come from other
documents of the same three files as the validation and test pages, and 6 of them share a publisher footer, word for
word, with the 4 test pages of file 4 (`docs/DATA.md`). A score on the 8 real test pages after this change is a second
scoring of the same pages, by a method changed after the first one.

###### Approaches to uncertainty and variability

One seeded split, one training run and greedy decoding: no confidence interval is computed. 140 test lines and 12 drawn
plus 8 real test pages are small samples, and a different seed would give different numbers. The 140 test lines stay
the same across attempts, so this card will state how many times they have been scored.

## Test results

Source: `docs/execution-evidence/2026-12-13-r2-default/results.json`

The default path of the tutorial notebook, run on a fresh Colab GPU session through the Colab CLI (the runtime is in `docs/release-verification.md`). The test lines and the
real test pages are the same ones the earlier run scored (see Decision thresholds). `tools/validate_release_assets.py`
checks every row below against the named file; results are stated only in this table.

| Result | `results.json` key | Value |
|---|---|---|
| Handwritten test lines | `lines.test_lines` | 140 |
| CER, frozen model | `lines.frozen.cer` | 0.7739 |
| CER, adapted | `lines.adapted.cer` | 0.6915 |
| CER gain | `lines.cer_gain` | 0.0823 |
| CER per line, frozen model | `lines.frozen.cer_macro` | 1.0712 |
| CER per line, adapted | `lines.adapted.cer_macro` | 0.7293 |
| Retention check on the test pages held | `pages.passed` | true |
| Epoch kept | `adapt.selected_epoch` | 4 |
| Training pages (drawn and replay) | `adapt.data.train_pages` | 71 |
| Replay pages trained on | `adapt.data.replay_pages` | 23 |
| Run time by the notebook's timer, minutes | `minutes.total` | 101.6500 |

#### Ethical considerations and biases

###### Data

The Belfort lines are public council minutes with crowdsourced transcripts (Tarride et al. 2023). They name people who
lived in Belfort. The drawn pages are invented text. The real pages come from DocLayNet's public documents.

###### Human Life

The adapter is not meant for any decision about a person. A misread name, date or amount in a record could mislead
anyone who relies on it without checking.

###### Mitigations

The notebook prints a failed retention check or the absence of a CER gain plainly and keeps going, so a bad result is
seen rather than hidden. It refuses a malformed upload with one message. Weights and data are pinned by digest, and the
adapter manifest ties the adapter to the exact base weights.

###### Risks and harms

The Belfort lines may have been in the model's training data, so this notebook cannot rule out that the frozen model has
seen them, and a gain on them may overstate what the adapter does for unseen handwriting. The adapter can make page
conversion worse in ways the four rules do not measure, such as list and caption tags, which the drawn pages do not use.

###### Use cases

Learning how to fine-tune and check a document model. Not for production transcription.

## Other recorded runs (not test results of this adapter)

smoldocling's test CER of 1.439 frozen and 0.782 adapted come from a separate recorded run, not from this notebook.

The full-size development run on a Colab T4 (`docs/phase3-result.md`) scored validation data only; these are validation
numbers, not test results. Validation CER by epoch, 0 to 4: 0.6345, 0.5852, 0.5746, 0.6573, 0.6601 (validation, 60
lines); epoch 2 was kept. Real validation pages, mean word F1: 0.884 frozen, 0.915 adapted (validation, 4 pages). The
run took 102.8 minutes and peaked at 11.26 GB of GPU memory.

## How to get started

Open `tutorials/granite_docling_v2_document_extraction_colab.ipynb` in Colab on a T4 GPU and run all cells. The recorded
2026-12-13 run took 101.7 minutes by the notebook's timer and about 103 in all, installation included. An earlier run
of the same tuning that day took 91.0 by the timer, so Colab T4 sessions vary by a tenth or more. Plan for close to two hours. See `README.md` for local development.
