# Granite Docling V2 document extraction pipeline

DIMER pipeline for IBM Granite Docling V2: it converts page images to DocLang and adapts the model to handwritten lines
with a bounded LoRA fine-tune, then checks that page conversion still works.

## Release status

**candidate**. The package converts pages, transcribes lines, fine-tunes, checks retention, exports and reloads a
verified adapter. The tutorial notebook has recorded runs on a Colab T4 (2026-12-13): the default path passed the
retention check on the test pages and lowered the handwriting CER, and its `results.json` backs the model card's Test
results. The real test pages had been scored once before the replay training was added, so that pass is a second
scoring. See `STATUS.md` and `docs/release-verification.md`.

## Model

- **Base:** `ibm-granite/granite-docling-v2-500m` at revision `5c755096c2bda47ca448794fb842f758dd959a58`, Apache-2.0.
- **Optional, inference only:** `ibm-granite/granite-docling-v2-2b` at revision
  `1188de9c73d1944d15bbd03ea8691fffe9d1ac09`, off by default in the notebook (`RUN_2B=False`).
- **Card:** `MODEL_CARD.md`. Weight digests and sizes: `docs/WEIGHTS.md`. Data and licences: `docs/DATA.md`.

### Transformers 5.27.0, not the fleet's 5.20.2

The DIMER fleet targets Transformers 5.20.2. Granite Docling V2 needs 5.23.0 or newer (its model card says so), so this
repository pins `transformers==5.27.0`, with `huggingface-hub` at the 2.x line that version requires. The pin is exact,
the notebook installs it from a hash-locked file, and the model-backed tests check that the loaded weights equal
the stored ones and that the prompt tokens follow the model card's recipe.

## Tutorial notebook

`tutorials/granite_docling_v2_document_extraction_colab.ipynb` runs on a free Colab T4. The recorded run of this
notebook on 2026-12-13 took 101.7 minutes by its own timer and about 103 in all, installation included (an earlier
run that day took 91.0 by the timer); plan for close to two hours. It converts a public page, scores the frozen model on 140 handwritten test lines, fine-tunes on the lines with drawn pages and real replay
pages mixed in (a replay page's target is the frozen model's own output), scores again, checks retention on drawn and
real pages, and exports and reloads the adapter. Its last cell prints `results.json` between two marker lines with its
SHA-256; `python tools/extract_results.py <executed.ipynb> <results.json>` cuts it out and checks the digest.
It is generated; never edit it by hand. See `tutorials/README.md`.

Your own lines (`USE_BYOD=True`): a zip or folder of line images with a `transcripts.csv` that has the columns `file`
and `text`. Put quotes around a text that contains a comma, for example `line-1.png,"Paris, le 3 mai"`. Files are
processed on Colab, inside the runtime; do not upload confidential data.

## Development

```bash
uv venv --python 3.12
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev]"
CUDA_VISIBLE_DEVICES=-1 pytest
ruff check . && ruff format --check .
python tools/validate_release_assets.py
python tools/build_notebook.py --check
```

After changing `tools/notebook_template.py`, the generator or any file under `src/`, rebuild the notebook with
`python tools/build_notebook.py`; after changing the pins, rebuild the lock with `python tools/build_notebook.py --lock`
(needs `uv`). CI fails when the committed notebook differs from what the generator writes.

The default run leaves out the tests that need the real 500M weights. They take minutes on a CPU:

```bash
CUDA_VISIBLE_DEVICES=-1 pytest tests/test_model_backed.py -m model_backed -s
```

Weights are never committed. Local Python commands run with `CUDA_VISIBLE_DEVICES=-1`. `probe/` holds the feasibility
probe and the full-size run.

## Licence

Apache-2.0. See `LICENSE`.
