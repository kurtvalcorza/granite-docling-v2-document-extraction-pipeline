# Release verification

How a run of the tutorial notebook is recorded, and which runs exist.

## What a recorded run holds

Each run gets a folder `docs/execution-evidence/<date>-<what>/` with:

- the notebook's git blob SHA and SHA-256, which must equal the committed `tutorials/granite_docling_v2_document_extraction_colab.ipynb`;
- the runtime: GPU, driver, CUDA, Python, and the Colab CLI or browser;
- `results.json` from `outputs/`, byte for byte, and its SHA-256;
- the executed notebook's cell timings and any printed failure statement.

## What the validator checks once a run is recorded

`tools/validate_release_assets.py` reads the `results.json` the model card names (its `Source:` line). Its
`notebook_source.module_sha256` must equal the committed notebook's `metadata.dimer.generated_from.module_sha256`: a
run of another package source is history, not evidence. This digest covers the package modules only, not the
notebook's cells, so the notebook itself is tied by the blob recorded with each run (above), checked by hand. The notebook's sentences for no CER gain and for a failed retention
check go in the card's lead, between the `# ` title and `## Model details`, exactly when the results record them. The
status may say `candidate` or `release` only when the card names a results.json whose `pages.passed` is true.

`predictions.csv` holds transcripts of the test lines; it is kept with the run only when its licence allows (the
Belfort lines are MIT).

## Runs needed for `candidate`

| Run | Path | Status |
|---|---|---|
| Default path | all cells, defaults | ran 2026-12-12; retention check did not hold on the real test pages |
| Refused input | `USE_BYOD=True` with a missing `BYOD_PATH` | ran 2026-12-12; refused with one line |
| 2B page | a separate small notebook (plan Task 13 Step 3.3), not this notebook with `RUN_2B=True` | ran 2026-12-12; converted |

Section 13 of the tutorial (`RUN_2B`) is an optional demo; none of these evidence runs covers it.

## Recorded executions

All three ran on 2026-12-12 at commit `f578b104f7b4f41d9c637b5067ec9173aea384a5`, one after another, each on a fresh
Colab Tesla T4 session through the Colab CLI (`colab exec -f`, run by `.agent/scripts/colab-serial-test-suite.py`).
This is sequential execution of every code cell in one kernel, not a browser Run all: no form was rendered and no
upload dialog was answered. Each session was stopped and its release confirmed (`stop_verified`). The notebook files
were fetched at that commit and their git blobs checked before any session started.

| Folder | Notebook (blob) | Wall time | Executed notebook SHA-256 |
|---|---|---|---|
| `2026-12-12-default/` | tutorial (`fe3196f981ebda11c8ca75706e439743f0b5a0bb`) | 5456 s | `a458fc16e8e8fa0f420b7182a952952483fc774b929ef63796e0761b2d6322c9` |
| `2026-12-12-refused-input/` | tutorial (`fe3196f981ebda11c8ca75706e439743f0b5a0bb`), two assignments changed | 5348 s | `422ee7135d9f892e425bd4a033633516c2191fc08c95d47d2796087955e24920` |
| `2026-12-12-two-b-page/` | `probe/two_b.ipynb` (`8d4b5224a78c0d602e1d9bb9ee146854a1aa8e6c`) | 278 s | `6e8524e8d19acce3aeddd6247c57df7198de93c41c32fb55183754db827f05fa` |

Each folder holds the executed notebook byte for byte and the runner's `run_summary.json`. Runtime, printed by the
notebook: Python 3.12.12, torch 2.14.0+cu130, transformers 5.27.0, peft 0.22.0, Tesla T4. The tutorial runs record
`notebook_source.module_sha256` `3459fd21f81d6cab6f0e3f107467d289f32aaa569993ff499abf3fa9fb06f1fb`, the committed
notebook's. Its `repository_revision` names a commit from before the history was squashed for publication; the digest,
not that id, ties the run to the code.

**`results.json` was not kept.** The Colab CLI returns the executed notebook only, not `outputs/`, so the model card
names no `Source:` and quotes no test number. The numbers below are what the executed notebooks print; the validator
has not checked them against a `results.json`.

### Default path

All 26 code cells ran without an error output. Printed by the notebook:

- Handwriting, 140 test lines: CER 0.6956 adapted against 0.7739 frozen, a gain of 0.0783.
- Epoch 2 was kept; validation CER by epoch 0 to 4: 0.6345, 0.5852, 0.5746, 0.6573, 0.6601 (validation), equal to the
  development run in `docs/phase3-result.md`. The retention check on validation pages held.
- Retention on the test pages: `rendered_wer`, `rendered_structure` and `readable` held. `real_text` did not: mean
  word-F1 drop 0.0216 against a limit of 0.02, and page `doclaynet-test3-row12` dropped 0.0535 against a per-page
  limit of 0.05. The notebook printed its `TEST_RETENTION_FAILED` statement and went on, as designed.
- The adapter was exported, its files verified, and reloaded in a new process: all 9 results identical, and all 9
  differ from the frozen model.
- Whole run, as the notebook times it: 89.09 minutes (66 of them tuning). Section 13 (`RUN_2B`) was skipped, as
  by default.

### Refused input

`USE_BYOD=True` and `BYOD_PATH='/content/no-such-byod.zip'`, every other cell unchanged. The refusal cell is the
notebook's last code cell, so the whole default path ran first, with the same printed results as above (87.37 minutes
by the notebook's timer). The last cell printed exactly one line and no traceback:

`Refused: /content/no-such-byod.zip: there is no such file or folder in this runtime. Set BYOD_PATH to your zip or folder, or leave it empty for the upload dialog.`

### 2B page

All 7 cells ran. The 2B weights were downloaded at the pinned revision and verified against the manifest, loaded in
float32 (8.84 GB of GPU memory allocated, 11.36 GB peak process RAM) and converted the demo page. The `lm_head`
answer is recorded in `docs/WEIGHTS.md`.

The development runs of `probe/` are recorded in `docs/feasibility.md` and `docs/phase3-result.md`; they scored
validation data only and are not runs of this notebook.
