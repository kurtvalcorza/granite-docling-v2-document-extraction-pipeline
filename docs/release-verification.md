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
| Default path | all cells, defaults | not run |
| Refused input | `USE_BYOD=True` with a malformed `transcripts.csv` | not run |
| 2B page | a separate small notebook (plan Task 13 Step 3.3), not this notebook with `RUN_2B=True` | not run |

Section 13 of the tutorial (`RUN_2B`) is an optional demo; none of these evidence runs covers it.

## Recorded executions

None yet. The development runs of `probe/` are recorded in `docs/feasibility.md` and `docs/phase3-result.md`; they
scored validation data only and are not runs of this notebook.
