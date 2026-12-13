# Release status

Current status: **scaffold**.

| Field | Value |
|---|---|
| Lifecycle | `scaffold` |
| Topology | `PACKAGE` |
| Capability mode | `GRADIENT-ADAPTATION` |
| Artifact class | `ADAPTER` |

## Where it stands (2026-12-13)

- **Done:** conversion, line transcription, LoRA fine-tuning with the retention check, verified export and reload in a
  new process. The full-size run on a Colab T4 passed every limit on validation data: 102.8 minutes in all, a
  calculated 99.7 for the tutorial, peak 11.26 GB, epoch 2 kept (`docs/phase3-result.md`).
- **Done:** the tutorial notebook, its hash-locked runtime, the model card and the release checks. They pass offline
  (`tools/validate_release_assets.py`, `tools/build_notebook.py --check`, the test suite). The notebook has not run on
  a GPU in this form.
- **Ran:** the three runs `candidate` needs, on a Colab T4 on 2026-12-12 (`docs/release-verification.md`). The
  refused input and the 2B page passed. The default path ran to the end, but **the retention check did not hold on
  the real test pages** (`real_text`: mean word-F1 drop 0.0216 against 0.02; one page 0.0535 against 0.05), so the
  status stays `scaffold`. Handwriting improved on the 140 test lines (CER 0.7739 frozen, 0.6956 adapted).
- **Missing:** the runs' `results.json`. The Colab CLI keeps only the executed notebook, so the card cannot name a
  checked result. A later run must keep `outputs/results.json`.
- **Next:** one change to tuning, designed and approved before it is built, then the default path again.

## What `candidate` needs

Recorded Colab runs against the exact committed notebook blob, kept under `docs/execution-evidence/` and listed in
`docs/release-verification.md`:

1. The default path, passing the retention check on the test pages.
2. A refused bring-your-own-data input, printing one message and no traceback.
3. One 2B page conversion, run in a separate small notebook (plan Task 13 Step 3.3), not this notebook with
   `RUN_2B=True`. Section 13 of the tutorial is an optional demo that the evidence runs do not cover.

Then the model card's Test results section names the recorded `results.json`, and the validator checks its numbers.
A failed retention check keeps the status at `scaffold` and goes to Kurt; that is where it is now.

## What `release` would still need

A browser run of the bring-your-own-data path with accepted input through tuning (NOTEBOOK REL12), and DIMER serving
integration.
