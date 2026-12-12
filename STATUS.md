# Release status

Current status: **scaffold**.

| Field | Value |
|---|---|
| Lifecycle | `scaffold` |
| Topology | `PACKAGE` |
| Capability mode | `GRADIENT-ADAPTATION` |
| Artifact class | `ADAPTER` |

## Where it stands (2026-12-12)

- **Done:** conversion, line transcription, LoRA fine-tuning with the retention check, verified export and reload in a
  new process. The full-size run on a Colab T4 passed every limit on validation data: 102.8 minutes in all, a
  calculated 99.7 for the tutorial, peak 11.26 GB, epoch 2 kept (`docs/phase3-result.md`).
- **Done:** the tutorial notebook, its hash-locked runtime, the model card and the release checks. They pass offline
  (`tools/validate_release_assets.py`, `tools/build_notebook.py --check`, the test suite). The notebook has not run on
  a GPU in this form.
- **Not done:** any test-split score. The test lines and pages are first scored by a recorded run of the finished
  notebook.

## What `candidate` needs

Recorded Colab runs against the exact committed notebook blob, kept under `docs/execution-evidence/` and listed in
`docs/release-verification.md`:

1. The default path, passing the retention check on the test pages.
2. A refused bring-your-own-data input, printing one message and no traceback.
3. One 2B page conversion, run in a separate small notebook (plan Task 13 Step 3.3), not this notebook with
   `RUN_2B=True`. Section 13 of the tutorial is an optional demo that the evidence runs do not cover.

Then the model card's Test results section names the recorded `results.json`, and the validator checks its numbers.
A failed retention check keeps the status at `scaffold` and goes to Kurt.

## What `release` would still need

A browser run of the bring-your-own-data path with accepted input through tuning (NOTEBOOK REL12), and DIMER serving
integration.
