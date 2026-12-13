# Release status

Current status: **candidate**.

| Field | Value |
|---|---|
| Lifecycle | `candidate` |
| Topology | `PACKAGE` |
| Capability mode | `GRADIENT-ADAPTATION` |
| Artifact class | `ADAPTER` |

## Where it stands (2026-12-13)

- **Done:** conversion, line transcription, LoRA fine-tuning with the retention check and real replay pages, verified
  export and reload in a new process, the tutorial notebook, its hash-locked runtime, the model card and the release
  checks.
- **Ran:** the three runs `candidate` needs, on a Colab T4 on 2026-12-13, against the committed notebook blobs
  (`docs/release-verification.md`). They were recorded twice that day: once for the replay training, and again after
  the follow-up fixes changed the package; the second recording is the evidence, and its results equal the first's. The default path passed the retention check on the test pages and lowered the
  handwriting CER; the refused input printed one line and no traceback; the 2B page converted. The default run's
  `results.json` is recorded, and the model card's Test results table is checked against it.
- **Caveat:** the real test pages and the 140 test lines were scored before, in the 2026-12-12 run whose retention
  check failed, and replay training was designed after that result. The pass is a second scoring of the same pages
  by a changed method, from one run with one seed (`MODEL_CARD.md`, Decision thresholds).
- **Tuning length:** an 8-epoch run on validation data kept epoch 4, so the tutorial stays at 4 epochs
  (`docs/longer-tuning.md`).
- **History:** the 2026-12-12 runs, without replay pages, failed `real_text` (mean word-F1 drop 0.0216 against 0.02;
  one page 0.0535 against 0.05). They are kept in `docs/release-verification.md`.

## What `candidate` needed

Recorded Colab runs against the exact committed notebook blob, kept under `docs/execution-evidence/` and listed in
`docs/release-verification.md`:

1. The default path, passing the retention check on the test pages.
2. A refused bring-your-own-data input, printing one message and no traceback.
3. One 2B page conversion, run in a separate small notebook (plan Task 13 Step 3.3), not this notebook with
   `RUN_2B=True`. Section 13 of the tutorial is an optional demo that the evidence runs do not cover.

Then the model card's Test results section names the recorded `results.json`, and the validator checks its numbers.
All of this holds as of 2026-12-13. A change to the package, the template or the notebook makes these runs history
and needs them again.

## What `release` would still need

A browser run of the bring-your-own-data path with accepted input through tuning (NOTEBOOK REL12), and DIMER serving
integration.
