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
| Default path | all cells, defaults | ran 2026-12-13; retention check held on the test pages (`2026-12-13-r2-default/`) |
| Refused input | `USE_BYOD=True` with a missing `BYOD_PATH` | ran 2026-12-13; refused with one line (`2026-12-13-r2-refused-input/`) |
| 2B page | a separate small notebook (plan Task 13 Step 3.3), not this notebook with `RUN_2B=True` | ran 2026-12-13; converted (`2026-12-13-r2-two-b-page/`) |

The earlier runs below are kept as history: the first 2026-12-13 recording ran the package before the follow-up fixes,
and the 2026-12-12 runs ran an earlier notebook, before replay training.

Section 13 of the tutorial (`RUN_2B`) is an optional demo; none of these evidence runs covers it.

## Recorded executions, 2026-12-13, second recording

All three runs are at commit `9098e960e78d4b240f4ad05de2eedb75410a24a6`, after the follow-up fixes (a refusal message
without a colon kept whole, the artifact check of the replay page count, one notebook sentence). Those fixes changed
the package source and so the notebook, which made the first recording below history. Each ran on a fresh Colab Tesla
T4 session on the second Colab account, through the Colab CLI 0.7.5 (`colab exec -f`, run by
`.agent/scripts/colab-serial-test-suite.py`), one after another, from 16:35 to 19:57 UTC. This is sequential execution
of every code cell in one kernel, not a browser Run all: no form was rendered and no upload dialog was answered. The
notebook files were fetched at the commit and their git blobs checked before any session started; each session was
stopped and its release confirmed (`stop_verified`).

| Folder | Notebook (blob) | Wall time | Executed notebook SHA-256 |
|---|---|---|---|
| `2026-12-13-r2-default/` | tutorial (`332f70e179a4fe659e75a3bc570bb03a7175f756`) | 6204 s | `5ba1149d1159d28b68c500f093c822e089806d8818b320f6d3dd2179c4ca1174` |
| `2026-12-13-r2-refused-input/` | tutorial (`332f70e179a4fe659e75a3bc570bb03a7175f756`), two assignments changed | 5574 s | `017126320d9ea08e97c9cc01cea0814986ac0e42cf501f762f2e6a87b8a3f8f7` |
| `2026-12-13-r2-two-b-page/` | `probe/two_b.ipynb` (`8f0b5b8ae50ac2d1cf9462bc7784d33156f83ed2`) | 289 s | `d5ab7a9c50f833afd71e60ee85e74ed741e44f83a228515db98e7f30d42e4e9e` |

Each folder holds the executed notebook byte for byte and the runner's `run_summary.json`. `2026-12-13-r2-default/`
also holds `results.json`, cut from the executed notebook by `tools/extract_results.py`, which checked it against the
SHA-256 the notebook printed (`384610267f54b27b97f7e7125377023253a491562ef0fcc2a1f04b48818f9470`); the model card
names it. Runtime, printed by the notebook: Python 3.12.12, torch 2.14.0+cu130, CUDA 13.0, Tesla T4. Both tutorial runs
record `notebook_source.module_sha256` `d88372a2d1a71ecf694149f31592e7229852ab6bc849dcbc16f384ed22ccd908`, the
committed notebook's.

### Default path, second recording

All 26 code cells ran without an error output. Every result in `results.json` equals the first recording's, except
the timings and the training losses, which differ in the seventh significant digit or later (GPU arithmetic is not
bit-exact from session to session): the same 140-line CER of 0.6915 adapted against 0.7739 frozen, the same
retention values on all four rules, the same dropped replay page, the same kept epoch 4 and validation CER by epoch,
and the same reload result. The whole run took 101.65 minutes by the notebook's timer (79.68 of them tuning) against
90.97 in the first recording, on a slower session; it stays under the 105-minute limit. The 8-epoch probe in
`docs/longer-tuning.md` settled the question of the falling validation CER: the lowest value of 8 epochs is at epoch 4.

### Refused input, second recording

The same settings as the first recording. Its `lines` and `pages` records equal the default run's, and `adapt` differs
only in timings and losses (90.83 minutes by the notebook's timer). The last cell printed exactly one line and no
traceback:

`Refused: /content/no-such-byod.zip: there is no such file or folder in this runtime. Set BYOD_PATH to your zip or folder, or leave it empty for the upload dialog.`

### 2B page, second recording

All 7 cells ran without an error output, on the first try. The demo page converted in 564 new tokens, not truncated,
and the `lm_head` answer equals the one in `docs/WEIGHTS.md` (tied in effect), as in the first recording.

## Recorded executions, 2026-12-13, first recording (history)

The default path and the refused input ran at commit `e85e4fd368585e3f7f9f5e0ed811a980bd6c3487`, the 2B page at
commit `dd4392bd9c82b7c804e3f8cba22b822bfdbbc3a0`; the tutorial notebook and `probe/two_b.ipynb` are byte-identical at
both commits and at the merge of this change. Each ran on a fresh Colab Tesla T4 session through the Colab CLI 0.7.5
(`colab exec -f`, run by `.agent/scripts/colab-serial-test-suite.py`), one after another, on a second Colab account
because the first was busy. This is sequential execution of every code cell in one kernel, not a browser Run all: no
form was rendered and no upload dialog was answered. The notebook files were fetched at the commit and their git blobs
checked before any session started; each session was stopped and its release confirmed (`stop_verified`).

| Folder | Notebook (blob) | Wall time | Executed notebook SHA-256 |
|---|---|---|---|
| `2026-12-13-default/` | tutorial (`110ea773c176ccc1a0dbb4d7869eff9dec7cc01f`) | 5573 s | `242f4fe5d4d0eee2c9d45430145d31c6bccdcf63123cb6c6f4ac91e22e255b6d` |
| `2026-12-13-refused-input/` | tutorial (`110ea773c176ccc1a0dbb4d7869eff9dec7cc01f`), two assignments changed | 5605 s | `cb1a2d6ae699654353223e1065986073482e751eae0db2b2e92c5735e354b843` |
| `2026-12-13-two-b-page/` | `probe/two_b.ipynb` (`391d7e903ea0ed1b13dd823c364e4653bbdc29b0`) | 297 s | `4ebebb8e8ecd5ba50f413525f3387ffe6059b3730016e9a31b05016e901c0795` |

Each folder holds the executed notebook byte for byte and the runner's `run_summary.json`. `2026-12-13-default/` also
holds `results.json`, cut from the executed notebook by `tools/extract_results.py`, which checked it against the
SHA-256 the notebook printed (`44f262d6271435d7999ef24569d85892fea202692feac4ea1a42fccabb376481`); the model card
named it until the second recording. Runtime, printed by the notebook: Python 3.12.12, torch 2.14.0+cu130, CUDA 13.0, Tesla T4. Both tutorial runs
record `notebook_source.module_sha256` `faf3356d4302effc2c151f406760e378d5868f4a429a463da17ddbbe4b2275fa`, the
committed notebook's.

### Default path, 2026-12-13, first recording

All 26 code cells ran without an error output. The model card's Test results table holds the checked numbers; in short:

- Handwriting, 140 test lines: CER 0.6915 adapted against 0.7739 frozen, a gain of 0.0823.
- Retention on the test pages held under all four rules. `real_text`: mean word-F1 drop 0.0007 against 0.02, largest
  page drop 0.0241 against 0.05. `rendered_wer`: mean WER rise 0.0063 against 0.02. All 48 headings and 12 tables of the
  drawn test pages kept.
- Training used 71 pages: 48 drawn and 23 replay pages. One of the 24 replay pages, `doclaynet-test4-row17`, was
  dropped by the rules in `docs/DATA.md`.
- Epoch 4, the last, was kept; validation CER by epoch 0 to 4 (validation): 0.6345, 0.6801, 0.6638, 0.6361, 0.5811.
  It was still falling at the last epoch, so a longer run might have done better; this run does not show it.
- The adapter was exported, its files verified, and reloaded in a new process: 8 lines and 1 page compared, all
  identical, and all 9 differ from the frozen model.
- Whole run, as the notebook times it: 90.97 minutes (70.61 of them tuning).

The test lines and the real test pages are the ones the 2026-12-12 run scored; replay training was designed after that
run's retention check failed on them, so this is a second scoring of the same pages (`MODEL_CARD.md`, Decision
thresholds).

### Refused input, 2026-12-13, first recording

`USE_BYOD=True` and `BYOD_PATH='/content/no-such-byod.zip'`, every other cell unchanged. The refusal cell is the
notebook's last code cell, so the whole default path ran first. Its results equal the default run's: the `lines` and
`pages` records of the two `results.json` are identical, and `adapt` differs only in timings (91.58 minutes by the
notebook's timer). The last cell printed exactly one line and no traceback:

`Refused: /content/no-such-byod.zip: there is no such file or folder in this runtime. Set BYOD_PATH to your zip or folder, or leave it empty for the upload dialog.`

### 2B page, 2026-12-13, first recording

All 7 cells ran without an error output, on the second try: the first session lost its connection after 3 minutes
(the runner's exit 6), was released, and the row was run again on a fresh session. The 2B weights were downloaded at
the pinned revision and verified against the manifest, loaded, and converted the demo page in 564 new tokens, not
truncated. The `lm_head` answer equals the one recorded in `docs/WEIGHTS.md` (tied in effect).

## Recorded executions, 2026-12-12 (history)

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
