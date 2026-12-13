# Full-size training run on a Colab T4

**Decision: continue to Phase 4, with epoch 2 of 4.** The run took 102.8 minutes, peaked at 11.26 GB and reloaded the
saved adapter with identical results. It first failed the retention check on one rule, which measured change and not
accuracy. Kurt replaced that rule on 2026-12-12 (see "Retention"), and the same outputs, scored again, pass all four
rules. Only validation data was scored; the test split is untouched.

_Commit ids here (`98ac7d9`) belong to the build's history before publication, which was squashed into one commit
before the first push; they do not exist in this repository. The notebook's SHA-256 and the raw files in
`probe/phase3-run/` are the record of the run._

## The run

One run of `probe/phase3.ipynb` (SHA-256 `9572932bb92ec4e19dc050fc9cc6c467745e26183717fd057684b4a008240c0b`, built at
commit `98ac7d9`) on 2026-12-12 from 04:58 to 06:42 UTC, by Colab CLI 0.8.1 on a fresh Tesla T4 with 13.6 GB of RAM and
2 CPUs (not a browser "Run all"). It ran `adapt` with its defaults on 600 lines and 48 pages: 4 epochs, learning rate
1e-4, LoRA rank 16 on all 28 layers, float32. Python 3.12.16, CUDA 13.0, and the pinned versions of `pyproject.toml`.
The script `probe/run_phase3_colab.sh` released the session afterwards.

Raw results, byte for byte, in `probe/phase3-run/`:

| File | SHA-256 |
|---|---|
| `phase3.json` | `dfb174150d5b0b2f913bcc6b4fab2fd0bef4b7a0dfca4cc3f9c25fd275a8eddc` |
| `phase3.log` | `badfde91b1fdff1f192a3b9a18bbe532d65672d3e8a3d8dfd5ccd99fea136f49` |
| `rescore.txt` | output of `probe/rescore_phase3.py probe/phase3-run/phase3.json` |

The adapter (`phase3_adapter.zip`, 26,331,753 bytes, SHA-256
`e27c5ea5fe1fc99b689c15447e7d30f75d92935622d7c2504ef9b21ffca4513f`) and the executed notebook were kept outside the
repository; they are not needed to check the numbers here.

## Results against the limits

| Limit | Measured | Result |
|---|---|---|
| Tutorial at most 105 minutes | 99.7 minutes: 79.9 measured for the part the tutorial shares, 19.8 calculated for test scoring and the demo page | Pass |
| Peak GPU memory at most 13 GB | 11.26 GB allocated, in epoch 1 | Pass |
| Retention on validation pages | Failed under the old real-page rule; passes under the rule that replaced it | Pass, see below |
| The saved adapter reloads in a new process | 9 of 9 results identical (8 lines, 1 page) | Pass |
| Pages scored in pairs equal pages scored one at a time | 0 of 16 pages differ, for both models | Pass |

The whole run took 102.8 minutes, including checks the tutorial will not repeat. Its stopping limit was 145 minutes.

## Handwriting, validation CER

| Epoch | 0 (frozen) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| CER | 0.6345 | 0.5852 | **0.5746** | 0.6573 | 0.6601 |

`adapt` checks retention from the lowest validation CER up and keeps the first epoch that passes, or the lowest if none
does (`select_epoch`). In this run none passed under the old rule, so it kept epoch 2 as the lowest. Under the new rule
epoch 2 is checked first and passes, so the choice is the same. Epochs 3 and 4 fit the
training lines better (line loss 1.60 at epoch 2, 0.82 at epoch 4) and the validation lines worse. 60 validation lines
is a small sample; the test set decides what the tutorial reports.

## Retention

The check compares each page's output with the adapter off and on. At epoch 2 (all values from `phase3.json`):

| Rule | Limit | Epoch 2 | Result |
|---|---|---|---|
| 1. Rendered pages, WER rise | mean at most 0.02, a page at most 0.25 | mean 0.0061, largest 0.067 | Pass |
| 2. Rendered pages, structure | no fewer correct and no more extra headings and tables | 42 of 42 headings, 12 of 12 tables, 0 extra, as frozen | Pass |
| 3 (old). Real pages, WER of adapted against frozen | mean at most 0.10, a page at most 0.25 | mean 0.169, row4 0.364 | Fail |
| 3 (new). Real pages, word F1 against the PDF text | drop at most 0.02 in the mean, 0.05 on a page | mean rises 0.031, largest drop 0.023 | Pass |
| 4. Readable | nothing newly truncated, unreadable or losing words | none | Pass |

Under the old rule every epoch failed (mean 0.165 to 0.192), and epoch 4 also failed rule 2. The old rule had no
correct text to compare with, so it could not tell a better reading from a worse one. DocLayNet ships the PDF's own text
for each page (`pdf_cells`), and scored against it the adapted model read the real pages better on average:

| Real validation page | F1 frozen | F1 adapted | What changed |
|---|---|---|---|
| `doclaynet-test0-row1` | 0.852 | 0.839 | a few amounts in a table lost |
| `doclaynet-test0-row4` | 0.790 | 0.884 | a paragraph the frozen model skipped is read |
| `doclaynet-test0-row5` | 0.978 | 0.955 | a few price ranges in a table lost |
| `doclaynet-test0-row6` | 0.915 | 0.982 | table rows the frozen model invented or repeated are gone |
| mean | 0.884 | 0.915 | |

So F1 fell on 2 of the 4 pages, by at most 0.023, and rose on the other 2. Kurt replaced rule 3 with the F1 rule on
2026-12-12, after this run. Its limits were set from these 4 validation pages, so this pass is not independent evidence;
the 8 real test pages, never scored by either rule, are the first fair test. The F1 ignores word order and layout, and
the PDF text can differ from what the page shows. The re-score (`probe/rescore_phase3.py`) uses the outputs saved by the
run, and the three unchanged rules give exactly the report the run recorded.

## What this does not show

- Anything about the test split, which was not touched.
- Speed or memory on other GPUs, or on a T4 with other drivers.
- That every number in a table is right: rule 2 counts a table as correct with 90% of its cells equal.
