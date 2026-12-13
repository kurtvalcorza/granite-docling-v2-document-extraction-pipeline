# Longer tuning: 8 epochs on validation data

**Decision: keep the tutorial at 4 epochs and learning rate 1e-4.** With 8 epochs, the lowest validation CER was
still at epoch 4. After epoch 4 the training loss kept falling while the validation CER rose, so the adapter overfits
the 600 training lines after epoch 4. A higher learning rate or a schedule would not fix that, and the planned second stage
(the same 4-epoch budget with learning rate 2e-4, and with a cosine schedule) did not run. Only validation data was
scored; the test split is untouched.

## Why it was run

In the 2026-12-13 recorded tutorial run, the validation CER of the 4 epochs went 0.6345 (before tuning), 0.6801,
0.6638, 0.6361, 0.5811, and it was still falling at epoch 4. The question was whether more epochs, or a different
learning rate in the same time, would give a lower CER without failing retention or the 105-minute limit.

The rule, written before the run: a second stage runs only if the lowest validation CER of the 8 epochs is at epoch 6
or later **and** is at least 0.02 below that run's epoch-4 value. A tutorial change would need the same margin, retention held
on validation pages, and at most 105 minutes.

## The run

One run of `probe/longer.ipynb` (git blob `8c829b5e47bfa40470568d6bd009db39660cd5ae`) at commit `9098e96` on
2026-12-13 from 14:35 to 16:34 UTC, by Colab CLI 0.7.5 on a fresh Tesla T4 with 13.6 GB of RAM and 2 CPUs (not a
browser "Run all"). It ran `adapt` with `--epochs 8 --lr 1e-4` and every other setting at the tutorial's value: LoRA
rank 16, seed 42, 600 training lines, 71 training pages and 23 replay pages (one of 24 was dropped, as in the
tutorial run). The serial suite released the session and checked that it was gone.

Raw results, byte for byte, in `probe/longer-run/`:

| File | SHA-256 |
|---|---|
| `longer.json` | `af228c00df70c7b02c25577249cc10a99426a5adf49d7b568c120af8dcea7086` |
| `longer_9098e96_colab-cli-t4.ipynb` | `b3f2be6fafedbbf61243a1ecfccc7b0aed480506d4041a7d125d595c7cd0d1a3` |
| `run_summary.json` | `3deae4b173a84768c07ed5357e7ca991fb48fb85ebb761d8e1aeb421359fc066` |

`longer.json` was recovered from the executed notebook with `tools/extract_results.py`, which checks it against the
SHA-256 the notebook printed.

## The curve

| Epoch | Validation CER | Training loss, lines | Training loss, pages |
|---|---|---|---|
| 0 (before tuning) | 0.6345 | | |
| 1 | 0.6801 | 2.0667 | 0.0917 |
| 2 | 0.6638 | 1.5928 | 0.0572 |
| 3 | 0.6361 | 1.1909 | 0.0503 |
| **4** | **0.5811** | 0.8066 | 0.0377 |
| 5 | 0.6255 | 0.5212 | 0.0290 |
| 6 | 0.7669 | 0.3361 | 0.0229 |
| 7 | 0.6634 | 0.2295 | 0.0175 |
| 8 | 0.6724 | 0.1518 | 0.0170 |

Epochs 0 to 4 give the same validation CER, to every printed digit, as the 2026-12-13 tutorial run
(`docs/execution-evidence/2026-12-13-default/results.json`, `adapt.history`); the losses agree to about seven
digits. The first 4 epochs of an 8-epoch run are therefore the tutorial's 4 epochs.

The lowest CER is at epoch 4, which is before the rule's epoch 6, so the second stage did not run. Validation has 60 lines, so the CER
moves by several hundredths between neighbouring epochs. The jump at epoch 6 is one value, but epochs 5, 7 and 8 all
lie above epoch 4 too.

## Other measurements

| Measurement | Value |
|---|---|
| Kept epoch | 4 |
| Retention on validation pages, epoch 4 | passed: rendered mean WER rise 0.0015 (limit 0.02), structure 42 of 42 headings and 12 of 12 tables, real-page mean F1 drop -0.0161 (limit 0.02), worst page 0.0205 (limit 0.05) |
| One epoch with replay | 10.7 to 10.9 minutes |
| Whole run | 118.5 minutes by the notebook's timer, 119.0 by the suite |
| Peak GPU memory | 11.27 GB allocated (epoch 1), 13.86 GB reserved (page check) |

An 8-epoch tutorial would also take about 43 more minutes and break the 105-minute limit, whatever its CER.
