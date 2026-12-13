# Feasibility on a Colab T4

**Decision: continue, with 4 epochs.** The first run projected 134.0 minutes against a limit of 60, so the work stopped.
Kurt then raised the limit to 105 minutes and asked for a second run to measure speed-ups. With the settings below, the
full run projects to 81.6 minutes at a peak of 11.3 GB. The second run is described under "Speed test"; the sections
before it are the first run as recorded.

_Commit ids here (`471e5e5`, `236cfdc`) belong to the build's history before publication, which was squashed into one
commit before the first push; they do not exist in this repository. The raw files named in each section are the record
of each run._

## First run

One run of `probe/probe.ipynb` at commit `471e5e5` on 2026-12-11, by Colab CLI 0.8.1 on a fresh Tesla T4 (not a browser
"Run all"). It took 13 minutes with setup. The pinned versions installed and ran; the CUDA 12.6 fallback was not needed
and stays untested. Raw values: `probe/result.json`, `probe/outputs.json`, `probe/outputs_adapted.json`.

## Results against the rules

| Rule | Measured | Result |
|---|---|---|
| Peak GPU memory at most 13 GB | 7.81 GB allocated, in the longest-page batch; 12.89 GB reserved by PyTorch | Pass |
| Both stress batches fit | Eight lines of 31 tiles; two pages of 1,536 target tokens | Pass |
| Projected full run at most 60 minutes | **134.0 minutes** | **Stop** |
| Frozen validation CER at least 0.10 | 0.616 on 20 lines | Pass |
| Training loss falls | 2.181 to 1.658; lines alone 2.452 to 1.864 | Pass |
| Validation CER falls | 0.616 to 0.635 (471 to 486 edits of 765 characters) | Recorded, not a stop |
| Pages do not get worse | 4 drawn pages: no word errors before or after, same markup, some coordinates moved by one step | Pass |
| docling-core reads the output without losing text | 25 of 25 outputs | Pass |

The CER result says little: 64 lines and 2 epochs are a small part of the full recipe, and 20 lines are few. The
untuned model often wrote English for these French lines. After tuning it wrote mostly French, but often not the words
on the line. Of the 20 lines, 9 improved, 10 got worse and 1 stayed the same.

All lines and pages took the coarse route, so the fine route has no T4 measurement.

## Where the 134 minutes go

| Part | Minutes |
|---|---|
| Training, 4 epochs | 57.0 |
| Validation scoring, once untuned and after each epoch | 36.7 |
| Test scoring, untuned and tuned | 22.5 |
| Vision features for 648 images | 14.3 |
| Setup, demonstration page, export, reload | 3.5 |

The formula counts a real page as two drawn pages. That is an assumption, not a measurement.

Two causes can be removed without changing what is learned:

- The vision pass is repeated every time the same image is scored. It takes 1.4 s of the 2.2 s per line.
- Page generation takes 15.6 s with the LoRA layers attached and 8.2 s without, for the same number of tokens. Merging
  the adapter before scoring should remove the difference.

## What each change would give

Calculated from the measured unit times. None of these runs has been made.

| Change | 4 epochs | 3 epochs | 2 epochs | 1 epoch |
|---|---|---|---|---|
| As built | 134.0 | 111.9 | 89.8 | 67.7 |
| + encode each scored image once | 123.1 | 102.8 | 82.5 | 62.1 |
| + merge the adapter before scoring | 108.8 | 91.1 | 73.4 | 55.7 |
| + check pages only for the best epoch | 100.7 | 85.7 | 70.7 | 55.7 |

- The last change keeps the selection rule: epochs are checked in order of CER until one passes retention. The figures
  assume that the first one passes.
- Fewer pages alone do not help enough: with all three changes and 24 training pages, 4 epochs take 96.7 minutes.
- Approach B (LoRA on the last 8 layers) was not measured. If training time fell to 8/28, 4 epochs with all three changes
  would take about 60 minutes. That ratio is a guess.
- Gradient checkpointing saves memory at the cost of time, and the peak leaves room. Turning it off, and grouping lines
  of similar size, may shorten training. The speed test measured both.
- The page training time included the first training step of the process, about 13 seconds of warm-up. That makes the
  134.0 minutes about 2.6 too high.

For comparison, smoldocling trained for 8 epochs and its validation CER was still falling at the last one, so cutting
epochs may cost accuracy here too.

## Speed test

One run of `probe/speed.ipynb` at commit `236cfdc` on 2026-12-11, also by Colab CLI 0.8.1 on a fresh Tesla T4. It took
18 minutes with setup and no stage failed. Raw values: `probe/speed.json`.

**Scoring.** Reading stored features gave the same tokens as scoring straight after encoding (20 of 20 lines). Merging
the adapter gave the same tokens as leaving it attached (20 of 20 lines, 4 of 4 pages). It took 9.7 s per page instead
of 14.7 s, and restoring the original weights was exact.

**Training.** Turning checkpointing off does not change the result: on the T4 the largest difference in loss was 7e-07,
and the CPU checks on a tiny model compare the gradients too. Without checkpointing, 8 lines or 2 pages no longer fit at once, so their gradients are added up over parts of 2 lines or 1 page.

| Full run, minutes | 1 epoch | 2 epochs | 3 epochs | 4 epochs | Peak of the worst batch |
|---|---|---|---|---|---|
| Scoring changes, checkpointing on | 57.5 | 74.5 | 91.4 | 108.2 | 7.8 GB |
| + lines grouped by size | 53.2 | 65.8 | 78.3 | 90.9 | 7.8 GB |
| **Scoring changes, checkpointing off (chosen)** | 51.0 | 61.2 | 71.4 | **81.6** | 11.3 GB |
| + lines grouped by size | 49.8 | 58.9 | 68.0 | 77.1 | 11.3 GB |
| float16 autocast, checkpointing off | 44.7 | 48.6 | 52.6 | 56.6 | 9.1 GB |

The estimate for training lines was 2.5% above the time measured on the same 64 lines. The 600 lines take longer per
line than those 64, because more of their random batches contain a very wide line.

Why this row:

- It fits the limit with 4 epochs and changes no gradient.
- Grouping lines saves another 4.5 minutes but changes which lines are trained together, so it is left out.
- float16 is a timing only. Its losses differed by at most 7e-04, but nothing was trained with it. Using it would change
  the precision in the spec, which is Kurt's decision.

What the 81.6 minutes assume:

- The epoch with the lowest validation CER passes the page check. Each further epoch checked adds 3.2 minutes, so the
  worst case is about 91.
- A real page counts as two drawn pages.
- Every line takes the coarse route. None took the fine route in either run; a fine line has four times as many image
  tokens and may not fit in parts of 2.

## Values for later tasks

| Name | Value |
|---|---|
| `LINE_DOCLANG` | `<doclang><text>{text}</text></doclang>` (19 of 20 outputs) |
| `BATCH_LINES` | 8, computed in parts of `PART_LINES` = 2 |
| `BATCH_PAGES` | 2, computed in parts of `PART_PAGES` = 1 |
| `LEARNING_RATE` | 1e-4 |
| `EPOCHS` | 4 |
| Gradient checkpointing | Off |
| `MAX_PAGE_TARGET` | 1,536 tokens, end token included |

The feature store would take about 10 GB of disk for the full run; the machine had 245 GB free.

**What the code must do for this estimate to hold.** The T4 runs timed pages in pairs. One page alone costs about as much
per step as two together, so scoring pages singly would take nearly twice as long. `adapt` therefore scores pages in pairs.
The test set has to be scored in pairs as well, with the adapter merged. If its images are encoded once for each model,
that adds about 3.3 minutes: about 85 minutes in total, or 95 if all four epochs need a page check. These are calculated,
not measured. A page on which the model never stops costs about 3 minutes more per check, and no estimate includes that.
