# T4 feasibility probe

Throwaway code that decides whether the pipeline gets built. It loads Granite Docling V2 500M on one Colab T4,
tunes a LoRA on 64 handwritten lines and 8 drawn pages, and records what that costs and what changes.

| File | Purpose |
|---|---|
| `probe.py` | The probe. Needs a CUDA GPU and refuses to start without one |
| `build_probe_notebook.py` | Writes `probe.ipynb`, which carries `probe.py` and runs it |
| `smoke.py` | CPU check of the probe's functions on a tiny random model. No weights needed |

## Run it

1. Check locally: `CUDA_VISIBLE_DEVICES=-1 python probe/smoke.py`.
2. Rebuild the notebook after any change to `probe.py`: `python probe/build_probe_notebook.py`.
3. Run `probe.ipynb` on a Colab T4. It installs the pins into a separate `uv` environment and runs the probe there
   as a subprocess, because the Colab kernel has already loaded its own packages.
   Output can stay silent for several minutes while a stage runs, so give the Colab CLI a long `--timeout`.
4. Download `result.json`, `outputs.json`, `outputs_adapted.json` and `probe.log` from `/content`, then stop the
   runtime.

The JSON files are rewritten after every stage. If a run fails, `stage` names the step and `error` holds the
traceback; the values from earlier stages are kept.

## Read `result.json`

- **Measured:** `unit_seconds`, `stage_seconds`, `setup_seconds`, `peak_*`, losses, CER. The GPU queue is drained
  before every clock read.
- **Projected:** only keys with `projected` in the name. `projected_minutes` is the plan's formula applied to
  `unit_seconds`. The fresh-process reload was not run; its time is the sum of the import, verify and load times
  measured at the start. Feature files are dropped from the page cache after each use, so training times include
  disk reads; the full store would not fit in RAM.
- **Memory** is in decimal GB. `peak_gpu_gb` is the most memory held by tensors; `peak_gpu_reserved_gb` is what
  PyTorch had taken from the GPU, which is closer to what `nvidia-smi` shows. Two extra batches count towards both,
  because the probe's own lines and pages may miss the worst case:
  - `heaviest_line_batch`: the eight of the 600 training lines with the most image tokens plus target tokens. If the
    router used the fine route for any line, all eight use it. `fine` counts the lines on that route.
  - `longest_page_batch`: drawn pages whose targets are repeated up to 1,536 tokens, the cap for the full run. It uses
    the fine route if any page did.

  Each reports `fits`. If it is `false`, the batch failed even one sample at a time: treat that as a stop, whatever
  the peak says.
- **`batch_lines` and `batch_pages`** are the training sizes that fitted; `inference_batch_*` are the sizes for
  transcription. After an out-of-memory error the size is halved and the step is repeated. `oom_events` lists each
  case. The failed attempt is left out of the times, and also out of the peaks unless it was already at size one.
- **`unit_time_batch`** is the batch size behind `train_line` and `train_page`. If the size was reduced after some
  steps were timed, one more pass is timed at the final size and replaces the earlier value; `retimed` keeps the old
  one. If that pass runs out of memory, `retimed` holds an `error`, the earlier time stays, and `unit_time_batch`
  differs from `batch_lines` or `batch_pages`: the projection then describes a batch size that does not fit.
- **If `retimed` is present and the peak is above 13 GB, read `peak_gpu_gb_by_stage`.** The peak may belong to a
  larger batch than the one reported.
- **`loss_first_epoch` and `loss_last_epoch`** are means over samples, lines and pages together. Page targets are the
  frozen model's own output, so their loss starts low; `loss_lines_first_epoch` and `loss_lines_last_epoch` show the
  handwriting alone. `training` holds every step.
- **`cached_generation_matches_official_path`** compares cached features with the model card's recipe on one line for
  each route that occurs.
- **`page_targets_cut`** counts the probe's page targets that were cut to the 1,536-token cap.
- **`frozen_cer_validation` and `cer_after`** are total character edits over total reference characters on 20
  validation lines, with markup removed.
- **`doclang_roundtrip`** is `ok` when docling-core reads the output and keeps every non-space character. It does not
  compare structure or positions.

`outputs.json` holds the frozen model's raw DocLang and is a fixture for later tasks. `outputs_adapted.json` holds the
same lines and pages after tuning.

The probe checks the sibling's `SAMPLE_DIGEST`, which covers all 800 lines, then drops the 140 test lines. It never
scores or prints them.

## Speed test

The first run projected 134 minutes against a limit of 60. The owner has since raised the limit for the full run to
105 minutes. `speed.py` measures what shortens the run, in one more T4 run.
It imports `probe.py` and uses the same model, data, prompts and settings.

| File | Purpose |
|---|---|
| `speed.py` | The speed test. Needs a CUDA GPU |
| `speed.ipynb` | Carries `probe.py` and `speed.py`, written by `build_probe_notebook.py`. Stops after 40 minutes |
| `speed_smoke.py` | CPU check: `CUDA_VISIBLE_DEVICES=-1 python probe/speed_smoke.py`. Add check names to run only those |

Download `speed.json` and `speed.log` from `/content`. A failure in one of the comparisons is recorded in `errors`
and the later stages still run, but the notebook ends with an error. `error` means that the run itself stopped.

- **Measured:** `unit_seconds`, `stored_features`, `merged_adapter`, `variants`, `first_run_training_repeated`.
  Generation times include reading the features from disk, unless the name says `straight_after_encoding`.
- **Calculated:** `epoch_estimates`, `estimator_check` and `projection`. `projection.minutes_by_epochs` is the summary;
  `projection.units` says for each time whether it comes from this run, from the first run or is assumed.
- **`merged_adapter`:** `largest_difference_after_restoring` must be 0. A merge goes into a copy of the weights, and
  the originals are put back. Merged and attached outputs may differ in a few tokens, because the sums are rounded
  differently; `lines_agreement` and `pages_agreement` show where.
- **`variants`:** `typical` is the warm-up step on the most common line size; its time is not used. `worst_case` is the
  first run's heaviest line batch and longest page batch. `batch` is the size used for all `steps`. If it is below 8
  lines or 2 pages, the gradients are added up over `parts`, so the optimiser step stays the same.
- **The 13 GB limit:** a variant counts only with an allocated peak (`peak_gpu_gb`) of at most 13 GB. A batch above that
  is halved and run again, even if it raised no error; `over_limit` keeps the rejected steps. If one sample at a time is
  still too much, the variant has no projection, and `projection.missing` gives the reason.
- **`training_batches`:** a timed line batch has only lines with the same tile count. `different_lines` says how many
  different ones there were; below 8, lines were repeated
  with the target text of other lines of about that width.
- `peak_gpu_reserved_gb` is comparable only for `typical` and `worst_case`, which start with an empty cache.
- **`no_checkpointing_fp16`** is a timing only. If its loss is text such as `nan`, or `finite_gradients` is false, the
  step was timed but would not have trained anything.
- **`estimator_check`:** `same_64_lines` compares like with like: the first run's own 16 line batches. The 600 lines
  are wider on average, so `random_order_all_lines` should come out somewhat above the first run's time per line.
- **`first_run`** in the projection keeps that run's page training time, which includes about 13 seconds for the first
  training step of the process. All other scenarios leave it out.

## Full-size run

`phase3.py` trains with the installed package and its defaults on all 600 lines and 48 pages, saves the adapter and
checks it on **validation data only**. The test lines and pages stay unseen until the finished tutorial scores them.

| File | Purpose |
|---|---|
| `phase3.py` | The run. `--device cpu` is for the smoke test in `tests/test_phase3.py` |
| `build_phase3_notebook.py` | Builds the wheel and writes `phase3.ipynb`, which carries it. `--check` compares |
| `phase3.ipynb` | Stops itself after 150 minutes. Needs a T4 |
| `run_phase3_colab.sh` | One run with the Colab CLI, in WSL. Give it the digest of the approved notebook |
| `rescore_phase3.py` | Scores the saved page outputs of a `phase3.json` again with today's retention check, on the CPU |

Rebuild the notebook after any change to `src/`, `pyproject.toml`, `phase3.py` or `tools/reload_check.py`. A test fails
until that is done. It is skipped once `docs/phase3-result.md` exists, because the notebook is then evidence of a run.

In `phase3.json`, `stages` has the seconds and memory peaks of every stage, `adapt` is the record of the training, and
`errors` has a list of the errors of each stage that failed. Everything is measured except the `calculated_...` values
under `estimate`, which are left out when a stage they need failed. The summary at the end of the log shows every
check that should agree with `adapt` or with the committed page digest, and marks a difference with DIFFERS; a
difference does not change the exit code.

## Longer tuning

`longer.py` trains like the tutorial, with the 24 replay pages, but takes `--epochs` (default 8) and `--lr`
(default 1e-4), to see on **validation data only** whether more epochs keep lowering the validation CER while
the retention check on the validation pages holds. It reuses `phase3.py` for the recorder, the progress callback
and the time limit (`--max-minutes`, default 230). It does not save the adapter or run the reload check. The
rule it was run against and its result, an 8-epoch run on 2026-12-13 that kept epoch 4, are in
`docs/longer-tuning.md`; the raw files are in `longer-run/`.

| File | Purpose |
|---|---|
| `longer.py` | The run. `--device cpu` is for the smoke test in `tests/test_longer.py` |
| `build_longer_notebook.py` | Builds the wheel and writes `longer.ipynb`, which carries it, `longer.py` and `phase3.py`. `--check` compares |
| `longer.ipynb` | Stops itself after 240 minutes. Needs a T4 |

`longer.json` has the validation CER of every epoch (`adapt.history`), the kept epoch and the retention report of
each epoch checked, the seconds and memory peaks of every stage, `minutes`, `peak_gpu`, the settings, and the
version and `module_sha256` of the package that ran. Every finished epoch is printed as one JSON line beginning
`{"longer_epoch":`. The last cell prints `longer.json` between the tutorial's `results.json` marker lines with its
SHA-256, so `python tools/extract_results.py <executed.ipynb> longer.json` cuts it out of an executed notebook.
