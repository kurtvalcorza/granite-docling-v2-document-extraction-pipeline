# Real-page replay: design

Status: proposed 2026-12-13, waiting for Kurt's approval. Approach and results.json capture chosen by Kurt on 2026-12-13.

## Why

The recorded run of 2026-12-12 (`docs/release-verification.md`) improved the handwriting lines (test CER 0.7739 frozen,
0.6956 adapted) but failed the retention check on the real test pages. The `real_text` rule measured a mean word-F1 drop
of 0.0216 against a limit of 0.02, and page `doclaynet-test3-row12` dropped 0.0535 against 0.05. The drawn-page rules
held with a wide margin. Training sees handwriting lines and drawn pages, but no real page, so nothing during tuning
holds real-page output in place. The 4 real validation pages improved, so the epoch check could not see the drift.

## Goal

Tuning learns the handwriting lines while leaving real-page conversion where the frozen model has it. The default path
should then pass all four retention rules on the test pages, and the card should be able to name a checked
`results.json`.

Non-goals:
- Changing the retention rules or their limits.
- Using a test page, real or drawn, for training or for choosing anything.
- Changing the rank, the learning rate, the epochs or the layers.

Anti-goal: a pass reached by looking at the test pages. The 8 real test pages and the 12 drawn test pages stay unread
until the final scoring, as now.

## The change

1. **Replay pages.** 24 new real pages are pinned from DocLayNet v1.2, at the same revision, from the first row groups
   of the test shards already used (0, 3, 4). Each is pinned with its SHA-256 and text SHA-256 like the existing pins,
   using `tools/pick_real_pages.py`. They are a new split, `replay`. No replay page may share a source document
   (`document`) with a validation or test pin, so that pages of the same report don't sit on both sides. The pages are
   looked at one by one, as the existing pins were, and recorded in `docs/DATA.md`.
2. **Targets are the frozen model's own output.** Before tuning, the frozen 500M converts each replay page with the
   same prompt, greedy decoding and 4096-token budget as `convert`. That DocLang becomes the page's training target.
   A page is dropped, and the drop is printed, when its frozen output is truncated, does not parse, has no text, or
   fails `check_targets` (longer than `MAX_PAGE_TARGET`, 1536 tokens, or holding a foreign control token). Fewer than
   16 usable pages stops the run with one line. No label is needed, and none is taken from DocLayNet.
3. **Training mix.** The replay pages join the drawn training pages in the `pages` group. The loss, the batching and the
   epoch selection stay as they are. `results.json` and the adapter manifest record the ids of the replay pages used
   (`pages`), the list of ids of the pages dropped (`dropped`), and a digest of their targets.
4. **results.json is printed.** The last cell that writes `results.json` prints it verbatim between two marker lines,
   followed by its SHA-256. Recording a run then means cutting the text between the markers from the executed
   notebook, writing it to `docs/execution-evidence/<run>/results.json`, and checking the SHA-256. This works the same
   for a browser run and a Colab CLI run. The validator is unchanged: it checks the recorded file as before.

## Cost and limits

- Run time: the 2026-12-12 run took 89 minutes by the notebook's own timer, against a spec limit of 105. The frozen
  pre-pass adds about 4 minutes (about 10 s a page), and the larger page group adds an estimated 5 to 8 minutes over
  four epochs. The calculated total is about 98 to 101 minutes. If the builder's calculation from the recorded stage
  times exceeds 100 minutes, the replay set drops to 16 pages; it is not raised above 24.
  - Superseded on 2026-12-13: the rule above is kept for the record but no longer applies. The builder's calculation
    from the recorded stage times came to about 99.6 to 102.5 minutes by the notebook's timer (about 101 to 104 with
    installation), above the 100-minute trigger. Kurt decided on 2026-12-13 to keep all 24 replay pages rather than
    drop to 16. The estimate is calculated, not measured; the spec limit of 105 minutes is unchanged.
- Memory: replay pages are the same size class as the real validation pages, which already run on the T4.
- Download: the pages come from the shards and row groups already read, so no new shard is opened.
- The 140 test lines are scored a second time. The card says how many times they have been scored, as it already
  promises.

## Checks

- Offline tests: replay pins load and match their digests (with a fake opener); no replay document is also a
  validation or test document; the targets are the frozen output, and truncated or unparseable outputs are dropped;
  fewer than 16 usable pages refuses; the test split is never read before final scoring; the printed `results.json`
  round-trips to the same bytes and SHA-256.
- The notebook is rebuilt with `tools/build_notebook.py`, and `--check`, the validator and the full suite pass.
- One recorded default-path run on a Colab T4, on acct1 when it is free and with Kurt's yes. If retention holds and
  the printed `results.json` checks out, the card names it, the status moves to `candidate`, and the refused-input run
  is repeated against the new notebook blob. If retention still fails, the status stays `scaffold` and the result goes
  to Kurt with no further tuning.

## Left to the builder

How the replay split is stored in `REAL_PAGE_PINS`, which DocLayNet rows are picked (the picking tool's rules, plus the
document rule above), the marker text, and test names.
