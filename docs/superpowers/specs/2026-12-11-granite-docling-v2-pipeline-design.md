# Granite Docling V2 document extraction pipeline: design

Status: **approved by Kurt on 2026-12-11**. Date: 2026-12-11. Nothing described here is built yet.

## 1. Intent

Build a DIMER pipeline for IBM's Granite Docling V2. It converts a page image to DocLang, exports Markdown, HTML and
JSON, and fine-tunes the model on handwritten lines without losing page conversion. It is a new sibling of
`smoldocling-document-extraction-pipeline`, which stays as it is.

The fleet has been paused since 2026-11-15. On 2026-12-11 Kurt lifted the pause for this repository only.

**What Kurt decided**

| Decision | Choice | Date |
|---|---|---|
| Repository | New sibling, `granite-docling-v2-document-extraction-pipeline` | 2026-12-04 |
| Scope | Inference and fine-tuning | 2026-12-04 |
| Tuning task | Belfort handwritten lines, with full pages mixed in so page conversion is kept | 2026-12-11 |
| Method | LoRA on all 28 decoder layers | 2026-12-11 |
| Test pages | Public samples | 2026-12-11 |
| Full notebook run | At most 105 minutes on a T4 (first set at 60), with the most epochs up to 4 that fit | 2026-12-11 |

Anything marked **[call]** below was chosen by the author, not by Kurt, and is open to correction.

## 2. Goals, non-goals and failure conditions

**Goals**

1. Convert one page image to DocLang, and to Markdown, HTML and JSON, through one production API.
2. Fine-tune on the same 600 / 60 / 140 Belfort lines smoldocling uses, so the two can be compared on the same test lines.
3. Measure what tuning does to page conversion on held-out pages, and report a failure when it degrades.
4. Export a small safetensors adapter that reloads against a verified base in a fresh process.
5. Run from start to finish on a free Colab T4 with **Run all**: no upload, no token, no restart.

**Non-goals**

- PDF rendering, batching and serving (vLLM, MLX, llama.cpp).
- Fine-tuning the 2B model, the vision encoder, the density router or the MTP heads.
- Reproducing IBM's benchmark scores.
- Changing smoldocling, or retiring it.
- Any use of the local GPU.

**It has failed, even if it runs, when**

- page conversion gets worse and the notebook does not say so;
- the handwriting result is presented as a benchmark rather than one seeded tutorial split;
- the notebook only works on paid Colab hardware.

## 3. Verified facts

Checked 2026-12-11 against the Hub, PyPI, the Transformers source at `v5.27.0`, and `origin/main` of the sibling and
`ml-worker` repositories.

| Fact | Value |
|---|---|
| Default model | `ibm-granite/granite-docling-v2-500m` at `5c755096c2bda47ca448794fb842f758dd959a58` |
| Optional model | `ibm-granite/granite-docling-v2-2b` at `1188de9c73d1944d15bbd03ea8691fffe9d1ac09` |
| Licence | Apache-2.0, both |
| 500M weights file | `model.safetensors`, 1,153,217,716 bytes, bf16, 543 tensors |
| 500M decoder | 28 layers, 249,618,432 parameters, hidden size 1024, context 32,768 |
| Training support | `forward` accepts `labels` and returns a loss. IBM's model card gives no fine-tuning recipe. |
| DeepStack | Image features are added after decoder layers 0, 1 and 2 |
| Density router | 500M only. It picks 64 or 256 image tokens per tile. `fine_route="auto"` works in `forward` and `generate` at 5.27.0. At 5.23.0 the caller must run the router first. |
| MTP heads | In the checkpoint under `mtp.*`; Transformers ignores them |
| Vocabulary | One token per tag, including `<handwriting>` and `<location value="N"/>` for N = 0 to 1024 |
| DocLang versions | Model card 0.9; IBM's datasets 0.10; `docling-core` 2.110.0 requires `doclang>=0.11.0,<0.12` |
| smoldocling reference | Test CER 1.439 frozen, 0.782 adapted. Page WER 0.192 before, 0.709 after, with both tables lost. |

smoldocling retrains its last eight decoder layers. It does not use LoRA.

**Not yet known**

- Whether LoRA on 28 layers fits a free T4 in memory and time.
- Whether tuning lowers CER at all. V2 may already read some of these lines.
- What markup the frozen model gives for a handwritten line.
- Whether `docling-core` 2.110.0 reads the model's output without loss.

Phase 0 measures all four before the pipeline is built. Section 6 says which results stop the work.

## 4. Approaches considered

| | A. Retrain the last 8 layers | B. LoRA, last 8 layers | **C. LoRA, all 28 layers (chosen)** |
|---|---|---|---|
| Trained parameters | about 71M | about 2M | 7,110,656 |
| Adapter, float32 | about 280 MB | about 8 MB | about 28 MB |
| Reuse across steps | Vision and the first 20 layers | Vision and the first 20 layers | Vision only |
| Trade-off | Closest to smoldocling; highest risk to pages | Fastest, safest for pages; least capacity | Most room to adapt among the LoRA options; slowest |

B was the author's recommendation. Kurt chose C. If C does not pass Phase 0, the work stops and the numbers go back to
Kurt. The builder does not switch to A or B on its own.

## 5. Design

### 5.1 Repository

It follows the sibling's layout: `src/`, `tests/`, `tools/`, `tutorials/`, `weights/`, `docs/`, `MODEL_CARD.md`,
`README.md`, `STATUS.md`. The package is `granite_docling_v2_document_extraction_pipeline`.

| File in `src/` | Responsibility |
|---|---|
| `pipeline.py` | Staging and verifying weights, `convert`, `transcribe`, `evaluate` |
| `doclang.py` | Prompt building, DocLang to text, element counts, export through `docling-core` |
| `adaptation.py` | Vision-feature cache, LoRA training, epoch selection, retention check |
| `artifact.py` | Adapter export, manifest, verification, reload |
| `samples.py` | Belfort lines, rendered pages, splits, BYOD loader |
| `metrics.py` | CER, WER, element counts |

smoldocling keeps most of this in one 55 KB `pipeline.py`. **[call]** This repository splits it, because C adds training
code that needs its own tests.

Declared metadata: topology `PACKAGE`, capability mode `GRADIENT-ADAPTATION`, artifact class `ADAPTER`, format
`peft_adapter`. Lifecycle starts at `scaffold` and moves to `candidate` only when the evidence exists.

Target specs, as on `ml-worker` `main`: NOTEBOOK 3.1, PIPELINE 1.2, ARTIFACT 2.0, MODEL_ASSET 1.2, MODEL_CARD 1.2,
DATASET 1.1, RELEASE_VERIFICATION 1.1, DIMER_CONTRACT 1.1.

### 5.2 Dependencies

**[call]** Python 3.12, `transformers==5.27.0`, `peft==0.22.0`, `docling-core==2.110.0`, `doclang` within `>=0.11,<0.12`.
Phase 0 fixes the exact torch, torchvision and `huggingface-hub` pins. Transformers 5.27.0 needs `huggingface-hub>=2.4`,
so the sibling's 1.32.0 pin cannot be reused.

The fleet target is Transformers 5.20.2. The V2 card asks for 5.23.0 or newer, so this repository is an exception, and
its README says so.

`peft` and `docling-core` are new compared with the sibling. `peft` gives a standard adapter format and is already used
in eight fleet repositories. `docling-core` is IBM's own DocLang reader; writing another would duplicate it.

### 5.3 Inference

```python
pipe = GraniteDoclingV2Pipeline.from_pretrained()            # 500M, verified snapshot
page = pipe.convert(image)                                    # full page
page = pipe.convert(image, tasks=["table", "formula"])        # only these elements
page["doclang"], page["text"], page["truncated"], page["route"]
pipe.export(page, "outputs/page")                             # .md, .html, .json
pipe = GraniteDoclingV2Pipeline.from_pretrained(variant="2b") # inference only
```

- **Prompts:** callers pass task names; the pipeline builds the exact prompt. Allowed tasks are `ocr`, `table`,
  `formula`, `picture`, `code`, `layout` and `detailed`. Free text is refused, because the model does not support it.
- **Decoding:** greedy, special tokens kept. `truncated` is true when the token budget ran out.
- **Routing:** `auto` by default on the 500M; callers may force `coarse` or `fine`. The result names the route used. The
  2B has no router, so forcing a route on it is refused.
- **Precision [call]:** float32 on CPU and T4.
- **Export failure:** if `docling-core` cannot parse the output, `export` raises an error that names the problem and
  leaves the raw DocLang available. It never writes a partial file.
- **Weights:** the pinned revision only, each file checked by SHA-256 before loading, no fallback to another revision.
  The weights themselves are not committed.
- `adapt` on the 2B is refused.

### 5.4 Data

**Handwritten lines.** The sibling's Belfort sample, with the same revision, row-group digests, seed 42 and split: 600
train, 60 validation, 140 test. `SAMPLE_DIGEST` must equal the sibling's `b7e1dd68…`; a test checks this. Licence: MIT.

**Rendered pages [call].** A seeded generator draws report pages with Pillow. Each has a heading, paragraphs and at least
one table, and the generator writes the correct DocLang from the same layout data. Split: 48 train, 12 validation, 12
test. No page text, table content or layout template is shared between splits. The font ships in the repository under an
open licence and is pinned by digest, because a Pillow font change altered smoldocling's drawn pages in November 2026.

Rendered pages are cleaner than real scans. Passing the retention check therefore shows that tuning did not break clean
page conversion. It does not show that real documents are unaffected, and the model card and notebook must say so.

The tuning pages come from the same generator as the test pages, so they share its style. That is why the next group is
needed.

**Real pages [call].** Twelve public pages that are never trained on: 4 for validation, 8 for test, with tables and
headings among them. The first candidate source is DocLayNet v1.2, pinned by revision and digest. Its licence must be
read and recorded first; if it does not allow this use, another openly licensed source replaces it. No labels are
needed, because the check compares the adapted model with the frozen model on the same page.

**Demonstration page.** IBM's sample page, `docling_technical_report_p1.png`, is converted and exported without a score.

### 5.5 Fine-tuning

- **Trained:** rank-16 LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj` in all 28
  decoder layers: 7,110,656 parameters. The target is matched by the full path `model.text_model.layers.N.`, because
  the vision encoder may use the same module names.
- **Frozen:** everything else. A test lists the trainable names and fails on any other.
- **Cache:** the frozen vision encoder and connector run once per image. Their outputs, including the three DeepStack
  features, are stored on the CPU and reused every epoch. A test checks that the cached and uncached losses agree.
- **Route:** training uses the route the router picks for each image, the same one inference uses.
- **Prompts [call]:** lines use the text-only prompt, `<doclang> [<ocr>]`, in training, scoring and `transcribe`. Pages
  use the full-page prompt, `<doclang>`. smoldocling used one prompt for both, so lines and pages competed for it.
- **Line target:** the markup the frozen model most often writes for a validation line under that prompt, with the
  transcript as its text. If no form covers at least half of the non-empty outputs, the target is
  `<doclang><text><handwriting>` + transcript + `</handwriting></text></doclang>`.
- **Page target:** the generator's DocLang, in the form the frozen model writes. The model is not trained towards a newer
  DocLang version.
- **Loss:** the model's own loss on the assistant turn only; prompt and image tokens are masked.
- **Batches:** lines and pages go in separate batches, because their lengths differ widely. Every epoch contains all 600
  lines and all 48 pages, in seeded order.
- **Starting values [call]:** LoRA alpha 32, no dropout, AdamW, learning rate 1e-4, 4 epochs. Phase 0
  confirmed them and turned gradient checkpointing off: the gradients are the same and training is faster. A batch of 8
  lines or 2 pages is computed in parts of 2 lines or 1 page, and the gradients are added up. If a part does not fit in
  memory, it is halved. The final values are recorded in the artifact.
- **Scoring during a run:** each scored image is encoded once and its features are reused. The adapter is merged into the
  decoder weights for scoring and the original weights are put back exactly afterwards. Phase 0 measured identical
  output with the adapter merged and attached.
  Validation pages are decoded two at a time, in the same pairs for the original and the adapted model, as Phase 0 timed
  them. `convert`, `convert_batch`, `transcribe` and `evaluate` merge a loaded adapter in the same way while they decode.
- **Selection:** the trained epoch with the lowest validation CER among those that pass the retention check on the
  validation pages. Epochs are checked in order of CER, lowest first, and the checking stops at the first pass. If none passes, the trained epoch with the lowest CER is kept and the run is marked as failing
  retention. The untuned model is reported as epoch 0 but can never be selected, so a run cannot pass by exporting an
  adapter that does nothing. smoldocling does allow epoch 0 to win; this is a deliberate difference.
- **Failure:** any exception during training removes the adapter and leaves the original model in place.

The adapter can be switched on or off per request. With it off, output must be token-for-token equal to the original
model, and a test checks this.

### 5.6 Evaluation

**Handwriting, on the 140 test lines.** Corpus CER is the main metric. WER, exact matches, truncated count and hypothesis
length are also reported. The comparison has four rows: empty output, a constant word, the frozen model and the adapted
model. smoldocling's recorded numbers are quoted as a separate recorded run, not as a result of this notebook.

**Page retention, on 12 rendered and 8 real test pages.** The adapter is switched on for every page, which is the harder
case. The check passes only when all four hold:

1. on rendered pages, mean WER against the known text rises by no more than 0.02, and on no single page by more than 0.25;
2. on rendered pages, the number of correct headings and tables found is no lower than with the frozen model, and the
   number of extra ones is no higher;
3. on real pages, the bag-of-words F1 of the output against the page's PDF text (the text layer DocLayNet ships in
   `pdf_cells`) drops by no more than 0.02 in the mean and by no more than 0.05 on any single page; each page keeps at
   least half and at most double the headings and the tables that the frozen model found (two are always allowed);
4. no page in either group is newly truncated, newly unreadable by `docling-core`, or loses more words in it than before.

The limits for single pages, extra elements and half to double were added by Kurt on 2026-12-11, before any trained model
was scored, because the first version of the rules let a page without its body text pass. The check still does not
promise that every number in a table is right: a table counts as correct with 90% of its cells equal.

Rule 3 was replaced on 2026-12-12, after the Phase 3 validation run, by Kurt's decision. It used to measure change,
not accuracy: mean WER between the adapted and frozen outputs at most 0.10, and at most 0.25 on a page. That rule
failed the run (mean 0.169) although, scored against the PDF text, the adapted model's mean F1 on the 4 validation
pages rose (0.884 frozen, 0.915 adapted); it fell on 2 of the 4 pages, by at most 0.023. The F1 rule and its limits were set from those 4 validation pages only; the 8
real test pages have never been scored. Word order and layout are not in the F1, so rule 3 still leans on the
heading and table counts for structure. The notebook shows the pages that changed most.
The other limits are **[calls]**. They are fixed before the first scored run and are not changed afterwards to
make a run pass.

**Test data stays unseen.** Development runs, including the Phase 3 T4 run, score validation data only. The test lines
and test pages are first scored by the finished notebook in Phase 5.

**When results are bad.** A failed retention check, or no CER improvement, does not stop the notebook. It is printed
plainly, written to the results file and recorded in the adapter manifest. A failed retention check blocks any move to
`candidate`. No CER improvement does not, but the model card must lead with it.

After a failed retention check in Phase 5, the repository stays at `scaffold` and the result goes to Kurt. A new attempt
needs his yes, a changed recipe chosen on validation data, and new test pages: a new generator seed and different real
pages. The failed result stays on record. The 140 test lines stay the same, so the card states how many times they have
been scored.

### 5.7 Artifact

The adapter is a folder holding `adapter_model.safetensors`, `adapter_config.json` and a manifest. The manifest records
the base model and revision, the base weight digest, file sizes and digests, training settings, the sample digest, the
metrics and the retention result. It contains no training images or text.

Export writes to a staging folder, verifies it, then publishes it. Reload happens in a new process, against a freshly
verified base, and must reproduce the recorded transcripts exactly. A wrong base, missing file or changed byte is
refused. No pickle file is written or read.

### 5.8 Notebook

One notebook, `tutorials/granite_docling_v2_document_extraction_colab.ipynb`. Kind `TUTORIAL`, profile `E2E`, mode
`GUIDED`. It is generated by `tools/build_notebook.py`, and CI fails if the notebook and generator disagree.

The default path: set up → verify the model → convert a public page and export it → load lines and pages → score the
frozen model → fine-tune → score again → check retention → export → reload in a fresh process → summary.

- The environment is a `uv` environment installed from a hash-locked file, so no restart is needed.
- Bring-your-own-data is off by default. It accepts a zip or folder of line images with `transcripts.csv`, and runs the
  full tuning path. A refused input gives one clear message and no traceback.
- The notebook states that uploaded files are processed on Colab.
- The 2B appears only in an optional, off-by-default cell for inference.

The fleet spec also recommends a closing section that loads an adapter from an earlier release. That needs a published
release asset, so it cannot be in the first version. **[call]** It is a follow-up after the first recorded run.

## 6. Phases

| Phase | Delivers | Finished when |
|---|---|---|
| 0. Feasibility on a Colab T4 | A throwaway probe and a short results note | The limits below are met, or Kurt has decided what to do |
| 1. Inference | Weights, `convert`, `export`, CPU tests | Offline tests pass; a real page converts and exports on CPU |
| 2. Data and metrics | Lines, page generator, metrics | `SAMPLE_DIGEST` matches; generated DocLang survives a `docling-core` round trip |
| 3. Fine-tuning and artifact | `adapt`, retention check, export, reload | Tests pass on a tiny random model; a T4 run with the real one completes and passes retention on validation pages |
| 4. Notebook and documents | Notebook, model card, README, status | Validator and CI checks pass locally |
| 5. Evidence | Recorded Colab runs: default path, refused input, and one 2B page conversion | All recorded; the first two against the exact notebook blob |

**Finish line [call]: `candidate`**, the same status as smoldocling. `STATUS.md` lists what `release` would still need: a
browser run of the bring-your-own-data path with accepted input through tuning (NOTEBOOK REL12), and DIMER serving
integration.

If Phase 3 fails retention on the validation pages, the work pauses there and the result goes to Kurt before the notebook
is written.

**Phase 0 limits [call].** On a free Colab T4: peak GPU memory at or below 13 GB, and a projected full notebook run at or
below 105 minutes. The limit was 60 until Kurt raised it on 2026-12-11. smoldocling's takes about 27. The probe uses 64 training lines, 8 training pages, 20 validation lines
and 4 validation pages. It never touches the test split.

| Phase 0 result | What happens |
|---|---|
| Memory or time limit missed | Stop. Kurt chooses: fewer epochs, fewer pages, or approach B |
| Frozen CER on the validation lines below 0.10 | Stop. There is little to gain, so the task goes back to Kurt |
| Training loss does not fall | Stop and find the cause; the training code is wrong or the recipe is unusable |
| Loss falls but validation CER does not | Continue. 64 lines are too few to judge; it is recorded |
| Pages get worse in the probe | Continue, and record it. Phase 3 decides, with the full page mix |
| DocLang round trip loses content | Try the newest older `docling-core` that reads it. If none does, add a small tested converter before `docling-core`. If that cannot be done without loss, stop and ask Kurt |

The model's own output is the reference in a version conflict.

## 7. Constraints

- GPU work runs on Colab or Kaggle. Local runs are CPU only, with `CUDA_VISIBLE_DEVICES=-1`.
- Creating the GitHub repository, pushing, opening a PR, merging and publishing each need Kurt's explicit yes.
- Secret scanning before any push is the author's job while Gate 0 is disabled.
- There is no Codex subscription, so independent review uses `relay-reviewer` or `delegate --route agy`. Only public
  content may go to `agy`.
- The notebook-regeneration rule applies: merge commits, never squash, so the recorded commit reaches `main`.

## 8. Risks

| Risk | Response |
|---|---|
| C is too slow or too large for a T4 | Phase 0 measures it before anything else is built |
| Tuning damages pages, as in smoldocling | Pages in the training mix, a fixed retention check, and an adapter that can be switched off |
| The frozen model already reads the lines well, so there is little to gain | Phase 0 stops below a frozen CER of 0.10 **[call]** |
| Tuning keeps the generator's pages but damages real ones | Eight real test pages that are never trained on |
| Belfort lines were in V2's training data | It cannot be ruled out, so the card and notebook disclose it |
| DocLang version mismatch | Round-trip test in Phase 0, then in CI |
| Transformers 5.27.0 is four days old | Exact pin, hash lock and a regression test on recorded outputs |

## 9. Left to the builder

Internal function names, test organisation, page-generator visuals, plots, cache file format, batch sizes within the
Phase 0 limits, and notebook wording within the fleet writing standard.
