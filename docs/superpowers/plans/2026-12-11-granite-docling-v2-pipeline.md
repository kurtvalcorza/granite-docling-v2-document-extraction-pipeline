# Granite Docling V2 Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a DIMER pipeline that converts page images to DocLang with IBM Granite Docling V2 and fine-tunes the 500M model on handwritten lines without losing page conversion.

**Architecture:** A `PACKAGE`-topology Python package holds all logic; one generated Colab notebook embeds it. Fine-tuning is LoRA over all 28 decoder layers, with the frozen vision features computed once and passed back through the model's own `mm_encoder_outputs` argument. A throwaway T4 probe runs first and can stop the project.

**Tech Stack:** Python 3.12, PyTorch, Transformers, PEFT, docling-core, Pillow, pytest, ruff, `uv`, Google Colab T4.

**Spec:** `docs/superpowers/specs/2026-12-11-granite-docling-v2-pipeline-design.md`. Read it with this plan; "spec §" below refers to it.

## Global Constraints

- Pins: `torch==2.14.0`, `torchvision==0.29.0`, `transformers==5.27.0`, `peft==0.22.0`, `docling-core==2.110.0`, `doclang==0.11.0`, `safetensors==0.8.0`, `numpy==2.5.3`, `pillow==13.0.0`, `huggingface-hub==2.7.0`, `pyarrow==25.0.1`; dev `pytest==8.4.2`, `ruff==0.16.6`. Checked 2026-12-11: these resolve together for Python 3.12 on Linux. Not yet installed or run.
- 500M: `ibm-granite/granite-docling-v2-500m` at `5c755096c2bda47ca448794fb842f758dd959a58`. 2B: `ibm-granite/granite-docling-v2-2b` at `1188de9c73d1944d15bbd03ea8691fffe9d1ac09`.
- Precision is float32 on CPU and T4. Decoding is greedy with `skip_special_tokens=False`.
- No local GPU. Every local Python command runs with `CUDA_VISIBLE_DEVICES=-1`.
- Weights are git-ignored, loaded from a verified snapshot only, with no fallback revision. No pickle file is read or written.
- The 140 test lines and all test pages are never scored before Task 13.
- Commits are local. **Gate A** (any Colab run), **Gate B** (creating the GitHub repository, pushing, opening a PR) and **Gate C** (merging) each need Kurt's explicit yes when reached.
- Line length 110; ruff rules `E, F, I, UP, B, SIM`, as in the sibling.
- "Sibling" means `origin/main` of `../smoldocling-document-extraction-pipeline` (a sibling checkout). Read it with `git show origin/main:<path>`; its checkout is on an old branch.

## Review Focus

1. A transcript containing `&`, `<` or a DocLang tag: it must be escaped in the training target, never turned into a control token. (Task 4)
2. Output cut off by the token budget: `export` must say the budget ran out, not only that XML is invalid. (Task 4)
3. A blank page, for which the model returns `<doclang></doclang>`: conversion and export succeed with empty text. (Task 4)
4. A transparent, palette or EXIF-rotated image: it is converted as a viewer shows it, on white. (Task 5)
5. Calling `adapt` twice: the second run starts from the original model, not the first adapter. (Task 9)

## File Structure

| File | Responsibility |
|---|---|
| `src/granite_docling_v2_document_extraction_pipeline/__init__.py` | Public names only |
| `…/pipeline.py` | Variants, snapshot staging and verification, loading, `convert`, `transcribe`, `evaluate` |
| `…/doclang.py` | Prompts, escaping, DocLang to text and structure, export |
| `…/metrics.py` | CER, WER, baselines, page structure matching, retention report |
| `…/samples.py` | Belfort lines, line validation, splits, BYOD loader |
| `…/pages.py` | Page generator, real pages, demonstration page |
| `…/adaptation.py` | LoRA setup, feature store, training, epoch selection |
| `…/artifact.py` | Adapter export, manifest, verification, reload |
| `probe/` | Phase 0 probe and its result; not imported by anything |
| `tools/`, `tutorials/`, `weights/`, `docs/`, `tests/` | As in the sibling |

The spec puts pages in `samples.py`. They get their own file here because the sibling's `samples.py` is already about 460 lines.

---

## Phase 0: feasibility

### Task 1: T4 feasibility probe

**Files:**
- Create: `probe/probe.py`, `probe/build_probe_notebook.py`, `probe/README.md`, `.gitignore`, `.gitattributes`
- Create after the run: `probe/result.json`, `probe/outputs.json`, `docs/feasibility.md`

**Interfaces:**
- Produces `probe/result.json` with: `peak_gpu_gb`, `peak_ram_gb`, `feature_store_gb_projected`, `projected_minutes`, `frozen_cer_validation`, `loss_first_epoch`, `loss_last_epoch`, `cer_after`, `line_forms` (form to count), `line_routes`, `doclang_roundtrip` (name to `"ok"` or the error), `batch_lines`, `batch_pages`, `versions`.
- Produces `probe/outputs.json`: raw frozen DocLang as `{"pages": {name: doclang}, "lines": {id: doclang}}`, for the sample page, 4 rendered pages and 20 validation lines. Tasks 4 and 7 use it as a fixture.

- [ ] **Step 1: Start the local repository**

Run `git init -b main` in the project folder, copy the sibling's `.gitignore` and `.gitattributes`, commit the spec and this plan, then `git switch -c build/initial-pipeline`. No remote is added.

- [ ] **Step 2: Write `probe/probe.py`**

One script, run top to bottom, that writes both JSON files. It does this in order:

1. Install nothing; print versions; load the 500M at the pinned revision in float32.
2. Convert IBM's `docling_technical_report_p1.png` and 4 simple drawn pages with the prompt `<doclang>`. Save the raw output.
3. Load the sibling's Belfort split. Transcribe the first 20 **validation** lines with `<doclang> [<ocr>]`, batch 8. Record CER, route and form. A *form* is the tag sequence with text and `<location/>` tags removed.
4. Pass every saved output through `DocLangDocDeserializer().deserialize_str(text, repair_unescaped_text=True)` and compare the text before and after.
5. Train rank-16 LoRA on all 28 layers with 64 training lines and 8 drawn pages for 2 epochs, features cached. Page targets are the frozen model's own outputs: this measures cost, not page quality.
6. Score the 20 lines and 4 pages again. Write the projection.

Two memory rules the probe must use, because the full build will:
- Call the model with `logits_to_keep=K`, where `K` is the longest target plus one, on left-padded batches. Full logits would need about 5 GB for one dense page (133,800 vocabulary entries × about 10,000 positions × 4 bytes).
- Store features on disk, one safetensors file per image. A wide line can need about 20 MB on the fine route, so 600 lines might not fit in Colab's RAM.

Projected minutes, from measured unit times:

```
setup + demo page
+ cache(600 lines + 48 pages)
+ epochs × (train 600 lines + train 48 pages)
+ (epochs + 1) × (score 60 lines + 12 rendered + 4 real pages)
+ 2 × (score 140 lines + 12 rendered + 8 real pages)
+ export + fresh-process reload + (6 lines + 1 page)
```

Use 4 epochs. A real page counts as two rendered pages.

- [ ] **Step 3: Check it without a GPU**

Run: `python -m py_compile probe/probe.py && python probe/build_probe_notebook.py && python -c "import json,ast; [ast.parse(''.join(c['source'])) for c in json.load(open('probe/probe.ipynb'))['cells'] if c['cell_type']=='code' and not ''.join(c['source']).startswith('%')]"`
Expected: exit 0. The notebook embeds the script and installs the pins in its first cell.

- [ ] **Step 4: GATE A. Ask Kurt, then run once on a free Colab T4**

Use the Colab CLI in `NVIDIA-Container` as user `kurt` (see the `colab-cli-serial-test-suite` skill for setup and session rules). Its suite script needs a pushed commit, so call `colab new`, `colab exec -f`, download both JSON files, and `colab stop` directly. Confirm `colab sessions` lists nothing afterwards.

- [ ] **Step 5: Write `docs/feasibility.md` and decide**

| Result | Action |
|---|---|
| `peak_gpu_gb` > 13 or `projected_minutes` > 105 (60 until Kurt raised it on 2026-12-11) | **Stop.** Give Kurt the numbers and three options: fewer epochs, fewer pages, approach B |
| `frozen_cer_validation` < 0.10 | **Stop.** Task goes back to Kurt |
| `loss_last_epoch` ≥ `loss_first_epoch` | **Stop** and find the cause |
| CER does not fall, or pages get worse | Continue; record it |
| Round trip loses content | Try the newest older `docling-core` that reads it; then a small converter in `doclang.py`; if neither is lossless, **stop** |

The note also fixes these values for later tasks: `LINE_DOCLANG`, `BATCH_LINES`, `BATCH_PAGES`, `EPOCHS`, `LEARNING_RATE`. `LINE_DOCLANG` is the most frequent form if it covers at least half of the non-empty outputs; otherwise `<doclang><text><handwriting>{text}</handwriting></text></doclang>`. If the chosen form has location tags, each takes the median value seen at that position.

- [ ] **Step 6: Commit**

`git add probe docs .gitignore .gitattributes && git commit -m "Add T4 feasibility probe and result"`

**Tasks 2 to 13 start only if Step 5 says continue.**

Result, 2026-12-11: continue with 4 epochs, after a second T4 run for speed. The values are in `docs/feasibility.md`.

---

## Phase 1: inference

### Task 2: Package skeleton and CI

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `README.md` (stub), `STATUS.md`, `.github/workflows/ci.yml`, `src/…/__init__.py`, `tests/conftest.py`
- Test: `tests/test_package.py`

**Interfaces:**
- Produces: the importable package; the `forbid_model_imports` fixture, copied from the sibling's `tests/conftest.py` with `peft` and `docling_core` added to the blocked set.

- [ ] **Step 1: Write the failing test**

```python
def test_import_is_light(forbid_model_imports):
    import granite_docling_v2_document_extraction_pipeline as pkg
    assert pkg.__version__ == "0.1.0"

def test_declared_pins():
    deps = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]["dependencies"]
    assert {"transformers==5.27.0", "peft==0.22.0", "docling-core==2.110.0", "doclang==0.11.0"} <= set(deps)
    assert all("==" in d for d in deps)
```

- [ ] **Step 2: Run it.** `pytest tests/test_package.py -v`. Expected: FAIL, module not found.
- [ ] **Step 3: Create the files.** Use the sibling's `pyproject.toml` and `ci.yml` with the pins above (no `torchaudio`) and the Apache-2.0 licence. `STATUS.md` declares lifecycle `scaffold`, topology `PACKAGE`, capability mode `GRADIENT-ADAPTATION`, artifact class `ADAPTER`. CI runs ruff and pytest; Task 12 adds the notebook steps.
- [ ] **Step 4: Create `.venv` with `uv venv --python 3.12` and install with `uv pip install -e ".[dev]"` using the CPU torch index.** Expected: exit 0. Run the test: PASS.
- [ ] **Step 5: Commit** `"Add package skeleton and CI"`.

### Task 3: Verified snapshots

**Files:**
- Create: `src/…/pipeline.py`, `tools/stage_snapshot.py`, `weights/granite-docling-v2-500m/dimer-base-manifest.json`, `weights/granite-docling-v2-2b/dimer-base-manifest.json`, `docs/WEIGHTS.md`
- Test: `tests/test_snapshot.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Variant: key: str; model_id: str; revision: str; license: str; has_router: bool; trainable: bool`
  - `VARIANTS: dict[str, Variant]` with keys `"500m"` and `"2b"`
  - `default_weights_dir(variant: str = "500m") -> Path`
  - `verify_snapshot(path=None, *, variant="500m") -> dict[str, Any]`
  - `stage_missing_files(path=None, *, variant="500m", allow_download=False, downloader=None) -> list[str]`
  - `weight_digest(root: Path) -> str`

- [ ] **Step 1: Write the failing tests.** Port the sibling's snapshot tests from `tests/test_pipeline.py`, and add:

```python
def test_variants():
    assert VARIANTS["500m"].revision == "5c755096c2bda47ca448794fb842f758dd959a58"
    assert VARIANTS["2b"].revision == "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"
    assert VARIANTS["500m"].has_router and not VARIANTS["2b"].has_router
    assert VARIANTS["500m"].trainable and not VARIANTS["2b"].trainable

def test_one_changed_byte_is_refused(tiny_snapshot):
    flip_last_byte(tiny_snapshot / "model.safetensors")
    with pytest.raises(ValueError, match="model.safetensors: sha256"):
        verify_snapshot(tiny_snapshot)

def test_wrong_variant_manifest_is_refused(tiny_snapshot):
    with pytest.raises(ValueError, match="modelId"):
        verify_snapshot(tiny_snapshot, variant="2b")
```

- [ ] **Step 2: Run.** Expected: FAIL, `VARIANTS` not defined.
- [ ] **Step 3: Implement**, starting from the sibling's `verify_snapshot`, `stage_missing_files`, `_hub_download` and `_sha256`, with the constants moved into `Variant`.
- [ ] **Step 4: Stage the 500M** with `tools/stage_snapshot.py`, which downloads every file at the pinned revision, hashes the raw bytes and writes the manifest. Check `model.safetensors` is 1,153,217,716 bytes. For the 2B, write the manifest from Hub metadata for the weights file (size and LFS SHA-256) and hash the small files; do not download the 2B weights locally.
- [ ] **Step 5: Run the tests.** Expected: PASS. Also `python -c "…verify_snapshot()"` on the real 500M: returns with no error.
- [ ] **Step 6: Commit** the manifests and small config and tokenizer files. Confirm `git status` shows no `.safetensors`. Message: `"Pin and verify model snapshots"`.

### Task 4: DocLang helpers

**Files:**
- Create: `src/…/doclang.py`
- Test: `tests/test_doclang.py`, `tests/fixtures/frozen_outputs.json` (copied from `probe/outputs.json`)

**Interfaces:**
- Produces:
  - `TASKS = ("ocr", "table", "formula", "picture", "code", "layout", "detailed")`
  - `build_prompt(tasks: Sequence[str] | None = None) -> str`
  - `escape_text(text: str) -> str`
  - `clean_output(decoded: str) -> str` (removes the trailing `<|end_of_text|>` and whitespace)
  - `doclang_to_text(doclang: str) -> str`
  - `@dataclass class Structure: headings: list[str]; tables: list[list[list[str]]]; counts: dict[str, int]`
  - `structure(doclang: str) -> Structure`
  - `to_document(doclang: str) -> DoclingDocument`, raising `DocLangParseError`, also when none of the page's text survives
  - `lost_text(doclang: str, document: DoclingDocument) -> str`: the page text docling-core dropped, `""` when none. `export_document` warns with it.
  - `export_document(doclang: str, stem: str | Path, *, truncated: bool = False) -> dict[str, Path]`
  - `LINE_DOCLANG: str` (from Task 1), `line_target(text: str) -> str`

- [ ] **Step 1: Write the failing tests**

```python
def test_prompt_forms():
    assert build_prompt() == "<doclang>"
    assert build_prompt(["ocr"]) == "<doclang> [<ocr>]"
    assert build_prompt(["table", "formula"]) == "<doclang> [<table>, <formula>]"

@pytest.mark.parametrize("bad", [["translate"], ["<table>"], [], ["ocr", "ocr"], "ocr"])
def test_prompt_refuses(bad):
    with pytest.raises(ValueError, match="tasks"):
        build_prompt(bad)

def test_transcript_markup_is_escaped():
    target = line_target("A & B <table> <|end_of_text|>")
    assert "<table>" not in target and "<|end_of_text|>" not in target
    assert doclang_to_text(target) == "A & B <table> <|end_of_text|>"

def test_blank_page_exports(tmp_path):
    files = export_document("<doclang></doclang>", tmp_path / "blank")
    assert sorted(p.suffix for p in files.values()) == [".html", ".json", ".md"]
    assert doclang_to_text("<doclang></doclang>") == ""

def test_truncated_output_names_the_budget(tmp_path):
    with pytest.raises(DocLangParseError, match="token budget"):
        export_document("<doclang><text>half a sen", tmp_path / "cut", truncated=True)
    assert list(tmp_path.iterdir()) == []

def test_table_grid():
    s = structure("<doclang><table><ched/>Name<ched/>Qty<nl/><fcel/>Rice<fcel/>12<nl/></table></doclang>")
    assert s.tables == [[["Name", "Qty"], ["Rice", "12"]]]

def test_real_outputs_round_trip(frozen_outputs):
    for name, doclang in frozen_outputs["pages"].items():
        assert to_document(doclang).export_to_markdown().strip(), name
```

- [ ] **Step 2: Run.** Expected: FAIL, import error.
- [ ] **Step 3: Implement.** `to_document` calls `DocLangDocDeserializer().deserialize_str(text, repair_unescaped_text=True)`. `export_document` builds all three strings first, then writes, so a failure leaves no file. Merged table cells (`<lcel/>` and similar) become empty strings in the grid.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `"Add DocLang prompts, parsing and export"`.

### Task 5: Loading, `convert` and `transcribe`

**Files:**
- Modify: `src/…/pipeline.py`
- Create: `tests/tiny.py`
- Test: `tests/test_convert.py`, `tests/test_model_backed.py`

**Interfaces:**
- Consumes: Tasks 3 and 4.
- Produces:
  - `GraniteDoclingV2Pipeline.from_pretrained(device=None, weights_dir=None, allow_download=False, variant="500m")`
  - `.convert(image, *, tasks=None, route="auto", max_new_tokens=4096, use_adapter=True) -> dict` with keys `doclang, text, truncated, route, new_tokens, prompt, image_size, model_id, model_revision, adapted`
  - `.convert_batch(images, *, tasks=None, route="auto", max_new_tokens=4096, batch_size=1, use_adapter=True) -> list[dict]`, same keys
  - `.transcribe(images, *, max_new_tokens=192, batch_size=8, use_adapter=True) -> list[dict]`, always with the `ocr` task
  - `.export(result, stem) -> dict[str, Path]`
  - `.model`, `.processor`, `.device`, `.variant`, `.adapter: dict | None`
  - `prepare_image(image) -> PIL.Image.Image`
  - `tests/tiny.py: tiny_pipeline() -> GraniteDoclingV2Pipeline`: a seeded random `GraniteDoclingForConditionalGeneration` with 4 text layers, text hidden size 64, 3 vision layers with DeepStack taps at `[0, 1, 2]`, a density router, and the real processor and vocabulary.

- [ ] **Step 1: Write the failing tests**

```python
def test_refusals_before_model_imports(forbid_model_imports):
    with pytest.raises(ValueError, match="route"):
        check_request(variant="2b", tasks=None, route="fine", max_new_tokens=10)
    with pytest.raises(ValueError, match="max_new_tokens"):
        check_request(variant="500m", tasks=None, route="auto", max_new_tokens=0)

def test_images_are_shown_as_a_viewer_would():
    rgba = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    assert prepare_image(rgba).getpixel((0, 0)) == (255, 255, 255)
    assert prepare_image(with_exif_rotation(Image.new("RGB", (40, 20)), 6)).size == (20, 40)

def test_result_contract(tiny):
    r = tiny.convert(page(), max_new_tokens=5)
    assert r["new_tokens"] <= 5 and r["route"] in {"coarse", "fine"} and r["adapted"] is False
    assert r["truncated"] is (r["new_tokens"] == 5 and not r["ended"])

def test_batch_equals_single(tiny):
    images = [page(width=400), page(width=1600)]
    assert [r["doclang"] for r in tiny.transcribe(images, max_new_tokens=8, batch_size=2)] == \
           [r["doclang"] for r in tiny.transcribe(images, max_new_tokens=8, batch_size=1)]
```

`ended` (bool) is also a result key: true when the model wrote `<|end_of_text|>`. A run that ends exactly on the budget is not truncated.

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `check_request(*, variant, tasks, route, max_new_tokens) -> str` (returns the prompt) and the methods above. Build inputs with `processor.apply_chat_template` and `processor(...)`, left-padded. For `auto` on the 500M pass `fine_route="auto"` to `generate`, and read the route from `model.model.get_image_features(..., fine_route="auto").fine_route_mask` computed once and passed in as `mm_encoder_outputs`. With `"auto"` the prompt grows inside `generate`, so cut the new tokens at the **expanded** prompt length. For the 2B, always coarse; `check_request` refuses any `route` other than `auto` on it.
- [ ] **Step 4: Run.** Expected: PASS on CPU.
- [ ] **Step 5: Run the real model once on CPU.** `pytest tests/test_model_backed.py -m model_backed`, skipped when weights are absent. It converts IBM's sample page, exports it, and checks: not truncated, at least one heading, Markdown not empty. It also compares the loaded `lm_head.weight` with the tensor stored in the file or the tied embedding, whichever the checkpoint has.
- [ ] **Step 6: Commit** `"Add page conversion and line transcription"`.

---

## Phase 2: data and metrics

### Task 6: Handwritten lines and line metrics

**Files:**
- Create: `src/…/samples.py`, `src/…/metrics.py`
- Modify: `src/…/pipeline.py` (`evaluate`)
- Test: `tests/test_samples.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces, with the sibling's signatures: `fetch_sample_dataset`, `validate_dataset`, `split_dataset`, `check_split_disjoint`, `load_byod_dataset`, `dataset_digest`, `image_digest`, `ocr_metrics`, `empty_baseline`, `constant_baseline`, `normalise_text`, `edit_distance`, `word_error_rate`.
- Produces: `.evaluate(records, *, batch_size=8, max_new_tokens=192, use_adapter=True) -> dict`: `ocr_metrics` plus `hypotheses`, `truncated`, `mean_hypothesis_chars`, `adapted`.

- [ ] **Step 1: Port the sibling's tests** for these functions, unchanged except for imports. Add `assert SAMPLE_DIGEST == "b7e1dd684691a0eedb63a609311f4964e7732e5c1a8d254fe4e1293a8cd0964d"`, and a network-marked test that `dataset_digest` over the fetched splits equals it.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Copy `samples.py` and `metrics.py`** from the sibling. Change imports and the docstring's reference to DocTags. Keep every pin.
- [ ] **Step 4: Run, including the network test once.** Expected: PASS, split 600 / 60 / 140.
- [ ] **Step 5: Commit** `"Add Belfort sample and line metrics"`.

### Task 7: Rendered and real pages

**Files:**
- Create: `src/…/pages.py`, `assets/fonts/DejaVuSans.ttf`, `assets/fonts/DejaVuSans-Bold.ttf`, `assets/fonts/LICENSE_DEJAVU`, `tools/pick_real_pages.py`, `docs/DATA.md`
- Test: `tests/test_pages.py`

**Interfaces:**
- Consumes: `structure`, `doclang_to_text`, `escape_text`; `tests/fixtures/frozen_outputs.json` for the model's page conventions.
- Produces:
  - `@dataclass(frozen=True) class Page: id: str; image: Image.Image; doclang: str | None; group: str; layout: str | None; source: str`
  - `build_rendered_pages(seed: int = 42) -> dict[str, list[Page]]` with 48 `train`, 12 `validation`, 12 `test`
  - `fetch_real_pages(cache_dir=None) -> dict[str, list[Page]]` with 4 `validation`, 8 `test`, `doclang=None`
    (since Task 11b each also has `reference_text`, its PDF text; `Page` gained that last field, default `None`)
  - `fetch_demo_page(cache_dir=None) -> Page`
  - `font_path(bold: bool = False) -> Path`, `FONT_DIR: Path`, `pages_digest(pages) -> str`, `PAGES_DIGEST: str`, `REAL_PAGE_PINS: tuple[dict, ...]`

Decisions:
- **Page size and layouts:** 850 × 1100, 12 layouts: 8 for training, 2 for validation, 2 for test. Sentence and table vocabularies are separate lists per split.
- **Font:** DejaVu from matplotlib `v3.11.2`, SHA-256 `3fdf69ca…1e0d22` (regular) and `b184b89e…aef167` (bold). `font_path` uses the repository file, and otherwise downloads the same file from matplotlib's pinned tag and checks the same digest. The notebook needs the second route, because it may not fetch files from this repository (NOTEBOOK ST3 and ST4).
- **Real pages:** DocLayNet v1.2 at `0daf93102e2efce76c3e11a274a5e0d0969391d3`, licence CDLA-Permissive-1.0, read by range request. Only the first row group of test shards 0, 3 and 4 is read: about 117 MB of images. Checked 2026-12-11: they hold usable pages from 12 financial reports, 9 government tenders, and 5 laws or manuals. `pick_real_pages.py` takes, in row order, the first 4 pages per shard that have both a table (category 9) and a section header (category 8), each from a different source document. Shard 0 gives validation; shards 3 and 4 give test. No document type is shared between validation and test.

- [ ] **Step 1: Write the failing tests**

```python
def test_splits_share_nothing(pages):
    for key in (lambda p: p.layout, lambda p: doclang_to_text(p.doclang), lambda p: image_digest(p.image)):
        seen = [{key(p) for p in pages[s]} for s in ("train", "validation", "test")]
        assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])

def test_every_page_has_heading_and_table(pages):
    for p in chain.from_iterable(pages.values()):
        s = structure(p.doclang)
        assert s.headings and s.tables

def test_pages_are_reproducible(pages):
    assert pages_digest(pages) == PAGES_DIGEST == pages_digest(build_rendered_pages())

def test_generated_doclang_round_trips(pages):
    for p in pages["validation"]:
        md = to_document(p.doclang).export_to_markdown()
        assert all(h in md for h in structure(p.doclang).headings)

def test_generator_uses_the_models_own_tags(pages, frozen_outputs):
    assert tag_names(pages["train"][0].doclang) <= tag_names("".join(frozen_outputs["pages"].values()))

def test_changed_font_is_refused(font_copy, monkeypatch):
    flip_last_byte(font_copy / "DejaVuSans.ttf")
    monkeypatch.setattr(pages_module, "FONT_DIR", font_copy)
    with pytest.raises(ValueError, match="DejaVuSans.ttf: sha256"):
        font_path()
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement the generator.** Draw and serialise from one list of elements, so the image and DocLang cannot disagree. Boxes use the `<location value="N"/>` order and scale found in the fixture.
- [ ] **Step 4: Run `pick_real_pages.py`** and record each page's shard, row, source document and image SHA-256 in `REAL_PAGE_PINS`. **Look at all 12 pages.** Replace any that is not readable text or repeats a document, and note the replacement in `docs/DATA.md` with both licences.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `"Add rendered and real page sets"`.

### Task 8: Page metrics and the retention check

**Files:**
- Modify: `src/…/metrics.py`
- Test: `tests/test_retention.py`

**Interfaces:**
- Consumes: `structure`, `doclang_to_text`, `to_document`, `lost_text`, `Page`, and `convert` results.
- Produces:
  - `RENDERED_WER_RISE = 0.02`, `REAL_WER_CHANGE = 0.10`, `PAGE_WER_CHANGE = 0.25` (one page, both groups; added
    2026-12-11 with the limits on extra and lost headings and tables, see spec 5.6)
  - Changed 2026-12-12 (Task 11b): `real_change` and `REAL_WER_CHANGE` were replaced by `real_text`, word F1 against
    the PDF text with `REAL_F1_DROP = 0.02` and `PAGE_F1_DROP = 0.05`; `PAGE_WER_CHANGE` is for rendered pages only.
  - `match_structure(reference: str, output: str) -> dict[str, int]` with `headings_correct, headings_total, headings_extra, tables_correct, tables_total, tables_extra`
  - `retention_report(rendered: Sequence[tuple[Page, dict, dict]], real: Sequence[tuple[Page, dict, dict]]) -> dict`; tuples are (page, frozen result, adapted result). Keys: `passed: bool`, `rules: list[dict]` (4 entries with `name, passed, value, limit`), `pages: list[dict]`.

A heading is correct when its normalised CER against an unused reference heading is at most 0.10. A table is correct when row and column counts match and at least 90% of cells are equal after normalising.

- [ ] **Step 1: Write the failing tests**

```python
def test_identical_outputs_pass(): assert retention_report(same_rendered, same_real)["passed"]

@pytest.mark.parametrize("case, rule", [
    ("wer_rises_0.021", "rendered_wer"),
    ("one_heading_lost", "rendered_structure"),
    ("one_table_lost", "rendered_structure"),
    ("real_wer_0.101", "real_change"),
    ("real_page_loses_every_table", "real_change"),
    # real_change is now real_text (Task 11b, 2026-12-12): F1 against the PDF text, see spec 5.6
    ("newly_truncated", "readable"),
    ("newly_unparseable", "readable"),
    ("newly_lossy", "readable"),
])
def test_each_rule_fails_alone(case, rule):
    report = retention_report(*CASES[case])
    assert not report["passed"]
    assert [r["name"] for r in report["rules"] if not r["passed"]] == [rule]

def test_limits_are_inclusive():
    assert retention_report(*CASES["wer_rises_0.020"])["passed"]
    assert retention_report(*CASES["real_wer_0.100"])["passed"]

def test_page_bad_before_tuning_is_not_blamed_on_tuning():
    assert retention_report(*CASES["truncated_before_and_after"])["passed"]
```

`CASES` lives in the test file and is built from short synthetic pages.

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** A page is readable when it is not truncated, `to_document` accepts it and `lost_text` is empty. Compare rates with a `1e-9` tolerance. When the frozen real output is empty, WER change is 0 if the adapted output is empty too, otherwise 1.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `"Add page retention check"`.

---

## Phase 3: fine-tuning and artifact

### Task 9: LoRA training

**Files:**
- Create: `src/…/adaptation.py`
- Modify: `src/…/pipeline.py` (`adapt`, `remove_adapter`, `use_adapter` handling)
- Test: `tests/test_adaptation.py`

**Interfaces:**
- Consumes: Tasks 4 to 8.
- Produces:
  - `LORA_TARGETS = r"model\.text_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"`
  - `LORA_PARAMETERS = 7_110_656`, `RANK = 16`, `ALPHA = 32`
  - `lora_config() -> peft.LoraConfig` with `lora_dropout=0.0`, `bias="none"`
  - `@dataclass class Example: id: str; image: Image.Image; prompt: str; target: str; group: str`
  - `class FeatureStore: add(example) -> None; batch(ids) -> dict; bytes_on_disk: int; close()`
  - `batch_loss(model, batch: dict) -> torch.Tensor`
  - `EPOCHS = 4`, `LEARNING_RATE = 1e-4`, `BATCH_LINES = 8`, `BATCH_PAGES = 2`, `PART_LINES = 2`, `PART_PAGES = 1`
  - `merged_adapter(model)`, a context manager: the adapter is merged inside it and the original weights are back, bit for bit, after it, also after an error
  - `select_epoch(cer: dict[int, float], pages_pass: Callable[[int], bool]) -> tuple[int, bool]` returning (epoch, retention passed)
  - `.adapt(train, val, *, pages=None, real_pages=None, epochs=EPOCHS, lr=LEARNING_RATE, seed=42, progress=None) -> dict`
  - `.remove_adapter() -> None`

- [ ] **Step 1: Write the failing tests**

```python
def test_parameter_count_matches_spec():
    q, kv, mlp = 16*(1024+1024), 16*(1024+256), 16*(1024+2048)
    assert 28 * (2*q + 2*kv + 3*mlp) == LORA_PARAMETERS

def test_only_decoder_lora_is_trainable(tiny):
    start_lora(tiny)
    names = [n for n, p in tiny.model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ".text_model.layers." in n for n in names)
    assert {int(re.search(r"layers\.(\d+)", n)[1]) for n in names} == set(range(4))

@pytest.mark.parametrize("route", ["coarse", "fine"])
def test_cached_loss_equals_uncached(tiny, route):
    assert cached_loss(tiny, route) == pytest.approx(uncached_full_model_loss(tiny, route), abs=1e-5)

def test_prompt_and_image_tokens_are_masked(tiny):
    batch = store_batch(tiny)
    assert decode(batch["labels"][batch["labels"] != -100]) == target_text + "<|end_of_text|>"

def test_adapter_off_is_the_original_model(tiny):
    before = tiny.transcribe(lines)
    tiny.adapt(train, val, epochs=1)
    assert tiny.transcribe(lines, use_adapter=False) == before

def test_second_run_starts_from_the_original(tiny):
    a = tiny.adapt(train, val, epochs=1, seed=1); b = tiny.adapt(train, val, epochs=1, seed=1)
    assert a["history"] == b["history"]

def test_failure_restores_the_original(tiny):
    before = tiny.transcribe(lines)
    with pytest.raises(RuntimeError, match="boom"):
        tiny.adapt(train, val, epochs=2, progress=raise_on_epoch(1))
    assert tiny.adapter is None and tiny.transcribe(lines) == before

def test_epoch_selection():
    checked = []
    def pages_pass(epoch): checked.append(epoch); return epoch in {1, 3}
    assert select_epoch({0: .5, 1: .9, 2: .3, 3: .8}, pages_pass) == (3, True)   # epoch 0 never wins; 2 fails retention
    assert checked == [2, 3]                                  # lowest CER first, and it stops at the first pass
    assert select_epoch({0: .5, 1: .4, 2: .3}, lambda epoch: False) == (2, False)

def test_parts_give_the_same_gradients(tiny):
    assert_close(gradients(tiny, part=8), gradients(tiny, part=2))

def test_merging_changes_nothing_after_it(tiny):
    before, attached = base_weights(tiny), tiny.transcribe(lines)
    with merged_adapter(tiny.model): assert tiny.transcribe(lines) == attached
    assert all(torch.equal(a, b) for a, b in zip(before, base_weights(tiny), strict=True))

def test_scored_images_are_encoded_once(tiny, count_vision_calls):
    tiny.adapt(train, val, epochs=2)
    assert count_vision_calls.per_image == 1

def test_2b_is_refused():
    with pytest.raises(ValueError, match="500m"): pipeline_stub(variant="2b").adapt(train, val)
```

Histories are compared without their timing fields.

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement the feature store.** For each image: ask the router once, call the processor with that route, run `model.model.get_image_features` under `no_grad`, and save `pooler_output` plus the three DeepStack tensors to one float32 safetensors file in a temporary folder. `batch` rebuilds `GraniteDoclingImageFeaturesOutput` with per-image lists, as the model expects, and the model is called with `mm_encoder_outputs={"image": …}` and no `pixel_values`.
- [ ] **Step 4: Implement `batch_loss`.** Left-pad, pass `attention_mask`, `logits_to_keep=K` and `labels[:, -K:]`, and return the model's own loss.
- [ ] **Step 5: Implement `adapt`.** Attach with `peft.get_peft_model`, which injects the LoRA layers into the base model in place. Keep `.model` pointing at that base model, so paths such as `model.model.get_image_features` stay valid; keep the PEFT wrapper separately for `disable_adapter()` and `unload()`. Use AdamW with no weight decay, gradient clipping at 1.0, and no gradient checkpointing. Compute each batch in parts of `PART_LINES` or `PART_PAGES`, weighting every part by its target tokens, so the gradients equal those of the whole batch. If a part runs out of GPU memory, halve it and repeat the batch; at one sample, raise. Each epoch visits every line and page once, in separate batches, in one seeded order. After each epoch, score the validation lines from stored features with the adapter merged. After the last epoch, run the retention check on the 12 rendered and 4 real validation pages for the epoch with the lowest CER, and go on to the next lowest only if it fails. Keep each epoch's LoRA tensors in CPU memory (about 28 MB) and restore the selected one. `pages` and `real_pages` default to Task 7's sets, so bring-your-own-data runs also get the retention check.
- [ ] **Step 6: Run.** Expected: PASS on CPU.
- [ ] **Step 7: Commit** `"Add LoRA fine-tuning with retention check"`.

### Task 10: Adapter artifact

**Files:**
- Create: `src/…/artifact.py`
- Modify: `src/…/pipeline.py` (`save_artifact`, `from_artifact`)
- Test: `tests/test_artifact.py`

**Interfaces:**
- Consumes: `.adapter`, `weight_digest`, `VARIANTS`.
- Produces:
  - `.save_artifact(output_dir, *, results: Mapping | None = None) -> Path`
  - `GraniteDoclingV2Pipeline.from_artifact(artifact_dir, *, device=None, weights_dir=None, allow_download=False)`
  - `verify_artifact(path, *, base_sha256: str) -> dict`
  - `tools/reload_check.py ARTIFACT EXPECTED_JSON`: run in a new process; exits 0 only when transcripts are identical
  - Manifest keys: `artifactSpec` `"2.0"`, `format` `"peft_adapter"`, `formatVersion` `1`, `artifactClass` `"ADAPTER"`, `producer`, `baseModel` (`id`, `revision`, `weightSha256`), `files`, `training`, `sampleDigest`, `results`, `retention`, `retainedData` (both values `false`)

- [ ] **Step 1: Write the failing tests**

```python
def test_contents(saved):
    assert sorted(p.name for p in saved.iterdir()) == ["adapter_config.json", "adapter_model.safetensors", "manifest.json"]

def test_config_names_the_hub_model_not_a_local_path(saved):
    cfg = json.loads((saved / "adapter_config.json").read_text("utf-8"))
    assert cfg["base_model_name_or_path"] == "ibm-granite/granite-docling-v2-500m"
    assert cfg["revision"] == "5c755096c2bda47ca448794fb842f758dd959a58"

@pytest.mark.parametrize("damage, message", [
    (flip_weights_byte, "sha256"), (delete_weights, "missing"), (other_base, "base"),
    (add_pickle_file, "unexpected file"), (path_escape_in_manifest, "path"),
])
def test_refuses_damage_before_loading_a_model(saved, damage, message, forbid_model_imports):
    with pytest.raises(ValueError, match=message):
        GraniteDoclingV2Pipeline.from_artifact(damage(saved))

def test_failed_retention_is_recorded(saved_failing):
    assert manifest(saved_failing)["retention"]["passed"] is False

def test_reload_in_a_new_process(saved, expected_json):
    assert subprocess.run([sys.executable, "tools/reload_check.py", saved, expected_json]).returncode == 0

def test_interrupted_export_leaves_nothing(tiny_adapted, tmp_path, break_second_write):
    with pytest.raises(OSError): tiny_adapted.save_artifact(tmp_path / "a")
    assert not (tmp_path / "a").exists()
```

Each `damage` function returns a damaged copy of the saved folder.

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Write to a sibling temporary folder, run `verify_artifact` on it, then rename. `from_artifact` verifies the manifest before importing torch, then verifies the base, then loads the adapter with PEFT.
- [ ] **Step 4: Run.** Expected: PASS. Then run the full suite and ruff: exit 0 for both.
- [ ] **Step 5: Commit** `"Add verified adapter export and reload"`.

### Task 11: Phase 3 run on a T4

**Files:**
- Create: `probe/phase3.ipynb` (generated), `docs/phase3-result.md`

**Interfaces:**
- Consumes: the built wheel from Tasks 2 to 10.
- Produces: the go or no-go for Phase 4.

- [ ] **Step 1: Build the wheel** with `uv build --wheel` and generate a notebook that uploads and installs it, trains on the full 600 lines and 48 pages, scores **validation data only**, exports, and reloads in a new process.
- [ ] **Step 2: Prove the test split is untouched.** A test asserts the notebook source contains neither `["test"]` nor `['test']`.
- [ ] **Step 3: GATE A. Ask Kurt, then run it** as in Task 1, Step 4.
- [ ] **Step 4: Write `docs/phase3-result.md`**: CER per epoch, the four retention rules, peak memory, minutes, reload result.
- [ ] **Step 5: Decide.** If retention fails on the validation pages, or the run exceeds 13 GB or 105 minutes, **stop and take it to Kurt**. Otherwise continue.
- [ ] **Step 6: Commit** `"Record full-size T4 training run"`.

---

## Phase 4: notebook and documents

### Task 12: Notebook, documents and checks

**Files:**
- Create: `tools/build_notebook.py`, `tools/notebook_template.py`, `tools/validate_release_assets.py`, `tutorials/granite_docling_v2_document_extraction_colab.ipynb`, `tutorials/requirements-colab.lock.txt`, `tutorials/README.md`, `MODEL_CARD.md`, `docs/release-verification.md`
- Modify: `README.md`, `STATUS.md`, `.github/workflows/ci.yml`
- Test: `tests/test_notebook_parity.py`, `tests/test_notebook_content.py`, `tests/test_worker_colab_stubs.py`

**Interfaces:**
- Consumes: the whole public API.
- Produces: form fields `USE_BYOD = False`, `BYOD_PATH = ''`, `RUN_2B = False`; outputs under `outputs/`: `results.json`, `predictions.csv`, `retention.csv`, `page.md`, `page.html`, `page.json`, `adapter/`.

- [ ] **Step 1: Copy the generator and validator** from `swin-detection-pipeline` `origin/main` (`build_notebook.py/2.3-swd`, Notebook Spec 3.0), the closest current one for a single trained vision model. Declare spec 3.1 only after reading the 3.0 to 3.1 change list in `ml-worker` and applying what it requires.
- [ ] **Step 2: Generate the lock:** `uv pip compile --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28`, from the project pins plus `matplotlib==3.11.2`. Check that every module imported at run time is covered, including `docling_core` and `peft` imports made on first use.
- [ ] **Step 3: Write the failing content tests**

```python
def test_declares(nb): assert nb["metadata"]["dimer"] | {"notebook_kind": "TUTORIAL", "notebook_profile": "E2E", "notebook_mode": "GUIDED"} == nb["metadata"]["dimer"]
def test_default_path_has_no_upload_or_token(nb):
    assert form_fields(nb)["USE_BYOD"] is False and form_fields(nb)["RUN_2B"] is False
    assert all(c.gated_by == "USE_BYOD" for c in cells_calling(nb, "files.upload"))
    assert not cells_calling(nb, "notebook_login") and "HF_TOKEN" not in learner_code(nb)
def test_reads_nothing_from_this_repository(nb): assert "granite-docling-v2-document-extraction-pipeline/" not in code(nb)
def test_limits_are_not_changed(nb): assert "RENDERED_WER_RISE = 0.02" in code(nb) and "REAL_WER_CHANGE = 0.10" in code(nb)
# Since 2026-12-12 (Task 11b) the real-page limits are REAL_F1_DROP = 0.02 and PAGE_F1_DROP = 0.05; see spec 5.6.
def test_required_statements(nb):
    for s in REQUIRED_STATEMENTS: assert s in markdown(nb)
```

`REQUIRED_STATEMENTS` holds one exact sentence for each of these: rendered pages are cleaner than scans; a real-page change is not an accuracy score; Belfort may have been in the model's training data; smoldocling's 1.439 and 0.782 come from a separate run; one seeded split is not a benchmark; bring-your-own-data files are processed on Colab; do not upload confidential data.

- [ ] **Step 4: Write the template** in the order of spec §5.8. Score with four rows: empty output, constant word, frozen, adapted. Show the pages that changed most. A failed retention check or no CER gain prints a plain statement and the run still finishes. A refused upload prints one message with no traceback.
- [ ] **Step 5: Write the model card and README.** The README explains the Transformers 5.27.0 exception. Until Task 13 runs, the card says no result has been recorded; it never quotes validation numbers as test results.
- [ ] **Step 6: Run everything CI runs:** ruff, pytest, `tools/validate_release_assets.py`, `tools/build_notebook.py --check`. Expected: exit 0 each, checked separately and not through a pipe.
- [ ] **Step 7: Review the branch.** Give `relay-reviewer` the whole diff and the spec. Verify each finding against the code before fixing it.
- [ ] **Step 8: Commit** `"Add tutorial notebook, model card and release checks"`.

---

## Phase 5: evidence

### Task 13: Publish and record the runs

**Files:**
- Create: `docs/execution-evidence/<date>-*/`
- Modify: `docs/release-verification.md`, `MODEL_CARD.md`, `STATUS.md`, `README.md`

**Interfaces:**
- Consumes: the final notebook blob.
- Produces: status `candidate`, or a recorded failure.

- [ ] **Step 1: Scan for secrets and private paths** across all commits. Expected: none.
- [ ] **Step 2: GATE B. Ask Kurt** for the GitHub repository (and whether it is public), the push and the PR. The evidence script downloads the notebook from GitHub at a full commit SHA, so this must come first.
- [ ] **Step 3: GATE A. Ask Kurt for the Colab runs**, then use `colab-serial-test-suite.py run-one … --gpu T4 --expect-blob <blob>` for:
  1. the default path;
  2. a refused input, with `--set USE_BYOD=True --set "BYOD_PATH='…'" --expect-refusal --refusal-cell <id>`;
  3. one 2B page conversion, in a separate small notebook. It also settles the open 2B question from the model files: the config says the output head is tied to the embeddings, the card says it is separate. Compare the loaded `lm_head.weight` with the stored tensor, and record the answer in `docs/WEIGHTS.md`.
- [ ] **Step 4: Check the evidence yourself.** Open the executed notebook and compare its numbers with `results.json`. Confirm the blob matches and no session is left running.
- [ ] **Step 5: Act on the result.**
  - Retention passed: record the numbers, quoting the run, and set `STATUS.md` to `candidate`. If CER did not improve, the model card opens with that.
  - Retention failed: keep `scaffold`, record the failure and **take it to Kurt**. Do not re-tune.
- [ ] **Step 6: List what `release` still needs** in `STATUS.md`: a browser run of the bring-your-own-data path with accepted input through tuning (NOTEBOOK REL12), DIMER serving integration, and the recommended external-artifact section.
- [ ] **Step 7: Commit and push the evidence. GATE C: ask Kurt before merging.** Use a merge commit, never a squash, so the recorded commit reaches `main`.

---

## Spec coverage

| Spec section | Tasks |
|---|---|
| §5.1 Repository and metadata | 2, 12 |
| §5.2 Dependencies | 1, 2, 12 |
| §5.3 Inference, export, weights | 3, 4, 5 |
| §5.4 Lines, rendered pages, real pages | 6, 7 |
| §5.5 Fine-tuning | 1, 9 |
| §5.6 Evaluation and retention | 6, 8, 9, 12, 13 |
| §5.7 Artifact | 10 |
| §5.8 Notebook | 12 |
| §6 Phases and stop rules | 1, 11, 13 |
| §7 Constraints | Global Constraints; gates in 1, 11, 13 |
