"""Per-repository template for tools/build_notebook.py (/2.4-gdv2, NOTEBOOK_SPEC 3.1).

Only the task-specific prose and the stage cells live here. The isolated install, the router, the carried package
(every file of `src/granite_docling_v2_document_extraction_pipeline/` and `tools/reload_check.py`) and the model cell
are produced by the generator from repository sources, so they cannot drift from the package.

The default path follows spec section 5.8: set up, verify the model, convert a public page and export it, load the
lines and pages, score the frozen model, fine-tune, score again, check retention, export, reload in a fresh process,
summary. The test lines and test pages are read only by the scoring cells of Sections 7, 9 and 10.
"""

# ruff: noqa: E501  -- markdown prose and code-cell text are kept on single lines for readable rendering
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# The own-data limits are read from the package that the notebook carries, so the text cannot drift from the code.
from granite_docling_v2_document_extraction_pipeline.samples import (  # noqa: E402
    MAX_CSV_BYTES,
    MAX_IMAGE_BYTES,
    MAX_RECORDS,
    MAX_TOTAL_BYTES,
    min_byod_records,
    split_dataset,
)

BYOD_MINIMUM = min_byod_records()
_SPLIT_DEFAULTS = inspect.signature(split_dataset).parameters
BYOD_SPLIT_PERCENT = (
    round(100 * (1 - _SPLIT_DEFAULTS["val_fraction"].default - _SPLIT_DEFAULTS["test_fraction"].default)),
    round(100 * _SPLIT_DEFAULTS["val_fraction"].default),
    round(100 * _SPLIT_DEFAULTS["test_fraction"].default),
)
REPO = "granite-docling-v2-document-extraction-pipeline"
REPO_URL = f"https://github.com/kurtvalcorza/{REPO}"
MODEL_ID = "ibm-granite/granite-docling-v2-500m"
MODEL_REVISION = "5c755096c2bda47ca448794fb842f758dd959a58"
MODEL_2B_ID = "ibm-granite/granite-docling-v2-2b"
MODEL_2B_REVISION = "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"
MANIFEST_2B = json.loads(
    (ROOT / "weights" / "granite-docling-v2-2b" / "dimer-base-manifest.json").read_text(encoding="utf-8")
)

# One exact sentence for each statement the notebook must make (task 12, with the 2026-12-12 rule change).
REQUIRED_STATEMENTS = (
    "Rendered pages are cleaner than real scans, so passing the retention check shows that tuning did not break clean page conversion, not that real documents are unaffected.",
    "Real pages are scored by word F1 against the PDF's own text layer, which ignores word order and layout and can differ from what the page shows.",
    "The real-page rule was replaced after the validation run, and its limits were set from the 4 validation pages.",
    "The Belfort lines may have been in the model's training data, so this notebook cannot rule out that the frozen model has seen them.",
    "smoldocling's test CER of 1.439 frozen and 0.782 adapted come from a separate recorded run, not from this notebook.",
    "One seeded split of 140 test lines is a tutorial measurement, not a benchmark.",
    "Bring-your-own-data files are processed on Colab, inside this runtime.",
    "Do not upload confidential data.",
)
CLEAN_PAGES, F1_RULE, RULE_REPLACED, BELFORT, SMOLDOCLING, ONE_SPLIT, ON_COLAB, NO_CONFIDENTIAL = (
    REQUIRED_STATEMENTS
)


# The plain sentences a bad result prints, the same on the default path and in Section 14 (spec 5.6).
# The first sentence of each test-result statement is also the one the model card must carry once a run is recorded
# (tools/validate_release_assets.py checks it against results.json).
NO_GAIN_RESULT = "No CER gain: the adapted model is not better than the frozen one on the {count} test lines."
TEST_RETENTION_FAILED = (
    "Retention FAILED on the test pages: tuning made page conversion worse by at least one of the four rules."
)
NO_GAIN = NO_GAIN_RESULT + " This is the result; the notebook goes on."
VALIDATION_RETENTION_FAILED = "Retention FAILED on the validation pages at every trained epoch: the adapter of the lowest validation CER is kept and the run is marked as failing retention. The notebook goes on and reports it."


def _c(code: str) -> str:
    """A code cell written as plain Python: braces are escaped for `str.format`."""
    return code.replace("{", "{{").replace("}", "}}")


IMPORT_CELL = """# @title Infrastructure: import the carried package
import sys

sys.path.insert(0, str(CARRIED_ROOT / 'src'))
import granite_docling_v2_document_extraction_pipeline as gdv2
from granite_docling_v2_document_extraction_pipeline import (
    PAGES_DIGEST,
    VARIANTS,
    GraniteDoclingV2Pipeline,
    build_rendered_pages,
    constant_baseline,
    default_weights_dir,
    empty_baseline,
    fetch_demo_page,
    fetch_real_pages,
    fetch_sample_dataset,
    load_byod_dataset,
    pages_digest,
    retention_report,
    split_dataset,
    verify_artifact,
)

print({'package': gdv2.__version__, 'imported_from': str(Path(gdv2.__file__).parent)})"""

MODEL_CELL = """import json
import os
import time

import torch

STARTED = time.perf_counter()
MINUTES = {}  # minutes per stage of the default path; written to results.json


def lap(stage, since):
    MINUTES[stage] = round((time.perf_counter() - since) / 60, 2)
    return time.perf_counter()


def first_missing(*needs):
    # What a later cell needs from earlier sections, as (name, section) pairs. Returns one plain sentence naming the
    # section to run first, or '' when everything is there, so a cell run out of order prints a line, not a traceback.
    for name, section in needs:
        if name not in globals():
            return f'Run Section {section} first: this cell needs `{name}`, which Section {section} sets.'
    return ''


def no_adapter():
    # Sections 9 to 12 describe the adapter of Section 8. Without it they would score the frozen model as "adapted".
    if pipe.adapter is None:
        return 'No adapter is loaded: Section 8 did not finish (interrupted or failed). Run Section 8 again, then this cell.'
    return ''


MANIFEST = json.loads(r'''
{manifest}
''')

MODEL = VARIANTS['500m']
if (MANIFEST['modelId'], MANIFEST['revision'], MANIFEST['modelKey']) != (MODEL.model_id, MODEL.revision, MODEL.key):
    raise RuntimeError('The inline manifest does not name the model the package pins; the notebook was not regenerated after a change.')
WEIGHTS_DIR = default_weights_dir('500m')
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
(WEIGHTS_DIR / 'dimer-base-manifest.json').write_text(json.dumps(MANIFEST, indent=2) + '\\n', encoding='utf-8')
print({'model_id': MODEL.model_id, 'revision': MODEL.revision, 'license': MODEL.license, 'files': len(MANIFEST['files']), 'total_bytes': MANIFEST['totalBytes']})
if not torch.cuda.is_available():
    print('No GPU: the default path needs a T4 GPU (Runtime -> Change runtime type -> T4 GPU). On the CPU it would take many hours.')
    if os.environ.get('DIMER_ALLOW_CPU') != '1':
        raise RuntimeError('No GPU: choose Runtime -> Change runtime type -> T4 GPU, then run all cells again.')
since = time.perf_counter()
pipe = GraniteDoclingV2Pipeline.from_pretrained(allow_download=True)
since = lap('load_model', since)
print({'device': str(pipe.device), 'variant': pipe.variant, 'weights_sha256': pipe.weight_sha256, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})"""

DEMO_CODE = """import csv
import io
import os

OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)
ADAPTER_DIR = OUTPUT_DIR / 'adapter'  # Section 11 writes the adapter here, once


def write_text_atomic(path, text):
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(text, encoding='utf-8', newline='')
    os.replace(temporary, path)


def write_csv(path, header, rows):
    # csv quotes a text with a comma, so a transcript like "Paris, le 3 mai" stays one field.
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    write_text_atomic(path, buffer.getvalue())


since = time.perf_counter()
demo = fetch_demo_page()
page = pipe.convert(demo.image)
try:
    written = sorted(path.name for path in pipe.export(page, OUTPUT_DIR / 'page').values())
except gdv2.DocLangParseError as error:  # nothing is written; the raw DocLang stays available
    written = f'nothing written: {error}'
since = lap('demo_page', since)
print({'source': demo.source, 'route': page['route'], 'new_tokens': page['new_tokens'], 'truncated': page['truncated'], 'written': written})
print(page['doclang'][:600])"""

DATA_CODE = """since = time.perf_counter()
lines = fetch_sample_dataset()
drawn = build_rendered_pages()
real = fetch_real_pages()
found_digest = pages_digest(drawn)
if found_digest != PAGES_DIGEST:
    raise RuntimeError(f'The drawn pages have the digest {found_digest}, not {PAGES_DIGEST}: the font or Pillow drew them differently. Do not continue; the scores would not be comparable.')
# Training and validation data go to `adapt`; the test data stays in its own names and is read only by the scoring cells.
train_lines, val_lines, test_lines = lines['train'], lines['validation'], lines['test']
train_pages = {'train': drawn['train'], 'validation': drawn['validation']}
real_val_pages = {'validation': real['validation'], 'replay': real['replay']}  # replay: trained on, with the frozen output as target
reload_page = drawn['validation'][0]  # Section 12 records the adapter's output on it
test_pages = drawn['test'] + real['test']
since = lap('data', since)
print({'lines': {split: len(part) for split, part in lines.items()}, 'drawn_pages': {split: len(part) for split, part in drawn.items()}, 'real_pages': {split: len(part) for split, part in real.items()}, 'pages_digest_matches': True})"""

FROZEN_CODE = """import gc

SCORES = ('n', 'cer', 'wer', 'cer_macro', 'wer_macro', 'exact_match', 'char_edits', 'ref_chars', 'hyp_chars', 'word_edits', 'ref_words', 'truncated', 'mean_hypothesis_chars', 'adapted')


def scores_only(scored):
    # The numbers of a line score: no transcripts and no per-line rows, so results.json holds no line text.
    return {key: scored[key] for key in SCORES if key in scored}


def score_lines(records, adapted):
    scored = pipe.evaluate(records, use_adapter=adapted)
    texts = scored.pop('hypotheses')  # kept only for predictions.csv
    return scored, texts


def follow(event):
    # Progress of `adapt` (Sections 8 and 14): one short line per stage and epoch.
    print({key: (round(value, 4) if isinstance(value, float) else value) for key, value in event.items()}, flush=True)


def convert_pages(pages, adapted):
    # In pairs, the setting the full-size run timed (spec 5.5); the same pairs for both models.
    return pipe.convert_batch([page.image for page in pages], batch_size=2, use_adapter=adapted)


since = time.perf_counter()
baselines = {'empty': empty_baseline(test_lines), 'constant': constant_baseline(train_lines, test_lines)}
frozen_scored, frozen_texts = score_lines(test_lines, adapted=False)
since = lap('score_frozen_lines', since)
frozen_pages = convert_pages(test_pages, adapted=False)
since = lap('score_frozen_pages', since)
print(f"{'row':<10} {'CER':>8} {'WER':>8} {'exact':>7}")
for name, scored in (('empty', baselines['empty']), ('constant', baselines['constant']), ('frozen', frozen_scored)):
    print(f"{name:<10} {scored['cer']:>8.4f} {scored['wer']:>8.4f} {scored['exact_match']:>7.3f}")
print({'test_lines': frozen_scored['n'], 'truncated': frozen_scored['truncated'], 'test_pages': len(frozen_pages), 'pages_truncated': sum(result['truncated'] for result in frozen_pages)})"""

ADAPT_CODE = """DOWNSTREAM_OF_TRAINING = ('adapted_scored', 'adapted_texts', 'adapted_pages', 'cer_gain', 'rendered', 'real_entries', 'test_retention', 'lines_result', 'results', 'checked', 'reload')
gap = first_missing(('train_lines', 5), ('score_lines', 7))
if not gap and train_pages is None:
    gap = 'Run Section 5 again first: the last run of this cell freed the training pages to save memory, and training needs them.'
if not gap and 'ADAPTER_DIR' in globals() and ADAPTER_DIR.exists():
    raise RuntimeError(f'{ADAPTER_DIR} exists from an earlier run, and Section 11 will not overwrite it: move or delete {OUTPUT_DIR}/ (or restart the runtime with a fresh folder), then run all again.')
if gap:
    print(gap)
else:
    # What Sections 9 to 12 computed belongs to the adapter this cell replaces: drop it, so their checks ask for them
    # to be run again in order instead of mixing the new adapter with the old scores.
    for name in DOWNSTREAM_OF_TRAINING:
        globals().pop(name, None)
    since = time.perf_counter()
    record = pipe.adapt(train_lines, val_lines, pages=train_pages, real_pages=real_val_pages, progress=follow)
    since = lap('adapt', since)
    print({'selected_epoch': record['selected_epoch'], 'retention_on_validation_passed': record['retention']['passed'], 'val_cer': {entry['epoch']: round(entry['val_cer'], 4) for entry in record['history']}})
    if not record['retention']['passed']:
        print('__VALIDATION_RETENTION_FAILED__')
    drawn = train_pages = None  # 72 page images; the reload in Section 12 starts a second process that needs memory
    gc.collect()"""

ADAPTED_CODE = """gap = first_missing(('frozen_scored', 7), ('record', 8)) or no_adapter()
if gap:
    print(gap)
else:
    since = time.perf_counter()
    adapted_scored, adapted_texts = score_lines(test_lines, adapted=True)
    since = lap('score_adapted_lines', since)
    adapted_pages = convert_pages(test_pages, adapted=True)
    since = lap('score_adapted_pages', since)
    print(f"{'row':<10} {'CER':>8} {'WER':>8} {'exact':>7}")
    rows = (('empty', baselines['empty']), ('constant', baselines['constant']), ('frozen', frozen_scored), ('adapted', adapted_scored))
    for name, scored in rows:
        print(f"{name:<10} {scored['cer']:>8.4f} {scored['wer']:>8.4f} {scored['exact_match']:>7.3f}")
    cer_gain = frozen_scored['cer'] - adapted_scored['cer']
    print({'cer_gain': round(cer_gain, 4), 'adapted_truncated': adapted_scored['truncated'], 'mean_hypothesis_chars': {'frozen': round(frozen_scored['mean_hypothesis_chars'], 1), 'adapted': round(adapted_scored['mean_hypothesis_chars'], 1)}})
    if cer_gain <= 0:
        print(f'__NO_GAIN_TEST__')"""

RETENTION_CODE = """import matplotlib.pyplot as plt

gap = first_missing(('adapted_pages', 9))
if gap:
    print(gap)
else:
    rendered = [(p, f, a) for p, f, a in zip(test_pages, frozen_pages, adapted_pages, strict=True) if p.group == 'rendered']
    real_entries = [(p, f, a) for p, f, a in zip(test_pages, frozen_pages, adapted_pages, strict=True) if p.group == 'real']
    test_retention = json.loads(json.dumps(retention_report(rendered, real_entries)))
    for rule in test_retention['rules']:
        print(f"{rule['name']:<20} {'pass' if rule['passed'] else 'FAIL'}  value {rule['value']}  limit {rule['limit']}")
    print({'retention_on_test_pages_passed': test_retention['passed']})
    if not test_retention['passed']:
        print('__TEST_RETENTION_FAILED__ The run goes on, the failure is written to results.json and the adapter manifest, and the repository cannot move to candidate.')


    def change(entry):
        # How much worse the adapted output of a page is: the WER rise on a rendered page, the F1 drop on a real one.
        if entry['group'] == 'rendered':
            return entry['adapted']['wer'] - entry['frozen']['wer'], 'WER rise'
        return entry['frozen']['f1'] - entry['adapted']['f1'], 'F1 drop'


    ranked = sorted(test_retention['pages'], key=lambda entry: abs(change(entry)[0]), reverse=True)
    print('Pages that changed most (a negative number means the adapted output scored better):')
    for entry in ranked[:4]:
        value, measure = change(entry)
        print(f"  {entry['id']:<28} {entry['group']:<9} {measure} {value:+.4f}")
    by_id = {page.id: page for page in test_pages}
    shown = ranked[:2]
    figure, axes = plt.subplots(1, len(shown), figsize=(5 * len(shown), 6.5))
    for axis, entry in zip(list(getattr(axes, 'flat', [axes])), shown, strict=True):
        value, measure = change(entry)
        axis.imshow(by_id[entry['id']].image)
        axis.set_title(f"{entry['id']}\\n{measure} {value:+.3f}", fontsize=9)
        axis.axis('off')
    plt.tight_layout()
    plt.show()"""

EXPORT_CODE = """import platform

gap = first_missing(('test_retention', 10)) or no_adapter()
if not gap and ADAPTER_DIR.exists():
    gap = f'{ADAPTER_DIR} exists from an earlier run, so nothing was written and the files of that run are as they were. Move or delete it, then run this cell again.'
if gap:
    print(gap)
else:
    def flat_page(entry):
        row = {'id': entry['id'], 'group': entry['group']}
        for model in ('frozen', 'adapted'):
            for key, value in entry[model].items():
                row[f'{model}_{key}'] = value
        return row


    lines_result = {
        'test_lines': len(test_lines),
        'empty': scores_only(baselines['empty']),
        'constant': scores_only(baselines['constant']),
        'frozen': scores_only(frozen_scored),
        'adapted': scores_only(adapted_scored),
        'cer_gain': cer_gain,
        'improved': cer_gain > 0,
    }
    results = {
        'notebook_source': NOTEBOOK_SOURCE,
        'model': {'model_id': MODEL.model_id, 'revision': MODEL.revision, 'license': MODEL.license, 'weights_sha256': pipe.weight_sha256},
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        'data': {'sample_digest': record['sample_digest'], 'page_digest': record['page_digest'], 'test_pages': {'rendered': len(rendered), 'real': len(real_entries)}},
        'lines': lines_result,
        'pages': {'passed': test_retention['passed'], 'retention': test_retention},
        'adapt': record,
        'minutes': MINUTES,
    }
    since = time.perf_counter()
    write_text_atomic(OUTPUT_DIR / 'results.json', json.dumps(results, indent=2, ensure_ascii=False) + '\\n')
    by_line = {row['id']: row for row in frozen_scored['rows']}
    by_line_adapted = {row['id']: row for row in adapted_scored['rows']}
    write_csv(
        OUTPUT_DIR / 'predictions.csv',
        ['id', 'reference', 'frozen', 'adapted', 'cer_frozen', 'cer_adapted'],
        [[line['id'], line['text'], frozen, adapted, f"{by_line[line['id']]['cer']:.4f}", f"{by_line_adapted[line['id']]['cer']:.4f}"] for line, frozen, adapted in zip(test_lines, frozen_texts, adapted_texts, strict=True)],
    )
    flat = [flat_page(entry) for entry in test_retention['pages']]
    columns = list(dict.fromkeys(key for row in flat for key in row))
    write_csv(OUTPUT_DIR / 'retention.csv', columns, [[row.get(key, '') for key in columns] for row in flat])
    pipe.save_artifact(ADAPTER_DIR, results={'test_lines': lines_result, 'test_pages_retention_passed': test_retention['passed']})
    since = lap('export', since)
    print(sorted(path.name for path in OUTPUT_DIR.iterdir()))
    checked = verify_artifact(ADAPTER_DIR, base_sha256=pipe.weight_sha256, weights_dir=WEIGHTS_DIR)
    print({'adapter': str(ADAPTER_DIR), 'verified_files': [entry['path'] for entry in checked['files']], 'selected_epoch': checked['training']['selected_epoch']})"""

RELOAD_CODE = """import re
import subprocess

gap = first_missing(('checked', 11)) or no_adapter()
if gap:
    print(gap)
else:
    since = time.perf_counter()
    RELOAD_DIR = Path('reload_check')
    RELOAD_DIR.mkdir(exist_ok=True)
    # Validation data only: 8 lines and 1 page. The test split is not read here.
    line_images = [record['image'] for record in val_lines[:8]]
    page_image = reload_page.image
    names = {'line': [f'line-{i}.png' for i in range(len(line_images))], 'page': ['page-0.png']}
    for name, image in [*zip(names['line'], line_images, strict=True), ('page-0.png', page_image)]:
        image.save(RELOAD_DIR / name)  # PNG keeps the pixels exactly
    # The frozen outputs of the same inputs too: the reload counts only if at least one adapted output differs from them.
    expected = {
        'transcribe': {'images': names['line'], 'options': {}, 'results': pipe.transcribe(line_images), 'frozen': pipe.transcribe(line_images, use_adapter=False)},
        'convert': {'images': names['page'], 'options': {}, 'results': [pipe.convert(page_image)], 'frozen': [pipe.convert(page_image, use_adapter=False)]},
    }
    (RELOAD_DIR / 'expected.json').write_text(json.dumps(expected), encoding='utf-8')
    gc.collect()
    torch.cuda.empty_cache()
    command = [sys.executable, str(CARRIED_ROOT / 'reload_check.py'), str(ADAPTER_DIR), str(RELOAD_DIR / 'expected.json'), '--weights-dir', str(WEIGHTS_DIR), '--device', 'cuda' if torch.cuda.is_available() else 'cpu']
    environment = dict(os.environ, PYTHONPATH=str(CARRIED_ROOT / 'src'))
    done = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=1800)
    since = lap('reload', since)
    print(done.stdout.strip()[-1500:])
    counted = re.search(r'^(\\d+) of (\\d+) differ from the frozen model$', done.stdout, re.M)
    reload = {'exit_code': done.returncode, 'compared': {'lines': len(line_images), 'pages': 1}, 'differ_from_frozen': int(counted.group(1)) if counted else None}
    results['reload'] = reload
    write_text_atomic(OUTPUT_DIR / 'results.json', json.dumps(results, indent=2, ensure_ascii=False) + '\\n')
    if done.returncode != 0:
        print(done.stderr.strip()[-1500:])
        raise RuntimeError(f'The reload check failed (exit code {done.returncode}): the reloaded adapter did not give identical results, or none of its results differs from the frozen model, so it could not show that the adapter was applied. The printed lines above say which. Do not use outputs/adapter.')
    print(reload)"""

SUMMARY_CODE = """import hashlib

gap = first_missing(('reload', 12))
if gap:
    print(gap)
else:
    MINUTES['total'] = round((time.perf_counter() - STARTED) / 60, 2)
    results['minutes'] = MINUTES
    write_text_atomic(OUTPUT_DIR / 'results.json', json.dumps(results, indent=2, ensure_ascii=False) + '\\n')
    statements = []
    if lines_result['improved']:
        statements.append(f"Handwriting: the adapted model's test CER is {adapted_scored['cer']:.4f}, against {frozen_scored['cer']:.4f} frozen (a gain of {cer_gain:.4f}).")
    else:
        statements.append(f"Handwriting: NO CER GAIN. The adapted model's test CER is {adapted_scored['cer']:.4f}, against {frozen_scored['cer']:.4f} frozen.")
    if test_retention['passed']:
        statements.append(f'Pages: the retention check PASSED on the {len(rendered)} rendered and {len(real_entries)} real test pages.')
    else:
        failed = [rule['name'] for rule in test_retention['rules'] if not rule['passed']]
        statements.append(f"Pages: the retention check FAILED on the test pages ({', '.join(failed)}). Page conversion got worse; do not use this adapter for pages.")
    statements.append(f"Reload in a new process: {'identical' if reload['exit_code'] == 0 else 'FAILED'}. Whole run: {MINUTES['total']} minutes.")
    print('\\n'.join(statements))
    print(MINUTES)
    # results.json exactly as written, between two marker lines, and its SHA-256. To record a run,
    # tools/extract_results.py cuts it out of the executed notebook and checks the digest.
    written = (OUTPUT_DIR / 'results.json').read_bytes()
    print('----- results.json begin -----')
    print(written.decode('utf-8'), end='')
    print('----- results.json end -----')
    print(f'results.json sha256 {hashlib.sha256(written).hexdigest()}')"""

TWO_B_CODE = """import gc
import json

RUN_2B = False  # @param {type:"boolean"}
MANIFEST_2B = json.loads(r'''
__MANIFEST_2B__
''')

if not RUN_2B:
    print('2B skipped: RUN_2B is off (the default). Tick it and run this cell to convert the sample page with the 2B model.')
else:
    gap = first_missing(('pipe', 3), ('demo', 4))
    if gap:
        print(gap)
    else:
        two_b = VARIANTS['2b']
        if (MANIFEST_2B['modelId'], MANIFEST_2B['revision']) != (two_b.model_id, two_b.revision):
            raise RuntimeError('The inline 2B manifest does not name the model the package pins.')
        folder = default_weights_dir('2b')
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'dimer-base-manifest.json').write_text(json.dumps(MANIFEST_2B, indent=2) + '\\n', encoding='utf-8')
        pipe.model.to('cpu')  # the 500M leaves the GPU to the 2B for this cell
        torch.cuda.empty_cache()
        try:
            big = GraniteDoclingV2Pipeline.from_pretrained(variant='2b', allow_download=True)
            page_2b = big.convert(demo.image)
            print({'variant': '2b', 'revision': two_b.revision, 'new_tokens': page_2b['new_tokens'], 'truncated': page_2b['truncated']})
            print(page_2b['doclang'][:600])
        finally:
            big = None  # the 2B leaves the GPU first, also when it failed, so the 500M has room to go back
            gc.collect()
            torch.cuda.empty_cache()
            pipe.model.to('cuda' if torch.cuda.is_available() else 'cpu')"""

BYOD_CODE = """USE_BYOD = False  # @param {type:"boolean"}
BYOD_PATH = ''  # @param {type:"string"}


class Refused(Exception):
    # An input this cell cannot use: shown as one line, `Refused: <file>: <reason>`, never as a traceback.
    pass


def byod_source(path):
    if path:
        if not Path(path).exists():
            raise Refused(f'{path}: there is no such file or folder in this runtime. Set BYOD_PATH to your zip or folder, or leave it empty for the upload dialog.')
        return Path(path)
    try:
        from google.colab import files
    except ImportError:
        raise Refused('(no file): there is no upload dialog outside Colab. Set BYOD_PATH to a zip or folder in this runtime.') from None
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise Refused(f"{', '.join(sorted(uploaded)) or '(no file)'}: upload exactly one zip file (received {len(uploaded)}).")
    name, data = next(iter(uploaded.items()))
    target = Path('byod') / 'upload' / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def byod_splits(path):
    source = byod_source(path)
    report = {}
    try:
        records = load_byod_dataset(source, report=report)
        splits = split_dataset(records)
    except ValueError as error:
        raise Refused(f'{source.name}: {error}') from None
    print({'images': report['images'], 'rows': report['rows'], 'skipped': report['skipped'], 'split': {name: len(part) for name, part in splits.items()}})
    return splits


if not USE_BYOD:
    print('BYOD skipped: USE_BYOD is off (the default). Tick it, set BYOD_PATH or leave it empty for the upload dialog, and run this cell.')
else:
    gap = first_missing(('OUTPUT_DIR', 4), ('real_val_pages', 5), ('score_lines', 7))
    if gap:
        print(gap)  # before the upload dialog, so nothing is uploaded for nothing
    else:
        try:
            own = byod_splits(BYOD_PATH)
        except Refused as refusal:
            print(f'Refused: {refusal}')  # one line, no traceback; nothing was trained or written
        else:
            number = 1
            while (OUTPUT_DIR / f'byod_{number}').exists():
                number += 1
            byod_dir = OUTPUT_DIR / f'byod_{number}'
            byod_dir.mkdir()
            own_pages = build_rendered_pages()  # the same pages as the default path keep page conversion in the mix
            default_adapter = pipe.adapter_snapshot()  # Section 8's adapter, in CPU memory; None if Section 8 has not run
            try:
                own_frozen, own_frozen_texts = score_lines(own['test'], adapted=False)
                own_record = pipe.adapt(own['train'], own['validation'], pages={'train': own_pages['train'], 'validation': own_pages['validation']}, real_pages=real_val_pages, progress=follow)
                if not own_record['retention']['passed']:
                    print('__VALIDATION_RETENTION_FAILED__')
                own_adapted, own_adapted_texts = score_lines(own['test'], adapted=True)
                own_gain = own_frozen['cer'] - own_adapted['cer']
                own_count = len(own['test'])
                own_result = {'byod': True, 'frozen': scores_only(own_frozen), 'adapted': scores_only(own_adapted), 'cer_gain': own_gain, 'retention_on_validation_passed': own_record['retention']['passed'], 'adapt': own_record}
                write_text_atomic(byod_dir / 'results.json', json.dumps(own_result, indent=2, ensure_ascii=False) + '\\n')
                write_csv(byod_dir / 'predictions.csv', ['id', 'reference', 'frozen', 'adapted'], [[line['id'], line['text'], one, two] for line, one, two in zip(own['test'], own_frozen_texts, own_adapted_texts, strict=True)])
                pipe.save_artifact(byod_dir / 'adapter', results={'byod_test_lines': {'frozen': scores_only(own_frozen), 'adapted': scores_only(own_adapted)}})
            finally:
                # Also after an error or an interrupt: Sections 9 to 12 keep describing the default adapter.
                own_pages = None
                pipe.restore_adapter(default_adapter)
            print({'written_to': str(byod_dir), 'frozen_cer': round(own_frozen['cer'], 4), 'adapted_cer': round(own_adapted['cer'], 4), 'retention_on_validation_passed': own_record['retention']['passed']})
            if own_gain <= 0:
                print(f'__NO_GAIN_OWN__')
            print('The default adapter of Section 8 is loaded again.' if default_adapter is not None else 'The model is back to the original, without an adapter.')"""


ADAPT_CODE = ADAPT_CODE.replace("__VALIDATION_RETENTION_FAILED__", VALIDATION_RETENTION_FAILED)
RETENTION_CODE = RETENTION_CODE.replace("__TEST_RETENTION_FAILED__", TEST_RETENTION_FAILED)
ADAPTED_CODE = ADAPTED_CODE.replace("__NO_GAIN_TEST__", NO_GAIN.format(count="{len(test_lines)}"))
BYOD_CODE = BYOD_CODE.replace("__VALIDATION_RETENTION_FAILED__", VALIDATION_RETENTION_FAILED).replace(
    "__NO_GAIN_OWN__", NO_GAIN.format(count="{own_count}")
)


def _two_b_code() -> str:
    return _c(TWO_B_CODE).replace("__MANIFEST_2B__", _c(json.dumps(MANIFEST_2B, indent=2)))


GLOSSARY = (
    "<details>\n<summary><strong>Glossary</strong>: open when a term is unfamiliar</summary>\n\n"
    "| Term | Meaning in this notebook |\n"
    "|---|---|\n"
    "| **DocLang** | The markup the model writes for a page: one tag per element (heading, paragraph, table cell), with its position. `docling-core` turns it into Markdown, HTML and JSON. |\n"
    "| **CER** | Character error rate: the character edits needed to turn the output into the transcript, divided by the transcript's length. 0 is perfect; above 1 means the output is longer than it is right. |\n"
    "| **WER** | Word error rate: the same with words. |\n"
    "| **Word F1** | How well the words of the output match the PDF's own text, as a bag of words: order and layout do not count. |\n"
    "| **Frozen model** | The downloaded model, unchanged. |\n"
    "| **LoRA adapter** | Small extra weight matrices added to the decoder's 28 layers and trained, while the 500M original weights stay as they are. It can be switched off per request. |\n"
    "| **Epoch** | One pass over all 600 training lines and 48 training pages. |\n"
    "| **Retention check** | Four rules that compare page conversion with the adapter on and off, so tuning on handwriting cannot quietly break pages. |\n"
    "| **Rendered page** | A report page drawn by the package, whose correct DocLang is known exactly. |\n"
    "| **Real page** | A page of a real document from DocLayNet, whose correct DocLang is not known; only its PDF text is. |\n"
    "| **Baseline** | A trivial answer (nothing, or one fixed line) that any real reader must beat. |\n"
    "| **Isolated environment** | A separate Python 3.12 built from the hash-locked pins, in which every learner cell runs. |\n"
    "| **BYOD** | Bring Your Own Data: the optional Section 14, which runs the same tuning path on your own line images. |\n\n"
    "</details>"
)

TEMPLATE = {
    "package": "granite_docling_v2_document_extraction_pipeline",
    "repo_name": REPO,
    "stem": "granite_docling_v2_document_extraction",
    "notebook_name": "granite_docling_v2_document_extraction_colab.ipynb",
    "profile": "E2E",
    "mode": "GUIDED",
    "kind": "TUTORIAL",
    "isolated_runtime": True,
    "infrastructure_labels": True,
    "managed_python": "3.12.12",
    "uv": {
        "version": "0.12.15",
        "url": "https://files.pythonhosted.org/packages/1e/fd/432451d732917c49152a291de3ef171aa6b0f1a22d39780fb2c1f085ca4c/uv-0.12.15-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "bytes": 20081404,
        "sha256": "aee9802f46bae436bd91751bb33ddeb379ef1596b5c19df193219d545d244b60",
    },
    "lock": "tutorials/requirements-colab.lock.txt",
    "extra_pins": ["matplotlib==3.11.2"],
    "carry_package": True,
    "carried_files": {"reload_check.py": "tools/reload_check.py"},
    "identity": {
        "MODEL_ID": MODEL_ID,
        "MODEL_REVISION": MODEL_REVISION,
        "MODEL_LICENSE": "apache-2.0",
        "MODEL_KEY": "granite-docling-v2-500m",
    },
    "import_cell": IMPORT_CELL,
    "model_cell": MODEL_CELL,
    "weights_key": "granite-docling-v2-500m",
    "pipeline_class": "GraniteDoclingV2Pipeline",
    "runtime_imports": ["torch", "transformers", "peft"],
    "data_access": "the Hugging Face Hub for the pinned Belfort lines (`Teklia/Belfort-line`, about 43 MB), the real pages (`docling-project/DocLayNet-v1.2`, byte ranges of three parquet files, about 120 MB) and the sample page, and `raw.githubusercontent.com` for the pinned DejaVu fonts (matplotlib's `v3.11.2` tag); every file is checked against its SHA-256",
    "data_host": "the Hugging Face Hub and `raw.githubusercontent.com` for the pinned lines, pages and fonts (each SHA-256-verified)",
    "title": "Granite Docling V2: page conversion and LoRA fine-tuning on handwriting (DIMER tutorial, standalone)",
    "badges": [
        (
            "GitHub",
            "https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white",
            REPO_URL,
        ),
        (
            "Open In Colab",
            "https://img.shields.io/badge/Open%20in-Colab-lightgrey?style=flat&logo=googlecolab",
            f"https://colab.research.google.com/github/kurtvalcorza/{REPO}/blob/main/tutorials/granite_docling_v2_document_extraction_colab.ipynb",
        ),
        ("hosted-run evidence", None, f"{REPO_URL}/blob/main/docs/release-verification.md"),
        (
            "Model",
            "https://img.shields.io/badge/Hugging%20Face-granite--docling--v2--500m-ffcc4d?style=flat",
            f"https://huggingface.co/{MODEL_ID}",
        ),
    ],
    "capability": "page image to DocLang, Markdown, HTML and JSON with the pinned `ibm-granite/granite-docling-v2-500m`, and a LoRA fine-tune of its decoder on handwritten lines that is checked for damage to page conversion",
    "run_all": (
        "Selecting **Run all** in a fresh Colab runtime with a **T4 GPU** builds an isolated environment with a uv-managed CPython "
        "3.12.12 and the hash-locked pins (the kernel's own packages are left alone, so no restart is needed), stages and "
        "digest-verifies the pinned 500M model, converts and exports IBM's sample page, loads the pinned Belfort lines and the "
        "drawn and real pages, scores the frozen model on the 140 test lines and the 20 test pages, fine-tunes a LoRA adapter for "
        "up to 4 epochs, scores the adapted model on the same test data, checks page retention, exports the results and the "
        "adapter, and reloads the adapter in a fresh process. The full-size validation run took 102.8 minutes on a T4, the "
        "recorded run of 2026-12-12 89.1 minutes, and with the 24 replay pages this notebook is calculated (not measured) at "
        "about 99.6 to 102.5 minutes by its own timer, so plan for close to two hours. The default path needs no repository clone, "
        "no DIMER worker or service, no credential or token, no upload dialog, no configuration edit and no runtime restart "
        "(NOTEBOOK_SPEC 3.1 §5). The optional 2B conversion (Section 13) and bring-your-own-data (Section 14) are each behind a "
        "form switch that is off by default."
    ),
    "byod": (
        "After the default path, go to Section 14, tick `USE_BYOD`, set `BYOD_PATH` to a zip or folder already in the runtime or "
        "leave it empty for the Colab upload dialog, and run that cell. It takes line images with a `transcripts.csv` (columns "
        "`file` and `text`, optionally `id`; put quotes around a text that contains a comma), splits them with a fixed seed, and "
        "runs the full tuning path: frozen score, LoRA fine-tune with the retention check on the validation pages, adapted score "
        "and export, under `outputs/byod_<n>/`. An input it cannot use is refused with one line, `Refused: <file>: <reason>`, and "
        "nothing is trained. " + ON_COLAB + " " + NO_CONFIDENTIAL
    ),
    "intro": (
        "Granite Docling V2 [1] is IBM's 500M-parameter vision-language model that reads a page image and writes **DocLang**, a "
        "markup with one tag per page element. This notebook first uses it as it is: it converts IBM's sample page and exports "
        "it to Markdown, HTML and JSON through `docling-core` [2]. Then it **adapts** it: a LoRA adapter [3] on all 28 decoder "
        "layers is trained on 600 handwritten lines from the Belfort council minutes [4], with 48 drawn report pages and 24 "
        "real pages mixed in so that page conversion is kept. The real pages are trained on the frozen model's own output, "
        "so tuning holds real-page conversion where the untuned model has it. The adapter is checked twice: on 140 held-out handwritten lines (does it read "
        "handwriting better?) and on 12 drawn and 8 real held-out pages (did page conversion survive?).\n\n"
        f"**What the numbers can show.** {ONE_SPLIT} {BELFORT} {CLEAN_PAGES} {F1_RULE} {RULE_REPLACED} "
        "The sibling repository `smoldocling-document-extraction-pipeline` tuned SmolDocling on the same 600 / 60 / 140 lines. "
        f"{SMOLDOCLING}"
    ),
    "learning_objectives": (
        "install the pinned GPU runtime into an isolated environment, stage and digest-verify an immutable model snapshot, convert "
        "a page image to DocLang and export it, read a handwriting score against trivial baselines, fine-tune a LoRA adapter with "
        "pages in the mix, decide with fixed rules whether tuning damaged page conversion, export an adapter with a manifest and "
        "show that it reloads to identical results in a new process, and say what one seeded split can and cannot tell you."
    ),
    "exclusions": (
        "PDF rendering, batching or serving (vLLM, MLX, llama.cpp), fine-tuning the 2B model, the vision encoder, the density "
        "router or the MTP heads, reproducing IBM's benchmark scores, or any use of an adapter from an earlier release (a "
        "follow-up after the first recorded run)."
    ),
    "guided_opening": [
        (
            "> **⚠️ Notice.** For research, training and evaluation only. Not validated for production,\n"
            "> clinical, diagnostic or safety-critical use. Running this notebook downloads third-party\n"
            "> model weights and datasets under their own licenses (see the model card) and uses compute\n"
            "> on your own Colab account. Data you bring stays in your runtime, and you are\n"
            "> responsible for having the right to use it. Results here are tutorial evidence, not\n"
            '> benchmarks. Everything is provided "as is", without warranty of any kind. To the maximum\n'
            "> extent permitted by law, the maintainers and the DIMER platform accept no liability for\n"
            "> its use."
        ),
        (
            "## How to use this notebook\n\n"
            "**Who it is for.** Learners who can run notebook cells and read short Python, and who want to see how a document model "
            "is fine-tuned and how to check that the tuning did not break what it already did well. No experience with Granite "
            "Docling, LoRA or DocLang is assumed; the glossary below explains the terms.\n\n"
            "**Running it.** Choose a **T4 GPU** (*Runtime → Change runtime type*), then *Run all*. The default path needs no edit, "
            "no upload, no account and no token. It takes close to two hours, most of it in Section 8 (fine-tuning) and in the "
            "scoring of Sections 7 and 9. Section 1 builds the isolated Python 3.12 environment, and a second Run all in the same "
            "runtime reuses it, but stops at Section 8 while `outputs/adapter` from the first run exists: move or delete "
            "`outputs/` first (or restart the runtime with a fresh folder).\n\n"
            "**Where the code runs.** The first two code cells run in the notebook kernel: they build the environment and start one "
            "Python 3.12 process in it. Every later cell is sent to that process. Output and errors come back as usual, and "
            "variables persist from cell to cell.\n\n"
            "**Two kinds of cell.** *Infrastructure cells* (Sections 1-3) are collapsed and labelled **Infrastructure**; you may "
            "run them without reading them. *Learner cells* (Sections 4-12) are the workflow; Sections 13 and 14 are optional.\n\n"
            "**Form controls.** The default path has none. Section 13 has `RUN_2B`, and Section 14 has `USE_BYOD` and `BYOD_PATH`; "
            "both switches are off by default, so Run all skips them.\n\n"
            "**Section tags.** **[Concept]**: what the model does and why. **[Evaluation practice]**: how the evidence is made "
            "and read. **[Engineering]**: reproducibility, provenance and packaging.\n\n"
            "**Predict, then check.** Before each main result a **Predict before running** prompt asks you to commit to an "
            "expectation; after it, **What to notice** says what normal output looks like, and a collapsed **Check your reasoning** "
            "block gives a worked answer."
        ),
        (
            "## The task: Input → Model → Output\n\n"
            "| Stage | Input | Model / system | Output |\n"
            "|---|---|---|---|\n"
            "| **Convert** | one page image | Granite Docling V2 500M, prompt `<doclang>` | DocLang, then Markdown, HTML and JSON |\n"
            "| **Transcribe** | one handwritten line image | the same model, text-only prompt | the line's text |\n"
            "| **Adapt** | 600 lines, 48 drawn pages | LoRA rank 16 on the 28 decoder layers, up to 4 epochs | an adapter of 7,110,656 parameters |\n"
            "| **Check** | 140 test lines, 12 drawn and 8 real test pages | the model with the adapter off and on | CER against baselines; the four retention rules |\n"
            "| **Export** | everything above | safetensors and JSON | `outputs/`: results, predictions, retention, page exports, adapter |\n\n"
            "## Roadmap\n\n"
            "| Section | Tag | What happens | What you read |\n"
            "|---|---|---|---|\n"
            "| 1-3 | [Engineering] | isolated runtime, carried package, verified model | versions, digests |\n"
            "| 4. Convert a page | [Concept] | IBM's sample page to DocLang, Markdown, HTML, JSON | the DocLang and the files |\n"
            "| 5. Lines and pages | [Evaluation practice] | the pinned data, checked by digest | the split sizes |\n"
            "| 6. The retention rules | [Evaluation practice] | the limits, fixed before any test score | the four rules |\n"
            "| 7. Score the frozen model | [Evaluation practice] | 140 test lines and 20 test pages | CER against two baselines |\n"
            "| 8. Fine-tune | [Concept] | LoRA training with pages mixed in | the loss and validation CER per epoch |\n"
            "| 9. Score again | [Evaluation practice] | the same test data with the adapter on | the four rows |\n"
            "| 10. Check retention | [Evaluation practice] | the rules on the test pages | pass or fail, pages that changed most |\n"
            "| 11. Export | [Engineering] | results, predictions, retention, adapter | the file list |\n"
            "| 12. Reload and summary | [Engineering] | the adapter in a new process | identical or not; the plain statement |\n"
            "| Interpretation and limits, Conclusion | - | what the result shows and does not | after the default path |\n"
            "| 13. The 2B model (optional, off) | [Concept] | the sample page with the 2B model | its DocLang |\n"
            "| 14. Your own lines (optional, off) | [Evaluation practice] | the same tuning path on your data | its scores |\n\n"
            "**Fast path.** Short on time? Run all, then read Sections 9, 10 and 12."
        ),
        GLOSSARY,
    ],
    "prerequisites": [
        "- **Runtime:** Google Colab with a **T4 GPU** (Linux x86_64). Section 1 has `uv` provision a managed **CPython 3.12.12** and installs the hash-locked pins there, including the CUDA 13.0 build of torch 2.14.0, which the full-size validation run used on a T4. On the CPU the default path would take many hours; it is not supported. Memory: the full-size validation run peaked at 11.26 GB of GPU memory.",
        "- **Time:** close to two hours. The full-size validation run took 102.8 minutes and the recorded run of 2026-12-12 89.1 minutes. With the 24 replay pages this notebook is calculated, not measured, at about 99.6 to 102.5 minutes by its own timer and about 101 to 104 with installation (spec limit 105). Recorded runs of this notebook are listed with their notebook blob in `docs/release-verification.md`; a run of another blob is history, not evidence for this one.",
        "- **Knowledge:** basic Python; what an error rate is.",
        f"- **Data:** 800 handwritten French lines from `Teklia/Belfort-line` (MIT) [4], drawn report pages made by the package from seed 42, 36 real pages from DocLayNet v1.2 (CDLA-Permissive-1.0) [5], and IBM's sample page from the model repository. Everything is pinned by revision and SHA-256. {ON_COLAB} {NO_CONFIDENTIAL} Uploaded files stay in the notebook runtime; this pipeline sends them to no external service.",
    ],
    "cells": [
        {
            "md": (
                "## 4. Convert a public page and export it · [Concept]\n\n"
                "`convert` builds the full-page prompt, `<doclang>`, runs the model greedily with a budget of 4096 new tokens, and "
                "returns the raw DocLang, its plain text, the route the density router chose (`coarse` uses 64 image tokens per "
                "tile, `fine` 256) and whether the budget ran out (`truncated`). `export` hands the DocLang to `docling-core` and "
                "writes `outputs/page.md`, `outputs/page.html` and `outputs/page.json`; if `docling-core` cannot read it, nothing is "
                "written and the error names the problem. The page is IBM's own sample, so this is a demonstration, not a score.\n\n"
                "**Predict before running:** will the first tags be a heading, a paragraph or a picture?"
            ),
            "code": _c(DEMO_CODE),
        },
        {
            "md": (
                "**What to notice (Section 4):** the route, `truncated: False`, the three file names, and DocLang that starts with "
                "`<doclang>` and a title.\n\n"
                "<details><summary>Check your reasoning</summary>The page is the first page of IBM's Docling technical report, so the "
                "model starts with its title as a heading, then the author block and paragraphs. Each element carries `<location>` "
                "tags: positions on a 0 to 1024 grid.</details>\n\n"
                "## 5. Lines and pages · [Evaluation practice]\n\n"
                "Three sets, all pinned (see the glossary):\n\n"
                "- **Handwritten lines:** the 800 Belfort lines, shuffled with seed 42 into 600 train, 60 validation and 140 test, "
                "the same split as the smoldocling sibling. `fetch_sample_dataset` refuses data whose digest differs.\n"
                "- **Rendered pages:** 72 report pages drawn from seed 42 with the pinned DejaVu font: 48 train, 12 validation, 12 "
                "test. No text, table content or layout template is shared between the splits. The cell stops if the pages do not "
                "have the committed digest, because then they were drawn differently.\n"
                "- **Real pages:** 4 validation and 8 test pages from DocLayNet v1.2, never trained on, with their PDF text, and 24 "
                "replay pages from other documents of the same files. Tuning trains on the replay pages with the frozen model's own "
                "output as the target; no replay page shares a document with a validation or test page.\n\n"
                "The cell keeps the test data in its own names (`test_lines`, `test_pages`). `adapt` receives only the training and "
                "validation parts, and only the scoring cells of Sections 7, 9 and 10 read the test data.\n\n"
                "**Predict before running:** how many lines and pages does each split hold?"
            ),
            "code": _c(DATA_CODE),
        },
        {
            "md": (
                "**What to notice (Section 5):** lines 600 / 60 / 140, drawn pages 48 / 12 / 12, real pages 4 / 8 / 24 (validation, "
                "test, replay), and "
                "`pages_digest_matches: True`.\n\n"
                "## 6. The retention rules · [Evaluation practice]\n\n"
                "Tuning on handwriting can damage page conversion: smoldocling's adapted model lost both tables of its test page. So "
                "the adapter is checked on pages with the adapter switched on, against the same pages with it off, by four rules. "
                "All four must hold:\n\n"
                "1. **Rendered pages, WER:** the mean WER against the known text rises by at most 0.02 (`RENDERED_WER_RISE`), and "
                "on no single page by more than 0.25 (`PAGE_WER_CHANGE`).\n"
                "2. **Rendered pages, structure:** no fewer correct headings and tables, and no more extra ones. A heading is "
                "correct with a CER of at most 0.10; a table counts as correct with 90% of its cells equal (`TABLE_CELLS_EQUAL`), so "
                "the check does not promise that every number in a table is right.\n"
                "3. **Real pages, text:** the word F1 against the page's PDF text drops by at most 0.02 in the mean "
                "(`REAL_F1_DROP`) and by at most 0.05 on any page (`PAGE_F1_DROP`); each page keeps at least half and at most "
                "double the headings and tables of the frozen output (two are always allowed).\n"
                "4. **Readable:** no page is newly truncated or newly unreadable by `docling-core`, and `docling-core` drops no more of the page's words when it reads the adapted output than when it reads the frozen one.\n\n"
                f"{CLEAN_PAGES} {F1_RULE} {RULE_REPLACED} Rule 3 used to compare the adapted output with the frozen one, which "
                "could not tell a better reading from a worse one; on the 4 validation pages it failed although the word F1 rose "
                "from 0.884 to 0.915. The limits are constants of the carried `metrics.py` (Section 2) and are not parameters: they "
                "were fixed before the test pages were ever scored.\n\n"
                "## 7. Score the frozen model · [Evaluation practice]\n\n"
                "The comparison has four rows; this section fills three. **Empty** predicts nothing for every line (CER exactly 1). "
                "**Constant** predicts one training transcript, the one closest to all others, for every line: what corpus "
                "statistics give without looking at the image. **Frozen** is the downloaded model, reading each line with the "
                "text-only prompt. The cell also converts the 20 test pages with the frozen model, two at a time, the setting the "
                "full-size run timed; Section 10 compares them with the adapted output. Line texts stay in memory for "
                "`predictions.csv`; `results.json` gets only the numbers.\n\n"
                "**Predict before running:** will the frozen model beat the constant line? By a lot?"
            ),
            "code": _c(FROZEN_CODE),
        },
        {
            "md": (
                "**What to notice (Section 7):** the three rows, the number of truncated lines, and the pages converted.\n\n"
                "<details><summary>Check your reasoning</summary>The frozen model beats both baselines but is far from perfect: on "
                "the 60 validation lines its CER was 0.6345 in the full-size run (validation, not test). The lines are 19th- and "
                "20th-century French handwriting and the model was trained mostly on print. The constant line scores near 1, because "
                "nearly every character is a substitution.</details>\n\n"
                "## 8. Fine-tune · [Concept]\n\n"
                "`adapt` trains a rank-16 LoRA adapter (alpha 32, no dropout) on the attention and MLP projections of all 28 decoder "
                "layers, 7,110,656 parameters; everything else stays frozen. Before training, the frozen model converts the 24 replay "
                "pages as `convert` would (greedy, 4096 tokens); each output becomes that page's target. An output that was cut off, "
                "does not parse, has no text or is longer than a training target may be drops its page with one printed line, and "
                "fewer than 16 usable pages stop the run. Each epoch then holds all 600 lines (batches of 8) and all 48 drawn and "
                "usable replay pages (batches of 2) in a seeded order, at a learning rate of 1e-4, in float32. The vision encoder runs "
                "once per image and its output is reused every epoch. After every epoch the 60 validation lines are scored.\n\n"
                "The epoch is chosen on validation data only: epochs are tried from the lowest validation CER up, and the first that "
                "passes the four retention rules on the 12 drawn and 4 real validation pages is kept. The untuned model (epoch 0) can "
                "never be chosen, so an adapter that does nothing cannot pass. If no epoch passes, the lowest CER is kept and the "
                "run is marked as failing retention. Progress is printed after every stage; this cell is calculated at about 78 to 81 minutes on a T4.\n\n"
                "**Predict before running:** will the validation CER fall every epoch, or rise again after a while?"
            ),
            "code": _c(ADAPT_CODE),
        },
        {
            "md": (
                "**What to notice (Section 8):** the training loss of lines and pages per epoch, `val_cer` per epoch, the selected "
                "epoch and whether retention passed on the validation pages.\n\n"
                "<details><summary>Check your reasoning</summary>The training loss keeps falling, but the validation CER does not: in "
                "the full-size validation run it went 0.6345 (untuned), 0.5852, 0.5746, 0.6573, 0.6601, so epoch 2 was kept. After "
                "that the adapter fits the 600 training lines better and new lines worse. 60 validation lines are few, so the choice "
                "itself is noisy.</details>\n\n"
                "## 9. Score again · [Evaluation practice]\n\n"
                "The same 140 test lines and 20 test pages, with the adapter on. This completes the four rows.\n\n"
                f"{ONE_SPLIT} {BELFORT} {SMOLDOCLING}\n\n"
                "**Predict before running:** will the adapted CER be lower than the frozen one on the test lines?"
            ),
            "code": _c(ADAPTED_CODE),
        },
        {
            "md": (
                "**What to notice (Section 9):** the four rows, `cer_gain` (frozen minus adapted; positive is better) and the "
                "average output length. If there is no gain, the cell says so plainly and the notebook goes on.\n\n"
                "<details><summary>Check your reasoning</summary>On validation data the adapter lowered the CER from 0.6345 to "
                "0.5746. The test lines are other lines from the same documents, so a similar gain is plausible, but nothing on "
                "this page was measured on them before you ran it. A longer average output after tuning would mean the model "
                "writes more, not necessarily better.</details>\n\n"
                "## 10. Check retention on the test pages · [Evaluation practice]\n\n"
                "The four rules of Section 6 on the 12 rendered and 8 real test pages, comparing the outputs of Sections 7 and 9. The "
                "cell prints each rule with its value and limit, then the pages that changed most: on a rendered page by the WER "
                "rise, on a real page by the F1 drop. The two pages that changed most are shown.\n\n"
                "**Predict before running:** if one rule fails, which is it most likely to be?"
            ),
            "code": _c(RETENTION_CODE),
        },
        {
            "md": (
                "**What to notice (Section 10):** four lines with `pass` or `FAIL`, the overall result, and the pages that "
                "changed most with the sign of the change.\n\n"
                "<details><summary>Check your reasoning</summary>On the validation pages the rule closest to its limit was the real "
                "pages' F1: two of four pages dropped, by up to 0.023 against a page limit of 0.05, while the mean rose. Tables with "
                "many numbers are where a word can change. The test pages were never scored before this cell, so this is the first "
                "independent check of the rule that was set on validation data.</details>\n\n"
                "## 11. Export · [Engineering]\n\n"
                "Everything goes to `outputs/`, each file written to a temporary name and then renamed:\n\n"
                "- `results.json`: the four rows (numbers only), the retention report of the test pages, the record of `adapt` "
                "(settings, losses, validation CER, the selected epoch, the validation retention reports), the digests of the data, "
                "the model identity, the runtime and the minutes per stage. It holds no line or page text.\n"
                "- `predictions.csv`: one row per test line with the transcript, the frozen and the adapted output, and each CER. A "
                "text with a comma is quoted.\n"
                "- `retention.csv`: one row per test page with the numbers of both models.\n"
                "- `page.md`, `page.html`, `page.json`: the sample page of Section 4.\n"
                "- `adapter/`: `adapter_model.safetensors` (tensors only, no pickle), `adapter_config.json` and `manifest.json` "
                "with the base model, its weight digest, the file digests, the training record and the results. `save_artifact` "
                "writes to a temporary folder, reads it back and checks it before renaming it. The adapter is safetensors and its "
                "configuration plain JSON, as ARTIFACT_SPEC 2.0 §22 (SER7-SER13) asks of weights that are published."
            ),
            "code": _c(EXPORT_CODE),
        },
        {
            "md": (
                "## 12. Reload in a fresh process, and the summary · [Engineering]\n\n"
                "An adapter is only useful if it can be loaded elsewhere. The cell records the adapter's output on 8 validation lines "
                "and 1 validation page, then starts a **new Python process** that runs the carried `reload_check.py`: it verifies the "
                "base snapshot again, loads `outputs/adapter` with `from_artifact`, which refuses a wrong base, a missing file or a "
                "changed byte, and compares the new output with the recorded one, field by field. It also records the frozen model's "
                "output on the same inputs: exit code 0 means every result is identical **and** at least one of them differs from "
                "the frozen model's, which shows that the adapter was applied. The count is printed and kept in `results.json`.\n\n"
                "**Predict before running:** will the reloaded adapter give exactly the same text, token for token?"
            ),
            "code": _c(RELOAD_CODE),
        },
        {
            "md": (
                "**What to notice:** `exit_code: 0` and the compared counts. In the full-size validation run 9 of 9 results were "
                "identical.\n\n"
                "The last cell of the default path prints the result in plain words: the CER gain or `NO CER GAIN`, retention "
                "`PASSED` or `FAILED`, the reload, and the minutes. Then it prints `results.json` exactly as written, between the "
                "lines `----- results.json begin -----` and `----- results.json end -----`, and its SHA-256. "
                "`tools/extract_results.py` in the repository cuts it out of the executed notebook and checks the digest, so a run "
                "can be recorded from the notebook alone."
            ),
            "code": _c(SUMMARY_CODE),
        },
        {
            "md": (
                "## Interpretation and limits\n\n"
                "The four rows of Section 9 say how well this one adapter reads these 140 lines. "
                f"{ONE_SPLIT} {BELFORT} The lines come from one archive, in one language and a few hands, so the number says "
                "nothing about other scripts, languages or scans. The retention check says whether page conversion survived on 20 "
                f"pages. {CLEAN_PAGES} {F1_RULE} {RULE_REPLACED} A table counts as correct with 90% of its cells equal, so a wrong "
                f"number in a table can pass. {SMOLDOCLING}\n\n"
                "Successful execution proves that the recorded repository revision's package, carried in this notebook, can stage and "
                "verify the pinned model, convert and export a page, fine-tune and select an adapter on validation data, score it on "
                "held-out data against baselines, apply the fixed retention rules, export an adapter that reloads identically in a "
                "fresh process, and write the outputs shown, without the repository being reachable. It does **not** establish "
                "benchmark superiority, reproduction of IBM's reported scores, accuracy on other handwriting or on real scans, or "
                "fitness for production use.\n\n"
                "**Next experiments:** run Section 13 to compare the 2B model on the sample page; run Section 14 with lines from your "
                "own documents and compare the frozen and adapted rows.\n\n"
                "## Conclusion (your notes)\n\n"
                "Optional. Fill in from your own run, one sentence each:\n\n"
                "1. On the 140 test lines the CER went from ___ (frozen) to ___ (adapted), against ___ for the constant line.\n"
                "2. The retention check ___ on the test pages; the page that changed most was ___.\n"
                "3. What these numbers do not tell me: ___.\n\n"
                "## 13. Optional: the 2B model on the sample page · [Concept]\n\n"
                "Off by default. The 2B model [1] is used for inference only: this notebook does not adapt it, and it has no density "
                "router, so its route cannot be chosen. Tick `RUN_2B` and run the cell: it writes the 2B manifest, downloads about "
                f"{MANIFEST_2B['totalBytes'] / 1e9:.1f} GB at the pinned revision with every file checked, moves the 500M model off the GPU for the duration, and converts "
                "the sample page of Section 4."
            ),
            "code": _two_b_code(),
        },
        {
            "md": (
                "## 14. Your own lines (BYOD) · [Evaluation practice]\n\n"
                "Optional, and **off by default**: Run all only prints that it was skipped. Use it after the default path.\n\n"
                "**What it accepts.** A zip file or folder with line images (PNG, JPEG, TIFF, BMP, WebP or GIF; one line of text "
                "each) and a `transcripts.csv` in UTF-8 with the columns `file` and `text`, and optionally `id` for every row. "
                '**Put quotes around a text that contains a comma**, for example `line-1.png,"Paris, le 3 mai"`. An unquoted '
                "comma is refused, except that with an `id` column a short unquoted rest can be read as the id: always quote "
                "texts that contain commas. Every image needs a row and every row an image. At least "
                f"{BYOD_MINIMUM['total']} distinct images are needed (split {BYOD_MINIMUM['train']} / "
                f"{BYOD_MINIMUM['validation']} / {BYOD_MINIMUM['test']}); duplicates are removed first. "
                f"At most {MAX_RECORDS:,} images, each image file at most {MAX_IMAGE_BYTES // 2**20} MiB, "
                f"`transcripts.csv` at most {MAX_CSV_BYTES // 2**20} MiB and {MAX_TOTAL_BYTES // 2**30} GiB in all; "
                "anything larger is refused without being read whole.\n\n"
                "**What happens.** Tick `USE_BYOD` and set `BYOD_PATH`, or leave it empty in Colab for the upload dialog (one zip). "
                f"The lines are split {BYOD_SPLIT_PERCENT[0]} / {BYOD_SPLIT_PERCENT[1]} / {BYOD_SPLIT_PERCENT[2]} with a fixed "
                "seed, the frozen model is scored on your test part, `adapt` trains a "
                "new adapter on your train part with the drawn pages and the 24 replay pages mixed in, as in Section 8, and checks "
                "retention on the validation pages, and "
                "the adapted model is scored. The frozen pre-pass over the replay pages adds several minutes, and the run stops if "
                "fewer than 16 of them are usable. Results, predictions and the adapter go to `outputs/byod_<n>/`; the default path's "
                "files stay as they are. The adapter of Section 8 is kept in CPU memory while yours trains and is loaded again "
                "afterwards, also after an error or an interrupt, so Sections 9 to 12 still describe it. The cell needs Sections 4, "
                "5 and 7 (it says which to run first), not the hour of Section 8. An input the cell cannot use is refused with one line, `Refused: <file>: <reason>`, and no traceback; "
                "nothing is trained. Fix the input and run the cell again.\n\n"
                f"**Your data.** {ON_COLAB} This notebook sends it to no external service. {NO_CONFIDENTIAL} The same applies to "
                "personal, restricted or regulated data unless you are authorised to process it in this environment."
            ),
            "code": _c(BYOD_CODE),
        },
    ],
    "closing": (
        "## Troubleshooting\n\n"
        "| Symptom | Likely cause | What to do |\n"
        "|---|---|---|\n"
        "| Section 1 stops with `This notebook needs a Linux x86_64 runtime` | not a Colab or Linux runtime | Use Google Colab. |\n"
        "| `The pinned uv wheel failed its size/SHA-256 check`, or `CalledProcessError` from `uv pip install` | a network failure or an altered download | Run the Section 1 cell again; never edit a digest or loosen a pin. |\n"
        "| `No GPU` printed in Section 3 | a CPU runtime | *Runtime → Change runtime type → T4 GPU*, then Run all. |\n"
        "| `sha256 … != manifest` or a download error in Section 3 | the Hub was unreachable, or a file changed | Run the cell again; a file that does not match is never loaded. |\n"
        "| `The drawn pages have the digest …` in Section 5 | the font or Pillow drew the pages differently | Do not continue: the scores would not be comparable. Start a fresh runtime. |\n"
        "| `CUDA out of memory` in Section 8 | another notebook or the 2B model holds GPU memory | Restart the session and choose Run all with RUN_2B off. |\n"
        "| `… exists from an earlier run` in Section 11 | `outputs/adapter` is left from an earlier run; nothing was written | Move or delete it, then run the cell again. |\n"
        "| `Run Section N first` | a cell was run before the section it builds on, or after a restart | Run that section, then the cell again. |\n"
        "| `No adapter is loaded` in Sections 9 to 12 | Section 8 was interrupted or failed | Run Section 8 again. |\n"
        "| `The adapter did not reload to identical results` in Section 12 | a changed file in `outputs/adapter`, or another device | Do not use the adapter; run the notebook again from the top. |\n"
        "| `Refused: <file>: …` in Section 14 | a missing path, no upload dialog, several files, or a problem in `transcripts.csv` | Follow the message (for example, quote a text with a comma) and run Section 14 again. |\n"
        "| `The isolated environment's Python process exited` | the worker ran out of memory | Restart the session and choose Run all. |\n\n"
        "## References\n\n"
        '[1] IBM Research, "granite-docling-v2-500m" and "granite-docling-v2-2b," model cards, Hugging Face, 2026. [Online]. Available: https://huggingface.co/ibm-granite/granite-docling-v2-500m, https://huggingface.co/ibm-granite/granite-docling-v2-2b\n\n'
        '[2] Docling Project, "docling-core," GitHub repository. [Online]. Available: https://github.com/docling-project/docling-core\n\n'
        '[3] E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022. [Online]. Available: https://arxiv.org/abs/2106.09685\n\n'
        '[4] Teklia, "Belfort-line," dataset (MIT), Hugging Face, revision c4a74bbd39f2df314752e7e6026649a39d365cbb; its transcripts come from a crowdsourcing campaign described by S. Tarride *et al.*, 2023, doi: 10.1145/3604951.3605517. [Online]. Available: https://huggingface.co/datasets/Teklia/Belfort-line\n\n'
        '[5] B. Pfitzmann, C. Auer, M. Dolfi, A. S. Nassar, and P. Staar, "DocLayNet: A large human-annotated dataset for document-layout segmentation," in *Proc. ACM SIGKDD*, 2022, doi: 10.1145/3534678.3539043. [Online]. Available: https://huggingface.co/datasets/docling-project/DocLayNet-v1.2\n\n'
        f'[6] K. Valcorza, "{REPO}: README, model card and data," GitHub repository. [Online]. Available: {REPO_URL}/blob/main/README.md, {REPO_URL}/blob/main/MODEL_CARD.md, {REPO_URL}/blob/main/docs/DATA.md'
    ),
}
