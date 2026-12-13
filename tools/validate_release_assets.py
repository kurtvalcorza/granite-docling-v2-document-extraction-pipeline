"""Static release-asset validation for the Granite Docling V2 document extraction pipeline.

Adapted from swin-detection-pipeline `origin/main` (tools/validate_release_assets.py, NOTEBOOK_SPEC 3.0) for an E2E
notebook that carries its package as files (generator /2.4-gdv2, NOTEBOOK_SPEC 3.1). It checks the standalone tutorial
notebook, the tutorial registry, the model card, README, STATUS.md and the weight documentation for conformance and
for consistency with each other, and runs the generator parity check (PAR3).

The model card's results are checked against the run they quote: while no test result has been recorded, the card
must say so and its results table must be empty; once it names a recorded `results.json`, every row of the table
must show the value at its key there (floats with exactly 4 decimals), and the prose of that section may state no
number and no pass or fail. Validation numbers may appear only on lines that say they are validation.

This is source validation only. A PASS here is NOT clean-runtime execution evidence; the release gate is defined in
docs/release-verification.md.

    python tools/validate_release_assets.py     # exit 0 when every check passes, 1 otherwise
"""

# ruff: noqa: E501  -- rule messages name the file and requirement in full; they are kept on one line
from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "granite_docling_v2_document_extraction_pipeline"
REPO_NAME = "granite-docling-v2-document-extraction-pipeline"
NOTEBOOK_NAME = "granite_docling_v2_document_extraction_colab.ipynb"
NOTEBOOK_SPEC = "3.1"
MODEL_ID = "ibm-granite/granite-docling-v2-500m"
MODEL_REVISION = "5c755096c2bda47ca448794fb842f758dd959a58"
MODEL_2B_REVISION = "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"
# Other 40-hex revisions a document may cite: the Belfort parquet conversion and DocLayNet v1.2.
KNOWN_SHAS = frozenset(
    {
        MODEL_2B_REVISION,
        "c4a74bbd39f2df314752e7e6026649a39d365cbb",
        "0daf93102e2efce76c3e11a274a5e0d0969391d3",
    }
)
FORM_DEFAULTS = {"USE_BYOD": False, "BYOD_PATH": "", "RUN_2B": False}
STATUS_TOKENS = ("scaffold", "candidate", "release")
# `adaptation.MIN_REPLAY_PAGES`: a recorded default run must show at least this many replay pages trained on.
MIN_REPLAY_PAGES = 16
NO_RESULT = "No test result has been recorded yet."
RESULTS_SOURCE = re.compile(r"^Source: `(docs/execution-evidence/[^`]+/results\.json)`$", re.M)
# The full-size validation run (docs/phase3-result.md): numbers that must never be quoted as test results.
VALIDATION_NUMBERS = ("0.6345", "0.5852", "0.5746", "0.6573", "0.6601", "0.884", "0.915")
SECTION_ORDER = (
    "## Prerequisites",
    "## 1. Install the pinned runtime",
    "## 2. Pipeline code (carried verbatim from",
    "## 3. Pin, stage and verify the model",
    "## 4. Convert a public page and export it",
    "## 5. Lines and pages",
    "## 6. The retention rules",
    "## 7. Score the frozen model",
    "## 8. Fine-tune",
    "## 9. Score again",
    "## 10. Check retention on the test pages",
    "## 11. Export",
    "## 12. Reload in a fresh process, and the summary",
    "## Interpretation and limits",
    "## Conclusion (your notes)",
    "## 13. Optional: the 2B model on the sample page",
    "## 14. Your own lines (BYOD)",
    "## Troubleshooting",
    "## References",
)
MARKDOWN_MARKERS = (
    f"**Notebook specification:** DIMER Notebook Specification {NOTEBOOK_SPEC} — **standalone** (§4)",
    "**Profile:** `E2E`",
    "**Mode:** `GUIDED`",
    "**Kind:** `TUTORIAL`",
    "**Run all:**",
    "**Bring Your Own Data:**",
    "**This notebook is standalone.**",
    "**Learning objectives:**",
    "Successful execution proves that the recorded repository revision",
    "without the repository being reachable",
    "It does **not** establish benchmark superiority",
    "a table counts as correct with 90% of its cells equal",
    "Put quotes around a text that contains a comma",
    "> **⚠️ Notice.** For research, training and evaluation only.",
    f"https://github.com/kurtvalcorza/{REPO_NAME}/blob/main/MODEL_CARD.md",
)
CODE_MARKERS = (
    "PINS = [",
    "NOTEBOOK_SOURCE = {",
    "_ip.input_transformers_cleanup.append(_route_to_isolated_runtime)",
    "MANIFEST = json.loads(r'''",
    "pipe = GraniteDoclingV2Pipeline.from_pretrained(allow_download=True)",
    "pipe.export(page, OUTPUT_DIR / 'page')",
    "pipe.adapt(train_lines, val_lines, pages=train_pages, real_pages=real_val_pages, progress=follow)",
    "retention_report(rendered, real_entries)",
    "pipe.save_artifact(ADAPTER_DIR",
    "str(CARRIED_ROOT / 'reload_check.py')",
    "from google.colab import files",
    "files.upload()",
)
# Patterns that must never appear in any code cell (comment-stripped).
FORBIDDEN_PATTERNS = (
    ("credential in clone URL", re.compile(r"https://[^/'\"\s]*@github\.com/|x-access-token:")),
    (
        "repository clone or download (ST1)",
        re.compile(
            r"\bgit\b[^\n]*\bclone\b|github\.com/kurtvalcorza|raw\.githubusercontent\.com/kurtvalcorza", re.I
        ),
    ),
    ("mutable git dependency (MOD14)", re.compile(r"git\+https?://(?![^\n]*@[0-9a-f]{40}\b)")),
    (
        "editable or package self-install",
        re.compile(
            r"""['"](?:-e|--editable)['"]|pip install (?:-e|--editable)\b|pip install[^\n]*granite.docling.v2.document"""
        ),
    ),
    ("mutable model reference (MOD14)", re.compile(r"revision\s*=\s*['\"](?:main|latest)['\"]")),
    ("trust_remote_code enabled", re.compile(r"trust_remote_code['\"]?\s*[=:]\s*True")),
    (
        "unsafe deserialization",
        re.compile(
            r"\bpickle\.load|\btorch\.load\s*\((?![^)]*weights_only\s*=\s*True)|weights_only\s*=\s*False"
        ),
    ),
    ("archive extractall", re.compile(r"\.extractall\s*\(")),
    ("notebook magic or shell escape", re.compile(r"(?m)^\s*[%!]|get_ipython\(\)")),
    ("token or login", re.compile(r"notebook_login|HF_TOKEN\s*=|login\(token")),
)
PLACEHOLDER = re.compile(r"\b(TODO|TBD|FIXME)\b|Insert text here|Tooltip:", re.I)
UNSUPPORTED_CLAIMS = re.compile(
    r"\b(production[- ]ready|battle[- ]tested|state[- ]of[- ]the[- ]art results (were|are) reproduced"
    r"|benchmark superiority (is|was) (shown|established)|is release-grade|now release-grade)\b",
    re.I,
)
REQUIRED_CARD_HEADINGS = [
    (4, "Description"),
    (4, "Intended Use and Limitations"),
    (6, "Primary Intended Uses"),
    (6, "Primary Intended Users"),
    (6, "Out-of-scope use cases"),
    (4, "Factors"),
    (6, "Groups"),
    (6, "Instrumentation"),
    (6, "Environment"),
    (4, "Metrics"),
    (6, "Performance Measures"),
    (6, "Decision thresholds"),
    (6, "Approaches to uncertainty and variability"),
    (4, "Ethical considerations and biases"),
    (6, "Data"),
    (6, "Human Life"),
    (6, "Mitigations"),
    (6, "Risks and harms"),
    (6, "Use cases"),
]


class ValidationError(AssertionError):
    """Raised for any release-asset defect; the message names the file and the rule."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _cell_source(cell: dict) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value


def _strip_comments(source: str) -> str:
    """The source without comment tokens (string contents are kept)."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):
        return source
    return tokenize.untokenize(
        (t.type, "" if t.type == tokenize.COMMENT else t.string, t.start, t.end, t.line) for t in tokens
    )


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    _check(spec is not None and spec.loader is not None, f"tools/{name}.py is required")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# --- notebook --------------------------------------------------------------------------------------


def validate_notebook() -> None:
    path = ROOT / "tutorials" / NOTEBOOK_NAME
    _check(path.is_file(), f"tutorials/{NOTEBOOK_NAME} is missing")
    notebook = json.loads(_read(path))
    meta = notebook["metadata"]["dimer"]
    expected = {
        "notebook_profile": "E2E",
        "notebook_mode": "GUIDED",
        "notebook_kind": "TUTORIAL",
        "notebook_spec": NOTEBOOK_SPEC,
        "standalone": True,
    }
    for key, value in expected.items():
        _check(
            meta.get(key) == value,
            f"{path.name}: metadata.dimer.{key} must be {value!r}, found {meta.get(key)!r}",
        )
    cells = notebook["cells"]
    _check(
        all(not c.get("outputs") for c in cells if c["cell_type"] == "code"),
        f"{path.name}: committed cells must have no outputs",
    )
    code = [_cell_source(c) for c in cells if c["cell_type"] == "code"]
    markdown = "\n".join(_cell_source(c) for c in cells if c["cell_type"] == "markdown")
    for index, source in enumerate(code):
        try:
            ast.parse(source)
        except SyntaxError as error:
            raise ValidationError(f"{path.name}: code cell {index} does not parse: {error}") from None
    stripped = "\n".join(_strip_comments(source) for source in code)
    for name, pattern in FORBIDDEN_PATTERNS:
        found = pattern.search(stripped)
        _check(found is None, f"{path.name}: {name}: {found.group(0) if found else ''!r}")
    joined = "\n".join(code)
    for marker in CODE_MARKERS:
        _check(marker in joined, f"{path.name}: code marker missing: {marker!r}")
    for marker in MARKDOWN_MARKERS:
        _check(marker in markdown, f"{path.name}: markdown marker missing: {marker!r}")
    for statement in _load_tool("notebook_template").REQUIRED_STATEMENTS:
        _check(statement in markdown, f"{path.name}: required statement missing: {statement!r}")
    forms = dict(re.findall(r"^(\w+) = (.+?)\s+# @param", joined, re.M))
    for name, value in FORM_DEFAULTS.items():
        _check(
            name in forms and ast.literal_eval(forms[name]) == value,
            f"{path.name}: form field {name} must default to {value!r}",
        )
    headings = [line for line in markdown.splitlines() if line.startswith("## ")]
    positions = []
    for section in SECTION_ORDER:
        found = [i for i, line in enumerate(headings) if line.startswith(section)]
        _check(len(found) == 1, f"{path.name}: section {section!r} must appear exactly once")
        positions.append(found[0])
    _check(positions == sorted(positions), f"{path.name}: sections are out of the spec 5.8 order")
    build = _load_tool("build_notebook")
    template = _load_tool("notebook_template").TEMPLATE
    rendered = build.to_bytes(build.render(ROOT, template, meta["generated_from"]["revision"]))
    _check(
        path.read_bytes().replace(b"\r\n", b"\n") == rendered,
        f"{path.name}: stale; run python tools/build_notebook.py (PAR3)",
    )


# --- documents -------------------------------------------------------------------------------------


def validate_model_card() -> None:
    text = _read(ROOT / "MODEL_CARD.md")
    _check(text.startswith("---\n"), "MODEL_CARD.md must start with YAML front matter")
    front = text.split("---", 2)[1]
    for line in (
        "license: apache-2.0",
        'model_card_spec: "1.2"',
        "pipeline_tag: image-text-to-text",
        f"base_model: {MODEL_ID}",
        "date_published:",
    ):
        _check(line in front, f"MODEL_CARD.md front matter must declare {line!r}")
    _check(not PLACEHOLDER.search(text), "MODEL_CARD.md contains placeholder or scaffolding text")
    _check(
        not UNSUPPORTED_CLAIMS.search(text), "MODEL_CARD.md makes an unsupported release or benchmark claim"
    )
    _check(len(re.findall(r"(?m)^# (?!#)(.+)$", text)) == 1, "MODEL_CARD.md must have exactly one H1")
    found = [(len(m.group(1)), m.group(2).strip()) for m in re.finditer(r"(?m)^(#{1,6})\s+(.+?)\s*$", text)]
    positions = []
    for heading in REQUIRED_CARD_HEADINGS:
        matches = [
            i
            for i, item in enumerate(found)
            if item[0] == heading[0] and item[1].casefold() == heading[1].casefold()
        ]
        _check(len(matches) == 1, f"MODEL_CARD.md: required heading missing or repeated: {heading}")
        positions.append(matches[0])
    _check(positions == sorted(positions), "MODEL_CARD.md: required headings are out of order")
    for needed in (
        "## Immutable provenance",
        "## Test results",
        "a table counts as correct with 90% of its cells equal",
        "Rendered pages are cleaner than real scans",
    ):
        _check(needed in text, f"MODEL_CARD.md must contain {needed!r}")
    validate_card_results(text)


# The results table's header is fixed, word for word; a reworded header row is refused like any other row.
RESULTS_HEADER = ["Result", "`results.json` key", "Value"]
# Where the Test results section ends: the next `## ` heading, or the ethics block that the model-card layout puts
# right after it, whichever comes first. Sub-headings (`###`, `####`) before that belong to the section.
_SECTION_END = re.compile(r"\n## |\n#### Ethical considerations and biases[ \t]*(?:\n|$)")
# A bad result that the card must state, and only then (spec 5.6). Matched without case to catch rewordings.
_LEAD_MARKERS = {
    "no_gain": re.compile(r"no cer gain", re.I),
    "retention": re.compile(r"retention failed on the test pages", re.I),
}
_KEY_CELL = re.compile(r"`([A-Za-z_]\w*(?:\.\w+)*)`")
_SEPARATOR = re.compile(r":?-{3,}:?")
# In the prose of the results section: any digit, or a verdict word. Results live only in the checked table.
_PROSE_RESULT = re.compile(r"\d|\b(?:pass|passed|passes|passing|fail|failed|fails|failing)\b", re.I)


def _results_rows(section: str) -> list[tuple[str, str, str]]:
    """The rows of the results table as (label, key, shown). Any other table row in the section is refused."""
    rows = []
    for line in section.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells == RESULTS_HEADER or all(_SEPARATOR.fullmatch(cell) for cell in cells):
            continue
        key = _KEY_CELL.fullmatch(cells[1]) if len(cells) == 3 else None
        _check(
            key is not None and not any(_KEY_CELL.search(cell) for cell in (cells[0], cells[2])),
            f"MODEL_CARD.md: a Test results table row must read | label | `results.json key` | value |: {line.strip()[:120]!r}",
        )
        rows.append((cells[0], key.group(1), cells[2]))
    return rows


def _value_at(results: dict, key: str):
    value = results
    for part in key.split("."):
        _check(
            isinstance(value, dict) and part in value,
            f"MODEL_CARD.md: the key {key!r} is not in the recorded results.json",
        )
        value = value[part]
    return value


def _same(shown: str, value) -> bool:
    """A bool as true/false, an integer as an integer, a float with exactly 4 decimals, a text as it is."""
    if isinstance(value, bool):
        return shown == str(value).lower()
    if isinstance(value, int):
        return re.fullmatch(r"-?\d+", shown) is not None and int(shown) == value
    if isinstance(value, float):
        return re.fullmatch(r"-?\d+\.\d{4}", shown) is not None and shown == f"{value:.4f}"
    if isinstance(value, str):
        return shown == value
    return False  # a list, an object or null is not one value to show


def validate_card_results(text: str, root: Path = ROOT) -> None:
    """The card's results table against the recorded results.json, or the "no result" state.

    The section runs from `## Test results` to the next `## ` heading or the ethics block, whichever comes first,
    sub-headings included. Every table row in it must be `| label | `key` | value |` under the fixed header
    `RESULTS_HEADER` (a reworded header row is refused: the header is fixed) and is compared with the value at its
    key; floats are shown with exactly 4 decimals. The prose of the section holds no digit and no pass or fail, so
    a result cannot be stated outside the checked table.

    The named results.json must come from the committed notebook (`notebook_source.module_sha256` equals the
    notebook's `metadata.dimer.generated_from.module_sha256`). The notebook's sentence for no CER gain
    (`NO_GAIN_RESULT`, with the number of test lines) stands in the card's lead exactly when results.json has
    `lines.cer_gain <= 0`, and its sentence for a failed retention check (`TEST_RETENTION_FAILED`) exactly when
    `pages.passed` is false; a sentence that is not due appears nowhere. Before a result is recorded neither
    appears. The named results.json must also show the replay pages: an `adapt.replay` record with at least
    `MIN_REPLAY_PAGES` page ids under `pages`.
    """
    _check("## Test results" in text, "MODEL_CARD.md must have a '## Test results' section")
    after = text.split("## Test results", 1)[1]
    section = _SECTION_END.split(after, maxsplit=1)[0]
    rows = _results_rows(section)
    source = RESULTS_SOURCE.search(section)
    for line in section.splitlines():
        if line.lstrip().startswith("|") or RESULTS_SOURCE.fullmatch(line.strip()):
            continue
        found = _PROSE_RESULT.search(line)
        if found:
            raise ValidationError(
                f"MODEL_CARD.md: the Test results prose states {found.group(0)!r} outside the checked table: {line.strip()[:120]!r}"
            )
    if source is None:
        _check(
            NO_RESULT in section,
            f"MODEL_CARD.md: without a recorded results.json the Test results section must say {NO_RESULT!r}",
        )
        _check(
            not rows, "MODEL_CARD.md: the results table must be empty while no test result has been recorded"
        )
    else:
        _check(
            NO_RESULT not in section,
            "MODEL_CARD.md: the card names a recorded results.json but still says no result was recorded",
        )
        path = root / source.group(1)
        _check(path.is_file(), f"MODEL_CARD.md: the recorded results file {source.group(1)} does not exist")
        _check(bool(rows), "MODEL_CARD.md: the results table is empty although a results.json is named")
        results = json.loads(_read(path))
        _validate_notebook_source(results, source.group(1), root)
        _validate_replay(results, source.group(1))
        for label, key, shown in rows:
            value = _value_at(results, key)
            _check(
                _same(shown, value),
                f"MODEL_CARD.md: {label!r} shows {shown} but {source.group(1)} has {key} = {value!r} (floats with exactly 4 decimals)",
            )
    _validate_lead(text, None if source is None else results, None if source is None else source.group(1))
    for number in VALIDATION_NUMBERS:
        for line in text.splitlines():
            if re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", line):
                _check(
                    "validation" in line.lower(),
                    f"MODEL_CARD.md quotes the validation number {number} on a line that does not say it is validation: {line.strip()[:120]!r}",
                )


def _validate_replay(results: dict, name: str) -> None:
    """The recorded run trained with replay pages: `adapt.replay.pages` lists at least `MIN_REPLAY_PAGES` ids."""
    adapt = results.get("adapt") if isinstance(results, dict) else None
    replay = adapt.get("replay") if isinstance(adapt, dict) else None
    pages = replay.get("pages") if isinstance(replay, dict) else None
    _check(
        isinstance(pages, list),
        f"{name} has no adapt.replay record: the default run trains with the replay pages",
    )
    _check(
        len(pages) >= MIN_REPLAY_PAGES,
        f"{name} records {len(pages)} replay pages in adapt.replay.pages; at least {MIN_REPLAY_PAGES} are needed",
    )


def _validate_notebook_source(results: dict, name: str, root: Path) -> None:
    """The recorded run is a run of the committed notebook: its `notebook_source.module_sha256` equals the
    committed notebook's `metadata.dimer.generated_from.module_sha256`."""
    notebook = root / "tutorials" / NOTEBOOK_NAME
    _check(
        notebook.is_file(),
        f"MODEL_CARD.md names {name}, but the committed notebook {notebook.name} is missing",
    )
    committed = json.loads(_read(notebook)).get("metadata", {}).get("dimer", {}).get("generated_from", {})
    recorded = results.get("notebook_source") if isinstance(results, dict) else None
    recorded = recorded.get("module_sha256") if isinstance(recorded, dict) else None
    _check(
        isinstance(recorded, str) and recorded == committed.get("module_sha256"),
        f"{name} records notebook_source.module_sha256 {recorded!r}, not the committed notebook's "
        f"{committed.get('module_sha256')!r}: a run of another package source is history, not evidence",
    )


def card_lead(text: str) -> str | None:
    """The card's lead: the text between the `# ` title and `## Model details`, or None without both."""
    title = re.search(r"^# .*$", text, re.M)
    details = re.search(r"^## Model details[ \t]*$", text, re.M)
    if title is None or details is None or details.start() < title.end():
        return None
    return text[title.end() : details.start()]


def _validate_lead(text: str, results: dict | None, name: str | None) -> None:
    """The card states no CER gain and a failed retention check exactly when the recorded results say so.

    A due sentence must stand in the card's lead (`card_lead`, between the `# ` title and `## Model details`);
    a sentence that is not due may appear nowhere in the card."""
    template = _load_tool("notebook_template")
    if results is None:
        for marker in _LEAD_MARKERS.values():
            if found := marker.search(text):
                raise ValidationError(
                    f"MODEL_CARD.md states {found.group(0)!r} although no test result has been recorded"
                )
        return
    gain, passed = _value_at(results, "lines.cer_gain"), _value_at(results, "pages.passed")
    _check(
        isinstance(gain, int | float) and not isinstance(gain, bool),
        f"{name}: lines.cer_gain is not a number",
    )
    _check(isinstance(passed, bool), f"{name}: pages.passed is not true or false")
    expected = {
        "no_gain": (gain <= 0, template.NO_GAIN_RESULT.format(count=_value_at(results, "lines.test_lines"))),
        "retention": (not passed, template.TEST_RETENTION_FAILED),
    }
    lead = card_lead(text)
    for what, (due, sentence) in expected.items():
        if due:
            _check(
                lead is not None and sentence in lead,
                f"MODEL_CARD.md must state in its lead (between the title and '## Model details'), as {name} records: {sentence!r}",
            )
        elif found := _LEAD_MARKERS[what].search(text):
            raise ValidationError(f"MODEL_CARD.md states {found.group(0)!r} but {name} does not record it")


def validate_identity_consistency() -> None:
    """The pinned model identity is the same in every document, and no unexplained revision is cited."""
    for name in ("README.md", "MODEL_CARD.md", "docs/WEIGHTS.md"):
        text = _read(ROOT / name)
        _check(MODEL_ID in text, f"{name} must name the upstream model `{MODEL_ID}`")
        _check(MODEL_REVISION in text, f"{name} must cite the immutable revision {MODEL_REVISION}")
        stray = sorted(
            {
                sha
                for sha in re.findall(r"\b[0-9a-f]{40}\b", text)
                if sha != MODEL_REVISION and sha not in KNOWN_SHAS
            }
        )
        _check(not stray, f"{name} cites an unexpected 40-hex revision: {stray}")


WEIGHT_DOCS = ("README.md", "MODEL_CARD.md", "docs/WEIGHTS.md")
EXTERNAL_WEIGHT_BYTES: dict[int, str] = {}
EXTERNAL_WEIGHT_DIGESTS: dict[str, str] = {}
_DIGEST = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{64}(?![0-9a-fA-F])")
_GROUPED = r"(\d{1,3}(?:[,   ]\d{3})+|\d+)"
_BYTE_COUNT = re.compile(r"(?<![\d,\-])" + _GROUPED + r"\s*bytes\b|totalBytes`?\s*" + _GROUPED)


def validate_weight_facts(root: Path = ROOT) -> None:
    """Every SHA-256 and byte count quoted in the weight prose comes from a committed manifest or a labelled entry."""
    digests: set[str] = set()
    sizes: set[int] = set()
    for path in sorted(root.glob("weights/*/dimer-base-manifest.json")):
        manifest = json.loads(_read(path))
        sizes.add(manifest["totalBytes"])
        for entry in manifest["files"]:
            digests.add(entry["sha256"])
            sizes.add(entry["bytes"])
    _check(bool(digests), "no weights/*/dimer-base-manifest.json to check weight facts against")
    for name in WEIGHT_DOCS:
        text = _read(root / name)
        bad = sorted(set(_DIGEST.findall(text)) - digests - set(EXTERNAL_WEIGHT_DIGESTS))
        _check(not bad, f"{name} cites SHA-256 digests that no manifest holds: {bad}")
        found = {int(re.sub(r"[,   ]", "", m.group(1) or m.group(2))) for m in _BYTE_COUNT.finditer(text)}
        bad_sizes = sorted(found - sizes - set(EXTERNAL_WEIGHT_BYTES))
        _check(not bad_sizes, f"{name} cites byte counts that no manifest holds: {bad_sizes}")


def _validate_release_evidence(token: str) -> None:
    """`candidate` and `release` need a recorded test result whose retention check passed."""
    card = _read(ROOT / "MODEL_CARD.md")
    section = _SECTION_END.split(card.split("## Test results", 1)[-1], maxsplit=1)[0]
    source = RESULTS_SOURCE.search(section) if "## Test results" in card else None
    _check(
        source is not None,
        f"STATUS.md says {token}, but MODEL_CARD.md names no recorded results.json (its 'Source:' line)",
    )
    path = ROOT / source.group(1)
    _check(path.is_file(), f"STATUS.md says {token}, but {source.group(1)} does not exist")
    pages = json.loads(_read(path)).get("pages")
    _check(
        isinstance(pages, dict) and pages.get("passed") is True,
        f"STATUS.md says {token}, but {source.group(1)} does not record pages.passed true",
    )


def validate_release_status() -> None:
    """STATUS.md, README.md and tutorials/README.md agree on one lifecycle token; `candidate` and `release`
    need the card to name a recorded results.json whose `pages.passed` is true."""
    status = _read(ROOT / "STATUS.md")
    match = re.search(r"Current status: \*\*(scaffold|candidate|release)\*\*", status)
    _check(
        match is not None,
        "STATUS.md must declare 'Current status: **scaffold**', '**candidate**' or '**release**'",
    )
    token = match.group(1)
    if token != "scaffold":
        _validate_release_evidence(token)
    readme = _read(ROOT / "README.md")
    _check("## Release status" in readme, "README.md must have a '## Release status' section")
    _check(
        readme.split("## Release status", 1)[1].lstrip().startswith(f"**{token}**"),
        f"README.md release status must open with **{token}**",
    )
    registry = _read(ROOT / "tutorials" / "README.md")
    _check(f"| `{token}` |" in registry, f"tutorials/README.md must record the `{token}` status")
    _check(
        "docs/release-verification.md" in registry,
        "tutorials/README.md must point at docs/release-verification.md",
    )
    for other in STATUS_TOKENS:
        if other != token:
            _check(
                f"| `{other}` |" not in registry,
                f"tutorials/README.md carries the conflicting status `{other}`",
            )
    for name in ("README.md", "STATUS.md", "tutorials/README.md", "docs/release-verification.md"):
        text = _read(ROOT / name)
        _check(not PLACEHOLDER.search(text), f"{name} contains placeholder text")
        _check(not UNSUPPORTED_CLAIMS.search(text), f"{name} makes an unsupported release or benchmark claim")
    _check(
        "## Recorded executions" in _read(ROOT / "docs" / "release-verification.md"),
        "docs/release-verification.md must have '## Recorded executions'",
    )
    for name in ("README.md", "tutorials/README.md"):
        _check(
            "quote" in _read(ROOT / name).lower(),
            f"{name} must tell users to quote a CSV text that contains a comma",
        )
    _check(
        "Transformers 5.27.0" in readme and "5.20.2" in readme,
        "README.md must explain the Transformers 5.27.0 exception to the fleet's 5.20.2",
    )


CHECKS = (
    validate_notebook,
    validate_model_card,
    validate_identity_consistency,
    validate_weight_facts,
    validate_release_status,
)


def validate_all() -> list[str]:
    problems = []
    for check in CHECKS:
        try:
            check()
        except ValidationError as error:
            problems.append(f"{check.__name__}: {error}")
    return problems


def main() -> int:
    problems = validate_all()
    print(
        "\n".join(problems)
        if problems
        else f"PASS: {len(CHECKS)} release-asset checks (source validation only, not execution evidence)"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
