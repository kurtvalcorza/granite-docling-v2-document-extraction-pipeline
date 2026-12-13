"""What the tutorial notebook must and must not do (task 12, spec 5.8)."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "tutorials" / "granite_docling_v2_document_extraction_colab.ipynb"
FORM = re.compile(r"^(\w+) = (.+?)\s+# @param", re.M)

# One exact sentence for each required statement. Two replace "a real-page change is not an accuracy score",
# which the rule change of 2026-12-12 made obsolete.
REQUIRED_STATEMENTS = (
    "Rendered pages are cleaner than real scans, so passing the retention check shows that tuning did "
    "not break clean page conversion, not that real documents are unaffected.",
    "Real pages are scored by word F1 against the PDF's own text layer, which ignores word order and "
    "layout and can differ from what the page shows.",
    "The real-page rule was replaced after the validation run, and its limits were set from the 4 "
    "validation pages.",
    "The Belfort lines may have been in the model's training data, so this notebook cannot rule out that "
    "the frozen model has seen them.",
    "smoldocling's test CER of 1.439 frozen and 0.782 adapted come from a separate recorded run, not from "
    "this notebook.",
    "One seeded split of 140 test lines is a tutorial measurement, not a benchmark.",
    "Bring-your-own-data files are processed on Colab, inside this runtime.",
    "Do not upload confidential data.",
)


@dataclass
class Cell:
    source: str
    gated_by: str | None  # the form switch that every action of the cell depends on, if any


@pytest.fixture(scope="module")
def nb() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _source(cell: dict) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def code(nb: dict) -> str:
    return "\n".join(_source(c) for c in nb["cells"] if c["cell_type"] == "code")


def markdown(nb: dict) -> str:
    return "\n".join(_source(c) for c in nb["cells"] if c["cell_type"] == "markdown")


def learner_cells(nb: dict) -> list[str]:
    """Code cells that run in the isolated environment, without the carried files (which are data here)."""
    return [
        _source(c)
        for c in nb["cells"]
        if c["cell_type"] == "code"
        and "# dimer: kernel cell" not in _source(c)
        and not _source(c).startswith("print(carry(")
    ]


def learner_code(nb: dict) -> str:
    return "\n".join(learner_cells(nb))


def form_fields(nb: dict) -> dict[str, object]:
    return {name: ast.literal_eval(value) for name, value in FORM.findall(learner_code(nb))}


def _inert(value: ast.expr) -> bool:
    """A literal, or `json.loads` of a literal (the inline 2B manifest): setting it does nothing else."""
    if isinstance(value, ast.Constant):
        return True
    return (
        isinstance(value, ast.Call)
        and ast.unparse(value.func) == "json.loads"
        and len(value.args) == 1
        and isinstance(value.args[0], ast.Constant)
    )


def _gate(source: str) -> str | None:
    """The switch `X` when the cell's only top-level action is `if not X: <print> else: <work>`."""
    tree = ast.parse(source)
    actions = [
        n
        for n in tree.body
        if not isinstance(n, ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom)
    ]
    actions = [n for n in actions if not (isinstance(n, ast.Assign) and _inert(n.value))]
    if len(actions) != 1 or not isinstance(actions[0], ast.If):
        return None
    test = actions[0].test
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and isinstance(test.operand, ast.Name):
        skipped = actions[0].body
        if all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) for n in skipped):
            return test.operand.id
    return None


def cells_calling(nb: dict, name: str) -> list[Cell]:
    return [Cell(s, _gate(s)) for s in learner_cells(nb) if f"{name}(" in s]


def test_declares(nb):
    declared = {"notebook_kind": "TUTORIAL", "notebook_profile": "E2E", "notebook_mode": "GUIDED"}
    assert nb["metadata"]["dimer"] | declared == nb["metadata"]["dimer"]


def test_default_path_has_no_upload_or_token(nb):
    assert form_fields(nb)["USE_BYOD"] is False and form_fields(nb)["RUN_2B"] is False
    assert form_fields(nb)["BYOD_PATH"] == ""
    uploads = cells_calling(nb, "files.upload")
    assert uploads and all(c.gated_by == "USE_BYOD" for c in uploads)
    assert all(
        c.gated_by == "RUN_2B" for c in cells_calling(nb, "from_pretrained") if "variant='2b'" in c.source
    )
    assert not cells_calling(nb, "notebook_login") and "HF_TOKEN" not in learner_code(nb)


def test_reads_nothing_from_this_repository(nb):
    assert "granite-docling-v2-document-extraction-pipeline/" not in code(nb)
    assert "git clone" not in code(nb) and "pip install -e" not in code(nb)


def test_limits_are_not_changed(nb):
    # Since 2026-12-12 (Task 11b) the real-page limits are REAL_F1_DROP and PAGE_F1_DROP; see spec 5.6.
    for limit in (
        "RENDERED_WER_RISE = 0.02",
        "PAGE_WER_CHANGE = 0.25",
        "REAL_F1_DROP = 0.02",
        "PAGE_F1_DROP = 0.05",
        "TABLE_CELLS_EQUAL = 0.90",
    ):
        assert limit in code(nb), limit
    assert "REAL_WER_CHANGE" not in code(nb) and "real_change" not in learner_code(nb)


def test_required_statements(nb):
    for s in REQUIRED_STATEMENTS:
        assert s in markdown(nb), s


def test_table_rule_and_clean_pages_are_explained(nb):
    assert "a table counts as correct with 90% of its cells equal" in markdown(nb)


def test_test_split_is_read_only_by_the_scoring_cells(nb):
    """`test_lines` and `test_pages` appear in the data cell, the scoring, retention and export cells only."""
    users = [s for s in learner_cells(nb) if re.search(r"\btest_(lines|pages)\b", s)]
    markers = (
        "lines = fetch_sample_dataset()",  # data: defines them
        "frozen_scored, frozen_texts = score_lines(test_lines, adapted=False)",  # frozen scoring
        "adapted_scored, adapted_texts = score_lines(test_lines, adapted=True)",  # adapted scoring
        "retention_report(rendered, real_entries)",  # retention on the test pages
        "OUTPUT_DIR / 'predictions.csv'",  # export of what was scored
    )
    assert len(users) == len(markers)
    assert all(marker in cell for marker, cell in zip(markers, users, strict=True))
    adapt_cell = next(s for s in learner_cells(nb) if "pipe.adapt(" in s and "USE_BYOD" not in s)
    assert "test" not in re.findall(r"pipe\.adapt\((.*)\)", adapt_cell)[0]
    reload_cell = next(s for s in learner_cells(nb) if "reload_check.py" in s)
    assert "test_" not in reload_cell


def test_training_replays_the_real_pages(nb):
    """The replay pages go to `adapt` with the validation pages; the test pages do not."""
    data_cell = cell_with(nb, "lines = fetch_sample_dataset()")
    assert "real_val_pages = {'validation': real['validation'], 'replay': real['replay']}" in data_cell


def test_bring_your_own_data_replays_the_validation_and_replay_pages_only(nb):
    """Section 14 gives `adapt` the same real pages as the default path, and never the test pages."""
    byod = next(s for s in learner_cells(nb) if "USE_BYOD = False" in s)
    calls = re.findall(r"pipe\.adapt\((.*)\)", byod)
    assert len(calls) == 1 and "real_pages=real_val_pages" in calls[0]
    assert not re.search(r"\btest_pages\b|real\[['\"]test['\"]\]", byod)


def test_scoring_uses_pairs_and_saves_no_line_text(nb):
    source = learner_code(nb)
    assert "convert_batch([page.image for page in pages], batch_size=2, use_adapter=adapted)" in source
    assert "scored.pop('hypotheses')" in source
    results = re.search(r"^\s*results = \{(.*?)^\s*\}", source, re.M | re.S)
    assert results and "texts" not in results.group(1) and "test_lines'" not in results.group(1)
    # The per-line scores saved to results.json are numbers only: no key that holds text.
    scores = ast.literal_eval(re.search(r"^SCORES = (.*)$", source, re.M)[1])
    assert "hypotheses" not in scores and "references" not in scores and "transcript" not in scores


def test_failures_print_plain_statements(nb):
    source = learner_code(nb)
    for text in ("NO CER GAIN", "Retention FAILED on the test pages", "Refused: {refusal}"):
        assert text in source


def cell_with(nb: dict, marker: str) -> str:
    found = [s for s in learner_cells(nb) if marker in s]
    assert len(found) == 1, marker
    return found[0]


def helpers(nb: dict) -> dict:
    """The model cell's `first_missing` and `no_adapter`, run on their own."""
    tree = ast.parse(cell_with(nb, "def first_missing("))
    functions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("first_missing", "no_adapter")
    ]
    namespace: dict = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "model-cell", "exec"), namespace)
    return namespace


def test_a_cell_run_out_of_order_prints_one_line(nb):
    namespace = helpers(nb)
    assert namespace["first_missing"](("pipe", 3)) == (
        "Run Section 3 first: this cell needs `pipe`, which Section 3 sets."
    )
    namespace["pipe"] = type("Pipe", (), {"adapter": None})()
    assert namespace["first_missing"](("pipe", 3)) == ""
    assert namespace["no_adapter"]().startswith("No adapter is loaded: Section 8 did not finish")
    namespace["pipe"].adapter = {"selected_epoch": 2}
    assert namespace["no_adapter"]() == ""
    gated = {
        "record = pipe.adapt(train_lines": ("train_pages is None",),
        "adapted_scored, adapted_texts = score_lines(": ("no_adapter()",),
        "retention_report(rendered, real_entries)": (),
        "pipe.save_artifact(ADAPTER_DIR": ("no_adapter()", "ADAPTER_DIR.exists()"),
        "reload_check.py": ("no_adapter()",),
        "statements = []": (),
    }
    for marker, checks in gated.items():
        cell = cell_with(nb, marker)
        assert "gap = first_missing(" in cell and "if gap:\n    print(gap)\nelse:\n" in cell, marker
        assert cell.index("if gap:") < cell.index(marker), marker
        for check in checks:
            assert cell.index(check) < cell.index("if gap:"), (marker, check)


def test_training_again_drops_what_sections_9_to_12_computed(nb):
    """After a new Section 8 the later cells ask to be run again in order instead of mixing two adapters."""
    cell = cell_with(nb, "record = pipe.adapt(train_lines")
    dropped = ast.literal_eval(re.search(r"^DOWNSTREAM_OF_TRAINING = (\(.*\))$", cell, re.M)[1])
    tree = ast.parse(cell)
    # Each later cell's gate asks for a name that Section 8 drops, so it says "Run Section N first".
    gates = {
        "retention_report(rendered": "('adapted_pages', 9)",
        "pipe.save_artifact(ADAPTER_DIR": "('test_retention', 10)",
        "reload_check.py": "('checked', 11)",
        "statements = []": "('reload', 12)",
    }
    for marker, need in gates.items():
        assert need in cell_with(nb, marker).split("if gap:")[0], marker
        assert ast.literal_eval(need)[0] in dropped, need
    assert {"adapted_scored", "cer_gain", "results"} <= set(dropped)
    assert "record" not in dropped and "frozen_scored" not in dropped
    loops = [
        n for n in ast.walk(tree) if isinstance(n, ast.For) and "globals().pop(name, None)" in ast.unparse(n)
    ]
    assert len(loops) == 1 and ast.unparse(loops[0].iter) == "DOWNSTREAM_OF_TRAINING"
    assert cell.index("globals().pop(name, None)") < cell.index("record = pipe.adapt(")
    assert cell.index("if gap:") < cell.index("globals().pop(name, None)")  # a refused run drops nothing


def test_a_refused_export_writes_nothing(nb):
    cell = cell_with(nb, "pipe.save_artifact(ADAPTER_DIR")
    refused = cell.index("ADAPTER_DIR.exists()")
    for write in ("write_text_atomic(", "write_csv(", "pipe.save_artifact("):
        assert refused < cell.index(write), write


def test_own_data_puts_the_default_adapter_back(nb):
    cell = cell_with(nb, "files.upload()")
    tree = ast.parse(cell)
    tries = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and n.finalbody]
    guarded = [n for n in tries if any("pipe.adapt(" in ast.unparse(s) for s in n.body)]
    assert len(guarded) == 1
    assert "pipe.restore_adapter(default_adapter)" in ast.unparse(guarded[0].finalbody)
    assert cell.index("default_adapter = pipe.adapter_snapshot()") < cell.index("pipe.adapt(")
    assert cell.index("gap = first_missing(") < cell.index("own = byod_splits(BYOD_PATH)")
    assert "('follow'," not in cell  # `follow` is defined in Section 7, so own data does not need Section 8
    assert "def follow(" in cell_with(nb, "def score_lines(")


def test_own_data_prints_the_same_plain_sentences(nb):
    default_path = learner_code(nb)
    own = cell_with(nb, "files.upload()")
    validation_failed = (
        "Retention FAILED on the validation pages at every trained epoch: the adapter of the lowest "
        "validation CER is kept and the run is marked as failing retention. "
        "The notebook goes on and reports it."
    )
    no_gain = "No CER gain: the adapted model is not better than the frozen one on the {"
    assert default_path.count(validation_failed) == 2 and validation_failed in own
    assert (
        no_gain + "len(test_lines)} test lines." in default_path and no_gain + "own_count} test lines." in own
    )


def test_own_data_limits_come_from_the_code(nb):
    from granite_docling_v2_document_extraction_pipeline.samples import min_byod_records

    least = min_byod_records()
    text = markdown(nb)
    assert (
        f"At least {least['total']} distinct images are needed "
        f"(split {least['train']} / {least['validation']} / {least['test']})"
    ) in text
    assert "The lines are split 65 / 15 / 20 with a fixed seed" in text  # 1 - 0.15 - 0.2, 0.15, 0.2
    assert "min_byod_records" not in learner_code(nb)


def test_outputs(nb):
    source = learner_code(nb)
    for name in (
        "'results.json'",
        "'predictions.csv'",
        "'retention.csv'",
        "OUTPUT_DIR / 'page'",
        "OUTPUT_DIR / 'adapter'",
    ):
        assert name in source, name


def test_every_learner_cell_parses(nb):
    for source in learner_cells(nb):
        ast.parse(source)


def test_csv_quoting_is_documented():
    for name in ("README.md", "tutorials/README.md"):
        assert "quote" in (ROOT / name).read_text(encoding="utf-8").lower(), name
    nb_text = NOTEBOOK.read_text(encoding="utf-8")
    assert "Put quotes around a text that contains a comma" in nb_text


# --- Final review F3, F7, F8 ------------------------------------------------------------------------


def with_helpers(nb: dict, names: dict) -> dict:
    """The helpers' namespace with `names` added: `first_missing` reads the globals it was defined in."""
    namespace = helpers(nb)
    namespace.update(names)
    return namespace


class _Moves:
    def __init__(self) -> None:
        self.moves: list[str] = []

    def to(self, device: str) -> None:
        self.moves.append(device)


def _two_b_namespace(nb: dict, tmp_path: Path, convert) -> tuple[dict, _Moves]:
    import types

    source = cell_with(nb, "RUN_2B = False")
    manifest = json.loads(source.split("r'''")[1].split("'''")[0])
    model = _Moves()
    two_b = types.SimpleNamespace(model_id=manifest["modelId"], revision=manifest["revision"])
    big = types.SimpleNamespace(from_pretrained=lambda **kwargs: types.SimpleNamespace(convert=convert))
    cuda = types.SimpleNamespace(empty_cache=lambda: None, is_available=lambda: True)
    namespace = with_helpers(
        nb,
        {
            "pipe": types.SimpleNamespace(model=model),
            "demo": types.SimpleNamespace(image=None),
            "torch": types.SimpleNamespace(cuda=cuda),
            "VARIANTS": {"2b": two_b},
            "default_weights_dir": lambda variant: tmp_path / variant,
            "GraniteDoclingV2Pipeline": big,
        },
    )
    return namespace, model


def test_section_13_run_alone_prints_the_section_to_run_first(nb, capsys):
    source = cell_with(nb, "RUN_2B = False").replace("RUN_2B = False", "RUN_2B = True")
    exec(source, helpers(nb))
    assert (
        capsys.readouterr().out.strip()
        == "Run Section 3 first: this cell needs `pipe`, which Section 3 sets."
    )
    exec(source, with_helpers(nb, {"pipe": object()}))
    assert (
        capsys.readouterr().out.strip()
        == "Run Section 4 first: this cell needs `demo`, which Section 4 sets."
    )


def test_section_13_puts_the_500m_back_on_its_device_even_when_the_2b_fails(nb, tmp_path, capsys):
    """F3: Sections 1-4 only (no `gc` from Section 7), and the 2B call raises."""
    source = cell_with(nb, "RUN_2B = False").replace("RUN_2B = False", "RUN_2B = True")

    def fails(image):
        raise MemoryError("2B out of memory")

    namespace, model = _two_b_namespace(nb, tmp_path, fails)
    assert "gc" not in namespace
    with pytest.raises(MemoryError):
        exec(source, namespace)
    assert model.moves == ["cpu", "cuda"]
    assert namespace["big"] is None  # N1: the failed 2B does not keep its GPU memory for later cells

    page = {"new_tokens": 1, "truncated": False, "doclang": "<doclang></doclang>"}
    namespace, model = _two_b_namespace(nb, tmp_path, lambda image: page)
    exec(source, namespace)
    assert model.moves == ["cpu", "cuda"]
    tree = ast.parse(source)
    final = next(node for node in ast.walk(tree) if isinstance(node, ast.Try)).finalbody
    assert ast.unparse(final[0]) == "big = None"  # N1: the 2B is released before the 500M moves back
    assert "pipe.model.to(" in ast.unparse(final[-1])


def _cpu_guard(nb: dict) -> str:
    tree = ast.parse(cell_with(nb, "DIMER_ALLOW_CPU"))
    guard = [
        n for n in tree.body if isinstance(n, ast.If) and "torch.cuda.is_available" in ast.unparse(n.test)
    ]
    assert len(guard) == 1
    return ast.unparse(guard[0])


@pytest.mark.parametrize(("allow", "stops"), [(None, True), ("0", True), ("1", False)])
def test_without_a_gpu_the_default_path_stops_unless_allowed(nb, monkeypatch, allow, stops):
    """F7: one line, then a stop, unless DIMER_ALLOW_CPU=1 (maintainers' CPU runs)."""
    import os
    import types

    if allow is None:
        monkeypatch.delenv("DIMER_ALLOW_CPU", raising=False)
    else:
        monkeypatch.setenv("DIMER_ALLOW_CPU", allow)
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    if stops:
        with pytest.raises(
            RuntimeError, match=r"^No GPU: choose Runtime -> Change runtime type -> T4 GPU"
        ) as error:
            exec(_cpu_guard(nb), {"torch": torch, "os": os})
        assert "\n" not in str(error.value)
    else:
        exec(_cpu_guard(nb), {"torch": torch, "os": os})


def test_a_second_training_run_stops_while_the_first_adapter_is_on_disk(nb, tmp_path):
    """F8: Section 8 refuses before training when outputs/adapter exists."""
    import types

    output_dir = tmp_path / "outputs"
    (output_dir / "adapter").mkdir(parents=True)

    def adapt(*args, **kwargs):
        raise AssertionError("trained although outputs/adapter exists")

    namespace = with_helpers(
        nb,
        {
            "train_lines": [],
            "val_lines": [],
            "train_pages": [],
            "real_val_pages": [],
            "score_lines": None,
            "OUTPUT_DIR": output_dir,
            "ADAPTER_DIR": output_dir / "adapter",
            "pipe": types.SimpleNamespace(adapt=adapt),
        },
    )
    with pytest.raises(RuntimeError, match=r"adapter exists from an earlier run.*move or delete") as error:
        exec(cell_with(nb, "DOWNSTREAM_OF_TRAINING = ("), namespace)
    assert "\n" not in str(error.value)
    assert "stops at Section 8 while `outputs/adapter` from the first run exists" in " ".join(
        markdown(nb).split()
    )


def test_reload_cell_records_how_many_results_differ_from_the_frozen_model(nb):
    """N3: the count reload_check.py prints goes into results.json; the failure names both causes."""
    import re

    source = cell_with(nb, "reload_check.py")
    pattern = re.search(r"re\.search\(r'(.+?)', done\.stdout", source).group(1)
    printed = "9 of 9 results are identical\n3 of 9 differ from the frozen model\n"
    assert re.search(pattern, printed, re.M).group(1) == "3"
    assert "'differ_from_frozen'" in source
    assert "none of its results differs from the frozen model" in source
    assert source.startswith("import re\n")
