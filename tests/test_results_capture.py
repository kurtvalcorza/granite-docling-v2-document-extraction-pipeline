"""results.json as the notebook prints it, and cut out of an executed notebook by tools/extract_results.py."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import time
from pathlib import Path

import pytest

from test_notebook_content import NOTEBOOK, cell_with, with_helpers

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("extract_results", ROOT / "tools" / "extract_results.py")
extractor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(extractor)

RESULTS = {
    "lines": {"adapted": {"cer": 0.6956}, "frozen": {"cer": 0.7739}, "improved": True},
    "pages": {"passed": False, "retention": {"rules": []}},
    "adapt": {"replay": {"pages": ["doclaynet-test0-row0"], "dropped": [], "targets_sha256": "0" * 64}},
    "note": "Séance du conseil — 3 mai\ttab",
}


@pytest.fixture(scope="module")
def nb() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def write_text_atomic(path, text):
    """The notebook's own writer (Section 4)."""
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8", newline="")
    os.replace(temporary, path)


def run_summary(nb: dict, output_dir: Path) -> str:
    """The summary cell, the last one that writes results.json, run on invented results. Returns what it
    printed."""
    scored = {"cer": 0.5}
    namespace = with_helpers(
        nb,
        {
            "json": json,
            "time": time,
            "STARTED": time.perf_counter(),
            "MINUTES": {"adapt": 1.0},
            "results": json.loads(json.dumps(RESULTS)),
            "reload": {"exit_code": 0},
            "OUTPUT_DIR": output_dir,
            "write_text_atomic": write_text_atomic,
            "lines_result": {"improved": True},
            "adapted_scored": scored,
            "frozen_scored": scored,
            "cer_gain": 0.1,
            "test_retention": {"passed": True, "rules": []},
            "rendered": [],
            "real_entries": [],
        },
    )
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(cell_with(nb, "statements = []"), namespace)
    return printed.getvalue()


def executed(printed: str, cut: int) -> dict:
    """A notebook as Jupyter saves it: the stream split into two outputs, each a list of lines."""
    outputs = [
        {"name": "stdout", "output_type": "stream", "text": part.splitlines(keepends=True)}
        for part in (printed[:cut], printed[cut:])
    ]
    cells = [
        {"cell_type": "markdown", "source": [extractor.BEGIN], "metadata": {}},
        {"cell_type": "code", "source": [], "outputs": outputs, "metadata": {}, "execution_count": 1},
    ]
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


@pytest.mark.parametrize("cut", [0, 7, 101])
def test_the_printed_results_round_trip_to_the_same_bytes(nb, tmp_path, cut):
    printed = run_summary(nb, tmp_path)
    written = (tmp_path / "results.json").read_bytes()
    assert json.loads(written)["minutes"]["total"] >= 0
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text(json.dumps(executed(printed, cut)), encoding="utf-8")
    out = tmp_path / "recorded" / "results.json"
    digest = extractor.extract(notebook, out)
    assert out.read_bytes() == written
    assert digest == hashlib.sha256(written).hexdigest()
    assert f"results.json sha256 {digest}\n" in printed


def test_the_markers_follow_the_last_write(nb):
    source = cell_with(nb, "statements = []")
    last_write = source.rindex("write_text_atomic(OUTPUT_DIR / 'results.json'")
    assert last_write < source.index(extractor.BEGIN) < source.index(extractor.END)
    assert "results.json sha256 " in source
    others = [s for s in nb["cells"] if s["cell_type"] == "code" and extractor.BEGIN in "".join(s["source"])]
    assert len(others) == 1


def damaged(printed: str, change) -> dict:
    return executed(change(printed), 0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda text: text.replace('"adapt"', '"adapted"'), "sha256"),
        (lambda text: text.replace("results.json sha256 ", "sha256 "), "sha256 line"),
        (lambda text: text.replace(extractor.END, "end"), "markers"),
        (lambda text: text + text, "markers"),
        (lambda text: text.replace(f"{extractor.BEGIN}\n", ""), "markers"),
        (
            lambda text: (
                text.replace(extractor.BEGIN, "@@")
                .replace(extractor.END, extractor.BEGIN)
                .replace("@@", extractor.END)
            ),
            "end marker",
        ),
        (
            lambda text: text.replace(f"{extractor.BEGIN}\n", f"printed {extractor.BEGIN}\n"),
            "line of its own",
        ),
        (lambda text: re.sub(r"(results\.json sha256 [0-9a-f]{64})", r"\1 extra", text), "sha256 line"),
    ],
    ids=[
        "edited body",
        "no digest line",
        "no end marker",
        "printed twice",
        "no begin marker",
        "end before begin",
        "begin mid-line",
        "text after the digest",
    ],
)
def test_a_damaged_print_is_refused(nb, tmp_path, change, message):
    printed = run_summary(nb, tmp_path)
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text(json.dumps(damaged(printed, change)), encoding="utf-8")
    out = tmp_path / "recorded" / "results.json"
    with pytest.raises(ValueError, match=message):
        extractor.extract(notebook, out)
    assert not out.exists()


def test_an_existing_file_is_not_overwritten(nb, tmp_path):
    printed = run_summary(nb, tmp_path)
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text(json.dumps(executed(printed, 0)), encoding="utf-8")
    out = tmp_path / "results.json"  # the file the summary cell wrote
    before = out.read_bytes()
    with pytest.raises(ValueError, match="exists"):
        extractor.extract(notebook, out)
    assert out.read_bytes() == before


def test_a_dangling_link_at_the_output_path_is_not_followed(nb, tmp_path):
    printed = run_summary(nb, tmp_path)
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text(json.dumps(executed(printed, 0)), encoding="utf-8")
    target = tmp_path / "elsewhere" / "results.json"
    target.parent.mkdir()
    out = tmp_path / "recorded.json"
    try:
        os.symlink(target, out)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symbolic links cannot be made here: {error}")
    assert not out.exists() and os.path.lexists(out)
    with pytest.raises(ValueError, match="exists"):
        extractor.extract(notebook, out)
    assert not target.exists()
