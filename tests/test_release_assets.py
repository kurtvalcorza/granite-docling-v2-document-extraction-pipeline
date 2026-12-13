"""The model card's Test results section against a recorded results.json (tools/validate_release_assets.py).

Until a hosted run is recorded the card must say so and show no result. Once it names a results.json, every
table row must show the value at its key, a float with exactly 4 decimals, and the prose of the section may
hold no number and no pass or fail. The section runs to the next `## ` heading or the ethics block. Anywhere
in the card, the sentences for no CER gain and for a failed retention check appear exactly when results.json
says so.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "validate_release_assets", ROOT / "tools" / "validate_release_assets.py"
)
validator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(validator)

RESULTS = {
    "lines": {
        "adapted": {"cer": 0.6345 - 0.2, "n": 140},
        "frozen": {"cer": 0.71234},
        "improved": True,
        "cer_gain": 0.27784,
        "test_lines": 140,
    },
    "pages": {"passed": False},
    "notebook_source": {"module_sha256": "a" * 64},
    "adapt": {"replay": {"pages": [f"r-{i}" for i in range(16)], "dropped": [], "targets_sha256": "0" * 64}},
}
# The notebook's sentences, written out here so a change to them in the template is noticed.
NO_GAIN = "No CER gain: the adapted model is not better than the frozen one on the 140 test lines."
RETENTION_FAILED = (
    "Retention FAILED on the test pages: tuning made page conversion worse by at least one of the four rules."
)
SOURCE = "Source: `docs/execution-evidence/run1/results.json`"
HEADER = "| Result | `results.json` key | Value |\n|---|---|---|\n"


def committed_notebook(root: Path, module_sha256: str = "a" * 64) -> None:
    """A stand-in for the committed notebook: only the metadata the validator reads."""
    path = root / "tutorials" / validator.NOTEBOOK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"dimer": {"generated_from": {"module_sha256": module_sha256}}}
    path.write_text(json.dumps({"metadata": meta, "cells": []}), encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "docs" / "execution-evidence" / "run1"
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps(RESULTS), encoding="utf-8")
    committed_notebook(tmp_path)
    return tmp_path


def card(body: str, source: bool = True, lead: str | None = None) -> str:
    """A card whose lead holds the statements RESULTS calls for, unless `lead` is given."""
    if lead is None:
        lead = RETENTION_FAILED if source else ""
    return (
        f"# Card\n\n{lead}\n\n## Model details\n\nText.\n\n## Test results\n\n"
        + (SOURCE + "\n\n" if source else "")
        + body
        + "\n## Next\n\nText 1.\n"
    )


def test_the_card_in_the_repository_is_valid():
    validator.validate_card_results((ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"))


def test_correct_rows_pass(root):
    body = (
        HEADER
        + "| adapted CER | `lines.adapted.cer` | 0.4345 |\n"
        + "| test lines | `lines.adapted.n` | 140 |\n"
        + "| improved | `lines.improved` | true |\n"
        + "| retention | `pages.passed` | false |\n"
    )
    validator.validate_card_results(card(body), root=root)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(HEADER + "| adapted CER | `lines.adapted.cer` | 0.4346 |\n", id="wrong-4th-decimal"),
        pytest.param(HEADER + "| retention | `pages.passed` | true |\n", id="wrong-bool"),
        pytest.param(HEADER + "| adapted CER | `lines.adapted.cer` | 0 |\n", id="coarse-0"),
        pytest.param(HEADER + "| frozen CER | `lines.frozen.cer` | 1 |\n", id="coarse-1"),
        pytest.param(HEADER + "| adapted CER | `lines.adapted.cer` | 0.43 |\n", id="two-decimals"),
        pytest.param(HEADER + "| adapted CER | `lines.adapted.cer` | 0.43450 |\n", id="five-decimals"),
        pytest.param(HEADER + "| test lines | `lines.adapted.n` | 140.0000 |\n", id="float-for-int"),
        pytest.param(HEADER + "| lines | `lines.adapted` | 1 |\n", id="key-is-not-a-value"),
        pytest.param(HEADER + "| missing | `lines.nothing` | 1 |\n", id="key-not-recorded"),
        pytest.param(
            "| Result | `results.json` key | Value | Note |\n|---|---|---|---|\n"
            "| adapted CER | `lines.adapted.cer` | 0.9999 | x |\n"
            + HEADER
            + "| retention | `pages.passed` | false |\n",
            id="four-column-row",
        ),
        pytest.param(HEADER + "| adapted CER | 0.4345 | `lines.adapted.cer` |\n", id="key-in-wrong-column"),
        pytest.param(
            HEADER
            + "| retention | `pages.passed` | false |\n\nThe adapted model reached a test CER of 0.1234.\n",
            id="number-in-prose",
        ),
        pytest.param(
            HEADER
            + "| retention | `pages.passed` | false |\n\nThe retention check passed on the test pages.\n",
            id="passed-in-prose",
        ),
        pytest.param(HEADER + "| retention | `pages.passed` | false |\n\nIt failed.\n", id="failed-in-prose"),
        pytest.param(HEADER, id="no-rows-with-a-source"),
        pytest.param(
            "No test result has been recorded yet.\n\n" + HEADER + "| retention | `pages.passed` | false |\n",
            id="source-and-no-result",
        ),
    ],
)
def test_wrong_cards_are_refused(root, body):
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(body), root=root)


def test_no_result_state_is_valid(root):
    validator.validate_card_results(
        card("No test result has been recorded yet.\n\n" + HEADER, source=False), root=root
    )


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(HEADER, id="no-statement"),
        pytest.param(
            "No test result has been recorded yet.\n\n"
            + HEADER
            + "| adapted CER | `lines.adapted.cer` | 0.4345 |\n",
            id="a-row-without-a-source",
        ),
        pytest.param(
            "No test result has been recorded yet. The CER was 0.4345.\n\n" + HEADER, id="number-in-prose"
        ),
        pytest.param(
            "No test result has been recorded yet. Retention passed.\n\n" + HEADER, id="passed-in-prose"
        ),
    ],
)
def test_no_result_state_refuses_results(root, body):
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(body, source=False), root=root)


def test_a_missing_results_file_is_refused(tmp_path):
    body = HEADER + "| retention | `pages.passed` | false |\n"
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(body), root=tmp_path)


def test_validation_numbers_need_the_word_validation(root):
    body = "No test result has been recorded yet.\n\n" + HEADER
    text = card(body, source=False) + "\nThe adapted CER was 0.5746.\n"
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(text, root=root)
    validator.validate_card_results(card(body, source=False) + "\nValidation CER 0.5746.\n", root=root)


ROWS = HEADER + "| adapted CER | `lines.adapted.cer` | 0.4345 |\n| retention | `pages.passed` | false |\n"


@pytest.mark.parametrize(
    "below",
    [
        pytest.param(
            "\n### What this means\n\n"
            "The adapted model reached a test CER of 0.1234 and the retention check passed.\n",
            id="wrong-prose-under-a-sub-heading",
        ),
        pytest.param(
            "\n### Lines\n\n" + HEADER + "| adapted CER | `lines.adapted.cer` | 0.9999 |\n",
            id="second-table-under-a-sub-heading",
        ),
        pytest.param("\n#### Pages\n\nIt failed.\n", id="verdict-under-a-level-4-heading"),
    ],
)
def test_sub_headings_belong_to_the_section(root, below):
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(ROWS + below), root=root)


def test_a_correct_second_table_under_a_sub_heading_passes(root):
    below = "\n### Lines\n\n" + HEADER + "| test lines | `lines.test_lines` | 140 |\n"
    validator.validate_card_results(card(ROWS + below), root=root)


def test_the_section_ends_at_the_ethics_block(root):
    ethics = "\n#### Ethical considerations and biases\n\n###### Data\n\nPublished in 2023; nothing failed.\n"
    validator.validate_card_results(card(ROWS + ethics), root=root)


def recorded(tmp_path: Path, gain: float, passed: bool) -> Path:
    folder = tmp_path / "docs" / "execution-evidence" / "run1"
    folder.mkdir(parents=True)
    lines = {**RESULTS["lines"], "cer_gain": gain}
    (folder / "results.json").write_text(
        json.dumps(
            {
                "lines": lines,
                "pages": {"passed": passed},
                "notebook_source": RESULTS["notebook_source"],
                "adapt": RESULTS["adapt"],
            }
        ),
        encoding="utf-8",
    )
    committed_notebook(tmp_path)
    return tmp_path


def table_for(passed: bool) -> str:
    return HEADER + f"| retention | `pages.passed` | {str(passed).lower()} |\n"


@pytest.mark.parametrize("gain", [0.1, 0.0, -0.05])
@pytest.mark.parametrize("passed", [True, False])
def test_the_lead_states_exactly_what_the_results_record(tmp_path, gain, passed):
    root = recorded(tmp_path, gain, passed)
    due = [sentence for sentence, needed in ((NO_GAIN, gain <= 0), (RETENTION_FAILED, not passed)) if needed]
    validator.validate_card_results(card(table_for(passed), lead=" ".join(due)), root=root)
    for missing in due:  # a statement the results call for is left out
        lead = " ".join(sentence for sentence in due if sentence != missing)
        with pytest.raises(validator.ValidationError):
            validator.validate_card_results(card(table_for(passed), lead=lead), root=root)
    for stale in {NO_GAIN, RETENTION_FAILED} - set(due):  # a statement the results do not record
        with pytest.raises(validator.ValidationError):
            validator.validate_card_results(card(table_for(passed), lead=" ".join([*due, stale])), root=root)


def test_a_reworded_statement_does_not_count(tmp_path):
    root = recorded(tmp_path, -0.05, True)
    reworded = "No CER gain on the 140 test lines."
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(table_for(True), lead=reworded), root=root)


@pytest.mark.parametrize("stale", [NO_GAIN, RETENTION_FAILED, "There was no CER gain."])
def test_no_statement_before_a_result_is_recorded(root, stale):
    body = "No test result has been recorded yet.\n\n" + HEADER
    with pytest.raises(validator.ValidationError):
        validator.validate_card_results(card(body, source=False, lead=stale), root=root)


def test_the_notebook_prints_the_sentences_the_card_must_carry():
    notebook = (ROOT / "tutorials" / "granite_docling_v2_document_extraction_colab.ipynb").read_text(
        encoding="utf-8"
    )
    assert RETENTION_FAILED in notebook
    assert NO_GAIN.replace("140", "{len(test_lines)}") in notebook


# --- Final review F1 and F2 -----------------------------------------------------------------------


def test_a_run_of_another_notebook_is_refused(root):
    """F2 (a): the reviewer's P1 results carry a foreign notebook_source.module_sha256."""
    validator.validate_card_results(card(ROWS), root=root)
    committed_notebook(root, "0" * 64)
    with pytest.raises(validator.ValidationError, match="history, not evidence"):
        validator.validate_card_results(card(ROWS), root=root)
    committed_notebook(root)
    results = json.loads((root / "docs/execution-evidence/run1/results.json").read_text(encoding="utf-8"))
    for source in ({}, {"module_sha256": None}, "x"):
        results["notebook_source"] = source
        (root / "docs/execution-evidence/run1/results.json").write_text(json.dumps(results), encoding="utf-8")
        with pytest.raises(validator.ValidationError, match="history, not evidence"):
            validator.validate_card_results(card(ROWS), root=root)


def test_the_committed_notebook_must_exist_when_a_result_is_named(root):
    (root / "tutorials" / validator.NOTEBOOK_NAME).unlink()
    with pytest.raises(validator.ValidationError, match="committed notebook"):
        validator.validate_card_results(card(ROWS), root=root)


@pytest.mark.parametrize("gain", [0.1, -0.05])
@pytest.mark.parametrize("passed", [True, False])
def test_a_due_sentence_outside_the_lead_is_refused(tmp_path, gain, passed):
    """F2 (b): the reviewer's P1 card put the sentences in an appendix at the end."""
    root = recorded(tmp_path, gain, passed)
    due = [sentence for sentence, needed in ((NO_GAIN, gain <= 0), (RETENTION_FAILED, not passed)) if needed]
    validator.validate_card_results(card(table_for(passed), lead=" ".join(due)), root=root)
    for sentence in due:
        rest = " ".join(other for other in due if other != sentence)
        in_appendix = card(table_for(passed), lead=rest) + f"\n## Appendix\n\n{sentence}\n"
        with pytest.raises(validator.ValidationError, match="in its lead"):
            validator.validate_card_results(in_appendix, root=root)
        in_details = card(table_for(passed), lead=rest).replace("Text.", f"Text. {sentence}")
        with pytest.raises(validator.ValidationError, match="in its lead"):
            validator.validate_card_results(in_details, root=root)


def test_the_reviewers_p1_card_is_refused(tmp_path):
    root = recorded(tmp_path, -0.01, False)
    committed_notebook(root, "0" * 64)  # results.json records "a" * 64: another notebook
    text = (
        "# Card\n\nGood results.\n\n## Model details\n\nText.\n\n## Test results\n\n"
        + SOURCE
        + "\n\n"
        + table_for(False)
        + "\n#### Ethical considerations and biases\n\nlong text.\n\n"
        + f"## Appendix\n\n{NO_GAIN} {RETENTION_FAILED}\n"
    )
    with pytest.raises(validator.ValidationError, match="history, not evidence"):
        validator.validate_card_results(text, root=root)
    committed_notebook(root)
    with pytest.raises(validator.ValidationError, match="in its lead"):
        validator.validate_card_results(text, root=root)


def test_the_repository_card_lead_is_found():
    lead = validator.card_lead((ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"))
    expected = "The test results below come from one recorded run of the tutorial notebook"
    assert lead is not None and expected in lead


STATUS_FILES = ("README.md", "STATUS.md", "tutorials/README.md", "docs/release-verification.md")


def lifecycle_root(tmp_path: Path, monkeypatch, token: str, card_text: str, results: dict | None) -> Path:
    """A copy of the status files at `token`, with the given card and recorded results."""
    for name in STATUS_FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        for other in validator.STATUS_TOKENS:  # the committed files may hold any status
            if other != token:
                text = text.replace(f"**{other}**", f"**{token}**")
                text = text.replace(f"| `{other}` |", f"| `{token}` |")
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "MODEL_CARD.md").write_text(card_text, encoding="utf-8")
    if results is not None:
        folder = tmp_path / "docs" / "execution-evidence" / "run1"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    return tmp_path


NO_RESULT_CARD = card("No test result has been recorded yet.\n\n" + HEADER, source=False)


@pytest.mark.parametrize("token", ["candidate", "release"])
def test_a_candidate_without_a_recorded_result_is_refused(tmp_path, monkeypatch, token):
    """F1: the reviewer's P2 case, STATUS/README/registry at candidate while the card records nothing."""
    lifecycle_root(tmp_path, monkeypatch, token, NO_RESULT_CARD, None)
    with pytest.raises(validator.ValidationError, match="names no recorded results.json"):
        validator.validate_release_status()


@pytest.mark.parametrize("token", ["candidate", "release"])
def test_a_candidate_whose_retention_failed_is_refused(tmp_path, monkeypatch, token):
    lifecycle_root(tmp_path, monkeypatch, token, card(ROWS), RESULTS)
    with pytest.raises(validator.ValidationError, match="pages.passed true"):
        validator.validate_release_status()


def test_a_candidate_named_result_must_exist(tmp_path, monkeypatch):
    lifecycle_root(tmp_path, monkeypatch, "candidate", card(ROWS), None)
    with pytest.raises(validator.ValidationError, match="does not exist"):
        validator.validate_release_status()


@pytest.mark.parametrize("token", ["candidate", "release"])
def test_a_legitimate_candidate_is_accepted(tmp_path, monkeypatch, token):
    passed = {**RESULTS, "pages": {"passed": True}}
    body = HEADER + "| retention | `pages.passed` | true |\n"
    root = lifecycle_root(tmp_path, monkeypatch, token, card(body, lead=""), passed)
    validator.validate_release_status()
    monkeypatch.setattr(validator, "ROOT", ROOT)  # the card check loads the template from the repository
    committed_notebook(root)
    validator.validate_card_results(card(body, lead=""), root=root)


def test_scaffold_needs_no_result(tmp_path, monkeypatch):
    lifecycle_root(tmp_path, monkeypatch, "scaffold", NO_RESULT_CARD, None)
    validator.validate_release_status()


# --- RR2-03: the recorded run must show its replay pages -------------------------------------------


def test_the_minimum_of_replay_pages_is_that_of_the_package():
    from granite_docling_v2_document_extraction_pipeline import adaptation

    assert validator.MIN_REPLAY_PAGES == adaptation.MIN_REPLAY_PAGES == 16


@pytest.mark.parametrize(
    "adapt",
    [
        None,
        {},
        {"replay": None},
        {"replay": {"dropped": []}},
        {"replay": {"pages": "r-0"}},
        {"replay": {"pages": [f"r-{i}" for i in range(15)], "dropped": ["r-15"]}},
    ],
    ids=["no adapt", "no replay", "replay null", "no pages", "pages not a list", "15 pages"],
)
def test_a_recorded_run_without_enough_replay_pages_is_refused(root, adapt):
    validator.validate_card_results(card(ROWS), root=root)
    path = root / "docs/execution-evidence/run1/results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    if adapt is None:
        del results["adapt"]
    else:
        results["adapt"] = adapt
    path.write_text(json.dumps(results), encoding="utf-8")
    with pytest.raises(validator.ValidationError, match="replay"):
        validator.validate_card_results(card(ROWS), root=root)


def test_the_replay_check_waits_for_a_recorded_result(root):
    """Before a result is recorded nothing is read, so no replay record is needed."""
    (root / "docs/execution-evidence/run1/results.json").unlink()
    validator.validate_card_results(card("No test result has been recorded yet.\n", source=False), root=root)
