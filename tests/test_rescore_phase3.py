"""`probe/rescore_phase3.py`: the saved outputs of a run, scored again without a model."""

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from granite_docling_v2_document_extraction_pipeline.pages import Page

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("rescore_phase3", ROOT / "probe" / "rescore_phase3.py")
rescore_phase3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rescore_phase3)

BODY = " ".join(f"w{i}" for i in range(100))
DOCLANG = f"<doclang><text>{BODY}</text></doclang>"
WORSE = f"<doclang><text>{' '.join(f'x{i}' for i in range(10))} {BODY[30:]}</text></doclang>"


def page(page_id, group):
    doclang = DOCLANG if group == "rendered" else None
    text = BODY if group == "real" else None
    return Page(page_id, Image.new("RGB", (8, 8)), doclang, group, None, "test", text)


RENDERED, REAL = [page("r0", "rendered")], [page("d0", "real"), page("d1", "real")]


def output(doclang):
    return {"doclang": doclang, "text": "", "truncated": False, "new_tokens": 1, "route": "coarse"}


def record(adapted_real, rules):
    pages = {
        p.id: {"group": p.group, "pairs": {"frozen": output(DOCLANG), "adapted": output(DOCLANG)}}
        for p in RENDERED + REAL
    }
    pages["d1"]["pairs"]["adapted"] = output(adapted_real)
    checked = [{"epoch": 1, "passed": False, "rules": []}, {"epoch": 2, "passed": False, "rules": rules}]
    return {"pages": pages, "adapt": {"selected_epoch": 2, "retention": {"checked": checked}}}


def recorded_rules():
    """The three rules that did not change, as the run would have recorded them for identical outputs."""
    found = rescore_phase3.rescore(record(DOCLANG, []), RENDERED, REAL)["report"]["rules"]
    return [r for r in found if r["name"] in rescore_phase3.UNCHANGED_RULES]


def test_the_saved_outputs_are_scored_with_the_new_rule():
    found = rescore_phase3.rescore(record(WORSE, recorded_rules()), RENDERED, REAL)
    rule = next(r for r in found["report"]["rules"] if r["name"] == "real_text")
    assert not rule["passed"] and rule["value"]["pages_over_page_limit"] == ["d1"]
    assert found["unchanged_rules_as_recorded"] == dict.fromkeys(rescore_phase3.UNCHANGED_RULES, True)
    assert found["epoch"] == 2
    line = rescore_phase3.verdict(found)
    assert (
        line.startswith("epoch 2: retention FAILED") and "real_text FAILED" in line and line.endswith("True")
    )


def test_a_rule_that_differs_from_the_record_is_shown():
    rules = recorded_rules()
    rules[0] = {**rules[0], "passed": False}
    found = rescore_phase3.rescore(record(DOCLANG, rules), RENDERED, REAL)
    assert found["report"]["passed"]
    assert found["unchanged_rules_as_recorded"][rules[0]["name"]] is False


def test_the_adapter_flag_comes_from_the_slot():
    entries = rescore_phase3.saved_entries(record(DOCLANG, []), RENDERED + REAL)
    assert [(frozen["adapted"], adapted["adapted"]) for _, frozen, adapted in entries] == [(False, True)] * 3


def test_other_pages_are_refused():
    with pytest.raises(ValueError, match="expected"):
        rescore_phase3.saved_entries(record(DOCLANG, []), RENDERED + REAL[:1])
