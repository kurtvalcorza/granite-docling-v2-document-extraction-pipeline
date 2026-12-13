"""The retention check: did page conversion survive the tuning? All pages here are short and synthetic."""

import json
import random
from itertools import permutations

import pytest
from PIL import Image

from granite_docling_v2_document_extraction_pipeline import metrics
from granite_docling_v2_document_extraction_pipeline.doclang import doclang_to_text
from granite_docling_v2_document_extraction_pipeline.metrics import (
    PAGE_F1_DROP,
    PAGE_WER_CHANGE,
    REAL_F1_DROP,
    RENDERED_WER_RISE,
    edit_distance,
    match_structure,
    retention_report,
    word_bag,
    word_f1,
)
from granite_docling_v2_document_extraction_pipeline.pages import Page

RULES = ["rendered_wer", "rendered_structure", "real_text", "readable"]
WORDS = 494  # with the 2 words of the heading and the 4 of the table, a page has 500
GRID = [["a", "b"], ["c", "d"]]


def heading(text):
    return f'<heading level="2">{text}</heading>'


def table(rows):
    cells = "".join("".join(f"<fcel/>{cell}" for cell in row) + "<nl/>" for row in rows)
    return f"<table>{cells}</table>"


def text(words):
    return f"<text>{words}</text>"


def document(*elements):
    return f"<doclang>{''.join(elements)}</doclang>"


def body(wrong=0, count=WORDS):
    """`count` words, of which the first `wrong` are misread."""
    return " ".join(f"{'x' if i < wrong else 'w'}{i}" for i in range(count))


def page_markup(wrong=0, first=None, last=None):
    """A heading, a text with `wrong` misread words, and a table; the first and last can be replaced."""
    return document(first or heading("Main results"), text(body(wrong)), last or table(GRID))


PAGE = page_markup()
PLAIN_HEADING = page_markup(first=text("Main results"))  # the same words, but no heading
PLAIN_TABLE = page_markup(last=text("a b c d"))  # the same words, but no table
UNPARSEABLE = PAGE.replace("</text>", "")  # the same words, headings and tables
LOSSY = page_markup(first="<title>Main results</title>")  # docling-core drops a `<title>`


TITLE = "<title>Main results</title>"
MORE_LOSSY = document(TITLE, f"<title>{body()}</title>", table(GRID))  # as LOSSY, but the body is dropped too
NO_BODY = document(heading("Main results"), table(GRID))
# The body as three paragraphs, and the same words as three headings.
PARTS = [body()[:800], body()[800:1600], body()[1600:]]
PARAGRAPHS = document(heading("Main results"), *map(text, PARTS), table(GRID))
ALL_HEADINGS = document(heading("Main results"), *map(heading, PARTS), table(GRID))
FIVE_TABLES = document(heading("Main results"), text(body()), *[table(GRID)] * 5)
ONE_TINY_TABLE = document(heading("Main results"), text(f"{body()} {'a b c d ' * 5}"), table([["x"]]))


def result(doclang, adapted, truncated=False):
    return {"doclang": doclang, "truncated": truncated, "adapted": adapted}


def entry(group, name="p0", frozen=PAGE, adapted=PAGE, *, target=PAGE, cut_before=False, cut_after=False):
    """A rendered page has `target` as its DocLang; a real page has its text as the PDF text."""
    page = Page(
        id=f"{group}-{name}",
        image=Image.new("RGB", (8, 8)),
        doclang=target if group == "rendered" else None,
        group=group,
        layout=None,
        source="test",
        reference_text=doclang_to_text(target) if group == "real" and target is not None else None,
    )
    return page, result(frozen, False, cut_before), result(adapted, True, cut_after)


same_rendered = [entry("rendered")]
same_real = [entry("real")]


def rendered(*args, **options):
    return [entry("rendered", "p1", *args, **options), entry("rendered", "p2")]


def real(*args, **options):
    return [entry("real", "p1", *args, **options), entry("real", "p2")]


def two(group, *wrong, frozen=0):
    """Two pages of 500 words, so one misread word moves the mean by 0.001."""
    return [
        entry(group, f"p{i}", page_markup(frozen), page_markup(frozen + count))
        for i, count in enumerate(wrong)
    ]


def one_of(group, count, *args):
    """`count` pages, of which only the first is not the same before and after."""
    return [entry(group, "p1", *args), *(entry(group, f"same{i}") for i in range(count - 1))]


def elements(kind, count, total):
    """A page with `count` of `total` equal tables or headings; the rest is text with the same words."""
    make, words = {"tables": (table, GRID), "headings": (heading, "Some words")}[kind]
    plain = text(" ".join(sum(GRID, [])) if kind == "tables" else words)
    return document(text(body()), *[make(words)] * count, *[plain] * (total - count))


# `LOSSY` has no heading, so the frozen output it is compared with has none either.
CASES = {
    "wer_rises_0.020": (two("rendered", 10, 10, frozen=7), same_real),
    "wer_rises_0.021": (two("rendered", 10, 11, frozen=7), same_real),
    "one_heading_lost": (rendered(PAGE, PLAIN_HEADING), same_real),
    "one_table_lost": (rendered(PAGE, PLAIN_TABLE), same_real),
    "real_f1_drop_0.020": (same_rendered, two("real", 10, 10)),
    "real_f1_drop_0.021": (same_rendered, two("real", 10, 11)),
    "real_page_loses_every_heading": (same_rendered, real(PAGE, PLAIN_HEADING)),
    "real_page_loses_every_table": (same_rendered, real(PAGE, PLAIN_TABLE)),
    "rendered_page_wer_0.250": (one_of("rendered", 13, PAGE, page_markup(125)), same_real),
    "rendered_page_wer_0.252": (one_of("rendered", 13, PAGE, page_markup(126)), same_real),
    "real_page_f1_drop_0.050": (same_rendered, one_of("real", 3, PAGE, page_markup(25))),
    "real_page_f1_drop_0.052": (same_rendered, one_of("real", 3, PAGE, page_markup(26))),
    "real_page_without_body_of_8": (same_rendered, one_of("real", 8, PAGE, NO_BODY)),
    "real_page_without_body_of_12": (same_rendered, one_of("real", 12, PAGE, NO_BODY)),
    "five_tables_to_a_tiny_one": (same_rendered, one_of("real", 8, FIVE_TABLES, ONE_TINY_TABLE)),
    "paragraphs_to_headings_rendered": (rendered(PARAGRAPHS, ALL_HEADINGS), same_real),
    "paragraphs_to_headings_real": (same_rendered, real(PARAGRAPHS, ALL_HEADINGS)),
    "one_extra_table": (rendered(PAGE, PAGE.replace(table(GRID), table(GRID) + table([["x"]]))), same_real),
    "lossy_before_and_after": (rendered(LOSSY, LOSSY), real(LOSSY, LOSSY)),
    "lossy_to_more_lossy": (same_rendered, real(LOSSY, MORE_LOSSY)),
    "rendered_lossy_to_more_lossy": (rendered(LOSSY, MORE_LOSSY), same_real),
    "more_lossy_to_lossy": (same_rendered, real(MORE_LOSSY, LOSSY)),
    "lossy_to_unparseable": (same_rendered, real(LOSSY, LOSSY.replace("</text>", ""))),
    "newly_truncated": (rendered(cut_after=True), same_real),
    "newly_unparseable": (rendered(PAGE, UNPARSEABLE), same_real),
    "newly_lossy": (rendered(PLAIN_HEADING, LOSSY), same_real),
    "real_newly_truncated": (same_rendered, real(cut_after=True)),
    "real_newly_unparseable": (same_rendered, real(PAGE, UNPARSEABLE)),
    "real_newly_lossy": (same_rendered, real(PLAIN_HEADING, LOSSY)),
    "truncated_before_and_after": (rendered(cut_before=True, cut_after=True), same_real),
    "truncated_before_unparseable_after": (rendered(PAGE, UNPARSEABLE, cut_before=True), same_real),
    "unparseable_before_truncated_after": (rendered(UNPARSEABLE, PAGE, cut_after=True), same_real),
    "unparseable_before_lossy_after": (
        same_rendered,
        real(PLAIN_HEADING.replace("</text>", ""), LOSSY),
    ),
}


def rule(report, name):
    return next(r for r in report["rules"] if r["name"] == name)


def failed(report):
    return [r["name"] for r in report["rules"] if not r["passed"]]


# --- the four rules ------------------------------------------------------------------------------


def test_the_limits_are_the_ones_of_the_design():
    assert (RENDERED_WER_RISE, PAGE_WER_CHANGE) == (0.02, 0.25)
    assert (REAL_F1_DROP, PAGE_F1_DROP) == (0.02, 0.05)  # since 2026-12-12; see the comment in metrics.py
    assert not hasattr(metrics, "REAL_WER_CHANGE")


def test_identical_outputs_pass():
    report = retention_report(same_rendered, same_real)
    assert report["passed"] is True
    assert [r["name"] for r in report["rules"]] == RULES
    assert all(set(r) == {"name", "passed", "value", "limit"} for r in report["rules"])


@pytest.mark.parametrize(
    "case, rule",
    [
        ("wer_rises_0.021", "rendered_wer"),
        ("one_heading_lost", "rendered_structure"),
        ("one_table_lost", "rendered_structure"),
        ("real_f1_drop_0.021", "real_text"),
        ("real_page_loses_every_heading", "real_text"),
        ("real_page_loses_every_table", "real_text"),
        ("rendered_page_wer_0.252", "rendered_wer"),
        ("real_page_f1_drop_0.052", "real_text"),
        ("real_page_without_body_of_8", "real_text"),
        ("real_page_without_body_of_12", "real_text"),
        ("five_tables_to_a_tiny_one", "real_text"),
        ("paragraphs_to_headings_rendered", "rendered_structure"),
        ("paragraphs_to_headings_real", "real_text"),
        ("one_extra_table", "rendered_structure"),
        ("lossy_to_more_lossy", "readable"),
        ("rendered_lossy_to_more_lossy", "readable"),
        ("lossy_to_unparseable", "readable"),
        ("newly_truncated", "readable"),
        ("newly_unparseable", "readable"),
        ("newly_lossy", "readable"),
        ("real_newly_truncated", "readable"),
        ("real_newly_unparseable", "readable"),
        ("real_newly_lossy", "readable"),
        ("truncated_before_unparseable_after", "readable"),
        ("unparseable_before_truncated_after", "readable"),
    ],
)
def test_each_rule_fails_alone(case, rule):
    report = retention_report(*CASES[case])
    assert not report["passed"]
    assert [r["name"] for r in report["rules"] if not r["passed"]] == [rule]


def test_limits_are_inclusive():
    assert retention_report(*CASES["wer_rises_0.020"])["passed"]
    assert retention_report(*CASES["real_f1_drop_0.020"])["passed"]
    assert retention_report(*CASES["rendered_page_wer_0.250"])["passed"]
    assert retention_report(*CASES["real_page_f1_drop_0.050"])["passed"]


def test_the_limit_cases_sit_exactly_at_the_limits():
    for case, name, key, value in [
        ("wer_rises_0.020", "rendered_wer", "mean_wer_rise", 0.020),
        ("wer_rises_0.021", "rendered_wer", "mean_wer_rise", 0.021),
        ("rendered_page_wer_0.250", "rendered_wer", "largest_page_wer_rise", 0.250),
        ("rendered_page_wer_0.252", "rendered_wer", "largest_page_wer_rise", 0.252),
        ("real_f1_drop_0.020", "real_text", "mean_f1_drop", 0.020),
        ("real_f1_drop_0.021", "real_text", "mean_f1_drop", 0.021),
        ("real_page_f1_drop_0.050", "real_text", "largest_page_f1_drop", 0.050),
        ("real_page_f1_drop_0.052", "real_text", "largest_page_f1_drop", 0.052),
    ]:
        assert rule(retention_report(*CASES[case]), name)["value"][key] == pytest.approx(value, abs=1e-12)


def test_page_bad_before_tuning_is_not_blamed_on_tuning():
    assert retention_report(*CASES["truncated_before_and_after"])["passed"]
    assert retention_report(*CASES["unparseable_before_lossy_after"])["passed"]
    assert retention_report(*CASES["lossy_before_and_after"])["passed"]
    assert retention_report(*CASES["more_lossy_to_lossy"])["passed"]


def test_a_repaired_page_passes():
    assert retention_report(rendered(UNPARSEABLE, PAGE, cut_before=True), same_real)["passed"]


def test_rendered_wer_is_a_mean_over_pages_not_over_words():
    short = document(text("one two three four"))
    pages = [
        entry("rendered"),
        entry("rendered", "p1", short, document(text("one two three x")), target=short),
    ]
    assert rule(retention_report(pages, same_real), "rendered_wer")["value"][
        "mean_wer_rise"
    ] == pytest.approx(0.25 / 2)


def test_a_lower_wer_passes_and_is_reported_as_negative():
    report = retention_report([entry("rendered", "p0", page_markup(50), PAGE)], same_real)
    assert report["passed"]
    assert rule(report, "rendered_wer")["value"]["mean_wer_rise"] == pytest.approx(-0.1)


def test_one_more_heading_does_not_make_up_for_a_lost_table():
    pages = [entry("rendered", "p1", PLAIN_HEADING, PAGE), entry("rendered", "p2", PAGE, PLAIN_TABLE)]
    report = retention_report(pages, same_real)
    assert failed(report) == ["rendered_structure"]
    found = rule(report, "rendered_structure")
    extra = {"headings_extra": 0, "tables_extra": 0}
    assert found["value"] == {"headings_correct": 2, "tables_correct": 1, **extra}
    assert found["limit"] == {"headings_correct": 1, "tables_correct": 2, **extra}


def test_extra_headings_and_tables_are_counted_apart_and_against_the_frozen_output():
    odd_heading = document(heading("Main results"), heading("x"), text(body()), table(GRID))
    odd_table = document(heading("Main results"), table([["x"]]), text(body()), table(GRID))
    assert retention_report(rendered(odd_heading, odd_heading), same_real)["passed"]
    assert retention_report(rendered(odd_table, PAGE), same_real)["passed"]
    for frozen, adapted in ((odd_heading, odd_table), (odd_table, odd_heading)):
        assert failed(retention_report(rendered(frozen, adapted), same_real)) == ["rendered_structure"]


def test_a_heading_lost_on_one_page_can_be_found_on_another():
    pages = [
        entry("rendered", "p1", PLAIN_HEADING, PAGE),
        entry("rendered", "p2", PAGE, PLAIN_HEADING),
    ]
    assert retention_report(pages, same_real)["passed"]


@pytest.mark.parametrize("kind", ["tables", "headings"])
@pytest.mark.parametrize(
    "frozen, adapted, cause",
    [
        (0, 2, None),
        (0, 3, "many"),
        (1, 2, None),
        (1, 3, "many"),
        (3, 6, None),
        (3, 7, "many"),
        (1, 0, "few"),
        (2, 1, None),
        (5, 3, None),
        (5, 2, "few"),
    ],
)
def test_a_real_page_keeps_half_to_double_of_its_elements(kind, frozen, adapted, cause):
    total = max(frozen, adapted)
    report = retention_report(
        same_rendered, real(elements(kind, frozen, total), elements(kind, adapted, total))
    )
    value = rule(report, "real_text")["value"]
    assert value["mean_f1_drop"] == 0.0
    assert failed(report) == (["real_text"] if cause else [])
    pages = {key: ids for key, ids in value.items() if isinstance(ids, list) and ids}
    assert pages == ({f"pages_with_too_{cause}_{kind}": ["real-p1"]} if cause else {})


def test_an_emptied_table_is_a_lost_table():
    emptied = document(heading("Main results"), text(body()), text("a b c d"), table([["", ""], ["", ""]]))
    report = retention_report(same_rendered, real(PAGE, emptied))
    assert rule(report, "real_text")["value"]["pages_with_too_few_tables"] == ["real-p1"]


def test_the_failing_pages_are_named():
    nobody = dict.fromkeys(
        [
            "pages_over_page_limit",
            "pages_with_too_few_headings",
            "pages_with_too_many_headings",
            "pages_with_too_few_tables",
            "pages_with_too_many_tables",
        ],
        [],
    )
    report = retention_report(*CASES["real_page_loses_every_table"])
    assert rule(report, "real_text")["value"] == {
        "mean_f1_drop": 0.0,
        "largest_page_f1_drop": 0.0,
        **nobody,
        "pages_with_too_few_tables": ["real-p1"],
    }
    assert rule(report, "real_text")["limit"] == {
        "mean_f1_drop": 0.02,
        "largest_page_f1_drop": 0.05,
        **nobody,
    }
    report = retention_report(*CASES["real_page_without_body_of_12"])
    assert rule(report, "real_text")["value"]["pages_over_page_limit"] == ["real-p1"]
    report = retention_report(*CASES["rendered_page_wer_0.252"])
    assert rule(report, "rendered_wer")["value"]["pages_over_page_limit"] == ["rendered-p1"]
    assert rule(report, "rendered_wer")["limit"] == {
        "mean_wer_rise": 0.02,
        "largest_page_wer_rise": 0.25,
        "pages_over_page_limit": [],
    }


def test_the_causes_of_an_unreadable_page_are_apart():
    pages = [
        entry("real", "cut", cut_after=True),
        entry("real", "broken", PAGE, UNPARSEABLE),
        entry("real", "lossy", PLAIN_HEADING, LOSSY),
        entry("real", "both", PAGE, UNPARSEABLE, cut_after=True),
    ]
    found = rule(retention_report(same_rendered, pages), "readable")
    assert found["value"] == {
        "newly_truncated": ["real-cut", "real-both"],
        "newly_unparseable": ["real-broken", "real-both"],
        "more_lost_words": ["real-lossy"],
    }
    assert found["limit"] == {"newly_truncated": [], "newly_unparseable": [], "more_lost_words": []}


@pytest.mark.parametrize("adapted, drop", [("<doclang></doclang>", 0.0), (PAGE, -1.0)])
def test_an_empty_output_has_no_overlap_with_the_pdf_text(adapted, drop):
    report = retention_report(same_rendered, [entry("real", "p0", "<doclang></doclang>", adapted)])
    assert report["pages"][1]["frozen"]["f1"] == 0.0
    assert rule(report, "real_text")["value"]["mean_f1_drop"] == drop
    assert report["passed"]


def test_a_better_real_page_makes_up_for_a_worse_one_in_the_mean_only():
    """One page gains 0.10 and another loses 0.06: the mean drop is negative, the single page is over."""
    pages = [
        entry("real", "p1", page_markup(50), PAGE),
        entry("real", "p2", PAGE, page_markup(30)),
    ]
    found = rule(retention_report(same_rendered, pages), "real_text")
    assert found["value"]["mean_f1_drop"] == pytest.approx(-0.02)
    assert found["value"]["pages_over_page_limit"] == ["real-p2"]
    assert not found["passed"]


# --- the report ----------------------------------------------------------------------------------


def test_the_report_has_one_entry_per_page_with_its_numbers():
    report = retention_report(rendered(page_markup(5), PLAIN_TABLE), real(PLAIN_HEADING, LOSSY))
    assert [(p["id"], p["group"]) for p in report["pages"]] == [
        ("rendered-p1", "rendered"),
        ("rendered-p2", "rendered"),
        ("real-p1", "real"),
        ("real-p2", "real"),
    ]
    assert report["pages"][0] == {
        "id": "rendered-p1",
        "group": "rendered",
        "headings_total": 1,
        "tables_total": 1,
        "frozen": {
            "wer": pytest.approx(0.01),
            "headings_correct": 1,
            "headings_extra": 0,
            "tables_correct": 1,
            "tables_extra": 0,
            "truncated": False,
            "parsed": True,
            "lost_words": 0,
        },
        "adapted": {
            "wer": 0.0,
            "headings_correct": 1,
            "headings_extra": 0,
            "tables_correct": 0,
            "tables_extra": 0,
            "truncated": False,
            "parsed": True,
            "lost_words": 0,
        },
    }
    same_words = {"recall": 1.0, "precision": 1.0, "f1": 1.0}
    assert report["pages"][2] == {
        "id": "real-p1",
        "group": "real",
        "frozen": {
            **same_words,
            "headings": 0,
            "tables": 1,
            "truncated": False,
            "parsed": True,
            "lost_words": 0,
        },
        "adapted": {
            **same_words,
            "headings": 0,
            "tables": 1,
            "truncated": False,
            "parsed": True,
            "lost_words": 2,
        },
    }


@pytest.mark.parametrize("case", CASES)
def test_the_report_is_plain_json_without_page_text(case):
    report = retention_report(*CASES[case])
    written = json.dumps(report, allow_nan=False)
    assert json.loads(written) == report
    assert not [word for word in ("Main", "results", "w100", "x0", "doclang") if word in written]


# --- comparisons that mean nothing ---------------------------------------------------------------


def with_result(group, frozen_adapted, adapted_adapted):
    page, _, _ = entry(group, "odd")
    return [(page, result(PAGE, frozen_adapted), result(PAGE, adapted_adapted))]


@pytest.mark.parametrize(
    "rendered_pages, real_pages, message",
    [
        ([], same_real, "no rendered pages"),
        (same_rendered, [], "no real pages"),
        (same_real, same_real, "real-p0.*'real'"),
        (same_rendered, same_rendered, "rendered-p0.*'rendered'"),
        (same_rendered, [entry("demo")], "demo-p0.*'demo'"),
        ([entry("rendered", "odd", target=None)], same_real, "rendered-odd.*doclang"),
        ([entry("rendered", "odd", target="<doclang></doclang>")], same_real, "rendered-odd.*no text"),
        (same_rendered * 2, same_real, "rendered-p0.*twice"),
        (same_rendered, same_real * 2, "real-p0.*twice"),
        (with_result("rendered", True, True), same_real, "frozen result.*rendered-odd"),
        (with_result("rendered", False, False), same_real, "adapted result.*rendered-odd"),
        (same_rendered, with_result("real", True, True), "frozen result.*real-odd"),
        (same_rendered, with_result("real", False, False), "adapted result.*real-odd"),
        (same_rendered, with_result("real", True, False), "frozen result.*real-odd"),
        (same_rendered, [entry("real", "odd", target=None)], "real-odd.*no reference text"),
        (same_rendered, [entry("real", "odd", target="<doclang></doclang>")], "real-odd.*no reference text"),
    ],
)
def test_a_comparison_without_meaning_is_refused(rendered_pages, real_pages, message):
    with pytest.raises(ValueError, match=message):
        retention_report(rendered_pages, real_pages)


@pytest.mark.parametrize("which", ["frozen", "adapted"])
@pytest.mark.parametrize(
    "change, message",
    [
        ({"doclang": None}, "doclang"),
        ({"doclang": ...}, "doclang"),
        ({"truncated": None}, "truncated"),
        ({"truncated": 0}, "truncated"),
        ({"truncated": ...}, "truncated"),
        ({"adapted": ...}, "adapter"),
    ],
)
def test_an_incomplete_result_is_refused(which, change, message):
    """`...` stands for a key that is missing."""
    page, frozen, adapted = entry("real", "odd")
    broken = {"frozen": frozen, "adapted": adapted}[which]
    broken.update(change)
    for key in [key for key, value in broken.items() if value is ...]:
        del broken[key]
    with pytest.raises(ValueError, match=f"{which} result of page 'real-odd'.*{message}"):
        retention_report(same_rendered, [(page, frozen, adapted)])


def test_refused_before_any_reading(monkeypatch):
    def forbidden(doclang):
        raise AssertionError("docling-core was used")

    monkeypatch.setattr(metrics, "to_document", forbidden)
    with pytest.raises(AssertionError, match="was used"):  # the check would be empty without this
        retention_report(same_rendered, same_real)
    with pytest.raises(ValueError, match="twice"):
        retention_report(same_rendered, same_real * 2)


# --- words of a real page against its PDF text ---------------------------------------------------


@pytest.mark.parametrize(
    "text, words",
    [
        ("Total  Assets\n2003", ["total", "assets", "2003"]),
        ("(a) [b] c. d, e; f: g", ["a", "b", "c", "d", "e", "f", "g"]),
        ("\u201cquoted\u201d \u2018single\u2019 \"plain\" 'also'", ["quoted", "single", "plain", "also"]),
        ("company\u2019s company's", ["company's", "company's"]),
        ("2003\u20132004 a\u2014b a-b", ["2003-2004", "a-b", "a-b"]),
        ("T\u2011DAB 1\u20122 \u201eMedianwert\u201c \u201aja\u2018", ["t-dab", "1-2", "medianwert", "ja"]),
        ("1.5 3,000 U.S. e.g.", ["1.5", "3,000", "u.s", "e.g"]),
        ("( ) . \u201c\u201d -", ["-"]),
        ("$12 %5 #x", ["$12", "%5", "#x"]),
        ("", []),
    ],
)
def test_the_words_of_a_text(text, words):
    assert sorted(word_bag(text).elements()) == sorted(words)


def test_word_f1_counts_repeated_words_once_per_match():
    found = word_f1("the cat and the dog", "the the the cat")
    assert found["recall"] == pytest.approx(3 / 5)  # "the" twice and "cat"
    assert found["precision"] == pytest.approx(3 / 4)  # one "the" too many
    assert found["f1"] == pytest.approx(2 * 0.6 * 0.75 / 1.35)


def test_word_f1_ignores_case_order_and_edge_punctuation():
    assert word_f1("Net income, 2003.", "2003 (net) INCOME")["f1"] == 1.0


@pytest.mark.parametrize("reference, output", [("a b", ""), ("", "a b"), ("", ""), ("a", "( )")])
def test_word_f1_is_zero_when_a_side_is_empty(reference, output):
    assert word_f1(reference, output) == {"recall": 0.0, "precision": 0.0, "f1": 0.0}


def test_word_f1_of_disjoint_texts_is_zero():
    assert word_f1("a b", "c d") == {"recall": 0.0, "precision": 0.0, "f1": 0.0}


def test_the_definition_of_the_real_page_measure_is_written_down():
    assert "F1" in metrics.WORD_F1_DEFINITION and "whitespace" in metrics.WORD_F1_DEFINITION


# --- matching headings and tables ----------------------------------------------------------------


def headings_correct(reference, output):
    found = match_structure(document(*map(heading, reference)), document(*map(heading, output)))
    assert found["headings_total"] == len(reference)
    return found["headings_correct"]


def tables_correct(reference, output):
    found = match_structure(document(*map(table, reference)), document(*map(table, output)))
    assert found["tables_total"] == len(reference)
    return found["tables_correct"]


def test_match_structure_counts_the_reference():
    output = document(heading("Main results"), heading("Another"), table(GRID), table(GRID))
    assert match_structure(PAGE, output) == {
        "headings_correct": 1,
        "headings_total": 1,
        "headings_extra": 1,
        "tables_correct": 1,
        "tables_total": 1,
        "tables_extra": 1,
    }
    assert match_structure("", "") == dict.fromkeys(match_structure(PAGE, PAGE), 0)


def test_a_heading_may_have_a_tenth_of_its_characters_wrong():
    assert headings_correct(["abcdefghij"], ["abcdefghiX"]) == 1
    assert headings_correct(["abcdefghi"], ["abcdefghX"]) == 0
    assert headings_correct(["Main  results"], [" Main results "]) == 1


def test_a_heading_is_used_once():
    assert headings_correct(["Results", "Results"], ["Results"]) == 1
    assert headings_correct(["Results"], ["Results", "Results"]) == 1
    assert headings_correct(["Results", "Results"], ["Results", "Results"]) == 2


def test_near_identical_headings_get_the_largest_number_of_matches():
    """The first output fits both references and the second fits only one of them."""
    reference = ["Results of phase 144", "Results of phase 155"]
    output = ["Results of phase 154", "Results of phase 244"]
    for one in permutations(reference):
        for other in permutations(output):
            assert headings_correct(one, other) == 2


def grid(**changed):
    """A table of 2 rows and 5 columns. `c3="x"` changes the cell with number 3."""
    cells = [changed.get(f"c{i}", f"cell{i}") for i in range(10)]
    return [cells[:5], cells[5:]]


def test_a_table_needs_nine_of_ten_cells():
    assert tables_correct([grid()], [grid(c3="x")]) == 1
    assert tables_correct([grid()], [grid(c3="x", c4="x")]) == 0


def test_a_table_needs_the_same_rows_and_columns():
    wide = [[str(10 * row + column) for column in range(20)] for row in range(20)]
    assert tables_correct([wide], [wide]) == 1
    assert tables_correct([wide], [wide[:-1]]) == 0
    assert tables_correct([wide], [[row[:-1] for row in wide]]) == 0
    assert tables_correct([wide], [[[*row, ""] for row in wide]]) == 0
    assert tables_correct([grid()], [[row[:2] for row in grid()] + [["cell", "cell"]] * 3]) == 0


def test_missing_cells_of_a_ragged_table_are_wrong_cells():
    first, second = grid()
    assert tables_correct([grid()], [[first, second[:4]]]) == 1
    assert tables_correct([grid()], [[first, second[:3]]]) == 0


def test_repeated_tables_get_the_largest_number_of_matches():
    reference = [grid(), grid(c0="x", c1="x")]
    output = [grid(c0="x"), grid(c5="y")]  # the first fits both, the second only the first reference
    for one in permutations(reference):
        for other in permutations(output):
            assert tables_correct(one, other) == 2
    assert tables_correct([grid()] * 3, [grid()] * 2) == 2


def test_a_table_without_text_is_not_counted():
    blank = [["", ""], ["", ""]]
    found = match_structure(document(table(blank), table(GRID)), document(table(GRID), table(blank)))
    assert (found["tables_correct"], found["tables_total"], found["tables_extra"]) == (1, 1, 0)


def test_the_width_of_a_ragged_table_is_its_longest_row():
    """10 cells in rows of 4 and 6. The output of the same shape fits, and one with rows of 4 does not."""
    cells = [f"cell{i}" for i in range(10)]
    ragged = [cells[:4], cells[4:]]
    assert tables_correct([ragged], [ragged]) == 1
    assert tables_correct([ragged], [[cells[:4], cells[4:8]]]) == 0
    assert tables_correct([ragged], [[[*cells[:4], "x"], cells[4:]]]) == 1  # 1 of 11 cells is wrong
    assert tables_correct([ragged], [[[*cells[:4], "x", "y"], cells[4:]]]) == 0  # 2 of 12


def test_a_thousand_equal_headings_are_matched():
    many = ["x"] * 1000
    assert headings_correct(many, many) == 1000


def test_matches_can_move_along_a_long_chain():
    """Reference `i` fits the outputs `i` and `i + 1`, and the last one fits only the first output."""
    size = 1500

    def same(i, j):
        return j in (i, i + 1) if i < size - 1 else j == 0

    assert metrics._count_matches(range(size), range(size), same) == size


def test_a_heading_of_another_length_is_not_compared(monkeypatch):
    def forbidden(reference, output):
        raise AssertionError("the lengths rule a match out")

    monkeypatch.setattr(metrics, "edit_distance", forbidden)
    assert headings_correct(["abcdefghij"], ["abcdefghijkl", "abcdefgh", "x" * 5000]) == 0


def plain_edit_distance(reference, hypothesis):
    """The textbook form, without the shortcuts of `edit_distance`."""
    previous = list(range(len(hypothesis) + 1))
    for row, ref_item in enumerate(reference, 1):
        current = [row]
        for column, hyp_item in enumerate(hypothesis, 1):
            changed = previous[column - 1] + (ref_item != hyp_item)
            current.append(min(current[-1] + 1, previous[column] + 1, changed))
        previous = current
    return previous[-1]


def test_the_shortcuts_of_edit_distance_do_not_change_it():
    rng = random.Random(8)
    for _ in range(3000):
        start, end = ("".join(rng.choices("ab", k=rng.randrange(5))) for _ in range(2))
        one, other = (start + "".join(rng.choices("abc", k=rng.randrange(8))) + end for _ in range(2))
        expected = plain_edit_distance(one, other)
        assert edit_distance(one, other) == expected, (one, other)
        assert edit_distance(list(one), list(other)) == expected, (one, other)
