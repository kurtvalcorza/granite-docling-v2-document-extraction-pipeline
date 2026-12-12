"""Text-recognition measures, two baselines that do not look at the image, and the page retention check.

`ocr_metrics` scores one hypothesis per record against `record["text"]`. The character and word error rates
are micro averages (total edits over total reference characters or words, the corpus rates of the
handwriting literature) and macro averages (the mean of the per-line rates). A rate is not capped: a
hypothesis longer than its reference can push it above 1.0, which means the model writes text the image does
not carry. The baselines answer with the empty string or with one constant training transcript, and are
scored by the same function.

`retention_report` decides whether page conversion survived the tuning. It compares the output for the same
pages with the adapter off ("frozen") and on ("adapted"): against the known DocLang on rendered pages, and
against the PDF's own text (`word_f1`) on real pages. Only this check needs docling-core, which is imported
when the first page is read.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from granite_docling_v2_document_extraction_pipeline.doclang import (
    DocLangParseError,
    doclang_to_text,
    lost_text,
    structure,
    to_document,
)

if TYPE_CHECKING:  # pages.py imports samples.py, which imports this module
    from granite_docling_v2_document_extraction_pipeline.pages import Page

METRIC_DEFINITIONS = {
    "cer": (
        "character error rate, micro: total character edits (insertions + deletions + substitutions) over "
        "total reference characters; 0 is perfect, values above 1 mean over-generation"
    ),
    "wer": (
        "word error rate, micro: total word edits over total reference words after lower-casing and "
        "whitespace tokenisation; punctuation kept"
    ),
    "cer_macro": "mean of the per-line character error rates (each line counts equally, whatever its length)",
    "wer_macro": "mean of the per-line word error rates",
    "exact_match": "fraction of lines whose hypothesis equals the reference after whitespace normalisation",
}
WORD_F1_DEFINITION = (
    "bag-of-words F1 of the output text against the PDF text of a real page: tokens are split on "
    "whitespace, the characters .,;:()[]\"'\u201c\u201d\u201e\u2018\u2019\u201a are stripped from both "
    "ends, \u2019 becomes ', \u2014, \u2013, \u2012 and \u2011 become -, tokens are lower-cased and empty "
    "ones dropped; recall is the multiset overlap over the reference tokens, precision the overlap over "
    "the output tokens, F1 their harmonic mean, and all three are 0 when either side has no token; word "
    "order is ignored"
)
MEDOID_POOL = 120  # training transcripts considered when choosing the constant baseline (quadratic cost)

# The limits of the retention check. They were fixed before the first scored run and are not changed
# afterwards to make a run pass, so they are not parameters.
#
# One exception, by Kurt's decision on 2026-12-12: the real-page rule was replaced after the full-size
# validation run. The old rule (`real_change`, the WER of the adapted against the frozen text, at most 0.10 in
# the mean and 0.25 on a page) failed although no correct text was compared; scored against the PDF text of
# the same pages, the adapted model's mean word F1 rose from 0.884 to 0.915, though it fell on 2 of the 4
# pages. The new limits were set from the 4 validation pages only. The 8 real test pages have never been
# scored by either rule.
RENDERED_WER_RISE = 0.02  # rise of the mean WER on rendered pages
PAGE_WER_CHANGE = 0.25  # WER rise of any single rendered page
REAL_F1_DROP = 0.02  # drop of the mean word F1 against the PDF text on real pages
PAGE_F1_DROP = 0.05  # drop of the word F1 of any single real page
HEADING_CER = 0.10  # highest character error rate of a correct heading
TABLE_CELLS_EQUAL = 0.90  # lowest share of equal cells in a correct table
_TOLERANCE = 1e-9  # for rounding, when a rate is compared with its limit


def normalise_text(text: str) -> str:
    """The transcript form the measures use: whitespace runs collapsed to one space, ends stripped."""
    return " ".join(str(text).split())


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Levenshtein distance (insertions, deletions and substitutions, unit cost) between two sequences."""
    # Equal items at the start and the end cost nothing, so only the part between them is compared.
    start, ref_end, hyp_end = 0, len(reference), len(hypothesis)
    while start < min(ref_end, hyp_end) and reference[start] == hypothesis[start]:
        start += 1
    while min(ref_end, hyp_end) > start and reference[ref_end - 1] == hypothesis[hyp_end - 1]:
        ref_end, hyp_end = ref_end - 1, hyp_end - 1
    reference, hypothesis = reference[start:ref_end], hypothesis[start:hyp_end]
    previous = list(range(len(hypothesis) + 1))
    for row_index, ref_item in enumerate(reference, 1):
        current = [row_index]
        for column_index, hyp_item in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def _words(text: str) -> list[str]:
    return text.lower().split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate of `hypothesis` against `reference` after lower-casing and whitespace tokenisation.

    Word edits divided by reference words. Punctuation is not stripped, so a stray comma counts.
    """
    ref = _words(reference)
    if not ref:
        raise ValueError("reference must contain at least one word")
    return edit_distance(ref, _words(hypothesis)) / len(ref)


_EDGE_CHARACTERS = ".,;:()[]\"'\u201c\u201d\u201e\u2018\u2019\u201a"
_SAME_CHARACTERS = str.maketrans({"\u2019": "'", "\u2014": "-", "\u2013": "-", "\u2012": "-", "\u2011": "-"})


def word_bag(text: str) -> Counter[str]:
    """The words of `text` with their counts, as `WORD_F1_DEFINITION` describes them."""
    tokens = (token.strip(_EDGE_CHARACTERS).translate(_SAME_CHARACTERS).lower() for token in text.split())
    return Counter(token for token in tokens if token)


def word_f1(reference: str, output: str) -> dict[str, float]:
    """Recall, precision and F1 of the words of `output` against those of `reference`; see
    `WORD_F1_DEFINITION`. A word counts as often as it is on both sides."""
    expected, found = word_bag(reference), word_bag(output)
    overlap = sum((expected & found).values())
    recall = overlap / sum(expected.values()) if expected else 0.0
    precision = overlap / sum(found.values()) if found else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {"recall": recall, "precision": precision, "f1": f1}


def ocr_metrics(hypotheses: Sequence[str], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one hypothesis per record against `record["text"]`: per-line rows and the corpus rates.

    Raises when the lengths differ, when nothing is scored, or when a reference is empty.
    """
    if len(hypotheses) != len(records) or not records:
        raise ValueError("hypotheses and records must be non-empty and the same length")
    rows = []
    char_edits = word_edits = ref_chars = ref_words = hyp_chars = exact = 0
    for hypothesis, record in zip(hypotheses, records, strict=True):
        reference = normalise_text(record["text"])
        hyp = normalise_text(str(hypothesis))
        if not reference:
            raise ValueError(f"record {record.get('id')!r} has an empty reference")
        ce = edit_distance(reference, hyp)
        we = edit_distance(_words(reference), _words(hyp))
        n_words = len(_words(reference))
        rows.append(
            {
                "id": record.get("id"),
                "ref_chars": len(reference),
                "hyp_chars": len(hyp),
                "char_edits": ce,
                "cer": ce / len(reference),
                "word_edits": we,
                "wer": we / n_words,
                "exact": hyp == reference,
            }
        )
        char_edits += ce
        word_edits += we
        ref_chars += len(reference)
        ref_words += n_words
        hyp_chars += len(hyp)
        exact += hyp == reference
    n = len(rows)
    return {
        "n": n,
        "cer": char_edits / ref_chars,
        "wer": word_edits / ref_words,
        "cer_macro": sum(r["cer"] for r in rows) / n,
        "wer_macro": sum(r["wer"] for r in rows) / n,
        "exact_match": exact / n,
        "char_edits": char_edits,
        "ref_chars": ref_chars,
        "hyp_chars": hyp_chars,
        "word_edits": word_edits,
        "ref_words": ref_words,
        "rows": rows,
        "definitions": dict(METRIC_DEFINITIONS),
    }


def empty_baseline(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Predict the empty string for every line. CER and WER are exactly 1.0, because every reference character
    is a deletion. It is the floor a recogniser must beat to do better than silence."""
    result = ocr_metrics([""] * len(records), records)
    result["baseline"] = "empty string for every line"
    return result


def medoid_transcript(train: Sequence[Mapping[str, Any]], *, pool: int = MEDOID_POOL) -> str:
    """The training transcript (among the first `pool`) with the smallest summed character error rate to the
    others: the single constant string that matches the corpus best on average."""
    texts = [normalise_text(r["text"]) for r in train[:pool]]
    texts = [t for t in texts if t]
    if not texts:
        raise ValueError("no non-empty training transcripts")
    return min(
        texts, key=lambda candidate: sum(edit_distance(other, candidate) / len(other) for other in texts)
    )


def constant_baseline(
    train: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], *, pool: int = MEDOID_POOL
) -> dict[str, Any]:
    """Predict one constant training transcript (the medoid) for every line. This is what corpus statistics
    buy without reading the image. The CER is usually near 1.0, because the edits are mostly substitutions."""
    text = medoid_transcript(train, pool=pool)
    result = ocr_metrics([text] * len(records), records)
    result["baseline"] = f"constant training transcript {text!r}"
    result["transcript"] = text
    return result


# --- page retention ---


def _tables_with_text(tables: Sequence[list[list[str]]]) -> list[list[list[str]]]:
    """A table without any text does not count as found, just as `structure` leaves out empty headings."""
    return [table for table in tables if any(cell for row in table for cell in row)]


def _same_heading(reference: str, output: str) -> bool:
    most_edits = (HEADING_CER + _TOLERANCE) * len(reference)
    if abs(len(reference) - len(output)) > most_edits:  # at least this many edits are needed
        return False
    return edit_distance(reference, output) <= most_edits


def _same_table(reference: list[list[str]], output: list[list[str]]) -> bool:
    """The width of a ragged table is that of its longest row. A cell that only one table has is not equal."""
    if len(reference) != len(output) or max(map(len, reference)) != max(map(len, output)):
        return False
    pairs = [
        pair for rows in zip(reference, output, strict=True) for pair in zip_longest(*rows, fillvalue=None)
    ]
    return sum(a == b for a, b in pairs) / len(pairs) >= TABLE_CELLS_EQUAL - _TOLERANCE


def _count_matches(reference: Sequence[Any], output: Sequence[Any], same: Callable[[Any, Any], bool]) -> int:
    """The largest number of one-to-one pairs for which `same` holds (bipartite matching).

    Each reference takes a free output that fits. When none is left, references that were placed before move
    to another output, if that frees one.
    """
    fits = [[j for j, candidate in enumerate(output) if same(item, candidate)] for item in reference]
    output_of: dict[int, int] = {}  # reference index: output index
    used_by: dict[int, int] = {}  # the reverse
    for first in range(len(reference)):
        wanted_by: dict[int, int] = {}  # output index: the reference that would take it
        waiting = deque([first])
        free = None
        while waiting and free is None:
            i = waiting.popleft()
            for j in fits[i]:
                if j in wanted_by:
                    continue
                wanted_by[j] = i
                if j not in used_by:
                    free = j
                    break
                waiting.append(used_by[j])
        while free is not None:  # each reference on the way takes the next output and frees its own
            i = wanted_by[free]
            left = output_of.get(i)
            output_of[i], used_by[free] = free, i
            free = left
    return len(output_of)


def match_structure(reference: str, output: str) -> dict[str, int]:
    """How many headings and tables of the DocLang `reference` are correct in the DocLang `output`.

    A heading is correct when its character error rate is at most `HEADING_CER`. A table is correct when it
    has the same number of rows and columns and at least `TABLE_CELLS_EQUAL` of its cells are equal. Texts
    are compared after whitespace normalisation. Each heading or table is used once, and the pairs are chosen
    so that the count is as high as possible. The totals count the reference. The extra ones are in the
    output but in no pair, so a misread heading is both missing and extra. Tables without text are left out.
    """
    expected, found = structure(reference), structure(output)  # their texts are normalised already
    counts = {}
    for kind, wanted, given, same in (
        ("headings", expected.headings, found.headings, _same_heading),
        ("tables", _tables_with_text(expected.tables), _tables_with_text(found.tables), _same_table),
    ):
        correct = _count_matches(wanted, given, same)
        counts |= {
            f"{kind}_correct": correct,
            f"{kind}_total": len(wanted),
            f"{kind}_extra": len(given) - correct,
        }
    return counts


def _check_comparison(
    rendered: Sequence[tuple[Page, dict, dict]], real: Sequence[tuple[Page, dict, dict]]
) -> None:
    """Refuse a comparison that cannot mean anything."""
    seen = set()
    for group, entries in (("rendered", rendered), ("real", real)):
        if not entries:
            raise ValueError(f"there are no {group} pages to compare")
        for page, frozen, adapted in entries:
            if page.group != group:
                raise ValueError(f"page {page.id!r} is in group {page.group!r}, not {group!r}")
            if page.id in seen:
                raise ValueError(f"page {page.id!r} is given twice")
            seen.add(page.id)
            if group == "rendered" and page.doclang is None:
                raise ValueError(f"rendered page {page.id!r} has no doclang to compare with")
            if group == "rendered" and not doclang_to_text(page.doclang):
                raise ValueError(f"the doclang of rendered page {page.id!r} has no text to compare with")
            if group == "real" and not word_bag(page.reference_text or ""):
                raise ValueError(f"real page {page.id!r} has no reference text to compare with")
            for name, result, state in (("frozen", frozen, "off"), ("adapted", adapted, "on")):
                label = f"the {name} result of page {page.id!r}"
                if result.get("adapted") is not (state == "on"):
                    raise ValueError(f"{label} was not made with the adapter {state}")
                if not isinstance(result.get("doclang"), str):
                    raise ValueError(f"{label} has no doclang text")
                if not isinstance(result.get("truncated"), bool):
                    raise ValueError(f"{label} does not say whether it is truncated")


def _readability(result: Mapping[str, Any]) -> dict[str, Any]:
    """Whether the output is complete, whether docling-core can read it, and how many words that loses."""
    doclang = result["doclang"]
    try:
        lost = len(lost_text(doclang, to_document(doclang)).split())
    except DocLangParseError:
        lost = None
    return {"truncated": result["truncated"], "parsed": lost is not None, "lost_words": lost}


_STRUCTURE_KEYS = ("headings_correct", "headings_extra", "tables_correct", "tables_extra")


def _rendered_entry(page: Page, frozen: Mapping[str, Any], adapted: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of one rendered page; both outputs are scored against its known DocLang."""
    entry: dict[str, Any] = {"id": page.id, "group": page.group}
    target = doclang_to_text(page.doclang)
    for name, result in (("frozen", frozen), ("adapted", adapted)):
        found = match_structure(page.doclang, result["doclang"])
        entry |= {key: found[key] for key in ("headings_total", "tables_total")}
        entry[name] = {
            "wer": word_error_rate(target, doclang_to_text(result["doclang"])),
            **{key: found[key] for key in _STRUCTURE_KEYS},
            **_readability(result),
        }
    return entry


def _real_entry(page: Page, frozen: Mapping[str, Any], adapted: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of one real page. Both outputs are scored against its PDF text, which has no layout."""
    entry: dict[str, Any] = {"id": page.id, "group": page.group}
    for name, result in (("frozen", frozen), ("adapted", adapted)):
        found = structure(result["doclang"])
        entry[name] = {
            **word_f1(page.reference_text, doclang_to_text(result["doclang"])),
            "headings": len(found.headings),
            "tables": len(_tables_with_text(found.tables)),
            **_readability(result),
        }
    return entry


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _rule(name: str, passed: bool, value: Any, limit: Any) -> dict[str, Any]:
    return {"name": name, "passed": passed, "value": value, "limit": limit}


def _limit_numbers(
    changes: Mapping[str, float], measure: str, mean_limit: float, page_limit: float
) -> tuple[bool, dict, dict]:
    """Compare the mean and each page with their limits: whether all hold, the value and the limit.

    `changes` holds by page id how much worse the adapted output is, as `measure` names it (`wer_rise`,
    `f1_drop`).
    """
    mean = _mean(list(changes.values()))
    over = [page_id for page_id, change in changes.items() if change > page_limit + _TOLERANCE]
    names = (f"mean_{measure}", f"largest_page_{measure}", "pages_over_page_limit")
    value = dict(zip(names, (mean, max(changes.values()), over), strict=True))
    limit = dict(zip(names, (mean_limit, page_limit, []), strict=True))
    return mean <= mean_limit + _TOLERANCE and not over, value, limit


def _rendered_rules(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rises = {e["id"]: e["adapted"]["wer"] - e["frozen"]["wer"] for e in entries}
    before, after = (
        {key: sum(e[name][key] for e in entries) for key in _STRUCTURE_KEYS} for name in ("frozen", "adapted")
    )
    kept = all(
        after[f"{kind}_correct"] >= before[f"{kind}_correct"]
        and after[f"{kind}_extra"] <= before[f"{kind}_extra"]
        for kind in ("headings", "tables")
    )
    return [
        _rule("rendered_wer", *_limit_numbers(rises, "wer_rise", RENDERED_WER_RISE, PAGE_WER_CHANGE)),
        _rule("rendered_structure", kept, after, before),
    ]


def _real_rule(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    drops = {e["id"]: e["frozen"]["f1"] - e["adapted"]["f1"] for e in entries}
    passed, value, limit = _limit_numbers(drops, "f1_drop", REAL_F1_DROP, PAGE_F1_DROP)
    pages: dict[str, list[str]] = {}
    for kind in ("headings", "tables"):
        counts = [(e["id"], e["frozen"][kind], e["adapted"][kind]) for e in entries]
        pages[f"pages_with_too_few_{kind}"] = [i for i, frozen, adapted in counts if 2 * adapted < frozen]
        pages[f"pages_with_too_many_{kind}"] = [
            i for i, frozen, adapted in counts if adapted > max(2, 2 * frozen)
        ]
    return _rule(
        "real_text",
        passed and not any(pages.values()),
        {**value, **pages},
        {**limit, **{cause: [] for cause in pages}},
    )


def _readable_rule(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    value: dict[str, list[str]] = {"newly_truncated": [], "newly_unparseable": [], "more_lost_words": []}
    for entry in entries:
        frozen, adapted = entry["frozen"], entry["adapted"]
        if adapted["truncated"] and not frozen["truncated"]:
            value["newly_truncated"].append(entry["id"])
        if frozen["parsed"] and not adapted["parsed"]:
            value["newly_unparseable"].append(entry["id"])
        if frozen["parsed"] and adapted["parsed"] and adapted["lost_words"] > frozen["lost_words"]:
            value["more_lost_words"].append(entry["id"])
    return _rule("readable", not any(value.values()), value, {cause: [] for cause in value})


def retention_report(
    rendered: Sequence[tuple[Page, dict, dict]], real: Sequence[tuple[Page, dict, dict]]
) -> dict[str, Any]:
    """Decide whether page conversion survived the tuning.

    Each entry is a page, its `convert` result with the adapter off (frozen) and the one with it on (adapted).
    The check passes when all four rules hold:

    - `rendered_wer`: the WER against the known text rises by at most `RENDERED_WER_RISE` in the mean and by
      at most `PAGE_WER_CHANGE` on any single page.
    - `rendered_structure`: over the rendered pages, neither the number of correct headings nor the number of
      correct tables is lower, and neither number of extra ones is higher (see `match_structure`). The limits
      are the frozen numbers.
    - `real_text`: on real pages, the word F1 against the PDF text (`word_f1`) drops by at most
      `REAL_F1_DROP` in the mean and by at most `PAGE_F1_DROP` on any single page; a rise is never a fault.
      Each page has at least half and at most double the headings and the tables of the frozen output; up to
      two are always allowed. This rule replaced `real_change` on 2026-12-12; see the limits above.
    - `readable`: compared with the frozen output of the same page, no output is newly truncated, docling-core
      can still read it, and docling-core drops no more words of it than before.

    Returns `passed`, `rules` (`name`, `passed`, `value` and `limit` of each) and `pages` (the numbers of
    each page; `lost_words` is `None` where docling-core cannot read the output). The report can be written
    as JSON and holds no page text. Raises `ValueError` when the comparison cannot mean anything, for example
    when both results of a page were made with the adapter off or a real page has no reference text, and
    when a result lacks a key that is needed.
    """
    _check_comparison(rendered, real)
    rendered_entries = [_rendered_entry(*entry) for entry in rendered]
    real_entries = [_real_entry(*entry) for entry in real]
    pages = rendered_entries + real_entries
    rules = [*_rendered_rules(rendered_entries), _real_rule(real_entries), _readable_rule(pages)]
    return {"passed": all(rule["passed"] for rule in rules), "rules": rules, "pages": pages}
