"""Prompts, line targets, reading of DocLang output, and export through docling-core.

`doclang_to_text` and `structure` accept whatever a model wrote, cut off or malformed, and never raise on it.
`to_document` and `export_document` are strict: output that docling-core cannot read is an error. docling-core
also drops some text without saying so: text outside any element, and text in elements it does not read, such
as `<title>`. `lost_text` names that text, `export_document` warns about it, and a page that would lose all of
its text is an error.

Importing this module loads no model library; docling-core is imported only inside the function that uses it.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import uuid
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument

TASKS = ("ocr", "table", "formula", "picture", "code", "layout", "detailed")
END_OF_TEXT = "<|end_of_text|>"
# The form the untuned model writes for a handwritten line (docs/feasibility.md, "Values for later tasks").
LINE_DOCLANG = "<doclang><text>{text}</text></doclang>"

# Element names the model's tokenizer has a token for. Anything else in angle brackets is page text.
_ELEMENT_NAMES = """
bold br caption centisecond chart checkbox ched chemical classification code content corn custom
description doclang docling__smiles ecel facets fcel field_heading field_item field_region
floating_group footnote form form_heading form_item form_text formula group h_ref h_thread
handwriting head heading hint hour implicit_key index inline italic key key_value label layer lcel
ldiv list list_text location marker meta minute molecule nl otsl page_break page_footer page_header
picture rhed rtl schema second section src srow strikethrough subscript summary superscript table
tabular text thread time_break title ucel underline uri value watermark xcel xref
"""
ELEMENTS = frozenset(_ELEMENT_NAMES.split())
# Elements that format part of a word or a run, so removing their tags must not insert a space.
_INLINE = {"bold", "italic", "underline", "strikethrough", "superscript", "subscript", "handwriting", "rtl"}
# `<content>` only marks text whose spaces matter, so it does not split a word either.
_NO_SPACE = _INLINE | {"content"}
# Each of these tags starts a table cell; the cell's text follows the tag.
_CELLS = {"ched", "rhed", "corn", "srow", "fcel", "ecel", "lcel", "ucel", "xcel"}
_TABLES = {"table", "index"}
# Directly inside a table, these belong to the table and not to the cell before them.
_TABLE_NOTES = {"caption", "footnote"}
_NOT_COUNTED = _INLINE | _CELLS | {"nl", "doclang", "location", "layer", "label", "br"}
# These end a heading that was never closed.
_HEADING_ENDS = (
    _TABLES
    | _CELLS
    | {"nl", "doclang", "page_break", "title", "text", "page_header", "page_footer", "footnote", "caption"}
    | {"picture", "list", "ldiv", "group", "field_region"}
)

_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_CDATA_START = "<![CDATA["
_ATTRIBUTE = r"""\s+[A-Za-z_][\w:.-]*\s*=\s*(?:"[^"<]*"|'[^'<]*')"""
_TAG = re.compile(rf"<(/?)([a-z_]+)(?:{_ATTRIBUTE})*\s*(/?)>")
# A tag without its end: whole attributes, then at most one that is cut off.
# No two runs of spaces are adjacent in the pattern; that would make a long run of them very slow to read.
_CUT_ATTRIBUTE = r"""\s+[A-Za-z_][\w:.-]*(?:\s*=\s*(?:"[^"<]*|'[^'<]*)?|\s*/?)"""
_CUT_TAG = re.compile(rf"</?([a-z_]*)((?:{_ATTRIBUTE})*(?:{_CUT_ATTRIBUTE}|\s*/?))")
# At most 7 digits: longer references are not characters, and int() refuses very long ones.
_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|apos|#[0-9]{1,7}|#x[0-9A-Fa-f]{1,7});")


class DocLangParseError(ValueError):
    """The DocLang output cannot be turned into a document."""


@dataclass
class Structure:
    """What a page contains, in reading order.

    `headings` holds the text of each `<heading>` that has any. `tables` holds one grid per `<table>` or
    `<index>`: rows of cell texts, where empty and merged cells are `""`. Rows can differ in length when the
    model wrote a ragged table; captions and chart data are not part of a grid.

    `counts` has the number of opening or self-closing tags for each element name. It leaves out the root
    (`doclang`), position and class tags (`location`, `layer`, `label`), table cells and row ends (`ched`,
    `rhed`, `corn`, `srow`, `fcel`, `ecel`, `lcel`, `ucel`, `xcel`, `nl`), and text formatting (`bold`,
    `italic`, `underline`, `strikethrough`, `superscript`, `subscript`, `handwriting`, `rtl`, `br`).
    """

    headings: list[str]
    tables: list[list[list[str]]]
    counts: dict[str, int]


# --- prompts and targets ---


def build_prompt(tasks: Sequence[str] | None = None) -> str:
    """The exact prompt for a full page (no tasks) or for the named tasks only."""
    if tasks is None:
        return "<doclang>"
    if isinstance(tasks, str) or not isinstance(tasks, Sequence) or not tasks:
        raise ValueError(f"tasks must be None or a non-empty list of names from {TASKS}, got {tasks!r}")
    unknown = [task for task in tasks if task not in TASKS]
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; valid tasks: {', '.join(TASKS)}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"tasks are repeated: {list(tasks)}")
    return f"<doclang> [{', '.join(f'<{task}>' for task in tasks)}]"


def escape_text(text: str) -> str:
    """Text for use inside DocLang. No `<` or `>` is left, so it cannot form a tag or a control token."""
    return html.escape(text, quote=False)


def line_target(text: str) -> str:
    """The DocLang a model should write for one handwritten line."""
    return LINE_DOCLANG.replace("{text}", escape_text(_normalise(text)))


def clean_output(decoded: str) -> str:
    """Decoded model output without its trailing end tokens and whitespace."""
    decoded = decoded.rstrip()
    while decoded.endswith(END_OF_TEXT):
        decoded = decoded.removesuffix(END_OF_TEXT).rstrip()
    return decoded


# --- tolerant reading ---


class _Piece(NamedTuple):
    kind: str  # "text", "open", "close" or "empty" (a self-closing tag)
    value: str  # the decoded text, or the element name


def _normalise(text: str) -> str:
    return " ".join(text.split())


def _drop_cut_tag(doclang: str) -> str:
    """Remove a tag that the end of the output cut off. A lone `<` is kept, because it may be page text."""
    start = doclang.rfind("<")
    tail = doclang[start:] if start >= 0 else ""
    if len(tail) < 2:
        return doclang
    match = _CUT_TAG.fullmatch(tail)
    if match:
        name, rest = match.groups()
        cut = name in ELEMENTS if rest else any(element.startswith(name) for element in ELEMENTS)
    else:
        cut = _CDATA_START.startswith(tail)
    return doclang[:start] if cut else doclang


def _split_markup(doclang: str) -> list[_Piece]:
    """Text and tags in order. Only names in `ELEMENTS` are tags; CDATA sections are text."""
    # No section is closed after the last "]]>". Searching only up to there keeps the time linear.
    end = doclang.rfind("]]>") + 3 if "]]>" in doclang else 0
    closed = _CDATA.sub(lambda m: escape_text(m.group(1)), doclang[:end])
    before, cdata_start, literal = doclang[end:].partition(_CDATA_START)
    if cdata_start:  # cut off inside a section: the rest is text, maybe with a part of its "]]>"
        doclang = closed + before + escape_text(re.sub(r"\]{1,2}\Z", "", literal))
    else:
        doclang = _drop_cut_tag(closed + before)
    pieces, cursor = [], 0

    def add_text(end: int) -> None:
        if end > cursor:
            text = _ENTITY.sub(lambda m: html.unescape(m.group(0)), doclang[cursor:end])
            pieces.append(_Piece("text", text))

    for match in _TAG.finditer(doclang):
        closing, name, self_closing = match.groups()
        if name not in ELEMENTS:
            continue
        add_text(match.start())
        pieces.append(_Piece("close" if closing else "empty" if self_closing else "open", name))
        cursor = match.end()
    add_text(len(doclang))
    return pieces


def _join_text(pieces: Sequence[_Piece]) -> str:
    """Block tags become spaces and inline tags vanish."""
    parts = [p.value if p.kind == "text" else "" if p.value in _NO_SPACE else " " for p in pieces]
    return _normalise("".join(parts))


def _headings(pieces: list[_Piece]) -> list[str]:
    """A closed heading keeps all its text. One that was never closed ends at the next block."""
    tags = [i for i, (kind, value) in enumerate(pieces) if kind != "text" and value == "heading"]
    found = []
    for start, end in pairwise([*tags, len(pieces)]):
        if pieces[start].kind != "open":
            continue
        inside = pieces[start + 1 : end]
        if end == len(pieces) or pieces[end].kind != "close":
            blocks = (
                i for i, (kind, value) in enumerate(inside) if kind != "text" and value in _HEADING_ENDS
            )
            inside = inside[: next(blocks, None)]
        found.append(_join_text(inside))
    return [text for text in found if text]


class _Table:
    """Collects the cells of one table."""

    def __init__(self) -> None:
        self.rows: list[list[list[_Piece]]] = [[]]  # row, cell, pieces of the cell
        self._depth = 0  # open elements inside the current cell
        self._note: str | None = None  # the open caption or footnote of the table

    def read(self, kind: str, value: str) -> None:
        tag = None if kind == "text" else value
        if tag in _CELLS or tag == "nl":
            self._depth, self._note = 0, None
            if tag == "nl":
                if self.rows[-1]:
                    self.rows.append([])
            elif kind != "close":
                self.rows[-1].append([])
        elif self._note:
            if kind == "close" and tag == self._note:
                self._note = None
        else:
            if kind == "open" and tag in _TABLE_NOTES and self._depth == 0:
                self._note = tag
            elif kind == "open":
                self._depth += 1
            elif kind == "close":
                self._depth = max(0, self._depth - 1)
            if self.rows[-1]:  # text before the first cell of a row belongs to no cell
                self.rows[-1][-1].append(_Piece(kind, value))

    def grid(self) -> list[list[str]]:
        return [[_join_text(cell) for cell in row] for row in self.rows if row]


def _tables(pieces: list[_Piece]) -> list[list[list[str]]]:
    tables: list[_Table] = []
    open_tables: list[_Table] = []  # innermost last
    for kind, value in pieces:
        if kind == "text" or value not in _TABLES:
            if open_tables:
                open_tables[-1].read(kind, value)
        elif kind == "close":
            del open_tables[-1:]
        else:
            if open_tables:
                open_tables[-1].read("empty", value)  # keeps the text around a nested table apart
            tables.append(_Table())
            if kind == "open":
                open_tables.append(tables[-1])
    return [table.grid() for table in tables]


def doclang_to_text(doclang: str) -> str:
    """The page text on one line, without markup and with entities decoded. Never raises."""
    return _join_text(_split_markup(doclang))


def structure(doclang: str) -> Structure:
    """Headings, table grids and element counts; see `Structure`. Never raises."""
    pieces = _split_markup(doclang)
    counts = Counter(
        value for kind, value in pieces if kind in {"open", "empty"} and value not in _NOT_COUNTED
    )
    return Structure(headings=_headings(pieces), tables=_tables(pieces), counts=dict(counts))


# --- docling-core ---


def _page_text(doclang: str) -> str:
    """The page text without list markers, which docling-core keeps as an attribute of the list item."""
    kept, in_marker = [], False
    for piece in _split_markup(doclang):
        if piece.kind != "text" and piece.value == "marker":
            in_marker = piece.kind == "open"
        if piece.kind != "text" or not in_marker:
            kept.append(piece)
    return _join_text(kept)


def _document_text(document: DoclingDocument) -> str:
    """All text the document holds, in every content layer and inside pictures, without list markers."""
    from docling_core.types.doc.document import ContentLayer

    texts = []
    for item, _ in document.iterate_items(traverse_pictures=True, included_content_layers=set(ContentLayer)):
        texts.append(getattr(item, "text", None))
        meta = getattr(item, "meta", None)
        texts += [getattr(getattr(meta, name, None), "text", None) for name in ("summary", "description")]
        texts.append(getattr(getattr(meta, "molecule", None), "smi", None))
        chart = getattr(meta, "tabular_chart", None)
        table = chart.chart_data if chart else getattr(item, "data", None)  # no item has both
        # A rich cell (it has a `ref`) only repeats the text of its own child items.
        texts += [c.text for c in getattr(table, "table_cells", None) or [] if not hasattr(c, "ref")]
    return " ".join(text for text in texts if text)


def _characters(text: str) -> Counter[str]:
    """Characters by count, without spaces and the control characters that docling-core removes."""
    return Counter(re.sub(r"[\s\x00-\x1f]+", "", text))


def lost_text(doclang: str, document: DoclingDocument) -> str:
    """The words of the page text that `document`, read from `doclang`, does not hold; `""` when none is lost.

    docling-core drops text outside any element, and text in elements it does not read, such as `<title>`.
    Text counts as lost when characters are missing; the words only name it, so a word that docling-core
    joined to its neighbour can be among them. List markers are not compared.
    """
    page, held = _page_text(doclang), _document_text(document)
    if not _characters(page) - _characters(held):
        return ""
    return " ".join((Counter(page.split()) - Counter(held.split())).elements())


def to_document(doclang: str) -> DoclingDocument:
    """Read DocLang with docling-core.

    Raises `DocLangParseError` when docling-core cannot read it, when there is no `<doclang>` element, and
    when the page has text but the document holds none of it. A document that lacks only part of the text is
    returned without a warning; `lost_text` tells what is missing.
    """
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

    try:
        document = DocLangDocDeserializer().deserialize_str(doclang, repair_unescaped_text=True)
    except Exception as error:
        raise DocLangParseError(f"docling-core cannot read the DocLang output: {error}") from error
    if not re.search(r"<doclang[\s/>]", doclang):
        # docling-core would return an empty document, also for a page with pictures only.
        raise DocLangParseError("docling-core cannot read the DocLang output: it has no <doclang> element")
    page = _characters(_page_text(doclang))
    if page and not page & _characters(_document_text(document)):
        raise DocLangParseError("docling-core read the DocLang output but kept none of the page's text")
    return document


def export_document(doclang: str, stem: str | Path, *, truncated: bool = False) -> dict[str, Path]:
    """Write `<stem>.md`, `<stem>.html` and `<stem>.json` and return the path of each.

    Either all three files are written or none: after an error, files from an earlier export are as they were.
    Missing parent folders are created. Markdown and HTML follow docling-core's defaults, which leave out
    text the model put on the "furniture" layer, such as page headers and footers. The JSON keeps it.

    Text that docling-core drops (see `lost_text`) is in none of the files. A `UserWarning` names it,
    shortened to 200 characters. If all text would be lost, nothing is written and
    `DocLangParseError` is raised.
    """
    if truncated:
        raise DocLangParseError(
            "the output is incomplete because the model ran out of its token budget; "
            "convert the page again with a larger max_new_tokens"
        )
    document = to_document(doclang)
    try:
        contents = {
            "md": document.export_to_markdown(),
            "html": document.export_to_html(),
            "json": json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2),
        }
    except Exception as error:
        raise DocLangParseError(f"docling-core cannot export the DocLang output: {error}") from error
    lost = lost_text(doclang, document)
    if lost:
        shown = lost if len(lost) <= 200 else f"{lost[:200]}..."
        warnings.warn(f"docling-core dropped part of the page text: {shown}", UserWarning, stacklevel=2)
    stem = Path(stem)
    # Not with_suffix: it would drop the last part of a name such as "page.v1".
    targets = {kind: stem.with_name(f"{stem.name}.{kind}") for kind in contents}
    _write_together({targets[kind]: text.encode("utf-8") for kind, text in contents.items()})
    return targets


def _write_together(files: dict[Path, bytes]) -> None:
    """Write files of one folder so that an error leaves the folder's files as they were."""
    folder = next(iter(files)).parent
    folder.mkdir(parents=True, exist_ok=True)
    # Not tempfile.mkdtemp: on Windows its files would keep the private permissions of the temporary folder.
    staging = folder / f".export-{uuid.uuid4().hex}"
    staging.mkdir()
    replaced: list[Path] = []
    try:
        for path, data in files.items():
            (staging / path.name).write_bytes(data)
            if path.is_file():
                shutil.copy2(path, staging / f"{path.name}.earlier")
        for path in files:
            os.replace(staging / path.name, path)
            replaced.append(path)
    except BaseException:
        for path in replaced:
            earlier = staging / f"{path.name}.earlier"
            if earlier.exists():
                os.replace(earlier, path)
            else:
                path.unlink()
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(staging, ignore_errors=True)
