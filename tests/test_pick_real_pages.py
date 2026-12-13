"""How tools/pick_real_pages.py chooses the replay pages, with fake shards and tokenizer: no network."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("pick_real_pages", ROOT / "tools" / "pick_real_pages.py")
picker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(picker)


def row(document: str) -> dict:
    return {"category_id": [], "metadata": {"original_filename": document, "page_no": 1, "doc_category": "x"}}


GOOD = (picker.REPLAY_WORDS, picker.REPLAY_TOKENS)  # both limits are inclusive


def test_the_limits():
    assert (picker.REPLAY_PER_SHARD, picker.REPLAY_WORDS, picker.REPLAY_TOKENS) == (8, 100, 1_000)


def test_one_page_per_document_within_the_word_and_token_limits():
    rows = [row("val.pdf"), row("a"), row("b"), row("c"), row("c"), *(row(f"d{i}") for i in range(8))]
    sizes = [GOOD, (picker.REPLAY_WORDS - 1, 10), (500, picker.REPLAY_TOKENS + 1), GOOD, GOOD, *[GOOD] * 8]
    seen = {"val.pdf"}
    chosen = picker.choose_replay(rows, sizes, skip=set(), seen=seen)
    # row 0: a validation or test document; 1: too few words; 2: too many tokens; 4: document taken by row 3
    assert chosen == [3, 5, 6, 7, 8, 9, 10, 11]
    assert seen == {"val.pdf", "c", *(f"d{i}" for i in range(7))}


def test_a_skipped_row_gives_its_place_to_the_next():
    rows = [row(f"d{i}") for i in range(9)]
    assert picker.choose_replay(rows, [GOOD] * 9, skip={2}, seen=set()) == [0, 1, 3, 4, 5, 6, 7, 8]


def test_too_few_pages_are_refused():
    rows = [row(f"d{i}") for i in range(8)]
    with pytest.raises(ValueError, match="only 7 pages qualify, 8 are needed"):
        picker.choose_replay(rows, [GOOD] * 8, skip={0}, seen=set())


class Column(list):
    def __init__(self, values):
        super().__init__(type("Value", (), {"as_py": lambda self, v=v: v})() for v in values)


class Shard:
    """The part of a parquet reader the tool uses: row group 0, as rows or as columns."""

    def __init__(self, rows, texts):
        self.rows, self.texts = rows, texts

    def read_row_group(self, index, columns):
        assert index == 0
        if columns == ["category_id", "metadata"]:
            return type("Table", (), {"to_pylist": lambda _: self.rows})()
        images = Column({"bytes": f"image {i}".encode()} for i in range(len(self.rows)))
        cells = Column(self.texts)
        return type("Table", (), {"column": lambda _, name: {"image": images, "pdf_cells": cells}[name]})()


def test_main_leaves_out_the_documents_of_the_scored_pins(tmp_path, monkeypatch, capsys):
    """`--replay` starts from the documents of the validation and test pins, not of earlier replay pins."""
    documents = ["val.pdf", "test.pdf", "old-replay.pdf", *(f"d{i}" for i in range(8))]
    rows = [row(d) for d in documents]
    texts = ["word " * 200] * len(rows)  # the fake pdf_text returns the cells as they are
    pins = [
        {"split": "validation", "document": "val.pdf"},
        {"split": "test", "document": "test.pdf"},
        {"split": "replay", "document": "old-replay.pdf"},
    ]
    monkeypatch.setattr(picker, "REAL_PAGE_PINS", pins)
    monkeypatch.setattr(picker, "REAL_PAGE_SHARDS", (0,))
    monkeypatch.setattr(picker, "_open_shard", lambda shard: Shard(rows, texts))
    monkeypatch.setattr(picker, "pdf_text", lambda cells: cells)
    monkeypatch.setattr(picker, "_token_counter", lambda: lambda text: len(text.split()))
    monkeypatch.setattr(sys, "argv", ["pick_real_pages.py", "--out", str(tmp_path), "--replay"])
    picker.main()
    printed = [ast.literal_eval(line.strip().rstrip(",")) for line in capsys.readouterr().out.splitlines()]
    assert [pin["row"] for pin in printed] == [2, *range(3, 10)]
    assert {pin["split"] for pin in printed} == {"replay"}
    assert not {"val.pdf", "test.pdf"} & {pin["document"] for pin in printed}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"doclaynet-test0-row{p['row']}.png" for p in printed
    )
