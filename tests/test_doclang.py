import json
import random
import re
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import pytest

from granite_docling_v2_document_extraction_pipeline.doclang import (
    ELEMENTS,
    LINE_DOCLANG,
    TASKS,
    DocLangParseError,
    build_prompt,
    clean_output,
    doclang_to_text,
    escape_text,
    export_document,
    line_target,
    lost_text,
    structure,
    to_document,
)

ROOT = Path(__file__).resolve().parents[1]
TABLE = "<doclang><table><ched/>Name<ched/>Qty<nl/><fcel/>Rice<fcel/>12<nl/></table></doclang>"

# --- prompts ---


def test_prompt_forms():
    assert build_prompt() == "<doclang>"
    assert build_prompt(["ocr"]) == "<doclang> [<ocr>]"
    assert build_prompt(["table", "formula"]) == "<doclang> [<table>, <formula>]"
    assert build_prompt(TASKS).count("<") == 8


@pytest.mark.parametrize(
    "bad", [["translate"], ["<table>"], [], ["ocr", "ocr"], "ocr", [["ocr"]], 5, {"ocr"}]
)
def test_prompt_refuses(bad):
    with pytest.raises(ValueError, match="tasks"):
        build_prompt(bad)


# --- text ---


def test_element_names_match_the_tokenizer():
    """Every element name the tokenizer has a token for is known, apart from the tokens listed here."""
    not_doclang = {
        # chat, reasoning and tool tokens
        *("documents", "end_of_utterance", "think", "think_off", "think_on"),
        *("tool_call", "tool_response", "tools"),
        # image placeholders
        *("fake_token_around_image", "image"),
        # task names that occur only in prompts
        *("layout", "ocr"),
        # encoded image data; not an element of the DocLang schema
        "base64",
        # image tiles
        *(f"row_{row}_col_{col}" for row in range(1, 17) for col in range(1, 17)),
    }
    path = ROOT / "weights" / "granite-docling-v2-500m" / "tokenizer.json"
    names = set()
    for token in json.loads(path.read_text(encoding="utf-8"))["added_tokens"]:
        # One token can hold two elements, such as `<picture><label value="`.
        names.update(re.findall(r"</?([a-z0-9_]+)(?=[\s/>])", token["content"]))
    assert not_doclang <= names
    assert names - not_doclang == ELEMENTS


def test_clean_output():
    assert clean_output("<doclang></doclang><|end_of_text|>\n") == "<doclang></doclang>"
    assert clean_output("<doclang></doclang> <|end_of_text|><|end_of_text|>") == "<doclang></doclang>"
    assert clean_output("<doclang><text>half a ") == "<doclang><text>half a"
    assert clean_output("a <|end_of_text|> b") == "a <|end_of_text|> b"


def test_transcript_markup_is_escaped():
    target = line_target("A & B <table> <|end_of_text|>")
    assert "<table>" not in target and "<|end_of_text|>" not in target
    assert doclang_to_text(target) == "A & B <table> <|end_of_text|>"


def test_line_target():
    assert LINE_DOCLANG == "<doclang><text>{text}</text></doclang>"
    assert line_target(" le  10\nmars ") == "<doclang><text>le 10 mars</text></doclang>"
    assert line_target("a {text} b") == "<doclang><text>a {text} b</text></doclang>"


@pytest.mark.parametrize("text", ["]]>", "<![CDATA[x]]>", "&amp; &#65;", "\"a\" 'b'", "{0} \\1"])
def test_escaped_text_survives(text):
    assert not set("<>") & set(escape_text(text))
    assert doclang_to_text(line_target(text)) == text
    assert to_document(line_target(text)).texts[0].text == text


@pytest.mark.parametrize(
    "doclang, text",
    [
        ("<doclang></doclang>", ""),
        ("", ""),
        ("<text>a &lt;table&gt; &amp;amp; &#233;&#xE9;</text>", "a <table> &amp; éé"),
        ("<text>AT&T, 3 < 4 & 5 > 2 &nbsp; &</text>", "AT&T, 3 < 4 & 5 > 2 &nbsp; &"),
        ("<text><![CDATA[a < b <table> &amp;]]></text>", "a < b <table> &amp;"),
        ("<text>mail <me@example.org> or <person></text>", "mail <me@example.org> or <person>"),
        ("<text>H<subscript>2</subscript>O</text><text>next</text>", "H2O next"),
        ('<text><location value="1"/><location value="20"/>a<br/>b</text>', "a b"),
        # cut off by the token budget
        ("<doclang><text>half a sen", "half a sen"),
        ("<text>done</text><tab", "done"),
        ("<text>done</te", "done"),
        ("<text>done</", "done"),
        ('<text>done</text><text><location value="4', "done"),
        ("<text>done</text><text><![CDA", "done"),
        ("<text><![CDATA[a < b & c", "a < b & c"),
        ("<text><![CDATA[a]]", "a"),
        ("<text><![CDATA[a]", "a"),
        ("<text><![CDATA[a <tab", "a <tab"),
        ("<text>3 <", "3 <"),
        ('<text>done</text><src uri="a', "done"),
        ("<text>done</text><src uri='a' cla", "done"),
        ('<text>done</text><src uri="x>y', "done"),
        ("<text>done</text><src uri='a' class  ", "done"),
        ("<text>done</text><src uri = ", "done"),
        ("<text>done</text><src uri='a' /", "done"),
        # only name="value" pairs make a tag
        ("<text>x <title of book> y</text>", "x <title of book> y"),
        ("<text>x <title of book", "x <title of book"),
        ("<text>a <text size=3> b</text>", "a <text size=3> b"),
        ("<text>a<src uri=\"x>y\"/>b<label value='>' />c</text>", "a b c"),
        ('<heading level = "1" >a</heading >', "a"),
        ("<text>foo<bold>b</bold><content>ar</content></text>", "foobar"),
        ("<text>a <person", "a <person"),
        ("<text>AT&am", "AT&am"),
        # a model stuck on one character
        ("<text>&#" + "9" * 5000 + ";</text>", "&#" + "9" * 5000 + ";"),
        ("<text>&#xD800;&#0;&#x110000;</text>", "���"),
    ],
)
def test_doclang_to_text(doclang, text):
    assert doclang_to_text(doclang) == text


@pytest.mark.parametrize("end", ["", "]", "]]"])
def test_cut_cdata_reads_like_the_closed_section(end):
    section = "<doclang><heading>h</heading><text><![CDATA[a <table><fcel/>x<nl/> b &amp; <tex"
    closed = section + "]]></text></doclang>"
    assert (
        doclang_to_text(section + end) == doclang_to_text(closed) == "h a <table><fcel/>x<nl/> b &amp; <tex"
    )
    assert structure(section + end) == structure(closed)
    assert structure(closed).tables == []


# --- structure ---


def test_table_grid():
    s = structure(TABLE)
    assert s.tables == [[["Name", "Qty"], ["Rice", "12"]]]
    assert s.headings == []
    assert s.counts == {"table": 1}


def test_merged_and_formatted_cells():
    s = structure(
        "<table><location value='1'/><caption>Not a cell</caption><corn/><ched/>A &amp; B<lcel/><nl/>"
        '<rhed/><location value="3"/>x<bold>y</bold><fcel/><text>p</text><text>q</text><ecel/><nl/>'
        "<ucel/><xcel/><srow/><![CDATA[<nl/>]]><nl/></table>"
    )
    assert s.tables == [[["", "A & B", ""], ["xy", "p q", ""], ["", "", "<nl/>"]]]


@pytest.mark.parametrize(
    "doclang, grid",
    [
        ("<table><ched/>a<ched/>b<nl/><fcel/>c<nl/></table>", [["a", "b"], ["c"]]),  # ragged
        ("<table><ched/>a<nl/><nl/><fcel/>b</table>", [["a"], ["b"]]),  # empty row, no last <nl/>
        ("<table><ched/>a<ched/>b<nl/><fcel/>c<fc", [["a", "b"], ["c"]]),  # cut in a tag
        ("<table><ched/>a<ched/>b<nl/><fcel/>c<fcel/>", [["a", "b"], ["c", ""]]),  # cut after a tag
        ("<table>", []),
        ("<table></table>", []),
        ("<table/>", []),
        ("<table>loose<nl/></table>", []),
    ],
)
def test_odd_tables(doclang, grid):
    s = structure(doclang)
    assert s.tables == [grid]
    assert s.counts == {"table": 1}


def test_nested_and_unopened_tables():
    s = structure("</table><fcel/>x<nl/><table><fcel/>out<table><fcel/>in</table>er<nl/></table>")
    assert s.tables == [[["out er"]], [["in"]]]


@pytest.mark.parametrize("name", ["caption", "footnote"])
def test_captions_and_footnotes_are_not_in_cells(name):
    note = f"<{name}>Note <bold>1</bold></{name}>"
    start = "<table><ched/>a<ched/>b<nl/><fcel/>Rice<fcel/>12"
    grid = [["a", "b"], ["Rice", "12"]]
    assert structure(f"{start}{note}</table>").tables == [grid]
    assert structure(f"{start}{note}<nl/></table>").tables == [grid]
    assert structure(f"{start}{note} kg</table>").tables == [[["a", "b"], ["Rice", "12 kg"]]]
    # never closed: the next cell, row end or table end closes it
    unclosed = (
        f"<table><fcel/>a<{name}>x<fcel/>b<{name}>y<nl/><fcel/>c<{name}>z</table><table><fcel/>d</table>"
    )
    assert structure(unclosed).tables == [[["a", "b"], ["c"]], [["d"]]]
    # inside another element of the cell it is cell text
    assert structure(f"<table><fcel/><picture>{note}</picture></table>").tables == [[["Note 1"]]]


def test_headings():
    s = structure(
        '<heading level="1"><location value="3"/>A &amp; <italic>B</italic> <formula>x</formula></heading>'
        "<text>body</text><heading></heading><heading/>"
        "<heading>not closed<text>body</text></heading><heading>cut of"
    )
    assert s.headings == ["A & B x", "not closed body", "cut of"]


@pytest.mark.parametrize(
    "doclang, headings",
    [
        ('<heading level="1"><text>Title</text></heading>', ["Title"]),
        ('<heading level="1">See <footnote>1</footnote> more</heading>', ["See 1 more"]),
        ("<heading>a<text>body</text><heading>b</heading>", ["a", "b"]),  # the first is never closed
        ("<heading>a<text>body</text>", ["a"]),
        ("<heading>a<heading/><text>body</text></heading>", ["a"]),
    ],
)
def test_closed_and_unclosed_headings(doclang, headings):
    assert structure(doclang).headings == headings


def test_counts_leave_out_layout_formatting_and_cells():
    s = structure(
        '<doclang><page_header><layer value="furniture"/><location value="1"/>h</page_header>'
        '<picture><label value="logo"/></picture><text>a<bold>b</bold><br/>c</text>'
        "<text>&lt;text&gt; <person></text>"
        "<page_break/><list><ldiv/>one<ldiv/>two</list><table><fcel/>x<nl/></table></doclang>"
    )
    assert s.counts == {
        "page_header": 1,
        "picture": 1,
        "text": 2,
        "page_break": 1,
        "list": 1,
        "ldiv": 2,
        "table": 1,
    }


def test_reading_never_raises(frozen_outputs):
    """Every real page, cut at many places, is still readable."""
    for doclang in frozen_outputs["pages"].values():
        for end in range(0, len(doclang), 37):
            assert "<location" not in doclang_to_text(doclang[:end])
            assert len(structure(doclang[:end]).tables) <= 1


def test_random_markup_never_raises():
    parts = [
        "<table>",
        "</table>",
        "<heading>",
        "</heading>",
        "<fcel/>",
        "<lcel>",
        "<nl/>",
        "<index/>",
        "<text>",
    ]
    parts += [
        "<",
        "</",
        ">",
        "/>",
        "<b",
        '<location value="',
        "&",
        "&#",
        "&#x;",
        "<![CDATA[",
        "]]>",
        "\x00",
        " a ",
    ]
    choose = random.Random(0)
    for _ in range(3000):
        doclang = "".join(choose.choices(parts, k=12))
        assert isinstance(doclang_to_text(doclang), str)
        assert isinstance(structure(doclang).tables, list)


def test_reading_time_is_linear():
    """Each case has about 100,000 to 500,000 characters; a quadratic reader needs minutes for some."""
    parts = [
        "<table>",
        "</table>",
        "<heading>",
        "<heading>a",
        "<table><fcel/>",
        "<caption>",
        "<nl/>",
        "<",
        "</",
    ]
    parts += ["&", "&#", "]]>", "<![CDATA[", "<text ", "<text a=", '<text a="', ' a="b"', " ", "a", '"', "<b"]
    cases = [start + part * 20_000 for part in parts for start in ("", "<text", '<text a="')]
    # Spaces between the parts of a tag, with and without something after them that is no tag.
    tags = ("<text", "<text a", "<text a=", '<text a="b"', "</text", "<text a /")
    cases += [tag + " " * 100_000 + end for tag in tags for end in ("", "!")]
    started = time.perf_counter()
    for doclang in cases:
        doclang_to_text(doclang)
        structure(doclang)
    assert time.perf_counter() - started < 60


# --- docling-core ---


def test_real_outputs_round_trip(frozen_outputs):
    for name, doclang in frozen_outputs["pages"].items():
        assert to_document(doclang).export_to_markdown().strip(), name


def test_fixture_is_the_probe_output():
    copy = ROOT / "tests" / "fixtures" / "frozen_outputs.json"
    assert copy.read_bytes() == (ROOT / "probe" / "outputs.json").read_bytes()


def document_text(document) -> str:
    """All text a DoclingDocument holds, in every content layer and inside pictures."""
    from docling_core.types.doc.document import ContentLayer

    texts = []
    for item, _ in document.iterate_items(traverse_pictures=True, included_content_layers=set(ContentLayer)):
        texts += [getattr(item, "text", None) or "", getattr(item, "marker", None) or ""]
        texts += [cell.text for cell in getattr(getattr(item, "data", None), "table_cells", [])]
    return " ".join(texts)


def test_no_page_text_is_lost(frozen_outputs):
    outputs = frozen_outputs["pages"] | frozen_outputs["lines"]
    assert len(outputs) == 25
    for name, doclang in outputs.items():
        before = "".join(doclang_to_text(doclang).split())
        after = "".join(document_text(to_document(doclang)).split())
        assert before, name
        assert Counter(before) == Counter(after), name


def test_real_structure(frozen_outputs):
    for name, doclang in frozen_outputs["pages"].items():
        s, document = structure(doclang), to_document(doclang)
        labels = Counter(item.label.value for item in document.texts)
        assert len(s.headings) == labels["section_header"] + labels["title"] == s.counts["heading"], name
        sizes = [(t.data.num_rows, t.data.num_cols) for t in document.tables]
        assert [(len(grid), len(grid[0])) for grid in s.tables] == sizes, name


@pytest.mark.parametrize(
    "doclang",
    [
        "",
        "plain text",
        "<text>no root element</text>",
        "<doclang><text>not closed",
        "<doclang><text>a</text></doclang><|end_of_text|>",
        "<doclang><text>a <person> b</text></doclang>",
    ],
)
def test_unreadable_output_is_refused(doclang, tmp_path):
    with pytest.raises(DocLangParseError, match="docling-core"):
        to_document(doclang)
    with pytest.raises(DocLangParseError, match="docling-core"):
        export_document(doclang, tmp_path / "page")
    assert list(tmp_path.iterdir()) == []


def test_parse_error_keeps_its_cause():
    assert issubclass(DocLangParseError, ValueError)
    with pytest.raises(DocLangParseError) as caught:
        to_document("<doclang><text>not closed")
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) in str(caught.value)


def test_real_outputs_lose_no_text(frozen_outputs):
    for name, doclang in (frozen_outputs["pages"] | frozen_outputs["lines"]).items():
        assert lost_text(doclang, to_document(doclang)) == "", name


@pytest.mark.parametrize(
    "body",
    [
        "",
        "<picture><description>d</description><summary>s</summary><caption>c</caption><text>t</text></picture>",
        '<picture><label value="bar_chart"/><tabular><ched/>a<nl/><fcel/>1<nl/></tabular></picture>',
        "<picture><custom><docling__smiles>CCO</docling__smiles></custom></picture>",
        "<table><caption>c</caption><fcel/><text>r<bold>i</bold>ch</text><lcel/><nl/></table>",
        "<page_header><layer value='furniture'/>h</page_header>",
        "<list><ldiv><marker>1.</marker></ldiv>one<ldiv><marker>*</marker></ldiv>two</list>",
        "<field_region><field_item><key>k</key><value>v</value></field_item></field_region>",
        "<text>a &amp; b<![CDATA[ <c> ]]>\x01</text><formula>x^2</formula><code>y = 1\n  z</code>",
    ],
)
def test_good_pages_lose_no_text(body):
    doclang = f"<doclang>{body}</doclang>"
    assert lost_text(doclang, to_document(doclang)) == ""


PARTLY_LOST = "<doclang>loose words<title>Report</title><text>body</text></doclang>"


def test_lost_text_is_named():
    assert lost_text(PARTLY_LOST, to_document(PARTLY_LOST)) == "loose words Report"


@pytest.mark.parametrize("body", ["loose words", "<title>Report</title>", "<section>a</section>"])
def test_page_that_loses_all_text_is_refused(body, tmp_path):
    with pytest.raises(DocLangParseError, match="none of the page's text"):
        export_document(f"<doclang>{body}</doclang>", tmp_path / "page")
    assert list(tmp_path.iterdir()) == []


# --- export ---


def test_export_warns_about_lost_text(tmp_path):
    with pytest.warns(UserWarning, match="loose words Report") as caught:
        files = export_document(PARTLY_LOST, tmp_path / "page")
    assert caught[0].filename == __file__
    assert files["md"].read_text(encoding="utf-8").strip() == "body"
    assert len(list(tmp_path.iterdir())) == 3
    with pytest.warns(UserWarning) as caught:
        export_document(f"<doclang>{'word ' * 500}<text>b</text></doclang>", tmp_path / "page")
    assert 200 < len(str(caught[0].message)) < 400


def test_export_of_a_good_page_does_not_warn(tmp_path, frozen_outputs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for name, doclang in frozen_outputs["pages"].items():
            export_document(doclang, tmp_path / name)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access control lists")
def test_exported_files_have_the_folder_permissions(tmp_path):
    def permissions(path):
        listing = subprocess.run(["icacls", path], capture_output=True, text=True, check=True).stdout
        return listing.replace(str(path), "").split()

    # pytest's own folder is private, so give everyone read access to see whether the files inherit it.
    subprocess.run(["icacls", tmp_path, "/grant", "*S-1-1-0:(OI)(CI)R"], capture_output=True, check=True)
    (tmp_path / "plain.txt").write_text("x")
    for path in export_document(TABLE, tmp_path / "page").values():
        assert permissions(path) == permissions(tmp_path / "plain.txt")


def test_export_writes_three_files(tmp_path):
    files = export_document(TABLE, str(tmp_path / "new" / "folder" / "page.v1"))
    assert files == {kind: tmp_path / "new" / "folder" / f"page.v1.{kind}" for kind in ("md", "html", "json")}
    assert sorted(files["md"].parent.iterdir()) == sorted(files.values())
    assert "Rice" in files["md"].read_text(encoding="utf-8")
    assert "<td>Rice</td>" in files["html"].read_text(encoding="utf-8")
    assert json.loads(files["json"].read_text(encoding="utf-8"))["schema_name"] == "DoclingDocument"


def test_export_is_utf8_with_lf(tmp_path):
    doclang = "<doclang><text>Besançon – 農</text><text>b</text></doclang>"
    files = export_document(doclang, tmp_path / "page")
    for path in files.values():
        assert b"\r" not in path.read_bytes()
        assert "Besançon – 農" in path.read_text(encoding="utf-8")


def test_blank_page_exports(tmp_path):
    files = export_document("<doclang></doclang>", tmp_path / "blank")
    assert sorted(p.suffix for p in files.values()) == [".html", ".json", ".md"]
    assert doclang_to_text("<doclang></doclang>") == ""


@pytest.mark.parametrize("doclang", ["<doclang><text>half a sen", TABLE])
def test_truncated_output_names_the_budget(doclang, tmp_path):
    with pytest.raises(DocLangParseError, match="token budget"):
        export_document(doclang, tmp_path / "cut", truncated=True)
    assert list(tmp_path.iterdir()) == []


def test_export_replaces_its_own_files(tmp_path):
    export_document("<doclang><text>old</text></doclang>", tmp_path / "page")
    files = export_document("<doclang><text>new</text></doclang>", tmp_path / "page")
    assert files["md"].read_text(encoding="utf-8").strip() == "new"
    assert len(list(tmp_path.iterdir())) == 3


@pytest.mark.parametrize("blocked", ["md", "html", "json"])
@pytest.mark.parametrize("existing", [True, False])
def test_failed_write_changes_nothing(tmp_path, blocked, existing):
    """A folder with the name of one target makes that file fail, after the files before it were written."""
    (tmp_path / f"page.{blocked}").mkdir()
    (tmp_path / f"page.{blocked}" / "inside.txt").write_text("keep")
    others = {tmp_path / f"page.{kind}" for kind in ("md", "html", "json") if kind != blocked}
    for path in others if existing else ():
        path.write_bytes(b"earlier\r\nexport")
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(OSError):
        export_document(TABLE, tmp_path / "page")
    assert sorted(tmp_path.rglob("*")) == before
    assert all(path.read_bytes() == b"earlier\r\nexport" for path in others if existing)
    assert (tmp_path / f"page.{blocked}" / "inside.txt").read_text() == "keep"


def test_failed_staging_changes_nothing(tmp_path, monkeypatch):
    (tmp_path / "page.md").write_bytes(b"earlier")
    original = Path.write_bytes

    def disk_full(path, data):
        if path.suffix == ".json":
            raise OSError("disk full")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", disk_full)
    with pytest.raises(OSError, match="disk full"):
        export_document(TABLE, tmp_path / "page")
    assert list(tmp_path.iterdir()) == [tmp_path / "page.md"]
    assert (tmp_path / "page.md").read_bytes() == b"earlier"
