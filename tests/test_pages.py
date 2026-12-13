"""Rendered and real pages: the splits, the drawing, the DocLang beside it, and the pinned downloads."""

import functools
import hashlib
import html
import io
import random
import re
import shutil
from dataclasses import replace
from itertools import chain, combinations

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

import granite_docling_v2_document_extraction_pipeline.pages as pages_module
from granite_docling_v2_document_extraction_pipeline.doclang import (
    END_OF_TEXT,
    clean_output,
    doclang_to_text,
    lost_text,
    structure,
    to_document,
)
from granite_docling_v2_document_extraction_pipeline.pages import (
    PAGES_DIGEST,
    REAL_PAGE_PINS,
    REPLAY_PAGES,
    build_rendered_pages,
    fetch_demo_page,
    fetch_real_pages,
    font_path,
    pages_digest,
)
from granite_docling_v2_document_extraction_pipeline.pipeline import default_weights_dir
from granite_docling_v2_document_extraction_pipeline.samples import image_digest

SPLITS = ("train", "validation", "test")
MAX_PAGE_TOKENS = 1536  # the longest page target that training accepts, end token included
ELEMENT = re.compile(
    r"<(page_header|page_footer|heading|text|table)\b[^>]*>(?:<layer value=\"furniture\"/>)?"
    r'<location value="(\d+)"/><location value="(\d+)"/><location value="(\d+)"/><location value="(\d+)"/>'
)


@pytest.fixture(scope="module")
def pages():
    return build_rendered_pages()


@pytest.fixture
def font_copy(tmp_path):
    folder = tmp_path / "fonts"
    shutil.copytree(pages_module.FONT_DIR, folder)
    return folder


def flip_last_byte(path):
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))


def tag_names(doclang):
    return set(re.findall(r"<([a-z_]+)", doclang))


def skeletons(doclang):
    """The markup of each kind of element with the text and the numbers taken out."""
    blank = re.sub(r'<location value="\d+"/>', "<L/>", doclang)
    blank = re.sub(r">[^<]+<", ">x<", blank)
    return set(re.findall(r"<(?:page_header|page_footer|heading|text)\b.*?</\w+>", blank))


def location_boxes(doclang):
    return [tuple(int(value) for value in match[1:]) for match in ELEMENT.findall(doclang)]


def pixel_box(box, size):
    """The smallest pixel box that holds everything inside a location box."""
    (left, top, right, bottom), (width, height) = box, size
    return (
        left * width // 512,
        top * height // 512,
        min(width, -(-right * width // 512)),
        min(height, -(-bottom * height // 512)),
    )


def ink_box(image):
    return ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()


# --- the three splits ---


def test_split_sizes_and_fields(pages):
    assert {name: len(part) for name, part in pages.items()} == {"train": 48, "validation": 12, "test": 12}
    every = list(chain.from_iterable(pages.values()))
    assert len({page.id for page in every}) == 72
    assert all(page.group == "rendered" and "42" in page.source for page in every)
    assert all(page.image.size == (850, 1100) and page.image.mode == "RGB" for page in every)
    assert [len({page.layout for page in pages[name]}) for name in SPLITS] == [8, 2, 2]


def test_splits_share_nothing(pages):
    for key in (lambda p: p.layout, lambda p: doclang_to_text(p.doclang), lambda p: image_digest(p.image)):
        seen = [{key(p) for p in pages[s]} for s in SPLITS]
        assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])


def test_no_page_is_drawn_twice(pages):
    every = list(chain.from_iterable(pages.values()))
    assert len({image_digest(page.image) for page in every}) == len(every)


def test_splits_share_no_sentence_heading_or_table_label(pages):
    """Compared without case, without values and without the number of a heading."""

    def plain(phrase):
        return re.sub(r"[\d.,]+", "#", phrase).lower().removeprefix("# ")

    def phrases(part):
        found = set()
        for page in part:
            read = structure(page.doclang)
            found |= {plain(heading) for heading in read.headings}
            cells = chain.from_iterable(chain.from_iterable(read.tables))
            found |= {plain(cell) for cell in cells}
            for text in re.findall(r"/>([^<]+)</", page.doclang):
                found |= {plain(sentence) for sentence in re.split(r"(?<=[.?]) (?=[A-Z])", text)}
        return {phrase for phrase in found if re.search("[a-z]", phrase)}

    seen = [phrases(pages[name]) for name in SPLITS]
    assert min(map(len, seen)) > 50
    for one, other in combinations(seen, 2):
        assert not one & other


def test_source_lists_are_separate():
    """The lists hold more than the pages of one seed show. Compared without case."""

    def lower(texts):
        return {text.lower() for text in texts}

    words = [pages_module._WORDS[name] for name in SPLITS]
    for one, other in combinations(words, 2):
        for name in ("titles", "headings", "sentences", "places", "running"):
            assert not lower(getattr(one, name)) & lower(getattr(other, name)), name
        labels = [
            {label for t in w.tables for label in (t.corner, *t.rows, *(column for column, _ in t.columns))}
            for w in (one, other)
        ]
        assert not lower(labels[0]) & lower(labels[1])


def test_every_page_has_heading_and_table(pages):
    for p in chain.from_iterable(pages.values()):
        s = structure(p.doclang)
        assert s.headings and s.tables
        for grid in s.tables:
            assert len({len(row) for row in grid}) == 1 and all(chain.from_iterable(grid))


def test_every_split_needs_escaping(pages):
    for part in pages.values():
        joined = "".join(page.doclang for page in part)
        assert "&amp;" in joined and "&lt;" in joined
        text = " ".join(doclang_to_text(page.doclang) for page in part)
        assert "&" in text and "<" in text and "&amp;" not in text and "&lt;" not in text


# --- reproducible ---


def test_pages_are_reproducible(pages):
    assert pages_digest(pages) == PAGES_DIGEST == pages_digest(build_rendered_pages())


def test_digest_covers_every_field(pages):
    part = {"validation": pages["validation"][:2]}
    page = part["validation"][0]
    reference = pages_digest(part)
    changed_image = page.image.copy()
    changed_image.putpixel((0, 0), (254, 255, 255))
    for change in (
        {"id": "other"},
        {"group": "real"},
        {"layout": "other"},
        {"doclang": page.doclang + " "},
        {"doclang": None},
        {"image": changed_image},
    ):
        other = replace(page, **change)
        assert pages_digest({"validation": [other, part["validation"][1]]}) != reference, change
    assert pages_digest({"test": part["validation"]}) != reference
    assert pages_digest({"validation": part["validation"][::-1]}) == reference


def test_digest_leaves_out_the_reference_text(pages):
    """The PDF text of a real page has a pin of its own, so the committed digest stays as it was."""
    with_text = {
        split: [replace(page, reference_text="words") for page in part] for split, part in pages.items()
    }
    assert pages_digest(with_text) == PAGES_DIGEST
    assert all(page.reference_text is None for part in pages.values() for page in part)


@pytest.mark.parametrize("seed", [0, 7])
def test_another_seed_draws_other_valid_pages(pages, seed):
    """A failed retention check calls for new test pages from a new seed, so every seed must fit."""
    others = build_rendered_pages(seed)
    for name in SPLITS:
        texts = [{doclang_to_text(page.doclang) for page in part[name]} for part in (pages, others)]
        assert not texts[0] & texts[1]


# --- the DocLang ---


def test_generated_doclang_round_trips(pages):
    for p in pages["validation"]:
        document = to_document(p.doclang)
        md = document.export_to_markdown()
        assert all(h in md for h in structure(p.doclang).headings)
        assert lost_text(p.doclang, document) == ""


def test_generator_uses_the_models_own_tags(pages, frozen_outputs):
    assert tag_names(pages["train"][0].doclang) <= tag_names("".join(frozen_outputs["pages"].values()))


def test_elements_are_written_as_the_model_writes_them(pages, frozen_outputs):
    known = skeletons("".join(frozen_outputs["pages"].values()))
    tags = tag_names("".join(frozen_outputs["pages"].values()))
    for page in chain.from_iterable(pages.values()):
        assert tag_names(page.doclang) <= tags
        assert skeletons(page.doclang) <= known
        assert page.doclang.startswith("<doclang><") and page.doclang.endswith("></doclang>")
        assert clean_output(page.doclang + END_OF_TEXT) == page.doclang
        assert "\n" not in page.doclang and "  " not in page.doclang
        for table in re.findall(r"<table>.*?</table>", page.doclang):
            rows = re.sub(r'<location value="\d+"/>|</?table>', "", table).split("<nl/>")
            assert rows.pop() == ""
            assert re.fullmatch(r"(<ched/>[^<]+)+", rows[0])
            assert all(re.fullmatch(r"(<fcel/>[^<]+)+", row) for row in rows[1:])


def test_headers_and_footers_are_there_where_the_layout_names_them(pages):
    layouts = {layout.name: layout for layout in pages_module._LAYOUTS}
    assert any(layout.header for layout in layouts.values())
    assert any(layout.footer for layout in layouts.values())
    for page in chain.from_iterable(pages.values()):
        kinds = [match[0] for match in ELEMENT.findall(page.doclang)]
        layout = layouts[page.layout]
        found = kinds.count("page_header"), kinds.count("page_footer")
        assert found == (len(layout.header), len(layout.footer)), page.id


def assert_reading_order(page):
    """Headers, then the columns of the layout from the left, each from the top down, then footers."""
    layout = next(layout for layout in pages_module._LAYOUTS if layout.name == page.layout)
    tags = {"title": "heading"}
    whole = layout.bands[0][0][0], layout.bands[0][-1][1]
    expected = [("page_header", whole, "header")] * len(layout.header)
    for band, columns in enumerate(layout.bands):
        for left, right, blocks in columns:
            expected += [(tags.get(name, name), (left, right), (band, left)) for name in blocks.split()]
    expected += [("page_footer", whole, "footer")] * len(layout.footer)
    found = ELEMENT.findall(page.doclang)
    assert [kind for kind, *_ in found] == [kind for kind, *_ in expected], page.id
    last_place, last_end = None, (0, 0)
    for (_, *values), (kind, (left, right), place) in zip(found, expected, strict=True):
        x0, y0, x1, y1 = pixel_box([int(value) for value in values], page.image.size)
        assert left - 2 <= x0 and x1 <= right + 2, f"{page.id}: {kind} is not in its column"
        if place == last_place:
            after = x0 >= last_end[0] if isinstance(place, str) else y0 >= last_end[1]
            assert after, f"{page.id}: {kind} stands before the element that it follows"
        last_place, last_end = place, (x1, y1)


def test_elements_come_in_reading_order(pages):
    swapped = 0
    for page in chain.from_iterable(pages.values()):
        assert_reading_order(page)
        texts = re.findall(r"<text>.*?</text>", page.doclang)
        for one, other in zip(texts, texts[1:], strict=False):
            if one + other in page.doclang:
                swapped += 1
                with pytest.raises(AssertionError, match="stands before|is not in its column"):
                    assert_reading_order(
                        replace(page, doclang=page.doclang.replace(one + other, other + one))
                    )
    assert swapped > 20


def test_headers_come_first_and_footers_last(pages):
    for page in chain.from_iterable(pages.values()):
        kinds = [match[0] for match in ELEMENT.findall(page.doclang)]
        order = [{"page_header": 0, "page_footer": 2}.get(kind, 1) for kind in kinds]
        assert order == sorted(order)


def test_page_targets_fit_the_token_limit(pages):
    """Counted with the tracked tokenizer; no target is ever cut, and there is room to spare."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(default_weights_dir("500m") / "tokenizer.json"))
    assert tokenizer.token_to_id(END_OF_TEXT) is not None
    for page in chain.from_iterable(pages.values()):
        count = len(tokenizer.encode(page.doclang, add_special_tokens=False).ids) + 1
        assert count <= MAX_PAGE_TOKENS - 256, f"{page.id}: {count} tokens"


# --- the drawing ---


def test_location_scale_matches_the_models():
    """Boxes of a page drawn in the probe, in pixels of 1275 x 1650, beside what the model wrote for them."""
    known = {
        (110, 189, 1137, 299): (44, 58, 457, 93),
        (110, 330, 1162, 471): (44, 102, 467, 146),
        (110, 554, 1152, 635): (44, 171, 463, 198),
    }
    for box, expected in known.items():
        found = pages_module._locations(box, (1275, 1650))
        assert all(abs(a - b) <= 1 for a, b in zip(found, expected, strict=True)), (found, expected)
    assert pages_module._locations((0, 0, 850, 1100), (850, 1100)) == (0, 0, 511, 511)


def test_boxes_are_inside_the_page_and_do_not_overlap(pages):
    for page in chain.from_iterable(pages.values()):
        boxes = location_boxes(page.doclang)
        kinds = re.findall(r"<(?:page_header|page_footer|heading|text|table)\b", page.doclang)
        assert len(boxes) == len(kinds)
        for left, top, right, bottom in boxes:
            assert 0 < left < right < 511 and 0 < top < bottom < 511
        for one, other in combinations(boxes, 2):
            apart = one[2] < other[0] or other[2] < one[0] or one[3] < other[1] or other[3] < one[1]
            assert apart, f"{page.id}: {one} overlaps {other}"


def test_all_ink_lies_in_the_boxes_and_fills_them(pages):
    for page in chain.from_iterable(pages.values()):
        rest = page.image.copy()
        for box in location_boxes(page.doclang):
            area = pixel_box(box, page.image.size)
            left, top, right, bottom = ink_box(page.image.crop(area))
            ink = (area[0] + left, area[1] + top, area[0] + right, area[1] + bottom)
            assert pages_module._locations(ink, page.image.size) == box
            rest.paste("white", area)
        assert ink_box(rest) is None, f"{page.id}: something is drawn outside the boxes"


@functools.cache
def word_picture(word, size, bold, colour, background):
    """The ink of one word as an array of RGB values, and how far its top lies above the baseline."""
    font = ImageFont.truetype(font_path(bold), size, layout_engine=ImageFont.Layout.BASIC)
    image = Image.new("RGB", (int(font.getlength(word)) + 2 * size, 3 * size), background)
    ImageDraw.Draw(image).text((size, 2 * size), word, fill=colour, font=font, anchor="ls")
    left, top, right, bottom = ImageChops.difference(
        image, Image.new("RGB", image.size, background)
    ).getbbox()
    return np.asarray(image)[top:bottom, left:right], 2 * size - top


def find_word(area, word, style, lines, columns):
    """`(left, top, right, bottom, baseline)` of the first place in the area, line by line, where the word
    looks exactly as drawn. The baseline must be in `lines` and the left edge in `columns`."""
    for baseline in lines:
        for background in ("#ffffff", "#dde1e6"):  # a row of a table can be shaded
            picture, rise = word_picture(word, *style, background)
            height, width, _ = picture.shape
            top = baseline - rise
            if top < 0 or top + height > area.shape[0]:
                continue
            # Look for the middle row of the word first, much faster than comparing it at every place.
            line, middle = area[top + height // 2].tobytes(), picture[height // 2].tobytes()
            start = line.find(middle, 3 * columns.start)
            while 0 <= start < 3 * columns.stop:
                left = start // 3
                if start % 3 == 0 and np.array_equal(area[top : top + height, left : left + width], picture):
                    return left, top, left + width, top + height, baseline
                start = line.find(middle, start + 1)
    return None


def assert_words_are_drawn(page):
    """Each word of the target is drawn in the box of its element, in reading order, and nothing else is.

    It reads only the DocLang and the picture. The layout gives the sizes and the colour of the letters."""
    layout = next(layout for layout in pages_module._LAYOUTS if layout.name == page.layout)
    body, heading, title = layout.sizes
    pixels, seen_title = np.array(page.image), False
    for match in ELEMENT.finditer(page.doclang):
        kind = match[1]
        content = page.doclang[match.end() : page.doclang.index(f"</{kind}>", match.end())]
        left, top, right, bottom = pixel_box([int(value) for value in match.groups()[1:]], page.image.size)
        area = pixels[top:bottom, left:right]
        size = {"heading": heading if seen_title else title, "text": body, "table": body}.get(kind, 12)
        seen_title = seen_title or kind == "heading"
        # Rows of cells of words. Running text is one cell, and may go on on the next line.
        rows = [re.split(r"<(?:ched|fcel)/>", row)[1:] for row in content.split("<nl/>")[:-1]]
        assert (kind == "table") == bool(rows and all(rows)), page.id
        rows = [[html.unescape(cell).split(" ") for cell in row] for row in rows or [[content]]]
        baseline, places = 0, []
        for number, row in enumerate(rows):
            style = (size, kind == "heading" or (kind == "table" and number == 0))
            style += (layout.colour if kind == "heading" else "black",)
            lines, columns = range(baseline + size // 2, area.shape[0] + 1), range(area.shape[1])
            for cell in row:
                for index, word in enumerate(cell):
                    place = find_word(area, word, style, lines, columns)
                    if place is None and index and kind != "table":  # the word starts the next line
                        lines = range(baseline + size, min(baseline + 2 * size, area.shape[0] + 1))
                        place = find_word(area, word, style, lines, range(size))
                    assert place, (
                        f"{page.id}: {word!r} of {' '.join(cell)!r} is not at its place in the picture"
                    )
                    places.append(place)
                    baseline = place[4]
                    lines = range(baseline, baseline + 1)
                    columns = range(place[2] + 2, place[2] + size)  # a space further
                columns = range(place[2] + size, area.shape[1])  # the next cell is further away than a space
        rest = area.copy()
        for x0, y0, x1, y1, _ in places:
            rest[y0:y1, x0:x1] = area[y0, max(0, x0 - 1)]  # the colour beside the word
        # What is left of a table is lines and shading: at most this many kinds of pixel rows. Elsewhere
        # nothing is left. The box is rounded outwards, so first cut it to the ink.
        inked = np.flatnonzero((area != 255).any(axis=(1, 2)))
        rest = rest[inked[0] : inked[-1] + 1]
        left_over = {"plain": 1, "shaded": 3}.get(layout.table_style, 2) if kind == "table" else 1
        assert len({row.tobytes() for row in rest}) <= left_over, (
            f"{page.id}: {kind} has ink that is not in the target"
        )


def test_the_words_of_every_target_are_in_its_picture(pages):
    for page in chain.from_iterable(pages.values()):
        assert_words_are_drawn(page)


def changed_targets(doclang):
    """The target with faults that leave its markup valid: name of the fault and the changed DocLang."""
    table = re.search(r"(<table>(?:<location[^>]*>)+)(.*?)</table>", doclang)
    rows = table[2].split("<nl/>")[:-1]
    cells = rows[1].split("<fcel/>")
    digit = re.sub(r"\d(?=\D*$)", lambda found: str((int(found[0]) + 1) % 10), rows[-1])
    point = re.sub(r"(\d)[.,](\d)", r"\1\2", rows[-1], count=1)
    text = re.search(r"<text>(?:<location[^>]*>)+([^<]+)", doclang)
    words = text[1].split(" ")
    for name, changed in {
        "rows reversed": [rows[0], *rows[:0:-1]],
        "cells swapped": [rows[0], "<fcel/>".join([cells[0], cells[1], *cells[:1:-1]]), *rows[2:]],
        "digit changed": [*rows[:-1], digit],
        "point left out": [*rows[:-1], point],
        "last letter left out": [rows[0][:-1], *rows[1:]],
        "row left out": rows[:-1],
    }.items():
        yield name, doclang.replace(table[2], "".join(row + "<nl/>" for row in changed))
    for name, changed in {
        "words joined": " ".join([*words[:2], words[2] + words[3], *words[4:]]),
        "words swapped": " ".join([words[1], words[0], *words[2:]]),
        "last word left out": " ".join(words[:-1]),
        "letter changed": text[1][:-2] + "#.",
    }.items():
        yield name, doclang.replace(text[1], changed)


@pytest.mark.parametrize("layout", [layout.name for layout in pages_module._LAYOUTS])
def test_a_target_that_differs_from_its_picture_is_noticed(pages, layout):
    page = next(page for page in chain.from_iterable(pages.values()) if page.layout == layout)
    for name, doclang in changed_targets(page.doclang):
        assert doclang != page.doclang, name
        with pytest.raises(AssertionError, match="is not at its place|is not in the target"):
            assert_words_are_drawn(replace(page, doclang=doclang))


def test_text_stays_in_its_column_and_cells_in_their_borders():
    for layout in pages_module._LAYOUTS:
        _, elements = pages_module._draw_page(layout, random.Random(5))
        for element in elements:
            for text, ink, area in element.runs:
                assert text.strip() == text and text
                assert area[0] <= ink[0] < ink[2] <= area[2], (layout.name, text)
                assert area[1] <= ink[1] < ink[3] <= area[3], (layout.name, text)
            for (_, _, one), (_, _, other) in combinations(element.runs, 2):
                apart = one[2] <= other[0] or other[2] <= one[0] or one[3] <= other[1] or other[3] <= one[1]
                assert apart, (layout.name, one, other)


def test_text_that_does_not_fit_is_refused():
    narrow = replace(pages_module._LAYOUTS[0], bands=(((60, 130, "table"),),))
    with pytest.raises(ValueError, match="does not fit"):
        pages_module._draw_page(narrow, random.Random(0))
    long = replace(pages_module._LAYOUTS[0], bands=(((60, 260, "text " * 12),),))
    with pytest.raises(ValueError, match="does not fit"):
        pages_module._draw_page(long, random.Random(0))


# --- fonts ---


def test_committed_fonts_match_their_pins():
    for bold, name in ((False, "DejaVuSans.ttf"), (True, "DejaVuSans-Bold.ttf")):
        path = font_path(bold)
        assert path == pages_module.FONT_DIR / name
    assert (pages_module.FONT_DIR / "LICENSE_DEJAVU").is_file()


def test_changed_font_is_refused(font_copy, monkeypatch):
    flip_last_byte(font_copy / "DejaVuSans.ttf")
    monkeypatch.setattr(pages_module, "FONT_DIR", font_copy)
    with pytest.raises(ValueError, match="DejaVuSans.ttf: sha256"):
        font_path()


def test_fonts_ask_for_the_basic_layout_engine(monkeypatch):
    """Checked on the request: without Raqm, as on Windows, every font gets the basic engine anyway."""
    asked = []
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **options: asked.append(options))
    for bold in (False, True):
        pages_module._font.__wrapped__(14, bold)
    assert asked == [{"layout_engine": ImageFont.Layout.BASIC}] * 2


def test_downloads_name_no_project_or_person(monkeypatch):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(b"data")

    monkeypatch.setattr(pages_module.urllib.request, "urlopen", urlopen)
    assert pages_module._download("https://example.org/x") == b"data"
    assert requests[0].header_items() == [("User-agent", "python-urllib")]


def test_missing_font_is_downloaded_once_and_checked(tmp_path, monkeypatch):
    good = font_path().read_bytes()
    urls = []

    def download(url):
        urls.append(url)
        return good

    monkeypatch.setattr(pages_module, "FONT_DIR", tmp_path / "absent")
    monkeypatch.setattr(pages_module, "PAGE_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pages_module, "_download", download)
    assert font_path().read_bytes() == good
    assert font_path().read_bytes() == good
    assert len(urls) == 1 and "/matplotlib/v3.11.2/" in urls[0] and urls[0].endswith("/DejaVuSans.ttf")
    flip_last_byte(font_path())
    assert font_path().read_bytes() == good  # a damaged cache is fetched again
    assert len(urls) == 2
    with pytest.raises(ValueError, match="DejaVuSans-Bold.ttf: sha256"):
        font_path(bold=True)  # the server sent another file
    assert not [path for path in (tmp_path / "cache").rglob("*") if "Bold" in path.name]


# --- real pages and the demonstration page ---


def png(colour):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 50), colour).save(buffer, "PNG")
    return buffer.getvalue()


def cells(shard, row):
    """The `pdf_cells` of a row: two groups of cells, as DocLayNet has them, with a word that is not ASCII."""

    def cell(text):
        return {
            "bbox": [1.0, 2.0, 3.0, 4.0],
            "font": {"color": [0, 0, 0, 255], "name": "F", "size": 9.0},
            "text": text,
        }

    return [[cell(f"Shard {shard}"), cell(f"row {row}")], [cell("Bilanz f\u00fcr"), cell("2003\u20132004")]]


def pdf_text(shard, row):
    return f"Shard {shard} row {row} Bilanz f\u00fcr 2003\u20132004"


@pytest.fixture
def fake_shards(tmp_path, monkeypatch):
    """Two small shards with one pinned and one replay page each, and an opener that counts how often each is
    opened. The replay pins come last, so they are not in order of shard."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    opened, pins, replay, shards = [], [], [], {}
    for number, split in ((0, "validation"), (3, "test")):
        images = [png((number, row, 9)) for row in range(4)]
        rows = [
            {"image": {"bytes": data, "path": None}, "pdf_cells": cells(number, row), "other": "x"}
            for row, data in enumerate(images)
        ]
        path = tmp_path / f"shard{number}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        shards[number] = (path.stat().st_size, len(rows))
        digest = hashlib.sha256(images[1]).hexdigest()
        text_digest = hashlib.sha256(pdf_text(number, 1).encode("utf-8")).hexdigest()
        pin = {"split": split, "shard": number, "row": 1, "document": f"{number}.pdf", "page": 3}
        pins.append({**pin, "sha256": digest, "text_sha256": text_digest})
        digest = hashlib.sha256(images[0]).hexdigest()
        text_digest = hashlib.sha256(pdf_text(number, 0).encode("utf-8")).hexdigest()
        pin = {"split": "replay", "shard": number, "row": 0, "document": f"{number}r.pdf", "page": 5}
        replay.append({**pin, "sha256": digest, "text_sha256": text_digest})

    def opener(url):
        number = int(re.search(r"test-(\d{5})-of-", url).group(1))
        opened.append(number)
        return tmp_path / f"shard{number}.parquet"

    monkeypatch.setattr(pages_module, "REAL_PAGE_PINS", tuple(pins + replay))
    monkeypatch.setattr(pages_module, "REAL_PAGE_SHARDS", shards)
    return opener, opened


def test_real_pages_are_read_once_and_only_images_are_kept(fake_shards, tmp_path):
    opener, opened = fake_shards
    cache = tmp_path / "cache"
    first = fetch_real_pages(cache, opener=opener)
    assert {name: [page.id for page in part] for name, part in first.items()} == {
        "validation": ["doclaynet-test0-row1"],
        "test": ["doclaynet-test3-row1"],
        "replay": ["doclaynet-test0-row0", "doclaynet-test3-row0"],
    }
    page = first["test"][0]
    assert page.group == "real" and page.doclang is None and page.layout is None
    assert "DocLayNet" in page.source and "3.pdf" in page.source
    assert page.image.getpixel((0, 0)) == (3, 1, 9)
    assert page.reference_text == pdf_text(3, 1)
    assert sorted(path.suffix for path in cache.iterdir()) == [".png"] * 4 + [".txt"] * 4
    replayed = first["replay"][1]
    assert replayed.group == "real" and replayed.doclang is None and "3r.pdf" in replayed.source
    assert replayed.image.getpixel((0, 0)) == (3, 0, 9) and replayed.reference_text == pdf_text(3, 0)
    assert (cache / "doclaynet-test3-row1.txt").read_bytes() == pdf_text(3, 1).encode("utf-8")
    again = fetch_real_pages(cache, opener=opener)
    assert opened == [0, 3]
    assert pages_digest(again) == pages_digest(first)
    assert [p.reference_text for p in again["validation"] + again["test"]] == [pdf_text(0, 1), pdf_text(3, 1)]


def test_a_replay_page_with_another_digest_is_refused(fake_shards, tmp_path, monkeypatch):
    opener, _ = fake_shards
    wrong = tuple(
        {**pin, "sha256": "0" * 64} if pin["split"] == "replay" else pin
        for pin in pages_module.REAL_PAGE_PINS
    )
    monkeypatch.setattr(pages_module, "REAL_PAGE_PINS", wrong)
    with pytest.raises(ValueError, match=r"doclaynet-test0-row0.png: sha256"):
        fetch_real_pages(tmp_path / "cache", opener=opener)
    assert not list((tmp_path / "cache").glob("doclaynet-test0-row0.*"))


def test_only_the_image_and_the_pdf_text_are_read(fake_shards, tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    opener, _ = fake_shards
    reads, original = [], pq.ParquetFile.read_row_group

    def read_row_group(self, index, columns=None, **options):
        reads.append((index, columns))
        return original(self, index, columns=columns, **options)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", read_row_group)
    fetch_real_pages(tmp_path / "cache", opener=opener)
    assert reads == [(0, ["image", "pdf_cells"])] * 2  # one row group of each shard, two columns


def test_a_missing_text_alone_is_read_again(fake_shards, tmp_path):
    opener, opened = fake_shards
    cache = tmp_path / "cache"
    fetch_real_pages(cache, opener=opener)
    (cache / "doclaynet-test0-row1.txt").unlink()
    again = fetch_real_pages(cache, opener=opener)
    assert opened == [0, 3, 0]
    assert again["validation"][0].reference_text == pdf_text(0, 1)


def test_real_page_text_with_another_digest_is_refused(fake_shards, tmp_path, monkeypatch):
    opener, _ = fake_shards
    wrong = tuple({**pin, "text_sha256": "0" * 64} for pin in pages_module.REAL_PAGE_PINS)
    monkeypatch.setattr(pages_module, "REAL_PAGE_PINS", wrong)
    with pytest.raises(ValueError, match=r"doclaynet-test0-row1.txt: sha256"):
        fetch_real_pages(tmp_path / "cache", opener=opener)
    assert not list((tmp_path / "cache").glob("*.txt"))


def test_a_damaged_cached_text_is_read_again(fake_shards, tmp_path):
    opener, opened = fake_shards
    cache = tmp_path / "cache"
    fetch_real_pages(cache, opener=opener)
    (cache / "doclaynet-test3-row1.txt").write_text("something else", encoding="utf-8")
    assert fetch_real_pages(cache, opener=opener)["test"][0].reference_text == pdf_text(3, 1)
    assert opened == [0, 3, 3]


def test_damaged_real_page_in_the_cache_is_read_again(fake_shards, tmp_path):
    opener, opened = fake_shards
    cache = tmp_path / "cache"
    first = fetch_real_pages(cache, opener=opener)
    damaged = cache / "doclaynet-test3-row1.png"
    damaged.write_bytes(damaged.read_bytes()[:-20])
    assert pages_digest(fetch_real_pages(cache, opener=opener)) == pages_digest(first)
    assert opened == [0, 3, 3]


def test_real_page_with_another_digest_is_refused(fake_shards, tmp_path, monkeypatch):
    opener, _ = fake_shards
    wrong = tuple({**pin, "row": 0} for pin in pages_module.REAL_PAGE_PINS)
    monkeypatch.setattr(pages_module, "REAL_PAGE_PINS", wrong)
    with pytest.raises(ValueError, match=r"doclaynet-test0-row0.png: sha256"):
        fetch_real_pages(tmp_path / "cache", opener=opener)
    assert not list((tmp_path / "cache").glob("*"))


def test_real_page_pins():
    checked = [pin for pin in REAL_PAGE_PINS if pin["split"] != "replay"]
    assert [pin["split"] for pin in checked] == ["validation"] * 4 + ["test"] * 8
    assert len({pin["document"] for pin in checked}) == 12
    assert len({pin["sha256"] for pin in REAL_PAGE_PINS}) == len(REAL_PAGE_PINS)
    assert all(re.fullmatch("[0-9a-f]{64}", pin["sha256"]) for pin in REAL_PAGE_PINS)
    assert all(re.fullmatch("[0-9a-f]{64}", pin["text_sha256"]) for pin in REAL_PAGE_PINS)
    assert len({pin["text_sha256"] for pin in REAL_PAGE_PINS}) == len(REAL_PAGE_PINS)
    kinds = [{pin["category"] for pin in checked if pin["split"] == s} for s in SPLITS[1:]]
    assert not kinds[0] & kinds[1]


def test_replay_pins():
    """Pages for training only: no document of a validation or test page, no pinned row twice, and only the
    first row group of the shards that are read anyway."""
    replay = [pin for pin in REAL_PAGE_PINS if pin["split"] == "replay"]
    checked = [pin for pin in REAL_PAGE_PINS if pin["split"] != "replay"]
    assert len(replay) == REPLAY_PAGES == 24
    assert not {pin["document"] for pin in replay} & {pin["document"] for pin in checked}
    assert len({pin["document"] for pin in replay}) == len(replay)  # one page per document
    places = [(pin["shard"], pin["row"]) for pin in REAL_PAGE_PINS]
    assert len(set(places)) == len(places)
    assert {pin["shard"] for pin in replay} == set(pages_module.REAL_PAGE_SHARDS)
    assert all(0 <= pin["row"] < 100 for pin in replay)  # the first row group has 100 rows


def test_pages_without_pdf_text_need_no_argument_for_it():
    page = pages_module.Page("x", Image.new("RGB", (4, 4)), None, "demo", None, "test")
    assert page.reference_text is None


def test_demo_page_with_another_digest_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(pages_module, "_download", lambda url: png("red"))
    with pytest.raises(ValueError, match="docling_technical_report_p1.png: sha256"):
        fetch_demo_page(tmp_path)


def test_caches_are_outside_the_model_folders_and_ignored():
    import subprocess

    cache = pages_module.PAGE_CACHE_DIR
    assert cache.parent == default_weights_dir("500m").parent
    if shutil.which("git") and (cache.parents[1] / ".git").exists():
        command = ["git", "check-ignore", "-q", str(cache / "real" / "x.png")]
        assert subprocess.run(command, cwd=cache.parents[1]).returncode == 0


@pytest.mark.network
def test_real_pages_from_the_hub(tmp_path):
    found = fetch_real_pages(tmp_path)
    assert {name: len(part) for name, part in found.items()} == {"validation": 4, "test": 8, "replay": 24}
    every = list(chain.from_iterable(found.values()))
    assert len({image_digest(page.image) for page in every}) == 36
    assert len(list(tmp_path.glob("*.png"))) == len(list(tmp_path.glob("*.txt"))) == 36
    assert sum(path.stat().st_size for path in tmp_path.iterdir()) < 60_000_000
    assert all(len(page.reference_text.split()) > 50 for page in every)


@pytest.mark.network
def test_demo_page_from_the_hub(tmp_path):
    page = fetch_demo_page(tmp_path)
    assert page.group == "demo" and page.doclang is None
    assert min(page.image.size) > 500


@pytest.mark.network
def test_fonts_from_matplotlib(tmp_path, monkeypatch):
    committed = [font_path(bold).read_bytes() for bold in (False, True)]
    monkeypatch.setattr(pages_module, "FONT_DIR", tmp_path / "absent")
    monkeypatch.setattr(pages_module, "PAGE_CACHE_DIR", tmp_path / "cache")
    assert [font_path(bold).read_bytes() for bold in (False, True)] == committed
