"""T4 feasibility probe for the Granite Docling V2 500M pipeline. Throwaway code; its numbers are not.

It measures, on one GPU, what the full build would cost and whether it can work: peak GPU and RAM, unit
times, the frozen character error rate (CER) on 20 validation lines, whether the LoRA loss falls, which markup
the frozen model writes for a handwritten line, and whether docling-core reads the output without losing text.

The JSON files are rewritten after every stage, so a late crash keeps the earlier evidence.
Everything named `*projected*` is arithmetic on measured unit times, not a measurement.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import html
import importlib.metadata
import io
import json
import os
import platform
import random
import re
import shutil
import statistics
import sys
import time
import traceback
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil
import pyarrow.parquet as pq
import torch
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc.document import ContentLayer
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.granite_docling.modeling_granite_docling import GraniteDoclingImageFeaturesOutput

IMPORT_SECONDS = time.time() - psutil.Process().create_time()  # interpreter start to the end of the imports

# --- pins -----------------------------------------------------------------------------------------

MODEL_ID = "ibm-granite/granite-docling-v2-500m"
MODEL_REVISION = "5c755096c2bda47ca448794fb842f758dd959a58"
SAMPLE_PAGE = "docling_technical_report_p1.png"
MODEL_FILES = {  # SHA-256 at the pinned revision
    "chat_template.jinja": "a4b0bf4348b014acca131da664d05b61e39d5dc8af980f1913846a57ccc6d289",
    "config.json": "95410800f2199a6df5b83199712888c8384690f658edc8b8014997a97371b4c9",
    "generation_config.json": "a9841f04a9bdc454da2b014adabe9af0e2a8fa7b6a2672db28b61748628badc0",
    "processor_config.json": "cf36736a8c0cdc9cb2e357f293747d8d777e7b96b01c952e5eb569834ef259cd",
    "tokenizer.json": "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461",
    "tokenizer_config.json": "3dbc3e8ffeec5820216ad7dbcf2aadb9c39e2d532ddc95d561693435df444924",
    SAMPLE_PAGE: "6b8456348cbaf29e10c5837414e9d1ecdcfaaa9f31bd1e58ae6071cd228caa05",
    "model.safetensors": "eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338",
}

# Belfort sample, copied from the smoldocling sibling. The split must stay byte-for-byte the same.
CORPUS_REPO = "Teklia/Belfort-line"
CORPUS_REVISION = "c4a74bbd39f2df314752e7e6026649a39d365cbb"
CORPUS_FILE = "default/test/0000.parquet"
CORPUS_BYTES = 210_579_166
CORPUS_ROWS = 3_819
CORPUS_URL = f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/{CORPUS_REVISION}/{CORPUS_FILE}"
ROW_GROUP_PINS = {
    0: ("1dc3141e4809ea628b17c3ca7b81d64e6ca92bce18dd5765ecd618bfc7867954", 5_481_145),
    1: ("c9d3b52013933c803f4886edbce68da0ae483347a4a6ff3e0f5ced1db4a7e653", 5_465_901),
    2: ("6e0578a90a07a9e25e65b765881d3fa33d6a797624425e01026980d7287f0bf6", 5_379_166),
    3: ("00cdfb7aabe924f31b9f1bb1ba4849040051e5619567b68bf99fdcbcab15131a", 5_821_303),
    4: ("fc063442fb20e7a60c2533ab44dcc69a22ad59f5ce24921fe6af5f53ceab7e1a", 5_163_559),
    5: ("2d7e29331bd4e93e0c8a1caa9a83b8f1ede9b17af6dae9377b83f56c56f05689", 4_713_140),
    6: ("49423d91780cb184c4b0069630e85acccb314a113256ced9692a5138c4782ef1", 5_069_794),
    7: ("3a010831456f185399579b4ecf9d46222f95368c3cdbbc2ff103a258b9c16e2f", 5_309_891),
}
SAMPLE_SEED = 42
SAMPLE_SPLIT = {"train": 600, "validation": 60, "test": 140}
SAMPLE_DIGEST = "b7e1dd684691a0eedb63a609311f4964e7732e5c1a8d254fe4e1293a8cd0964d"
USER_AGENT = "document-extraction-probe"

# --- settings -------------------------------------------------------------------------------------

PAGE_PROMPT = "<doclang>"
LINE_PROMPT = "<doclang> [<ocr>]"
FALLBACK_LINE_DOCLANG = "<doclang><text><handwriting>{text}</handwriting></text></doclang>"
LORA_TARGETS = r"model\.text_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
LORA_PARAMETERS = 7_110_656
MAX_PAGE_TARGET = 1536  # tokens; the full run caps its page targets at this value
IGNORE = -100
GB = 1e9  # decimal gigabytes throughout

TRAIN_UNITS = {"lines": "train_line", "pages": "train_page"}  # kind of pair: its key in `unit_seconds`

# The full notebook run the projection describes.
FULL_LINES, FULL_PAGES, FULL_EPOCHS = 600, 48, 4
VAL_LINES, TEST_LINES = 60, 140
VAL_PAGE_UNITS = 12 + 2 * 4  # 12 rendered + 4 real pages; a real page counts as two rendered pages
TEST_PAGE_UNITS = 12 + 2 * 8


@dataclass
class Sizes:
    """What the probe runs. The smoke test uses smaller numbers."""

    val_lines: int = 20
    train_lines: int = 64
    val_pages: int = 4
    train_pages: int = 8
    epochs: int = 2
    batch_lines: int = 8
    batch_pages: int = 2
    line_max_new_tokens: int = 256
    page_max_new_tokens: int = 4096
    rank: int = 16
    alpha: int = 32
    learning_rate: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 42


# --- text and DocLang -----------------------------------------------------------------------------

_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_TAG = re.compile(r"</?([a-z_]+)(?:\s[^<>]*)?/?>")
_LOCATION = re.compile(r'<location value="(\d+)"/>')
_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+|#x[0-9A-Fa-f]+);")
_MARKER = re.compile(r"<marker>(.*?)</marker>", re.DOTALL)
# Tags that format part of a word or a run, so removing them must not insert a space.
_INLINE = {"bold", "italic", "underline", "strikethrough", "superscript", "subscript", "handwriting", "rtl"}


def known_tags(processor) -> set[str]:
    """Element names the tokenizer has a token for. Anything else in angle brackets is page text."""
    names = {"location"}
    for token in processor.tokenizer.get_added_vocab():
        # One token can hold two elements, such as `<picture><label value="`.
        names.update(re.findall(r"</?([a-z_]+)(?=[\s/>])", token))
    return names


def normalise_text(text: str) -> str:
    return " ".join(str(text).split())


def edit_distance(reference, hypothesis) -> int:
    """Levenshtein distance with unit costs, as in the sibling."""
    previous = list(range(len(hypothesis) + 1))
    for row, ref_item in enumerate(reference, 1):
        current = [row]
        for col, hyp_item in enumerate(hypothesis, 1):
            substitution = previous[col - 1] + (ref_item != hyp_item)
            current.append(min(current[-1] + 1, previous[col] + 1, substitution))
        previous = current
    return previous[-1]


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    """Total character edits over total reference characters, after whitespace normalisation."""
    pairs = [(normalise_text(r), normalise_text(h)) for r, h in zip(references, hypotheses, strict=True)]
    return sum(edit_distance(r, h) for r, h in pairs) / sum(len(r) for r, _ in pairs)


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.lower().split(), hypothesis.lower().split()
    return edit_distance(ref, hyp) / max(1, len(ref))


def split_markup(doclang: str, tags: set[str]) -> list[tuple[str, str]]:
    """`("tag" | "text", value)` pieces in order. CDATA sections count as escaped text."""
    doclang = _CDATA.sub(lambda m: html.escape(m.group(1), quote=False), doclang)
    pieces, cursor = [], 0
    for match in _TAG.finditer(doclang):
        if match.group(1) not in tags:
            continue
        if match.start() > cursor:
            pieces.append(("text", doclang[cursor : match.start()]))
        pieces.append(("tag", match.group(0)))
        cursor = match.end()
    if cursor < len(doclang):
        pieces.append(("text", doclang[cursor:]))
    return pieces


def doclang_to_text(doclang: str, tags: set[str]) -> str:
    """Page text without markup. Block tags become spaces, inline tags vanish, entities are decoded."""
    out = []
    for kind, value in split_markup(doclang, tags):
        if kind == "text":
            out.append(_ENTITY.sub(lambda m: html.unescape(m.group(0)), value))
        elif _TAG.match(value).group(1) not in _INLINE:
            out.append(" ")
    return normalise_text("".join(out))


def line_form(doclang: str, tags: set[str]) -> str:
    """The tag sequence, with text and `<location/>` tags removed."""
    pieces = split_markup(doclang, tags)
    return "".join(value for kind, value in pieces if kind == "tag" and not _LOCATION.fullmatch(value))


def choose_line_doclang(outputs: list[str], truncated: list[bool], tags: set[str]) -> tuple[str, str]:
    """`(template, reason)` for the line target: the most frequent form when it covers at least half of the
    non-empty outputs and holds its text in one place, else the fallback. Location values are medians."""
    non_empty = [(o, cut) for o, cut in zip(outputs, truncated, strict=True) if doclang_to_text(o, tags)]
    if not non_empty:
        return FALLBACK_LINE_DOCLANG, "fallback: every frozen line output is empty"
    form, count = Counter(line_form(o, tags) for o, _ in non_empty).most_common(1)[0]
    share = f"{count} of {len(non_empty)} non-empty outputs"
    if 2 * count < len(non_empty):
        return FALLBACK_LINE_DOCLANG, f"fallback: the most frequent form covers only {share}"
    layouts: dict[tuple, list[list[tuple[str, str]]]] = {}
    for output, cut in non_empty:
        if cut or line_form(output, tags) != form:
            continue
        pieces = [p for p in split_markup(output, tags) if p[0] == "tag" or p[1].strip()]
        if sum(kind == "text" for kind, _ in pieces) == 1:
            shape = tuple("{text}" if k == "text" else _LOCATION.sub("{location}", v) for k, v in pieces)
            layouts.setdefault(shape, []).append(pieces)
    if not layouts:
        return FALLBACK_LINE_DOCLANG, f"fallback: form {form!r} ({share}) never holds the text in one place"
    shape, examples = max(layouts.items(), key=lambda item: len(item[1]))
    if not (shape[0].startswith("<doclang") and shape[-1] == "</doclang>"):
        return FALLBACK_LINE_DOCLANG, f"fallback: form {form!r} ({share}) is not a complete document"
    out = []
    for position, part in enumerate(shape):
        if part == "{location}":  # no piece of real markup can equal this: tags start with "<"
            values = [int(_LOCATION.fullmatch(example[position][1]).group(1)) for example in examples]
            part = f'<location value="{round(statistics.median(values))}"/>'
        out.append(part)
    return "".join(out), f"frozen form, {share}"


def line_target(template: str, transcript: str) -> str:
    return template.replace("{text}", html.escape(normalise_text(transcript), quote=False))


def _document_text(document) -> tuple[list[str], list[str]]:
    """`(texts, list markers)` held by a DoclingDocument, in every content layer and inside pictures."""
    texts, markers = [], []
    for item, _ in document.iterate_items(traverse_pictures=True, included_content_layers=set(ContentLayer)):
        if getattr(item, "text", None):
            texts.append(item.text)
        if getattr(item, "marker", None):
            markers.append(item.marker)
        meta = getattr(item, "meta", None)
        for name in ("summary", "description"):
            if getattr(meta, name, None):
                texts.append(getattr(meta, name).text)
        chart = getattr(meta, "tabular_chart", None)
        table = chart.chart_data if chart else getattr(item, "data", None)  # no item has both
        cells = getattr(table, "table_cells", None) or []
        # A rich cell (it has a `ref`) only repeats the text of its own child items.
        texts.extend(cell.text for cell in cells if cell.text and not hasattr(cell, "ref"))
    return texts, markers


def doclang_roundtrip(doclang: str, tags: set[str]) -> str:
    """`"ok"` when docling-core reads the output and every non-space character of its text survives.
    List markers are left out of the comparison, because docling-core keeps them as an attribute."""
    try:
        document = DocLangDocDeserializer().deserialize_str(doclang, repair_unescaped_text=True)
        texts, markers = _document_text(document)
    except Exception as exc:  # the error is the finding
        return f"{type(exc).__name__}: {str(exc)[:400]}"
    before_text = doclang_to_text(_MARKER.sub(" ", doclang), tags)
    before, after = Counter("".join(before_text.split())), Counter("".join("".join(texts).split()))
    if before == after:
        return "ok"
    words_before, words_after = Counter(before_text.split()), Counter(" ".join(texts).split())
    missing = " ".join(list((words_before - words_after).elements())[:20])
    extra = " ".join(list((words_after - words_before).elements())[:20])
    return (
        f"text differs: {(before - after).total()} characters missing, {(after - before).total()} extra; "
        f"words missing [{missing[:200]}], extra [{extra[:200]}]; list markers kept {len(markers)}"
    )


# --- Belfort lines --------------------------------------------------------------------------------


def with_retries(action, attempts: int = 4):
    for attempt in range(attempts):
        try:
            return action()
        except Exception as exc:  # network errors come in many types; the last one is raised
            if attempt == attempts - 1:
                raise
            print(f"    attempt {attempt + 1} failed ({type(exc).__name__}: {exc}); retrying", flush=True)
            time.sleep(5 * (attempt + 1))


class _HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of one HTTPS object, so pyarrow can read a few row groups of a large file."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = max(0, {0: 0, 1: self.pos, 2: self.size}[whence] + offset)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise ValueError(f"server ignored the Range request (HTTP {response.status})")
            data = response.read()
        if len(data) != end - start + 1:
            raise ValueError(f"short read: {len(data)} of {end - start + 1} bytes")
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        start, end = self.pos, min(self.size, self.pos + n) - 1
        data = with_retries(lambda: self._fetch(start, end))
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _declared_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def open_line(record: dict) -> Image.Image:
    return Image.open(io.BytesIO(record["jpeg"])).convert("RGB")


def tile_count(processor, record: dict) -> int:
    """Tiles the processor makes of a line, thumbnail included. Only the image header is read."""
    width, height = Image.open(io.BytesIO(record["jpeg"])).size
    return processor.image_processor.get_number_of_image_patches(height, width)


def dataset_digest(records: list[dict]) -> str:
    """The sibling's order-independent SHA-256 over (id, decoded-pixel digest, normalised text)."""
    parts = []
    for record in records:
        image = open_line(record)
        pixels = f"{image.width}x{image.height}:".encode() + image.tobytes()
        parts.append(f"{record['id']}:{hashlib.sha256(pixels).hexdigest()}:{normalise_text(record['text'])}")
    return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()


def fetch_belfort() -> dict[str, list[dict]]:
    """The sibling's train and validation lines as `{id, jpeg, text}`. The test split is needed to check the
    digest and is dropped here, so nothing later can score it."""
    declared = with_retries(lambda: _declared_size(CORPUS_URL))
    if declared != CORPUS_BYTES:
        raise ValueError(f"{CORPUS_FILE}: declared size {declared} != pinned {CORPUS_BYTES}")
    reader = pq.ParquetFile(_HttpRangeFile(CORPUS_URL, CORPUS_BYTES))
    if reader.metadata.num_rows != CORPUS_ROWS:
        raise ValueError(f"{CORPUS_FILE}: {reader.metadata.num_rows} rows != pinned {CORPUS_ROWS}")
    records = []
    for group, pin in ROW_GROUP_PINS.items():
        rows = reader.read_row_group(group, columns=["image", "text"]).to_pylist()
        digest, total = hashlib.sha256(), 0
        for row in rows:
            data, text = row["image"]["bytes"], str(row["text"]).encode("utf-8")
            digest.update(data)
            digest.update(text)
            total += len(data) + len(text)
        if (digest.hexdigest(), total) != pin:
            raise ValueError(f"row group {group}: content does not match its pin")
        for index, row in enumerate(rows):
            text = normalise_text(row["text"])
            if text:
                line_id = f"belfort-test-{group * 100 + index}"
                records.append({"id": line_id, "jpeg": row["image"]["bytes"], "text": text})
    random.Random(SAMPLE_SEED).shuffle(records)
    if len(records) < sum(SAMPLE_SPLIT.values()):
        raise ValueError(f"only {len(records)} non-empty lines")
    splits, cursor = {}, 0
    for name, count in SAMPLE_SPLIT.items():
        splits[name] = records[cursor : cursor + count]
        cursor += count
    found = dataset_digest([record for part in splits.values() for record in part])
    if found != SAMPLE_DIGEST:
        raise ValueError(f"SAMPLE_DIGEST mismatch: {found}")
    del splits["test"]
    return splits


# --- drawn pages ----------------------------------------------------------------------------------

_WORDS = """
annual budget council district drainage estimate facility forecast harvest inspection inventory irrigation
maintenance market measure municipal network office operation permit planning program project province
quality region report reservoir revenue review road rural sample schedule season service station storage
summary supply survey system target team training transport upgrade village volume water weather yield
across after before during from into over the this under with most each every several increased reduced
completed remained
""".split()  # noqa: SIM905


def draw_page(seed: int) -> tuple[Image.Image, str]:
    """A simple letter page at 150 dpi (headings, paragraphs, one table) and its text in reading order."""
    rng = random.Random(seed)
    image = Image.new("RGB", (1275, 1650), "white")
    draw = ImageDraw.Draw(image)
    body, bold, title = (ImageFont.load_default(size) for size in (22, 30, 44))
    left, right, y, words = 110, 1165, 100, []

    def phrase(count: int) -> str:
        return " ".join(rng.choice(_WORDS) for _ in range(count)).capitalize()

    def write(text: str, font, gap: int) -> None:
        nonlocal y
        line = ""
        for word in text.split():
            longer = f"{line} {word}".strip()
            if draw.textlength(longer, font=font) > right - left:
                draw.text((left, y), line, fill="black", font=font)
                y += round(font.size * 1.35)
                line = word
            else:
                line = longer
        draw.text((left, y), line, fill="black", font=font)
        y += round(font.size * 1.35) + gap
        words.append(text)

    def paragraph() -> None:
        write(" ".join(f"{phrase(rng.randint(8, 14))}." for _ in range(rng.randint(3, 5))), body, 22)

    write(phrase(5), title, 24)
    for _ in range(2):
        paragraph()
    write(phrase(3), bold, 12)
    paragraph()
    columns, rows = 4, rng.randint(5, 8)
    width, height = (right - left) // columns, 42
    for row in range(rows):
        for col in range(columns):
            cell = phrase(1) if row == 0 or col == 0 else f"{rng.randint(10, 9999) / 10:.1f}"
            box = (left + col * width, y, left + (col + 1) * width, y + height)
            draw.rectangle(box, outline="black", width=2)
            draw.text((box[0] + 12, y + 8), cell, fill="black", font=body)
            words.append(cell)
        y += height
    y += 30
    write(phrase(3), bold, 12)
    for _ in range(2):
        paragraph()
    if y > image.height:
        raise ValueError(f"drawn page {seed} overflows: {y} px")
    return image, normalise_text(" ".join(words))


# --- measuring and recording ----------------------------------------------------------------------


def synchronise() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    """Wall time of a block, with the GPU queue drained before both clock reads."""

    def __enter__(self) -> Timer:
        synchronise()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        synchronise()
        self.seconds = time.perf_counter() - self.start


def peak_ram_gb() -> float:
    """Peak resident memory of this process, memory-mapped weight pages included."""
    status = Path("/proc/self/status")
    if status.exists():
        return int(re.search(r"VmHWM:\s+(\d+) kB", status.read_text()).group(1)) * 1024 / GB
    memory = psutil.Process().memory_info()
    return getattr(memory, "peak_wset", memory.rss) / GB


@dataclass
class Recorder:
    """Holds the JSON files and rewrites them after every stage."""

    out_dir: Path
    result: dict = field(default_factory=lambda: {"stage": "start", "error": None})
    outputs: dict = field(default_factory=lambda: {"pages": {}, "lines": {}})
    adapted: dict = field(default_factory=lambda: {"pages": {}, "lines": {}})

    def save(self) -> None:
        self.result["peak_ram_gb"] = round(peak_ram_gb(), 3)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        files = {"result": self.result, "outputs": self.outputs, "outputs_adapted": self.adapted}
        for name, content in files.items():
            temporary = self.out_dir / f"{name}.json.tmp"
            text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
            temporary.write_text(text, encoding="utf-8", newline="\n")
            os.replace(temporary, self.out_dir / f"{name}.json")

    def read_gpu_peak(self, stage: str) -> None:
        """Fold the allocator peak since the last reset into this stage and the run, then reset it."""
        if not torch.cuda.is_available():
            self.result.setdefault("peak_gpu_gb", None)
            return
        for key, value in (
            ("peak_gpu_gb", torch.cuda.max_memory_allocated()),
            ("peak_gpu_reserved_gb", torch.cuda.max_memory_reserved()),
        ):
            by_stage = self.result.setdefault(f"{key}_by_stage", {})
            by_stage[stage] = max(by_stage.get(stage, 0), round(value / GB, 3))
            self.result[key] = max(by_stage.values())
        torch.cuda.reset_peak_memory_stats()

    @contextlib.contextmanager
    def stage(self, name: str):
        self.result["stage"] = name
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
        self.save()
        with Timer() as timer:
            yield
        self.read_gpu_peak(name)
        self.result.setdefault("stage_seconds", {})[name] = round(timer.seconds, 2)
        self.save()
        print(f"    {timer.seconds:.1f} s", flush=True)

    def fail(self, exc: BaseException) -> None:
        trace = "".join(traceback.format_exception(exc))[-6000:]
        self.result["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000], "traceback": trace}
        with contextlib.suppress(Exception):
            self.read_gpu_peak(self.result["stage"])
        self.save()


class BatchLimits:
    """Current batch sizes. Running out of GPU memory halves one and the same work is tried again."""

    def __init__(self, recorder: Recorder, lines: int, pages: int, purpose: str = "training") -> None:
        self.recorder, self.purpose, self.size = recorder, purpose, {"lines": lines, "pages": pages}

    def run(self, kind: str, work) -> tuple:
        """`(work(batch_size), its seconds)`, halving the size after each out-of-memory error. Only the
        attempt that worked is timed. A failed attempt is left out of the peak memory, unless no smaller size
        is left."""
        result = self.recorder.result
        while True:
            self.recorder.read_gpu_peak(result["stage"])  # keeps the peak of everything before this attempt
            size = self.size[kind]
            try:
                with Timer() as timer:
                    value = work(size)
                return value, timer.seconds
            except torch.OutOfMemoryError as exc:
                event = {"stage": result["stage"], "purpose": self.purpose, "kind": kind, "batch": size}
                result.setdefault("oom_events", []).append(event | {"message": str(exc)[:200]})
                if size == 1:
                    raise
            # Outside the handler, so the failed attempt's tensors are no longer referenced.
            self.size[kind] //= 2
            print(f"    out of memory: {self.purpose} {kind} batch is now {self.size[kind]}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()  # the failed size is not a size we would use


def free_cached_memory() -> None:
    """Give the reserved memory of a failed attempt back, so later stages do not inherit it. Call it outside
    the `except` block: until that ends, the error keeps the attempt's tensors alive. The peaks stay."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- model calls ----------------------------------------------------------------------------------


@dataclass
class Encoded:
    """One prompt with its image features. `input_ids` already has the image tokens of the chosen route."""

    input_ids: torch.Tensor
    fine: bool
    tiles: int
    features: dict[str, torch.Tensor] | None = None  # "pooled", "deep_0", "deep_1", ...
    path: Path | None = None

    def load(self, device) -> dict[str, torch.Tensor]:
        if self.features is not None:
            return self.features
        loaded = load_file(self.path, device=str(device))
        drop_page_cache(self.path)
        return loaded


def drop_page_cache(path: Path, written: bool = False) -> None:
    """Forget a file's cached pages (Linux only), so every epoch reads it from disk. The probe's few files
    would stay in RAM and cost nothing to read; the full run's store is too large for that. Pages that were
    just written must reach the disk first."""
    if hasattr(os, "posix_fadvise"):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            # Not every file system supports both calls.
            if written:
                with contextlib.suppress(OSError):
                    os.fsync(descriptor)
            with contextlib.suppress(OSError):
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)


def prompt_text(processor, prompt: str) -> str:
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    return processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)


@torch.no_grad()
def encode(model, processor, image: Image.Image, prompt: str, route: bool | str = "auto") -> Encoded:
    """One vision pass: the router picks the route, then the prompt gets that route's image tokens."""
    device = model.device
    inputs = processor(images=image, text=prompt_text(processor, prompt), return_tensors="pt")
    pixels, mask = inputs["pixel_values"].to(device), inputs["pixel_attention_mask"].to(device)
    output = model.model.get_image_features(pixels, mask, fine_route=route, return_dict=True)
    fine = bool(output.fine_route_mask[0])
    ids = inputs["input_ids"][0]
    if fine:  # the fine route has four times as many image tokens per tile
        ids = ids.repeat_interleave(torch.where(ids == model.config.image_token_id, 4, 1))
    features = {"pooled": output.pooler_output[0].clone()}
    features |= {f"deep_{i}": layer[0].clone() for i, layer in enumerate(output.deepstack_features)}
    return Encoded(input_ids=ids, fine=fine, tiles=int(mask.sum()), features=features)


def store_features(encoded: Encoded, path: Path) -> int:
    """Move the features to one safetensors file; returns its size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.cpu().contiguous() for name, tensor in encoded.features.items()}, path)
    drop_page_cache(path, written=True)
    encoded.features, encoded.path = None, path
    return path.stat().st_size


def feature_batch(items: list[Encoded], device) -> dict:
    """`mm_encoder_outputs` for a batch. Each sample keeps its own route."""
    loaded = [item.load(device) for item in items]
    layers = sorted(name for name in loaded[0] if name.startswith("deep_"))
    return {
        "image": GraniteDoclingImageFeaturesOutput(
            pooler_output=tuple(one["pooled"] for one in loaded),
            deepstack_features=[tuple(one[layer] for one in loaded) for layer in layers],
            fine_route_mask=torch.tensor([item.fine for item in items], device=device),
        )
    }


def left_pad(sequences: list[torch.Tensor], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, sequence in enumerate(sequences):
        ids[row, longest - len(sequence) :] = sequence
        mask[row, longest - len(sequence) :] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def generate(model, processor, items: list[Encoded], max_new_tokens: int) -> list[dict]:
    """Greedy decoding of one batch: `{doclang, ids, truncated}` per item, end token removed."""
    model.eval()
    eos = processor.tokenizer.eos_token_id
    ids, mask = left_pad([item.input_ids for item in items], model.config.pad_token_id, model.device)
    generated = model.generate(
        input_ids=ids,
        attention_mask=mask,
        mm_encoder_outputs=feature_batch(items, model.device),
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    out = []
    for row in generated[:, ids.shape[1] :].tolist():
        finished = eos in row
        tokens = row[: row.index(eos)] if finished else row
        text = processor.decode(tokens, skip_special_tokens=False)
        out.append({"doclang": text, "ids": tokens, "truncated": not finished})
    return out


def transcribe(model, processor, images: list, prompt: str, budget: int, limits: BatchLimits, kind: str):
    """Encode and decode every image, batched by route. Returns results in input order, and the timings."""
    with Timer() as encoding:
        items = [encode(model, processor, image, prompt) for image in images]
    results: list[dict | None] = [None] * len(items)
    generate_seconds = 0.0
    for fine in (False, True):
        waiting = [index for index, item in enumerate(items) if item.fine == fine]
        while waiting:

            def work(size: int, queue=waiting):
                chosen = queue[:size]
                return chosen, generate(model, processor, [items[i] for i in chosen], budget)

            (done, batch), seconds = limits.run(kind, work)
            generate_seconds += seconds
            for index, result in zip(done, batch, strict=True):
                results[index] = result | {"fine": fine, "tiles": items[index].tiles}
                items[index].features = None
            waiting = waiting[len(done) :]
    timing = {
        "images": len(images),
        "encode_seconds": round(encoding.seconds, 3),
        "generate_seconds": round(generate_seconds, 3),
        "seconds_per_image": (encoding.seconds + generate_seconds) / len(images),
        "new_tokens": sum(len(result["ids"]) for result in results),
        "truncated": sum(result["truncated"] for result in results),
    }
    return results, timing


# --- training -------------------------------------------------------------------------------------


def add_lora(model, sizes: Sizes, expected: int | None = LORA_PARAMETERS):
    """Inject LoRA into the text decoder in place. Returns the PEFT wrapper; keep using `model` for calls."""
    torch.manual_seed(sizes.seed)
    config = LoraConfig(r=sizes.rank, lora_alpha=sizes.alpha, lora_dropout=0.0, target_modules=LORA_TARGETS)
    wrapper = get_peft_model(model, config)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    stray = [n for n in trainable if not n.startswith("model.text_model.layers.") or ".lora_" not in n]
    if stray:
        raise ValueError(f"unexpected trainable parameters: {stray[:5]}")
    count = sum(p.numel() for p in trainable.values())
    if expected is not None and count != expected:
        raise ValueError(f"{count} trainable parameters, expected {expected}")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not all(layer.gradient_checkpointing for layer in model.model.text_model.layers):
        raise ValueError("gradient checkpointing is not active on every decoder layer")
    return wrapper


def page_target(output: dict, image_token: int, end_token: int) -> tuple[torch.Tensor, bool]:
    """`(target ids, whether they were cut)`: the frozen output, at most `MAX_PAGE_TARGET` tokens with the end
    token. An output that never finished gets no end token."""
    ids = [token for token in output["ids"] if token != image_token]
    end = [] if output["truncated"] and ids else [end_token]
    room = MAX_PAGE_TARGET - len(end)
    return torch.tensor(ids[:room] + end), len(ids) > room


def training_batch(model, pairs: list[tuple[Encoded, torch.Tensor]]) -> dict:
    """Model inputs for `(encoded prompt, target ids)` pairs. Only the last K positions get logits and labels;
    K is the longest target plus one, because the last prompt token predicts the first target token."""
    device = model.device
    sequences = [torch.cat([item.input_ids, target]) for item, target in pairs]
    ids, mask = left_pad(sequences, model.config.pad_token_id, device)
    keep = max(len(target) for _, target in pairs) + 1
    labels = torch.full((len(pairs), keep), IGNORE)
    for row, (_, target) in enumerate(pairs):
        labels[row, keep - len(target) :] = target
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
        "mm_encoder_outputs": feature_batch([item for item, _ in pairs], device),
        "labels": labels.to(device),
        "logits_to_keep": keep,
        "use_cache": False,
    }


def accumulate_gradients(model, pairs: list[tuple[Encoded, torch.Tensor]], size: int) -> float:
    """Gradients of the token-mean loss over `pairs`, computed `size` samples at a time. Returns that loss."""
    model.train()
    model.zero_grad(set_to_none=True)
    tokens, total = sum(len(target) for _, target in pairs), 0.0
    for start in range(0, len(pairs), size):
        part = pairs[start : start + size]
        weight = sum(len(target) for _, target in part) / tokens
        loss = model(**training_batch(model, part)).loss * weight
        loss.backward()
        total += loss.item()
    return total


def plan_batches(pairs_by_kind: dict[str, list], sizes: dict[str, int], rng: random.Random) -> list[tuple]:
    """One epoch: every pair once, lines and pages in separate batches, grouped by route, in seeded order."""
    batches = []
    for kind, pairs in pairs_by_kind.items():
        for fine in (False, True):
            group = [pair for pair in pairs if pair[0].fine == fine]
            rng.shuffle(group)
            batches += [(kind, group[i : i + sizes[kind]]) for i in range(0, len(group), sizes[kind])]
    rng.shuffle(batches)
    return batches


def training_pass(
    model, optimiser, pairs_by_kind: dict, sizes: Sizes, limits: BatchLimits, rng
) -> list[dict]:
    """One pass over the pairs. Returns a record per optimiser step; `seconds` leaves out failed attempts."""
    parameters = [p for group in optimiser.param_groups for p in group["params"]]
    # After an out-of-memory error the gradients are accumulated in smaller parts; the steps stay the same.
    batch_sizes, steps = {"lines": sizes.batch_lines, "pages": sizes.batch_pages}, []
    for kind, pairs in plan_batches(pairs_by_kind, batch_sizes, rng):
        loss, seconds = limits.run(kind, lambda size, pairs=pairs: accumulate_gradients(model, pairs, size))
        with Timer() as timer:
            torch.nn.utils.clip_grad_norm_(parameters, sizes.grad_clip, error_if_nonfinite=True)
            optimiser.step()
        step = {"kind": kind, "samples": len(pairs), "loss": loss, "seconds": seconds + timer.seconds}
        steps.append(step | {"batch": limits.size[kind]})
    model.zero_grad(set_to_none=True)
    return steps


def unit_time(steps: list[dict], kind: str) -> tuple[float, int | None]:
    """`(seconds per sample, batch size)`. The size is None when it changed between the steps."""
    chosen = [step for step in steps if step["kind"] == kind]
    sizes = {step["batch"] for step in chosen}
    seconds = sum(step["seconds"] for step in chosen) / sum(step["samples"] for step in chosen)
    return seconds, sizes.pop() if len(sizes) == 1 else None


def mean_loss(steps: list[dict], *kinds: str) -> float:
    """Mean over samples, so a batch of one line does not count as much as a batch of eight."""
    chosen = [step for step in steps if step["kind"] in kinds]
    return sum(step["loss"] * step["samples"] for step in chosen) / sum(step["samples"] for step in chosen)


def train(
    model, optimiser, pairs_by_kind: dict, sizes: Sizes, limits: BatchLimits, recorder: Recorder
) -> list:
    """The LoRA epochs. Returns the records of all optimiser steps."""
    rng = random.Random(sizes.seed)
    epochs = recorder.result["training"] = []
    for number in range(1, sizes.epochs + 1):
        steps = training_pass(model, optimiser, pairs_by_kind, sizes, limits, rng)
        losses = {
            "loss": mean_loss(steps, "lines", "pages"),
            "loss_lines": mean_loss(steps, "lines"),
            "loss_pages": mean_loss(steps, "pages"),
        }
        epochs.append({"epoch": number} | losses | {"steps": steps})
        print(f"    epoch {number}: " + " ".join(f"{k} {v:.4f}" for k, v in losses.items()), flush=True)
        recorder.save()
    return [step for epoch in epochs for step in epoch["steps"]]


# --- projection -----------------------------------------------------------------------------------


def project_minutes(unit: dict) -> dict:
    """The plan's formula with measured unit times in seconds. Of the validation and test passes, the first
    uses the frozen time and the others the adapted time: LoRA changes both speed and output length."""

    def scoring(lines: int, pages: int, adapted_passes: int) -> float:
        frozen = lines * unit["score_line_frozen"] + pages * unit["score_page_frozen"]
        adapted = lines * unit["score_line_adapted"] + pages * unit["score_page_adapted"]
        return frozen + adapted_passes * adapted

    seconds = {
        "setup": unit["setup"],
        "demo_page": unit["demo_page"],
        "cache": FULL_LINES * unit["cache_line"] + FULL_PAGES * unit["cache_page"],
        "train": FULL_EPOCHS * (FULL_LINES * unit["train_line"] + FULL_PAGES * unit["train_page"]),
        "score_validation": scoring(VAL_LINES, VAL_PAGE_UNITS, FULL_EPOCHS),
        "score_test": scoring(TEST_LINES, TEST_PAGE_UNITS, 1),
        "export_and_reload": unit["export"] + unit["reload"],
        "reload_check": 6 * unit["score_line_adapted"] + unit["score_page_adapted"],
    }
    return {
        "projected_minutes": round(sum(seconds.values()) / 60, 1),
        "projected_minutes_breakdown": {name: round(value / 60, 2) for name, value in seconds.items()},
    }


# --- the probe ------------------------------------------------------------------------------------


def route_name(fine: bool) -> str:
    return "fine" if fine else "coarse"


def line_rows(records: list[dict], results: list[dict], tags: set[str]) -> list[dict]:
    rows = []
    for record, result in zip(records, results, strict=True):
        reference, hypothesis = normalise_text(record["text"]), doclang_to_text(result["doclang"], tags)
        rows.append(
            {
                "id": record["id"],
                "route": route_name(result["fine"]),
                "tiles": result["tiles"],
                "ref_chars": len(reference),
                "hyp_chars": len(hypothesis),
                "char_edits": edit_distance(reference, hypothesis),
                "truncated": result["truncated"],
            }
        )
    return rows


def page_rows(names: list[str], texts: list[str], results: list[dict], tags, frozen=None) -> list[dict]:
    rows = []
    for index, (name, text, result) in enumerate(zip(names, texts, results, strict=True)):
        found = doclang_to_text(result["doclang"], tags)
        row = {
            "name": name,
            "route": route_name(result["fine"]),
            "tiles": result["tiles"],
            "new_tokens": len(result["ids"]),
            "truncated": result["truncated"],
            "wer_against_drawn_text": round(word_error_rate(text, found), 4),
        }
        if frozen is not None:
            before = doclang_to_text(frozen[index]["doclang"], tags)
            row["wer_against_frozen_output"] = round(word_error_rate(before, found), 4)
        rows.append(row)
    return rows


def matches_official_path(model, processor, image: Image.Image, prompt: str, max_new_tokens: int) -> bool:
    """Whether cached features give the same tokens as the model card's recipe: ask the router, call the
    processor for that route, generate from pixels."""
    cached = encode(model, processor, image, prompt)
    ours = generate(model, processor, [cached], max_new_tokens)[0]["ids"]
    text = prompt_text(processor, prompt)
    with torch.no_grad():
        coarse = processor(images=image, text=text, return_tensors="pt").to(model.device)
        fine = bool(model.model.predict_fine_route(coarse["pixel_values"], coarse["pixel_attention_mask"])[0])
        inputs = processor(images=image, text=text, return_tensors="pt", fine_route=fine).to(model.device)
        options = {"fine_route": fine, "max_new_tokens": max_new_tokens, "do_sample": False}
        tokens = model.generate(**inputs, **options)[0, inputs["input_ids"].shape[1] :].tolist()
    eos = processor.tokenizer.eos_token_id
    theirs = tokens[: tokens.index(eos)] if eos in tokens else tokens
    same_prompt = torch.equal(inputs["input_ids"][0].cpu(), cached.input_ids)
    return fine == cached.fine and same_prompt and ours == theirs


def run_probe(
    model,
    processor,
    lines: dict[str, list[dict]],
    sample_page: Image.Image,
    sizes: Sizes,
    recorder: Recorder,
    setup: dict[str, float],
    cache_dir: Path,
    expected_lora: int | None = LORA_PARAMETERS,
) -> None:
    """Every measured stage, in order. `setup` holds the seconds spent before the model is ready."""
    result, tags, tokenizer = recorder.result, known_tags(processor), processor.tokenizer
    # Training needs more memory than inference, so a smaller training batch must not slow inference down.
    inference = BatchLimits(recorder, sizes.batch_lines, sizes.batch_pages, "inference")
    training = BatchLimits(recorder, sizes.batch_lines, sizes.batch_pages, "training")
    result["settings"] = asdict(sizes)
    unit = result["unit_seconds"] = {"setup": sum(setup.values())}
    val_lines, train_lines = lines["validation"][: sizes.val_lines], lines["train"][: sizes.train_lines]
    val_images = [open_line(record) for record in val_lines]
    references = [record["text"] for record in val_lines]
    drawn = [draw_page(1000 + index) for index in range(sizes.val_pages + sizes.train_pages)]
    val_pages, train_pages = drawn[: sizes.val_pages], drawn[sizes.val_pages :]
    page_names = [f"drawn_{index}" for index in range(sizes.val_pages)]
    page_texts = [text for _, text in val_pages]
    sample_name = Path(SAMPLE_PAGE).stem

    def score_lines():
        budget = sizes.line_max_new_tokens
        return transcribe(model, processor, val_images, LINE_PROMPT, budget, inference, "lines")

    def score_pages(images: list[Image.Image]):
        budget = sizes.page_max_new_tokens
        return transcribe(model, processor, images, PAGE_PROMPT, budget, inference, "pages")

    with recorder.stage("demo_page"):
        (demo,), timing = score_pages([sample_page])
        unit["demo_page"] = timing["seconds_per_image"]
        result["demo_page"] = timing | {"route": route_name(demo["fine"]), "tiles": demo["tiles"]}
        recorder.outputs["pages"][sample_name] = demo["doclang"]

    with recorder.stage("frozen_pages"):
        frozen_pages, timing = score_pages([image for image, _ in val_pages])
        unit["score_page_frozen"] = timing["seconds_per_image"]
        result["pages_frozen"] = timing | {"rows": page_rows(page_names, page_texts, frozen_pages, tags)}
        for name, page in zip(page_names, frozen_pages, strict=True):
            recorder.outputs["pages"][name] = page["doclang"]

    with recorder.stage("frozen_lines"):
        frozen_lines, timing = score_lines()
        unit["score_line_frozen"] = timing["seconds_per_image"]
        raw = [line["doclang"] for line in frozen_lines]
        for record, output in zip(val_lines, raw, strict=True):
            recorder.outputs["lines"][record["id"]] = output
        result["lines_frozen"] = timing | {"rows": line_rows(val_lines, frozen_lines, tags)}
        result["frozen_cer_validation"] = corpus_cer(references, [doclang_to_text(o, tags) for o in raw])
        result["line_forms"] = dict(Counter(line_form(output, tags) for output in raw).most_common())
        routes = Counter(route_name(line["fine"]) for line in frozen_lines)
        result["line_routes"] = {name: routes[name] for name in ("coarse", "fine")}
        cuts = [line["truncated"] for line in frozen_lines]
        result["line_doclang"], result["line_doclang_reason"] = choose_line_doclang(raw, cuts, tags)

    with recorder.stage("official_path_check"):
        same = result["cached_generation_matches_official_path"] = {}
        for image, line in zip(val_images, frozen_lines, strict=True):
            name = route_name(line["fine"])
            if name not in same:  # one line for each route that occurs
                budget = sizes.line_max_new_tokens
                same[name] = matches_official_path(model, processor, image, LINE_PROMPT, budget)

    with recorder.stage("doclang_roundtrip"):
        cut = {sample_name: demo["truncated"]}
        cut |= {name: page["truncated"] for name, page in zip(page_names, frozen_pages, strict=True)}
        cut |= {r["id"]: line["truncated"] for r, line in zip(val_lines, frozen_lines, strict=True)}
        result["doclang_roundtrip"] = {
            name: ("(output was truncated) " if cut[name] else "") + doclang_roundtrip(output, tags)
            for name, output in (recorder.outputs["pages"] | recorder.outputs["lines"]).items()
        }

    # Page targets are the frozen model's own outputs: this measures cost, not page quality.
    with recorder.stage("page_targets"):
        page_outputs, result["page_targets"] = score_pages([image for image, _ in train_pages])

    def encode_to_disk(name: str, images: list[Image.Image], prompt: str) -> list[Encoded]:
        """The vision pass and the write to disk, timed together per image."""
        stored, total = [], 0
        with Timer() as timer:
            for index, image in enumerate(images):
                item = encode(model, processor, image, prompt)
                total += store_features(item, cache_dir / f"{name}-{index}.safetensors")
                stored.append(item)
        unit[f"cache_{name}"] = timer.seconds / len(images)
        result[f"cache_{name}s"] = {
            "images": len(images),
            "mean_bytes": total / len(images),
            "mean_tiles": statistics.fmean(item.tiles for item in stored),
            "fine": sum(item.fine for item in stored),
        }
        return stored

    with recorder.stage("feature_cache"):
        result["disk_free_gb"] = round(shutil.disk_usage(recorder.out_dir).free / GB, 1)
        line_items = encode_to_disk("line", [open_line(record) for record in train_lines], LINE_PROMPT)
        page_items = encode_to_disk("page", [image for image, _ in train_pages], PAGE_PROMPT)
        line_bytes, page_bytes = (result[f"cache_{kind}"]["mean_bytes"] for kind in ("lines", "pages"))
        store = FULL_LINES * line_bytes + FULL_PAGES * page_bytes
        result["feature_store_gb_projected"] = round(store / GB, 2)
        # How well the probe's lines stand for all 600: every per-line unit scales with tiles.
        tiles = [tile_count(processor, record) for record in lines["train"]]
        result["all_train_lines_mean_tiles"] = statistics.fmean(tiles)

    def line_ids(record: dict) -> torch.Tensor:
        text = line_target(result["line_doclang"], record["text"])
        return torch.tensor([*tokenizer(text, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id])

    page_targets = [page_target(o, model.config.image_token_id, tokenizer.eos_token_id) for o in page_outputs]
    result["page_targets_cut"] = sum(cut for _, cut in page_targets)
    pairs = {
        "lines": [(item, line_ids(r)) for item, r in zip(line_items, train_lines, strict=True)],
        "pages": [(item, ids) for item, (ids, _) in zip(page_items, page_targets, strict=True)],
    }
    result["target_tokens_max"] = {kind: max(len(t) for _, t in group) for kind, group in pairs.items()}

    with recorder.stage("training"):
        wrapper = add_lora(model, sizes, expected_lora)
        result["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(parameters, lr=sizes.learning_rate)
        steps = train(model, optimiser, pairs, sizes, training, recorder)
        timed_batch = result["unit_time_batch"] = {}
        for kind, name in TRAIN_UNITS.items():
            unit[name], timed_batch[name] = unit_time(steps, kind)
        for name, epoch in (("first", result["training"][0]), ("last", result["training"][-1])):
            result[f"loss_{name}_epoch"] = epoch["loss"]
            result[f"loss_lines_{name}_epoch"] = epoch["loss_lines"]
        # The passes below only measure. The optimiser keeps its memory, and its steps change nothing.
        for group in optimiser.param_groups:
            group["lr"] = 0.0

    with recorder.stage("adapted_lines"):
        adapted_lines, timing = score_lines()
        unit["score_line_adapted"] = timing["seconds_per_image"]
        for record, line in zip(val_lines, adapted_lines, strict=True):
            recorder.adapted["lines"][record["id"]] = line["doclang"]
        result["lines_adapted"] = timing | {"rows": line_rows(val_lines, adapted_lines, tags)}
        texts = [doclang_to_text(line["doclang"], tags) for line in adapted_lines]
        result["cer_after"] = corpus_cer(references, texts)

    with recorder.stage("adapted_pages"):
        adapted_pages, timing = score_pages([image for image, _ in val_pages])
        unit["score_page_adapted"] = timing["seconds_per_image"]
        for name, page in zip(page_names, adapted_pages, strict=True):
            recorder.adapted["pages"][name] = page["doclang"]
        rows = page_rows(page_names, page_texts, adapted_pages, tags, frozen=frozen_pages)
        result["pages_adapted"] = timing | {"rows": rows}

    def stress(name: str, kind: str, images: list, prompt: str, fine: bool, targets: list, about: dict):
        """Gradients of one chosen batch, for the peak memory. Not fitting is a finding, not a crash."""
        report = result[name] = {"fits": False, "fine": None, "fine_route_forced": fine} | about
        report["target_tokens"] = [len(target) for target in targets]

        def encode_batch(route: bool | str) -> list[Encoded]:
            items = []
            for index, image in enumerate(images):
                items.append(encode(model, processor, image, prompt, route=route))
                store_features(items[-1], cache_dir / f"{name}-{index}.safetensors")
            report["fine"] = sum(item.fine for item in items)
            return items

        with recorder.stage(name):
            try:
                items = encode_batch(True if fine else "auto")
                if not fine and report["fine"]:  # training never mixes routes in one batch
                    report["fine_route_forced"] = True
                    items = encode_batch(True)
                batch = list(zip(items, targets, strict=True))
                training.run(kind, lambda size: accumulate_gradients(model, batch, size))
                report["fits"] = True
            except torch.OutOfMemoryError as exc:
                report["message"] = str(exc)[:200]
            model.zero_grad(set_to_none=True)
            if not report["fits"]:
                free_cached_memory()
            report["batch"] = training.size[kind]

    # 64 lines may miss the batch that sets the full run's peak memory, so take the heaviest of all 600. If
    # the router sent any line to the fine route, assume a whole batch of such lines can occur there.
    fine = any(item.fine for item in line_items) or any(line["fine"] for line in frozen_lines)
    first = line_items[0]
    per_tile = int((first.input_ids == model.config.image_token_id).sum()) // first.tiles
    per_tile //= 4 if first.fine else 1
    targets = [line_ids(record) for record in lines["train"]]

    def weigh(fine: bool) -> list[int]:
        per_image_tile = per_tile * (4 if fine else 1)
        return [per_image_tile * count + len(target) for count, target in zip(tiles, targets, strict=True)]

    weights = weigh(fine)
    heaviest = sorted(range(len(tiles)), key=lambda i: weights[i], reverse=True)[: sizes.batch_lines]
    stress(
        "heaviest_line_batch",
        "lines",
        [open_line(lines["train"][i]) for i in heaviest],
        LINE_PROMPT,
        fine,
        [targets[i] for i in heaviest],
        {"tiles": [tiles[i] for i in heaviest]},
    )
    weights = weigh(result["heaviest_line_batch"]["fine_route_forced"])
    result["heaviest_line_batch"]["weights"] = [weights[i] for i in heaviest]

    # The logits grow with the target length, and the drawn pages are short.
    page_results = [demo, *frozen_pages, *page_outputs]
    stress(
        "longest_page_batch",
        "pages",
        [image for image, _ in train_pages[: sizes.batch_pages]],
        PAGE_PROMPT,
        any(page["fine"] for page in page_results),
        [
            target.repeat(MAX_PAGE_TARGET // len(target) + 1)[:MAX_PAGE_TARGET]
            for _, target in pairs["pages"][: sizes.batch_pages]
        ],
        {},
    )

    def stale() -> list[str]:
        """Kinds whose time belongs to another batch size, without those that failed to run again."""
        wrong = [kind for kind, name in TRAIN_UNITS.items() if timed_batch[name] != training.size[kind]]
        return [kind for kind in wrong if "error" not in retimed.get(TRAIN_UNITS[kind], {})]

    retimed: dict[str, dict] = {}
    if stale():
        result["retimed"] = retimed
        with recorder.stage("retime_training"):
            while kinds := stale():  # a pass can itself run out of memory and shrink the batch again
                name = TRAIN_UNITS[kinds[0]]
                retimed.setdefault(name, {"seconds_before": unit[name], "batch_before": timed_batch[name]})
                only = {kinds[0]: pairs[kinds[0]]}
                try:
                    steps = training_pass(model, optimiser, only, sizes, training, random.Random(sizes.seed))
                    unit[name], timed_batch[name] = unit_time(steps, kinds[0])
                except torch.OutOfMemoryError as exc:  # keep the earlier time, marked with its own batch size
                    retimed[name]["error"] = str(exc)[:200]
                if "error" in retimed[name]:
                    model.zero_grad(set_to_none=True)
                    free_cached_memory()

    with recorder.stage("projection"):
        adapter = cache_dir / "adapter_model.safetensors"
        with Timer() as timer:
            state = {k: v.cpu().contiguous() for k, v in get_peft_model_state_dict(wrapper).items()}
            save_file(state, adapter)
        unit["export"] = timer.seconds
        result["adapter_mb"] = round(adapter.stat().st_size / 1e6, 2)
        # Not run here: a fresh process imports, verifies and loads again. Each was timed at the start.
        unit["reload"] = sum(setup.get(key, 0.0) for key in ("import", "verify", "load"))
        result.update(project_minutes(unit))
        for kind in ("lines", "pages"):
            result[f"batch_{kind}"] = training.size[kind]
            result[f"inference_batch_{kind}"] = inference.size[kind]
    result["stage"] = "done"
    recorder.save()


# --- entry point ----------------------------------------------------------------------------------


def versions() -> dict:
    names = ["torch", "torchvision", "transformers", "peft", "docling-core", "doclang", "safetensors"]
    names += ["numpy", "pillow", "huggingface-hub", "pyarrow"]
    found = {name: importlib.metadata.version(name) for name in names}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return found | {"python": platform.python_version(), "cuda": torch.version.cuda, "gpu": gpu}


def verify_files(folder: Path) -> None:
    for name, expected in MODEL_FILES.items():
        with open(folder / name, "rb") as handle:
            found = hashlib.file_digest(handle, "sha256").hexdigest()
        if found != expected:
            raise ValueError(f"{name}: SHA-256 {found} does not match its pin")


def download_model() -> Path:
    """The pinned files only, without a token."""
    names = list(MODEL_FILES)
    return Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=names, token=False))


def load_model(folder: Path, device: str):
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(folder, dtype=torch.float32, local_files_only=True)
    return model.to(device).eval().requires_grad_(False), processor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the JSON files")
    parser.add_argument("--cache", type=Path, default=Path("probe_cache"), help="folder for features")
    parser.add_argument("--install-seconds", type=float, required=True, help="measured package install time")
    args = parser.parse_args()
    recorder = Recorder(args.out)
    result = recorder.result
    try:
        result["model"] = {"id": MODEL_ID, "revision": MODEL_REVISION, "dtype": "float32"}
        result["versions"] = versions()
        print(json.dumps(result["versions"], indent=2), flush=True)
        recorder.save()
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU is visible to torch; the probe measures a GPU")
        result["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / GB, 2)
        result["ram_total_gb"] = round(psutil.virtual_memory().total / GB, 2)
        setup = result["setup_seconds"] = {"install": args.install_seconds, "import": IMPORT_SECONDS}

        def timed(key: str, action):
            with Timer() as timer:
                value = action()
            setup[key] = timer.seconds
            return value

        with recorder.stage("download"):
            folder = timed("download", lambda: with_retries(download_model))
            timed("verify", lambda: verify_files(folder))
        with recorder.stage("belfort"):
            lines = timed("data", fetch_belfort)
        with recorder.stage("load"):
            model, processor = timed("load", lambda: load_model(folder, "cuda"))
        sample_page = Image.open(folder / SAMPLE_PAGE).convert("RGB")
        run_probe(model, processor, lines, sample_page, Sizes(), recorder, setup, args.cache)
    except BaseException as exc:  # recorded, then reported through the exit code
        recorder.fail(exc)
        traceback.print_exc()
        return 1
    print("probe finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
