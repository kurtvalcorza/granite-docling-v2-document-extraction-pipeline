"""Labelled lines of handwriting: the digest-pinned Belfort sample, the record contract and its checks,
image-disjoint splits, and the loader for a user's own lines.

A record is `{id, image, text}`: a PIL image of one line of text and its transcript, which is the text the
model should write for that image. Whitespace runs in `text` are collapsed. Case, punctuation and any other
character, including `<`, `&` and DocLang tags, are kept as the text they are.

Every image is first shown as a viewer shows it, with `prepare_image` (EXIF rotation, transparency on
white). Then the side and area limits below apply. A dataset that fails any check is refused with a
`ValueError` that names the record or the `transcripts.csv` line.

The default sample is drawn from the Belfort-line dataset (Teklia: minutes of the Belfort municipal council,
19th and 20th century French handwriting, transcribed by a crowdsourcing campaign; Tarride et al. 2023,
MIT), as converted to parquet by the Hugging Face Hub at an immutable revision. The first
`CORPUS_ROW_GROUPS` row groups of the test shard are read with HTTPS range requests, about 5.5 MB each. The
shard's declared size is checked first, and a row group is refused unless the SHA-256 of its decoded content
matches its pin. Every line image is 128 px tall and the widths run from about 145 to 9,000 px. The lines
are far from the printed pages the model was built for.
"""

from __future__ import annotations

import csv
import hashlib
import io
import lzma
import os
import random
import re
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from granite_docling_v2_document_extraction_pipeline.metrics import normalise_text
from granite_docling_v2_document_extraction_pipeline.pipeline import REPO_ROOT, prepare_image

CORPUS_NAME = "Belfort-line (test split), first eight parquet row groups"
CORPUS_REPO = "Teklia/Belfort-line"
CORPUS_REVISION = "c4a74bbd39f2df314752e7e6026649a39d365cbb"  # refs/convert/parquet commit on the Hub
CORPUS_FILE = "default/test/0000.parquet"
CORPUS_BYTES = 210_579_166
CORPUS_ROWS = 3_819
CORPUS_ROW_GROUPS = 8  # of 39; 100 lines each
CORPUS_LICENSE = (
    "MIT (Teklia; Belfort municipal council minutes, Zenodo record 8041668; "
    "Tarride et al. 2023, https://doi.org/10.1145/3604951.3605517)"
)
CORPUS_LANGUAGE = "fr"
CORPUS_URL = f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/{CORPUS_REVISION}/{CORPUS_FILE}"
# SHA-256 over the image bytes and UTF-8 transcript of each row group, in row order, and that byte total.
ROW_GROUP_PINS: dict[int, tuple[str, int]] = {
    0: ("1dc3141e4809ea628b17c3ca7b81d64e6ca92bce18dd5765ecd618bfc7867954", 5_481_145),
    1: ("c9d3b52013933c803f4886edbce68da0ae483347a4a6ff3e0f5ced1db4a7e653", 5_465_901),
    2: ("6e0578a90a07a9e25e65b765881d3fa33d6a797624425e01026980d7287f0bf6", 5_379_166),
    3: ("00cdfb7aabe924f31b9f1bb1ba4849040051e5619567b68bf99fdcbcab15131a", 5_821_303),
    4: ("fc063442fb20e7a60c2533ab44dcc69a22ad59f5ce24921fe6af5f53ceab7e1a", 5_163_559),
    5: ("2d7e29331bd4e93e0c8a1caa9a83b8f1ede9b17af6dae9377b83f56c56f05689", 4_713_140),
    6: ("49423d91780cb184c4b0069630e85acccb314a113256ced9692a5138c4782ef1", 5_069_794),
    7: ("3a010831456f185399579b4ecf9d46222f95368c3cdbbc2ff103a258b9c16e2f", 5_309_891),
}
DEFAULT_CACHE_DIR = REPO_ROOT / "weights" / "belfort"  # git-ignored; not relative to the current folder
USER_AGENT = "python-urllib"

SAMPLE_SEED = 42
SAMPLE_SPLIT = {"train": 600, "validation": 60, "test": 140}  # of the 800 lines the eight row groups hold
# dataset_digest over the three default splits together; a test pins it
SAMPLE_DIGEST = "b7e1dd684691a0eedb63a609311f4964e7732e5c1a8d254fe4e1293a8cd0964d"
MIN_RECORDS = 8
MAX_RECORDS = 5_000
MIN_TEXT_CHARS = 1
MAX_TEXT_CHARS = 512
MIN_IMAGE_SIDE = 16
MAX_IMAGE_SIDE = 16_384
MAX_IMAGE_PIXELS = 4096 * 4096
# Own data is read with bounded reads, never trusting a size a zip declares: one image, transcripts.csv, and
# everything read together. A member over its cap is refused before the next member is read.
MAX_IMAGE_BYTES = 20 * 1024**2
MAX_CSV_BYTES = 16 * 1024**2
MAX_TOTAL_BYTES = 1024**3
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _with_retries[T](action: Callable[[], T], attempts: int = 4) -> T:
    """Run `action`, trying again after a pause when it fails; the last error is raised."""
    for attempt in range(attempts):
        try:
            return action()
        except Exception:  # network errors come in many types
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


class _HttpRangeFile(io.RawIOBase):
    """A seekable read-only view of one HTTPS object served with `Range` requests, which is what `pyarrow`
    needs to read a parquet footer and a few row groups without downloading the file."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=300) as response:
            if response.status != 206:
                raise ValueError(f"{self.url}: server ignored the Range request (HTTP {response.status})")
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
        data = _with_retries(lambda: self._fetch(start, end))
        self.pos += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _declared_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
    if length is None:
        raise ValueError(f"{url}: no Content-Length in the HEAD response")
    return int(length)


def _group_digest(rows: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
    digest, total = hashlib.sha256(), 0
    for row in rows:
        data = row["image"]["bytes"]
        text = str(row["text"]).encode("utf-8")
        digest.update(data)
        digest.update(text)
        total += len(data) + len(text)
    return digest.hexdigest(), total


def fetch_corpus(
    *, cache_dir: str | Path | None = None, groups: Sequence[int] | None = None, opener: Any = None
) -> dict[int, list[dict[str, Any]]]:
    """Return the pinned row groups as lists of `{image, text}` (JPEG bytes, transcript).

    They come from the cache (one parquet file per row group) or from the Hub (the footer and the row groups
    needed, over range requests). A row group is refused unless the SHA-256 and byte total of its decoded
    content match `ROW_GROUP_PINS`. A fresh fetch also checks the shard's declared size and row count.
    """
    import pyarrow.parquet as pq

    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    wanted = list(groups) if groups is not None else sorted(ROW_GROUP_PINS)
    out: dict[int, list[dict[str, Any]]] = {}
    reader = None
    for group in wanted:
        if group not in ROW_GROUP_PINS:
            raise ValueError(f"row group {group} has no pin; pinned groups are {sorted(ROW_GROUP_PINS)}")
        local = cache / f"test-rg{group}.parquet"
        rows: list[dict[str, Any]] | None = None
        if local.is_file():
            try:
                rows = pq.read_table(local).to_pylist()
                if _group_digest(rows) != ROW_GROUP_PINS[group]:
                    rows = None
            except Exception:  # a cut-off or foreign file is as stale as one with the wrong digest
                rows = None
        if rows is None:
            if reader is None:
                if opener is not None:
                    reader = pq.ParquetFile(opener(CORPUS_URL))
                else:
                    declared = _with_retries(lambda: _declared_size(CORPUS_URL))
                    if declared != CORPUS_BYTES:
                        raise ValueError(f"{CORPUS_FILE}: declared size {declared} != pinned {CORPUS_BYTES}")
                    reader = pq.ParquetFile(_HttpRangeFile(CORPUS_URL, CORPUS_BYTES))
                if reader.metadata.num_rows != CORPUS_ROWS:
                    raise ValueError(f"{CORPUS_FILE}: {reader.metadata.num_rows} rows, pinned {CORPUS_ROWS}")
            table = reader.read_row_group(group, columns=["image", "text"])
            rows = table.to_pylist()
            found = _group_digest(rows)
            if found != ROW_GROUP_PINS[group]:
                raise ValueError(
                    f"{CORPUS_FILE} row group {group}: sha256 {found[0]} / {found[1]} bytes "
                    f"!= pinned {ROW_GROUP_PINS[group]}"
                )
            partial = local.with_name(local.name + ".part")
            try:
                pq.write_table(table, partial)
                os.replace(partial, local)  # an interrupted write leaves nothing under the final name
            finally:
                partial.unlink(missing_ok=True)
        out[group] = [{"image": r["image"]["bytes"], "text": str(r["text"])} for r in rows]
    return out


def read_corpus(groups: Mapping[int, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Decode the verified row groups into records, one per line. Lines with an empty transcript are
    skipped."""
    out = []
    for group in sorted(groups):
        for index, row in enumerate(groups[group]):
            text = normalise_text(row["text"])
            if not text:
                continue
            rid = f"belfort-test-{group * 100 + index}"
            image = _shown(_decode(row["image"], rid), rid)
            out.append({"id": rid, "image": image, "text": text, "source_row_group": group})
    return out


def build_sample_dataset(
    records: Sequence[Mapping[str, Any]], *, seed: int = SAMPLE_SEED, sizes: Mapping[str, int] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """A seeded draw: shuffle the records and cut `sizes` (train, validation, test) in that order."""
    sizes = dict(sizes or SAMPLE_SPLIT)
    pool = [dict(r) for r in records]
    random.Random(seed).shuffle(pool)
    needed = sum(sizes.values())
    if len(pool) < needed:
        raise ValueError(f"only {len(pool)} records available, need {needed}")
    out, cursor = {}, 0
    for name, count in sizes.items():
        out[name] = pool[cursor : cursor + count]
        cursor += count
    return out


def fetch_sample_dataset(
    *, cache_dir: str | Path | None = None, seed: int = SAMPLE_SEED
) -> dict[str, list[dict[str, Any]]]:
    """The pinned Belfort lines as train, validation and test records (600, 60 and 140 with the default
    seed)."""
    return build_sample_dataset(read_corpus(fetch_corpus(cache_dir=cache_dir)), seed=seed)


# --- Record contract -----------------------------------------------------------------------------


def validate_image(image: Image.Image) -> Image.Image:
    """The image itself when its sides and area are within the limits; otherwise a `ValueError`."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL.Image.Image, got {type(image).__name__}")
    width, height = image.size
    if min(width, height) < MIN_IMAGE_SIDE:
        raise ValueError(f"image side {min(width, height)} px < MIN_IMAGE_SIDE {MIN_IMAGE_SIDE}")
    if max(width, height) > MAX_IMAGE_SIDE:
        raise ValueError(f"image side {max(width, height)} px > MAX_IMAGE_SIDE {MAX_IMAGE_SIDE}")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"image area {width * height} px > MAX_IMAGE_PIXELS {MAX_IMAGE_PIXELS}")
    return image


def _shown(image: Image.Image, where: str) -> Image.Image:
    """The image as a viewer shows it, within the limits. Any failure is a `ValueError` that names `where`."""
    try:
        return validate_image(prepare_image(image))
    except Exception as error:
        raise ValueError(f"{where}: {error}") from error


def _decode(data: bytes, where: str) -> Image.Image:
    """Open the image and check its size from the header; only then decode the pixels."""
    try:
        image = Image.open(io.BytesIO(data))
        validate_image(image)
        image.load()
    except Exception as error:
        raise ValueError(f"{where}: not a decodable image ({error})") from error
    return image


def _open(image: Any, where: str) -> Image.Image:
    if isinstance(image, str | Path):
        path = Path(image)
        if not path.is_file():
            raise ValueError(f"{where}: image file not found: {path}")
        try:
            image = Image.open(path)
            validate_image(image)
            image.load()
        except Exception as error:
            raise ValueError(f"{where}: not a decodable image: {path} ({error})") from error
    if not isinstance(image, Image.Image):
        raise ValueError(f"{where}: must be a PIL.Image.Image or a file path")
    return image


def _check_record(record: Any, index: int) -> dict[str, Any]:
    where = f"records[{index}]"
    if not isinstance(record, Mapping):
        raise ValueError(f"{where} must be a mapping with id/image/text")
    for key in ("id", "image", "text"):
        if key not in record:
            raise ValueError(f"{where} is missing {key!r}")
    rid = record["id"]
    if not isinstance(rid, str) or not _ID_RE.match(rid):
        raise ValueError(f"{where}: id must match {_ID_RE.pattern}")
    image = _shown(_open(record["image"], f"{where}.image"), f"{where}.image")
    if not isinstance(record["text"], str):
        raise ValueError(f"{where}: text must be a str")
    text = normalise_text(record["text"])
    if not MIN_TEXT_CHARS <= len(text) <= MAX_TEXT_CHARS:
        raise ValueError(
            f"{where}: text has {len(text)} characters after whitespace normalisation; "
            f"{MIN_TEXT_CHARS}..{MAX_TEXT_CHARS} are required"
        )
    item = {"id": rid, "image": image, "text": text}
    if "source_row_group" in record:
        item["source_row_group"] = record["source_row_group"]
    return item


def validate_dataset(
    records: Sequence[Mapping[str, Any]], *, min_records: int = MIN_RECORDS, max_records: int = MAX_RECORDS
) -> dict[str, Any]:
    """Check a dataset of lines and report on it. Raises `ValueError` before any model library is imported."""
    if isinstance(records, Mapping) or not isinstance(records, Sequence) or isinstance(records, str | bytes):
        raise ValueError("records must be a list of {id, image, text} mappings")
    if not min_records <= len(records) <= max_records:
        raise ValueError(f"{len(records)} records; {min_records}..{max_records} are required")
    checked, ids = [], set()
    for index, record in enumerate(records):
        item = _check_record(record, index)
        if item["id"] in ids:
            raise ValueError(f"duplicate id {item['id']!r}")
        ids.add(item["id"])
        checked.append(item)
    chars = [len(r["text"]) for r in checked]
    words = [len(r["text"].split()) for r in checked]
    widths = [r["image"].width for r in checked]
    heights = [r["image"].height for r in checked]
    return {
        "records": checked,
        "n_records": len(checked),
        "text_chars": {"min": min(chars), "max": max(chars), "total": sum(chars)},
        "text_words": {"total": sum(words)},
        "image_width": {"min": min(widths), "max": max(widths)},
        "image_height": {"min": min(heights), "max": max(heights)},
        "digest": dataset_digest(checked),
    }


def image_digest(image: Image.Image) -> str:
    """SHA-256 of the pixels as `prepare_image` shows them, prefixed with the size. A split is made disjoint
    on this, and an image has the same digest before and after it is prepared."""
    rgb = prepare_image(image)
    return _sha256_bytes(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes())


def dataset_digest(records: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 over (id, image digest, normalised text), independent of the order of the records."""
    parts = sorted(f"{r['id']}:{image_digest(r['image'])}:{normalise_text(r['text'])}" for r in records)
    return _sha256_bytes("\n".join(parts).encode("utf-8"))


def check_split_disjoint(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Raise when an image (by decoded-pixel digest) appears in two splits; otherwise return the split
    sizes."""
    seen: dict[str, str] = {}
    for name, records in splits.items():
        for record in records:
            key = image_digest(record["image"])
            if key in seen and seen[key] != name:
                raise ValueError(f"image {record['id']!r} appears in both {seen[key]} and {name}")
            seen[key] = name
    return {name: len(records) for name, records in splits.items()}


def _split_sizes(n: int, val_fraction: float, test_fraction: float) -> tuple[int, int, int]:
    """(train, validation, test) that `split_dataset` cuts from `n` distinct images."""
    n_test = max(1, round(n * test_fraction))
    n_val = round(n * val_fraction)
    return n - n_test - n_val, n_val, n_test


def min_byod_records(*, val_fraction: float = 0.15, test_fraction: float = 0.2) -> dict[str, int]:
    """The smallest total from which `split_dataset` accepts every size up to `MAX_RECORDS`.

    A size is accepted when it leaves `MIN_RECORDS` training images and, when `val_fraction` is above 0, at
    least one validation image, after at least one test image is held out. Rounding can refuse a size above
    the first one accepted, so the first is not enough. With the default fractions the answer is 12, split 8
    / 2 / 2.
    """
    smallest = None
    for n in range(MAX_RECORDS, 0, -1):
        train, val, test = _split_sizes(n, val_fraction, test_fraction)
        if not (train >= MIN_RECORDS and (val >= 1 or val_fraction == 0)):
            break
        smallest = {"total": n, "train": train, "validation": val, "test": test}
    if smallest is None:
        raise ValueError("no dataset size satisfies these fractions")
    return smallest


def split_dataset(
    records: Sequence[Mapping[str, Any]],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Shuffle a user's dataset with a seed and cut it into train, validation and test after removing
    duplicate images. The training split must hold `MIN_RECORDS` images and the validation split, when
    `val_fraction` is above 0, at least one. The refusal names the split and the smallest total
    (`min_byod_records`)."""
    if not (0.0 <= val_fraction < 1.0 and 0.0 < test_fraction < 1.0 and val_fraction + test_fraction < 1.0):
        raise ValueError("fractions must satisfy 0 <= val < 1, 0 < test < 1, val + test < 1")
    checked = validate_dataset(records)["records"]
    seen: set[str] = set()
    unique = []
    for record in checked:
        key = image_digest(record["image"])
        if key not in seen:
            seen.add(key)
            unique.append(record)
    random.Random(seed).shuffle(unique)
    n = len(unique)
    n_train, n_val, n_test = _split_sizes(n, val_fraction, test_fraction)
    need = min_byod_records(val_fraction=val_fraction, test_fraction=test_fraction)
    duplicates = len(checked) - n
    if n_train < MIN_RECORDS or (val_fraction > 0 and n_val < 1):
        short = "training split" if n_train < MIN_RECORDS else "validation split"
        left = n_train if n_train < MIN_RECORDS else n_val
        raise ValueError(
            f"{n} distinct images ({duplicates} duplicate image(s) removed) leave the {short} with {left} "
            f"image(s); the training split needs {MIN_RECORDS} and the validation split 1, so supply "
            f"at least {need['total']} distinct images "
            f"(split {need['train']} / {need['validation']} / {need['test']})"
        )
    return {
        "test": unique[:n_test],
        "validation": unique[n_test : n_test + n_val],
        "train": unique[n_test + n_val :],
    }


# --- Own data ------------------------------------------------------------------------------------

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif")
_TABLE = "transcripts.csv"


def _skipped_member(relative: str) -> bool:
    """Operating-system litter that is never data: macOS resource forks and hidden files."""
    parts = PurePosixPath(relative).parts
    return any(part == "__MACOSX" or part.startswith(".") for part in parts)


def _is_wanted(relative: str) -> bool:
    """Whether a member is read: the table or an image that is not litter."""
    name = PurePosixPath(relative).name
    return not _skipped_member(relative) and (
        name == _TABLE or PurePosixPath(name).suffix.lower() in _IMAGE_SUFFIXES
    )


def _slashes(name: str) -> str:
    return name.replace("\\", "/")


def _member_cap(relative: str) -> tuple[int, str]:
    """The byte cap of one wanted member and its name in a refusal."""
    if PurePosixPath(relative).name == _TABLE:
        return MAX_CSV_BYTES, f"{_TABLE} may hold at most {MAX_CSV_BYTES:,} bytes"
    return MAX_IMAGE_BYTES, f"an image file may hold at most {MAX_IMAGE_BYTES:,} bytes"


def _bounded(source: Path, relative: str, data: bytes, cap: int, limit: str, total: int) -> int:
    """Refuse a member read past its cap, or a total past MAX_TOTAL_BYTES; the new total otherwise."""
    if len(data) > cap:
        raise ValueError(f"{source}: {relative!r} is larger than the limit: {limit}")
    total += len(data)
    if total > MAX_TOTAL_BYTES:
        raise ValueError(
            f"{source}: reading {relative!r} takes the data past the limit of {MAX_TOTAL_BYTES:,} bytes "
            "read in all; use fewer or smaller images"
        )
    return total


def _refuse_too_many(source: Path, wanted: Sequence[str]) -> None:
    """Refuse more images than MAX_RECORDS before any byte is read."""
    images = sum(1 for rel in wanted if PurePosixPath(rel).name != _TABLE)
    if images > MAX_RECORDS:
        raise ValueError(
            f"{source}: {images} image files, more than the {MAX_RECORDS} lines allowed; use fewer images"
        )


def _read_members(source: Path) -> tuple[dict[str, bytes], list[str]]:
    """The bytes of the wanted members (relative path -> bytes), and the paths of the others, not read.

    Nothing is read when the images number more than MAX_RECORDS. Each member is read with a bounded read
    (MAX_IMAGE_BYTES, MAX_CSV_BYTES; a zip's declared sizes are not trusted), and MAX_TOTAL_BYTES bounds the
    sum; a member over a cap is refused, naming it, before the next one is read."""
    found: dict[str, bytes] = {}
    skipped: list[str] = []
    total = 0
    if source.is_dir():
        wanted_files: list[tuple[str, Path]] = []
        for file in sorted(source.rglob("*")):
            if file.is_file():
                rel = file.relative_to(source).as_posix()
                if _is_wanted(rel):
                    wanted_files.append((rel, file))
                else:
                    skipped.append(rel)
        _refuse_too_many(source, [rel for rel, _ in wanted_files])
        for rel, file in wanted_files:
            cap, limit = _member_cap(rel)
            with file.open("rb") as handle:
                data = handle.read(cap + 1)
            total = _bounded(source, rel, data, cap, limit, total)
            found[rel] = data
    elif zipfile.is_zipfile(source):
        try:
            with zipfile.ZipFile(source) as archive:
                wanted: list[tuple[str, zipfile.ZipInfo]] = []
                seen: set[str] = set()
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    rel = _slashes(info.filename)
                    if not _is_wanted(rel):
                        skipped.append(rel)
                        continue
                    if rel in seen:
                        raise ValueError(f"{source}: the zip holds two entries with the path {rel!r}")
                    seen.add(rel)
                    wanted.append((rel, info))
                _refuse_too_many(source, [rel for rel, _ in wanted])
                for rel, info in wanted:
                    cap, limit = _member_cap(rel)
                    try:
                        with archive.open(info) as handle:  # in memory; no extractall
                            data = handle.read(cap + 1)
                    except (
                        zipfile.BadZipFile,
                        zlib.error,
                        lzma.LZMAError,
                        OSError,
                        RuntimeError,
                        NotImplementedError,
                        EOFError,
                    ) as error:
                        raise ValueError(f"{source}: cannot read {rel!r} from the zip ({error})") from error
                    total = _bounded(source, rel, data, cap, limit, total)
                    found[rel] = data
        except (zipfile.BadZipFile, OSError) as error:
            raise ValueError(f"{source}: cannot read the zip ({error})") from error
    else:
        raise ValueError(f"{source} is neither a directory nor a zip file")
    return found, sorted(skipped)


def _read_table(data: bytes) -> list[tuple[int, dict[str, Any]]]:
    """The rows of transcripts.csv with the line each ends on. Refuses what would be read wrongly."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{_TABLE} is not UTF-8 text ({error}); save it as UTF-8") from error
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    rows: list[tuple[int, dict[str, Any]]] = []
    start = 1
    try:
        fields = reader.fieldnames or []
        # Any other column could hold the rest of an unquoted text.
        if sorted(fields) not in (["file", "text"], ["file", "id", "text"]):
            raise ValueError(
                f"{_TABLE} must have the columns file and text, and may have id, each once; found {fields}"
            )
        while True:
            start = reader.line_num + 1  # where the next row begins, or a blank line
            row = next(reader, None)
            if row is None:
                break
            # line_num counts the lines read so far, so for a text with line breaks it is the row's last line.
            if None in row:
                raise ValueError(
                    f"{_TABLE} line {reader.line_num}: {len(fields) + len(row[None])} fields, more than the "
                    f"{len(fields)} in the header; a text with commas needs quotes around it"
                )
            rows.append((reader.line_num, row))
    except csv.Error as error:
        end = reader.reader.line_num
        where = f"line {end}" if end <= start else f"lines {start} to {end}"
        raise ValueError(
            f"{_TABLE} {where}: {error}; a text with commas or quotes needs quotes around it"
        ) from error
    if not rows:
        raise ValueError(f"{_TABLE} has no data rows: add one row per line image (file, text)")
    # In a row without its id, an unquoted comma would put the rest of the text in the id column.
    with_id = [line for line, row in rows if (row.get("id") or "").strip()]
    without = [line for line, row in rows if not (row.get("id") or "").strip()]
    if with_id and without:
        raise ValueError(
            f"{_TABLE} line {without[0]} has no id but line {with_id[0]} has one; give every row "
            "an id or none, and put quotes around a text with commas"
        )
    return rows


def load_byod_dataset(path: str | Path, *, report: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Records from a folder or zip with line images and a `transcripts.csv` with the columns `file` and
    `text`, and optionally `id` for every row; no other column is accepted. Every image file needs a
    transcript row and every row an image.

    Rows name images by file name, so two images with the same name in different folders are refused, never
    overwritten. `__MACOSX` entries, hidden files and files that are not images (a README, say) are skipped
    without being read and listed in `report["skipped"]`. Backslashes in paths count as slashes. A text with
    commas must be quoted. An image or an id used by two rows, an id that does not match the allowed
    pattern, a file that is not UTF-8 and a damaged zip are refused, naming the file or the line.
    """
    found, skipped = _read_members(Path(path))
    members: dict[str, bytes] = {}
    where_found: dict[str, str] = {}
    table_paths = [rel for rel in found if PurePosixPath(rel).name == _TABLE]
    if len(table_paths) > 1:
        raise ValueError(f"BYOD data holds more than one {_TABLE}: {', '.join(sorted(table_paths))}")
    for rel, data in found.items():
        name = PurePosixPath(rel).name
        if name == _TABLE:
            continue
        if name in members:
            raise ValueError(
                f"two images share the file name {name!r} ({where_found[name]} and {rel}); {_TABLE} "
                "names images by file name, so rename one of them"
            )
        members[name] = data
        where_found[name] = rel
    if not table_paths:
        raise ValueError(f"BYOD data must include {_TABLE} with the columns file and text")
    rows = _read_table(found[table_paths[0]])
    out = []
    used_files: dict[str, int] = {}
    used_ids: dict[str, int] = {}
    for line, row in rows:
        name = PurePosixPath(_slashes(str(row.get("file", "") or "").strip())).name
        where = f"{_TABLE} line {line} (file {name!r})"
        if name not in members:
            raise ValueError(
                f"{where}: names a missing image; every row must name an image file in the dataset"
            )
        if name in used_files:
            raise ValueError(f"{where}: this image is already used on line {used_files[name]}")
        used_files[name] = line
        image = _shown(_decode(members[name], where), where)
        text = normalise_text(str(row.get("text", "") or ""))
        if not MIN_TEXT_CHARS <= len(text) <= MAX_TEXT_CHARS:
            raise ValueError(
                f"{where}: the transcript has {len(text)} characters after whitespace normalisation; "
                f"{MIN_TEXT_CHARS}..{MAX_TEXT_CHARS} are required"
            )
        rid = str(row.get("id", "") or "").strip()
        rid = rid or re.sub(r"[^A-Za-z0-9_.:-]", "_", PurePosixPath(name).stem)[:64]
        if not _ID_RE.match(rid):
            raise ValueError(f"{where}: id {rid!r} must match {_ID_RE.pattern}")
        if rid in used_ids:
            raise ValueError(f"{where}: id {rid!r} is already used on line {used_ids[rid]}")
        used_ids[rid] = line
        out.append({"id": rid, "image": image, "text": str(row.get("text", "") or "")})
    unlisted = [where_found[n] for n in members if n not in used_files]
    if unlisted:
        raise ValueError(f"{len(unlisted)} image file(s) have no {_TABLE} row, e.g. {unlisted[0]}")
    if report is not None:
        report.update({"images": len(members), "rows": len(rows), "skipped": skipped})
    return out
