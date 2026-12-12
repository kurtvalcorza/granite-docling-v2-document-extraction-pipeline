"""Handwritten-line data: the record contract and its refusals, the pinned corpus, splits, the BYOD loader."""

import csv
import io
import subprocess
import urllib.error
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw

from granite_docling_v2_document_extraction_pipeline import VARIANTS, default_weights_dir, verify_snapshot
from granite_docling_v2_document_extraction_pipeline import samples as sm
from granite_docling_v2_document_extraction_pipeline.pipeline import REPO_ROOT
from granite_docling_v2_document_extraction_pipeline.samples import (
    SAMPLE_DIGEST,
    SAMPLE_SPLIT,
    build_sample_dataset,
    check_split_disjoint,
    dataset_digest,
    fetch_corpus,
    fetch_sample_dataset,
    image_digest,
    load_byod_dataset,
    min_byod_records,
    read_corpus,
    split_dataset,
    validate_dataset,
)
from test_snapshot import write_snapshot

LINES = [
    "les intérêts des 30000 francs",
    "Le Conseil municipal,",
    "séance du 12 mai",
    "adopté à l'unanimité",
    "rapport de la commission",
    "des finances",
    "Monsieur le Maire",
    "expose que",
    "la ville de Belfort",
    "considérant",
    "vu la délibération",
    "Art. 1er",
]


def line_image(i, size=(640, 64)):
    image = Image.new("RGB", size, (245, 240, 230))
    ImageDraw.Draw(image).text((8, 20), LINES[i % len(LINES)], fill=(20, 20, 60))
    image.putpixel((i % size[0], 0), (i % 256, 0, 0))
    return image


def record(i, text=None):
    return {
        "id": f"r{i:03d}",
        "image": line_image(i),
        "text": LINES[i % len(LINES)] if text is None else text,
    }


def records(n=12):
    return [record(i) for i in range(n)]


def encoded(image, fmt="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def rotated_jpeg(size=(200, 40)):
    """A JPEG whose EXIF orientation 6 makes a viewer show it turned a quarter, so 40 wide and 200 high."""
    exif = Image.Exif()
    exif[0x0112] = 6
    return encoded(Image.new("RGB", size, (200, 30, 30)), "JPEG", exif=exif)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def folder_of(tmp_path, names, csv_text, name="byod"):
    """A folder with one small line image per name and the given transcripts.csv text."""
    folder = tmp_path / name
    folder.mkdir()
    for i, file in enumerate(names):
        (folder / file).parent.mkdir(exist_ok=True)
        line_image(i).save(folder / file)
    (folder / "transcripts.csv").write_text(csv_text, encoding="utf-8", newline="")
    return folder


def pinned_shard(tmp_path, monkeypatch):
    """A fake shard of one row group, with the pins and the row count patched to match it."""
    shard = tmp_path / "shard.parquet"
    fake_parquet(fake_rows(), shard)
    monkeypatch.setattr(sm, "CORPUS_ROWS", 100)
    monkeypatch.setattr(sm, "ROW_GROUP_PINS", {0: sm._group_digest(pq.read_table(shard).to_pylist())})
    return shard


def mark_encrypted(path, name):
    """Set the encryption flag in the local and central headers of the entry `name`."""
    data = bytearray(path.read_bytes())
    for signature, flag_at, name_at in ((b"PK", 6, 30), (b"PK", 8, 46)):
        start = 0
        while (at := data.find(signature, start)) != -1:
            if bytes(data[at + name_at : at + name_at + len(name)]) == name:
                data[at + flag_at] |= 0x01
            start = at + 4
    path.write_bytes(bytes(data))


def break_member(path, marker):
    """Flip one byte of the stored member that holds `marker`, so that its CRC no longer matches."""
    data = bytearray(path.read_bytes())
    at = data.index(marker)
    data[at] ^= 0x01
    path.write_bytes(bytes(data))


# --- record contract -----------------------------------------------------------------------------


def test_validate_dataset_accepts_records_and_reports_counts_and_digest():
    manifest = validate_dataset(records())
    assert manifest["n_records"] == 12
    assert manifest["text_chars"]["total"] == sum(len(LINES[i % len(LINES)]) for i in range(12))
    assert manifest["image_width"] == {"min": 640, "max": 640}
    assert manifest["image_height"] == {"min": 64, "max": 64}
    assert manifest["digest"] == dataset_digest(records()) and len(manifest["digest"]) == 64
    assert manifest["records"][0]["text"] == LINES[0]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.pop("text"), "missing 'text'"),
        (lambda r: r.update(id="bad id!"), "id must match"),
        (lambda r: r.update(image="nope.png"), "image file not found"),
        (lambda r: r.update(image=Image.new("RGB", (20000, 32))), "MAX_IMAGE_SIDE"),
        (lambda r: r.update(image=Image.new("RGB", (200, 15))), "MIN_IMAGE_SIDE"),
        (lambda r: r.update(image=Image.new("RGB", (16384, 1025))), "MAX_IMAGE_PIXELS"),
        (lambda r: r.update(image=Image.new("F", (64, 32))), "cannot tell the grey range"),
        (lambda r: r.update(image=b"bytes are not an image"), "PIL.Image.Image or a file path"),
        (lambda r: r.update(text=""), "1..512"),
        (lambda r: r.update(text="   \n  "), "1..512"),
        (lambda r: r.update(text="x" * 513), "1..512"),
        (lambda r: r.update(text=123), "text must be a str"),
    ],
)
def test_validate_dataset_refuses_malformed_records(mutate, message):
    rows = records()
    mutate(rows[3])
    with pytest.raises(ValueError, match=rf"records\[3\].*{message}"):
        validate_dataset(rows)


def test_validate_dataset_enforces_bounds_and_unique_ids():
    with pytest.raises(ValueError, match="8..5000"):
        validate_dataset(records(7))
    with pytest.raises(ValueError, match="8..8 are required"):
        validate_dataset(records(9), max_records=8)
    with pytest.raises(ValueError, match="duplicate id"):
        validate_dataset([*records(11), record(0)])
    with pytest.raises(ValueError, match="list of"):
        validate_dataset({"id": "x"})
    assert (
        validate_dataset([{**record(0), "text": "  a   b  "}], min_records=1)["records"][0]["text"] == "a b"
    )


def test_validate_dataset_refuses_before_importing_model_libraries(forbid_model_imports):
    with pytest.raises(ValueError):
        validate_dataset(records(3))
    validate_dataset(records())


def test_an_unreadable_image_file_is_a_refusal_that_names_the_record(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    rows = records()
    rows[5]["image"] = broken
    with pytest.raises(ValueError, match=r"records\[5\]\.image.*broken\.png"):
        validate_dataset(rows)
    good = tmp_path / "good.png"
    good.write_bytes(encoded(line_image(1)))
    rows[5]["image"] = good
    assert validate_dataset(rows)["records"][5]["image"].size == (640, 64)


def test_any_error_from_prepare_image_is_a_refusal_that_names_the_record(monkeypatch):
    def boom(image):
        raise RuntimeError("boom")

    monkeypatch.setattr(sm, "prepare_image", boom)
    with pytest.raises(ValueError, match=r"records\[0\].*boom"):
        validate_dataset(records())


def test_images_are_shown_as_a_viewer_shows_them():
    upright = Image.open(io.BytesIO(rotated_jpeg()))
    transparent = Image.new("RGBA", (64, 32), (255, 0, 0, 0))  # fully transparent red
    rows = [{**record(0), "image": upright}, {**record(1), "image": transparent}, *records(8)[2:]]
    checked = validate_dataset(rows)["records"]
    assert checked[0]["image"].size == (40, 200)
    assert checked[1]["image"].getpixel((3, 3)) == (255, 255, 255)
    assert all(r["image"].mode == "RGB" for r in checked)


def test_digests_and_split_disjointness():
    rows = records(24)
    assert dataset_digest(rows) == dataset_digest(list(reversed(rows)))
    assert dataset_digest(rows) != dataset_digest([{**rows[0], "text": "other"}, *rows[1:]])
    assert image_digest(rows[0]["image"]) != image_digest(rows[1]["image"])
    splits = split_dataset(rows, seed=1)
    assert sum(len(v) for v in splits.values()) == 24 and all(splits.values())
    assert check_split_disjoint(splits) == {k: len(v) for k, v in splits.items()}
    leaked = {**splits, "test": [*splits["test"], splits["train"][0]]}
    with pytest.raises(ValueError, match="appears in both"):
        check_split_disjoint(leaked)
    duplicated = [*rows, {**rows[0], "id": "copy"}]
    assert sum(len(v) for v in split_dataset(duplicated, seed=1).values()) == 24
    with pytest.raises(ValueError, match="fractions"):
        split_dataset(rows, val_fraction=0.9)


# --- pinned corpus -------------------------------------------------------------------------------


def test_pins_and_split_sizes():
    assert sorted(sm.ROW_GROUP_PINS) == list(range(sm.CORPUS_ROW_GROUPS)) == list(range(8))
    assert all(len(digest) == 64 and total > 4_500_000 for digest, total in sm.ROW_GROUP_PINS.values())
    assert sum(SAMPLE_SPLIT.values()) == 100 * sm.CORPUS_ROW_GROUPS == 800
    assert SAMPLE_SPLIT == {"train": 600, "validation": 60, "test": 140}
    prefix = f"https://huggingface.co/datasets/{sm.CORPUS_REPO}/resolve/{sm.CORPUS_REVISION}/"
    assert sm.CORPUS_URL.startswith(prefix) and len(sm.CORPUS_REVISION) == 40
    assert "MIT" in sm.CORPUS_LICENSE and sm.CORPUS_LANGUAGE == "fr"
    assert SAMPLE_DIGEST == "b7e1dd684691a0eedb63a609311f4964e7732e5c1a8d254fe4e1293a8cd0964d"


def fake_rows(n=100):
    rows = []
    for i in range(n):
        image = line_image(i, (320, 32))
        rows.append(
            {"image": {"bytes": encoded(image, "JPEG")}, "text": LINES[i % len(LINES)] if i % 17 else ""}
        )
    return rows


def fake_parquet(rows, path):
    images = pa.array([r["image"] for r in rows], type=pa.struct([("bytes", pa.binary())]))
    pq.write_table(pa.table({"image": images, "text": pa.array([r["text"] for r in rows])}), path)


def test_fetch_corpus_refuses_a_row_group_that_does_not_match_its_pin(tmp_path, monkeypatch):
    shard = tmp_path / "shard.parquet"
    fake_parquet(fake_rows(), shard)
    with pytest.raises(ValueError, match="rows, pinned"):
        fetch_corpus(cache_dir=tmp_path / "cache", groups=[0], opener=lambda url: str(shard))
    with pytest.raises(ValueError, match="no pin"):
        fetch_corpus(cache_dir=tmp_path / "cache", groups=[99])
    monkeypatch.setattr(sm, "CORPUS_ROWS", 100)
    with pytest.raises(ValueError, match="sha256 .* != pinned"):
        fetch_corpus(cache_dir=tmp_path / "cache", groups=[0], opener=lambda url: str(shard))
    assert not list((tmp_path / "cache").iterdir())
    stale = tmp_path / "cache2"
    stale.mkdir()
    fake_parquet(fake_rows(), stale / "test-rg0.parquet")  # a cached file that fails its digest is refetched
    with pytest.raises(ValueError, match="sha256 .* != pinned"):
        fetch_corpus(cache_dir=stale, groups=[0], opener=lambda url: str(shard))


def test_a_verified_row_group_is_cached_and_read_back_without_the_network(tmp_path, monkeypatch):
    rows = fake_rows()
    shard = tmp_path / "shard.parquet"
    fake_parquet(rows, shard)
    monkeypatch.setattr(sm, "CORPUS_ROWS", 100)
    monkeypatch.setattr(sm, "ROW_GROUP_PINS", {0: sm._group_digest(pq.read_table(shard).to_pylist())})
    monkeypatch.setattr(sm, "DEFAULT_CACHE_DIR", tmp_path / "default-cache")
    first = fetch_corpus(groups=[0], opener=lambda url: str(shard))
    assert (tmp_path / "default-cache" / "test-rg0.parquet").is_file()
    again = fetch_corpus(groups=[0])  # no opener: the cache must answer
    assert again == first and again[0][1]["text"] == LINES[1]


def test_read_corpus_builds_records_from_verified_rows():
    rows = fake_rows(50)
    records_ = read_corpus({3: [{"image": r["image"]["bytes"], "text": r["text"]} for r in rows]})
    assert len(records_) == 50 - len([r for r in rows if not r["text"]])
    assert records_[0]["id"] == "belfort-test-301" and records_[0]["source_row_group"] == 3
    assert all(r["text"] == sm.normalise_text(r["text"]) and r["image"].mode == "RGB" for r in records_)
    sizes = {"train": 30, "validation": 8, "test": 8}
    splits = build_sample_dataset(records_, sizes=sizes)
    assert {k: len(v) for k, v in splits.items()} == sizes
    assert build_sample_dataset(records_, sizes=sizes) == splits
    assert check_split_disjoint(splits)
    with pytest.raises(ValueError, match="need"):
        build_sample_dataset(records_)


def test_read_corpus_names_the_line_it_refuses():
    small = encoded(Image.new("RGB", (200, 15)), "JPEG")
    with pytest.raises(ValueError, match=r"belfort-test-201.*MIN_IMAGE_SIDE"):
        read_corpus({2: [{"image": rotated_jpeg(), "text": "ok"}, {"image": small, "text": "too short"}]})
    turned = read_corpus({0: [{"image": rotated_jpeg(), "text": "ok"}]})
    assert turned[0]["image"].size == (40, 200)


# --- the request to the Hub ----------------------------------------------------------------------


class Response:
    def __init__(self, data=b"", status=206, headers=None):
        self.data, self.status, self.headers = data, status, headers or {}

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def hub(monkeypatch):
    """Scripted answers for `urlopen`; the requests it was given are in `.requests`."""

    class Hub:
        def __init__(self):
            self.script, self.requests, self.sleeps = [], [], []

        def urlopen(self, request, timeout=None):
            self.requests.append(request)
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step

    fake = Hub()
    monkeypatch.setattr(sm.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setattr(sm.time, "sleep", fake.sleeps.append)
    return fake


def test_requests_name_neither_the_project_nor_a_person(hub):
    hub.script = [Response(b"abcd"), Response(headers={"Content-Length": "123"})]
    assert sm._HttpRangeFile("https://example.org/f", 10).read(4) == b"abcd"
    assert sm._declared_size("https://example.org/f") == 123
    assert [r.get_header("User-agent") for r in hub.requests] == ["python-urllib", "python-urllib"]
    assert hub.requests[0].get_header("Range") == "bytes=0-3"


def test_a_failed_or_short_range_read_is_retried_then_raised(hub):
    transient = urllib.error.URLError("reset")
    hub.script = [transient, Response(b"ab"), Response(b"abcd")]
    assert sm._HttpRangeFile("https://example.org/f", 10).read(4) == b"abcd"
    assert hub.sleeps == [5, 10] and not hub.script
    hub.script = [Response(b"ab")] * 4
    with pytest.raises(ValueError, match=r"short read: 2 of 4 bytes"):
        sm._HttpRangeFile("https://example.org/f", 10).read(4)
    assert len(hub.sleeps) == 2 + 3 and not hub.script


def test_a_server_that_ignores_the_range_is_refused(hub):
    hub.script = [Response(b"abcdefghij", status=200)] * 4
    with pytest.raises(ValueError, match="ignored the Range request"):
        sm._HttpRangeFile("https://example.org/f", 10).read(4)


def test_the_range_file_reads_what_pyarrow_asks_for(monkeypatch):
    data = bytes(range(50))

    def answer(request, timeout=None):
        start, end = request.get_header("Range").removeprefix("bytes=").split("-")
        return Response(data[int(start) : int(end) + 1])

    monkeypatch.setattr(sm.urllib.request, "urlopen", answer)
    reader = sm._HttpRangeFile("https://example.org/f", 50)
    reader.seek(-10, 2)
    assert reader.read() == data[40:] and reader.tell() == 50
    assert reader.read(5) == b""
    buffer = bytearray(4)
    reader.seek(8)
    assert reader.readinto(buffer) == 4 and bytes(buffer) == data[8:12]


def test_the_cache_is_in_the_repository_not_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert sm.DEFAULT_CACHE_DIR == REPO_ROOT / "weights" / "belfort" and sm.DEFAULT_CACHE_DIR.is_absolute()
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "weights/belfort/test-rg0.parquet"], cwd=REPO_ROOT, capture_output=True
    )
    assert ignored.returncode == 0


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_cache_does_not_change_the_snapshot_check(variant, tmp_path):
    key = VARIANTS[variant].key
    assert sm.DEFAULT_CACHE_DIR.parent == default_weights_dir(variant).parent
    assert default_weights_dir(variant) not in (sm.DEFAULT_CACHE_DIR, *sm.DEFAULT_CACHE_DIR.parents)
    assert sm.DEFAULT_CACHE_DIR not in default_weights_dir(variant).parents
    snapshot = tmp_path / "weights" / key
    snapshot.mkdir(parents=True)
    write_snapshot(snapshot, VARIANTS[variant])
    before = verify_snapshot(snapshot, variant=variant)
    cache = tmp_path / "weights" / "belfort"
    cache.mkdir()
    (cache / "test-rg0.parquet").write_bytes(b"cached rows")
    assert verify_snapshot(snapshot, variant=variant) == before


# --- BYOD ----------------------------------------------------------------------------------------


def png(i):
    image = Image.new("RGB", (320, 48), "white")
    ImageDraw.Draw(image).text((8, 16), f"ligne numero {i}", fill="black")
    return encoded(image)


def archive_of(path, n, extra=None):
    with zipfile.ZipFile(path, "w") as archive:
        rows = "".join(f"img{i}.png,ligne numero {i}\n" for i in range(n))
        archive.writestr("transcripts.csv", "file,text\n" + rows)
        for i in range(n):
            archive.writestr(f"img{i}.png", png(i))
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return path


def test_load_byod_dataset_reads_images_with_transcripts_from_a_zip_or_directory(tmp_path):
    folder = tmp_path / "byod"
    folder.mkdir()
    table = []
    for i in range(9):
        line_image(i).save(folder / f"line{i}.png")
        table.append([f"line{i}.png", LINES[i], f"custom-{i}"])
    write_csv(folder / "transcripts.csv", ["file", "text", "id"], table)  # LINES[1] ends in a comma: quoted
    loaded = load_byod_dataset(folder)
    assert [r["text"] for r in loaded] == LINES[:9]
    assert len(loaded) == 9 and loaded[0]["id"] == "custom-0" and loaded[1]["id"] == "custom-1"
    archive = tmp_path / "byod.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for file in folder.iterdir():
            zf.write(file, f"nested/{file.name}")
    assert [r["id"] for r in load_byod_dataset(archive)] == [r["id"] for r in loaded]
    assert validate_dataset(loaded)["n_records"] == 9
    (folder / "orphan.png").write_bytes((folder / "line0.png").read_bytes())
    with pytest.raises(ValueError, match="no transcripts.csv row"):
        load_byod_dataset(folder)
    (folder / "orphan.png").unlink()
    (folder / "transcripts.csv").write_text("file,text\nmissing.png,abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing image"):
        load_byod_dataset(folder)
    (folder / "transcripts.csv").unlink()
    with pytest.raises(ValueError, match="transcripts.csv"):
        load_byod_dataset(folder)
    with pytest.raises(ValueError, match="neither a directory nor a zip"):
        load_byod_dataset(tmp_path / "nothing.zip")


def test_a_byod_transcript_is_kept_as_text(tmp_path):
    text = 'a < b & c <text>x</text> <loc_5> &amp; "q"'
    folder = tmp_path / "byod"
    folder.mkdir()
    line_image(0).save(folder / "a.png")
    (folder / "transcripts.csv").write_text(
        f'file,text\na.png,"{text.replace(chr(34), chr(34) * 2)}"\n', "utf-8"
    )
    loaded = load_byod_dataset(folder)
    assert loaded[0]["text"] == text
    assert validate_dataset(loaded, min_records=1)["records"][0]["text"] == text


def test_byod_images_are_shown_as_a_viewer_shows_them(tmp_path):
    folder = tmp_path / "byod"
    folder.mkdir()
    (folder / "turned.jpg").write_bytes(rotated_jpeg())
    clear = Image.new("RGBA", (64, 32), (255, 0, 0, 0))
    clear.save(folder / "clear.png")
    (folder / "transcripts.csv").write_text("file,text\nturned.jpg,a\nclear.png,b\n", encoding="utf-8")
    loaded = {r["id"]: r for r in load_byod_dataset(folder)}
    assert loaded["turned"]["image"].size == (40, 200)
    assert loaded["clear"]["image"].getpixel((3, 3)) == (255, 255, 255)


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (Image.new("RGB", (200, 15)), "MIN_IMAGE_SIDE"),
        (Image.new("RGB", (20000, 32)), "MAX_IMAGE_SIDE"),
        (Image.new("RGB", (16384, 1025)), "MAX_IMAGE_PIXELS"),
        (Image.new("F", (64, 32)), "cannot tell the grey range"),
    ],
)
def test_byod_refusals_name_the_csv_line(tmp_path, image, message):
    folder = tmp_path / "byod"
    folder.mkdir()
    line_image(0).save(folder / "ok.png")
    image.save(folder / "bad.tif", compression="tiff_deflate")  # under MAX_IMAGE_BYTES; pixels still refused
    (folder / "transcripts.csv").write_text("file,text\nok.png,a\nbad.tif,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"transcripts\.csv line 3 \(file 'bad\.tif'\).*{message}"):
        load_byod_dataset(folder)


def test_any_error_from_prepare_image_names_the_csv_line(tmp_path, monkeypatch):
    def boom(image):
        raise RuntimeError("boom")

    monkeypatch.setattr(sm, "prepare_image", boom)
    with pytest.raises(ValueError, match=r"transcripts\.csv line 2 \(file 'img0\.png'\).*boom"):
        load_byod_dataset(archive_of(tmp_path / "a.zip", 12))


def test_a_transcript_of_the_wrong_length_names_the_csv_line(tmp_path):
    folder = tmp_path / "byod"
    folder.mkdir()
    line_image(0).save(folder / "a.png")
    (folder / "transcripts.csv").write_text("file,text\na.png,   \n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"transcripts\.csv line 2 .*1..512"):
        load_byod_dataset(folder)


def test_stated_minimum_is_what_the_split_accepts(tmp_path):
    assert min_byod_records() == {"total": 12, "train": 8, "validation": 2, "test": 2}
    split = split_dataset(load_byod_dataset(archive_of(tmp_path / "ok.zip", 12)), seed=42)
    assert {k: len(v) for k, v in split.items()} == {"test": 2, "validation": 2, "train": 8}
    with pytest.raises(
        ValueError, match=r"training split with 7 image\(s\).*supply at least 12 distinct images"
    ):
        split_dataset(load_byod_dataset(archive_of(tmp_path / "small.zip", 11)), seed=42)


def test_same_named_images_are_refused_and_litter_is_skipped(tmp_path):
    message = r"two images share the file name 'img0.png' \(img0.png and b/img0.png\)"
    with pytest.raises(ValueError, match=message):
        load_byod_dataset(archive_of(tmp_path / "dup.zip", 12, {"b/img0.png": png(99)}))
    report = {}
    litter = {"__MACOSX/._img0.png": b"\0", "README.txt": b"notes", ".DS_Store": b""}
    loaded = load_byod_dataset(archive_of(tmp_path / "mac.zip", 12, litter), report=report)
    assert len(loaded) == 12 and report["skipped"] == [".DS_Store", "README.txt", "__MACOSX/._img0.png"]
    with zipfile.ZipFile(tmp_path / "missing.zip", "w") as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\nimg1.png,b\n")
        archive.writestr("img0.png", png(0))
    with pytest.raises(
        ValueError, match=r"transcripts.csv line 3 \(file 'img1.png'\): names a missing image"
    ):
        load_byod_dataset(tmp_path / "missing.zip")


# --- fix round 1 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["empty", "cut off", "not parquet"])
def test_a_damaged_cache_file_is_fetched_again(tmp_path, monkeypatch, damage):
    shard = pinned_shard(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    whole = shard.read_bytes()
    (cache / "test-rg0.parquet").write_bytes(
        {"empty": b"", "cut off": whole[: len(whole) // 2]}.get(damage, b"x" * 99)
    )
    rows = fetch_corpus(cache_dir=cache, groups=[0], opener=lambda url: str(shard))
    assert len(rows[0]) == 100
    assert fetch_corpus(cache_dir=cache, groups=[0]) == rows  # the repaired file now answers alone


def test_an_interrupted_cache_write_leaves_nothing_under_the_final_name(tmp_path, monkeypatch):
    shard = pinned_shard(tmp_path, monkeypatch)

    def cut(table, where, *args, **kwargs):
        Path(where).write_bytes(b"PAR1 partial")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", cut)
    with pytest.raises(OSError, match="disk full"):
        fetch_corpus(cache_dir=tmp_path / "cache", groups=[0], opener=lambda url: str(shard))
    assert list((tmp_path / "cache").iterdir()) == []


def test_an_unquoted_comma_is_refused_not_cut(tmp_path):
    folder = folder_of(
        tmp_path, ["a.png", "b.png"], "file,text,id\na.png,hello,id1\nb.png,hello, world,id2\n"
    )
    with pytest.raises(ValueError, match=r"transcripts\.csv line 3.*more than the 3.*quotes"):
        load_byod_dataset(folder)


@pytest.mark.parametrize(
    "row", ["b.png,12,50\n", "b.png,hello, world\n", "b.png,hello,world\n"], ids=["number", "space", "word"]
)
def test_an_unquoted_comma_that_fills_an_empty_id_is_refused(tmp_path, row):
    folder = folder_of(tmp_path, ["a.png", "b.png"], "file,text,id\na.png,one\n" + row)
    with pytest.raises(ValueError, match=r"transcripts\.csv line 2 has no id but line 3 has one.*quotes"):
        load_byod_dataset(folder)


def test_a_comma_that_ends_an_unquoted_text_is_refused_when_other_rows_have_ids(tmp_path):
    folder = folder_of(tmp_path, ["a.png", "b.png"], "file,text,id\na.png,one,x\nb.png,Le Conseil,\n")
    with pytest.raises(ValueError, match=r"transcripts\.csv line 3 has no id but line 2 has one"):
        load_byod_dataset(folder)


def test_an_id_column_may_be_empty_or_padded(tmp_path):
    empty = folder_of(tmp_path, ["a.png", "b.png"], "file,text,id\na.png,one,\nb.png,two,\n", "d1")
    assert [r["id"] for r in load_byod_dataset(empty)] == ["a", "b"]
    padded = folder_of(tmp_path, ["a.png"], 'file,text,id\na.png,"hello, world", id1 \n', "d2")
    assert [(r["id"], r["text"]) for r in load_byod_dataset(padded)] == [("id1", "hello, world")]


@pytest.mark.parametrize(
    "header",
    ["file,text,notes", "file,text,text", "file,text,", "file,id"],
    ids=["extra", "twice", "blank", "short"],
)
def test_only_the_known_columns_are_accepted(tmp_path, header):
    folder = folder_of(tmp_path, ["a.png"], header + "\na.png,hello, world\n")
    with pytest.raises(ValueError, match=r"transcripts\.csv must have the columns file and text.*once"):
        load_byod_dataset(folder)


def test_a_bad_quote_is_a_refusal_that_names_transcripts_csv(tmp_path):
    folder = folder_of(tmp_path, ["a.png"], 'file,text\na.png,"abc"x\n')
    with pytest.raises(ValueError, match=r"transcripts\.csv line 2"):
        load_byod_dataset(folder)


@pytest.mark.parametrize(
    ("body", "lines"),
    [('a.png,"abc"x\n', "line 2"), ('\n\na.png,"abc"x\n', "lines 2 to 4"), ('a.png,"x\nb\n', "lines 2 to 3")],
    ids=["plain", "after blank lines", "open quote"],
)
def test_a_bad_quote_names_the_lines_it_can_be_on(tmp_path, body, lines):
    folder = folder_of(tmp_path, ["a.png"], "file,text\n" + body)
    with pytest.raises(ValueError, match=rf"transcripts\.csv {lines}: "):
        load_byod_dataset(folder)


def test_ids_and_images_may_not_repeat(tmp_path):
    same_image = "file,text\na.png,one\na.png,two\n"
    with pytest.raises(ValueError, match=r"transcripts\.csv line 3 .*already used on line 2"):
        load_byod_dataset(folder_of(tmp_path, ["a.png"], same_image, "d1"))
    same_id = "file,text,id\na.png,one,x\nb.png,two,x\n"
    with pytest.raises(ValueError, match=r"transcripts\.csv line 3 .*id 'x'.*line 2"):
        load_byod_dataset(folder_of(tmp_path, ["a.png", "b.png"], same_id, "d2"))
    derived = "file,text\na.png,one\na.jpg,two\n"  # both derive the id 'a'
    with pytest.raises(ValueError, match=r"transcripts\.csv line 3 .*id 'a'.*line 2"):
        load_byod_dataset(folder_of(tmp_path, ["a.png", "a.jpg"], derived, "d3"))
    bad_id = "file,text,id\na.png,one,bad id!\n"
    with pytest.raises(ValueError, match=r"transcripts\.csv line 2 .*id 'bad id!' must match"):
        load_byod_dataset(folder_of(tmp_path, ["a.png"], bad_id, "d4"))


def test_two_zip_entries_with_one_path_are_refused(tmp_path):
    path = tmp_path / "dup.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", png(0))
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("img0.png", png(1))
    with pytest.raises(ValueError, match=r"dup\.zip.*two entries.*'img0\.png'"):
        load_byod_dataset(path)


def test_two_skipped_zip_entries_with_one_path_do_no_harm(tmp_path):
    path = tmp_path / "readmes.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", png(0))
        archive.writestr("README.txt", "one")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("README.txt", "two")
    assert len(load_byod_dataset(path)) == 1


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_damaged_compressed_member_names_the_zip_and_the_file(tmp_path, method):
    path = tmp_path / "packed.zip"
    with zipfile.ZipFile(path, "w", method) as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", bytes(range(256)) * 40)
        member = archive.getinfo("img0.png")
    data = bytearray(path.read_bytes())
    start = member.header_offset + 30 + len("img0.png")
    for offset in range(start + 12, start + member.compress_size - 4):
        data[offset] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(ValueError, match=r"packed\.zip: cannot read 'img0\.png'"):
        load_byod_dataset(path)


def test_backslashes_in_zip_paths_and_in_the_file_column_are_slashes(tmp_path):
    path = tmp_path / "win.zip"
    info = zipfile.ZipInfo("lines/a.png")
    info.filename = "lines\\a.png"  # as an archiver on Windows may write it
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("transcripts.csv", "file,text\nlines\\a.png,hello\n")
        archive.writestr(info, png(0))
    assert [r["text"] for r in load_byod_dataset(path)] == ["hello"]


def test_litter_is_skipped_before_its_bytes_are_read(tmp_path):
    path = tmp_path / "litter.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", png(0))
        archive.writestr("__MACOSX/._img0.png", b"LITTERBYTES")
        archive.writestr("README.txt", b"READMEBYTES")
    break_member(path, b"LITTERBYTES")
    break_member(path, b"READMEBYTES")
    report = {}
    assert len(load_byod_dataset(path, report=report)) == 1
    assert report["skipped"] == ["README.txt", "__MACOSX/._img0.png"]


def test_a_damaged_or_encrypted_zip_member_is_a_refusal_that_names_the_zip(tmp_path):
    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(damaged, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", b"IMAGEMARKER" + png(0))
    break_member(damaged, b"IMAGEMARKER")
    with pytest.raises(ValueError, match=r"damaged\.zip.*img0\.png"):
        load_byod_dataset(damaged)
    locked = tmp_path / "locked.zip"
    with zipfile.ZipFile(locked, "w") as archive:
        archive.writestr("transcripts.csv", "file,text\nimg0.png,a\n")
        archive.writestr("img0.png", png(0))
    mark_encrypted(locked, b"img0.png")
    with pytest.raises(ValueError, match=r"locked\.zip.*img0\.png"):
        load_byod_dataset(locked)


def test_a_transcripts_file_that_is_not_utf8_is_refused(tmp_path):
    folder = folder_of(tmp_path, ["a.png"], "file,text\n")
    (folder / "transcripts.csv").write_bytes("file,text\na.png,caf\xe9\n".encode("latin-1"))
    with pytest.raises(ValueError, match=r"transcripts\.csv.*UTF-8"):
        load_byod_dataset(folder)


def test_the_reported_line_is_the_real_line_of_the_file(tmp_path):
    text = 'file,text\n\na.png,ok\nb.png,"two\nlines"\nc.png,   \n'  # a blank line, a row of two lines
    folder = folder_of(tmp_path, ["a.png", "b.png", "c.png"], text)
    with pytest.raises(ValueError, match=r"transcripts\.csv line 6 \(file 'c\.png'\)"):
        load_byod_dataset(folder)
    folder = folder_of(tmp_path, ["a.png"], 'file,text\n\na.png,ok\nz.png,"two\nlines"\n', "d2")
    with pytest.raises(ValueError, match=r"transcripts\.csv line 5 \(file 'z\.png'\)"):
        load_byod_dataset(folder)


def test_size_limits_apply_before_the_pixels_are_decoded(tmp_path, monkeypatch):
    wide = encoded(Image.new("L", (20000, 32)))  # made before decoding is switched off
    big = tmp_path / "wide.png"
    big.write_bytes(wide)
    folder = folder_of(tmp_path, ["a.png"], "file,text\na.png,x\n")
    (folder / "a.png").write_bytes(wide)
    rows = records()
    rows[0]["image"] = big

    def refuse(self, *args, **kwargs):
        raise AssertionError("the pixels were decoded")

    monkeypatch.setattr(Image.Image, "load", refuse)
    with pytest.raises(ValueError, match="MAX_IMAGE_SIDE"):
        read_corpus({0: [{"image": wide, "text": "x"}]})
    with pytest.raises(ValueError, match=r"records\[0\]\.image.*MAX_IMAGE_SIDE"):
        validate_dataset(rows)
    with pytest.raises(ValueError, match=r"line 2.*MAX_IMAGE_SIDE"):
        load_byod_dataset(folder)


@pytest.mark.parametrize(("val", "test"), [(0.15, 0.2), (0.2, 0.2), (0.1, 0.3), (0.0, 0.25), (0.3, 0.3)])
def test_the_advised_minimum_is_accepted_and_so_is_every_larger_size(val, test):
    total = min_byod_records(val_fraction=val, test_fraction=test)["total"]

    def accepted(n):
        train, n_val, _ = sm._split_sizes(n, val, test)
        return train >= sm.MIN_RECORDS and (n_val >= 1 or val == 0)

    assert all(accepted(n) for n in range(total, sm.MAX_RECORDS + 1))
    assert not accepted(total - 1)
    rows = [record(i, f"ligne {i}") for i in range(total + 1)]
    for n in (total, total + 1):
        split = split_dataset(rows[:n], val_fraction=val, test_fraction=test)
        assert len(split["train"]) >= sm.MIN_RECORDS
    assert min_byod_records() == {"total": 12, "train": 8, "validation": 2, "test": 2}


def test_an_image_has_one_digest_before_and_after_preparation():
    clear = Image.new("RGBA", (64, 32), (255, 0, 0, 0))
    assert image_digest(clear) == image_digest(sm.prepare_image(clear))
    turned = Image.open(io.BytesIO(rotated_jpeg()))
    assert image_digest(turned) == image_digest(sm.prepare_image(turned))


# --- the pinned lines, from the Hub --------------------------------------------------------------


@pytest.mark.network
def test_the_pinned_lines_split_600_60_140_and_match_the_digest():
    """Fetches about 43 MB once, with no account, into the git-ignored default cache. Later runs read it."""
    splits = fetch_sample_dataset()
    assert {k: len(v) for k, v in splits.items()} == {"train": 600, "validation": 60, "test": 140}
    assert check_split_disjoint(splits) == SAMPLE_SPLIT
    for part in splits.values():
        assert validate_dataset(part, min_records=1)["n_records"] == len(part)
    assert dataset_digest([r for part in splits.values() for r in part]) == SAMPLE_DIGEST


# --- BYOD read limits (final review F-A1) ---------------------------------------------------------


def test_more_images_than_max_records_are_refused_before_any_byte_is_read(tmp_path, monkeypatch):
    folder = tmp_path / "many"
    folder.mkdir()
    for i in range(5):
        (folder / f"img{i}.png").write_bytes(b"x")
    (folder / "transcripts.csv").write_text("file,text\n", encoding="utf-8")
    zipped = archive_of(tmp_path / "many.zip", 5)
    monkeypatch.setattr(sm, "MAX_RECORDS", 4)
    opened = []
    real_open, real_zip_open = Path.open, zipfile.ZipFile.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: opened.append(self) or real_open(self, *a, **k))
    monkeypatch.setattr(
        zipfile.ZipFile, "open", lambda self, *a, **k: opened.append(a[0]) or real_zip_open(self, *a, **k)
    )
    with pytest.raises(ValueError, match=r"many.*5 image files, more than the 4"):
        load_byod_dataset(folder)
    with pytest.raises(ValueError, match=r"many\.zip.*5 image files, more than the 4"):
        load_byod_dataset(zipped)
    assert opened == []


def test_a_zip_member_over_the_image_cap_is_refused_without_reading_it_whole(tmp_path, monkeypatch):
    import tracemalloc

    size = 32 * 2**20
    path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("transcripts.csv", "file,text\na.png,hello\nhuge.png,world\n")
        archive.writestr("a.png", png(0))
        archive.writestr("huge.png", b"\0" * size)
    assert path.stat().st_size < 2**20  # a small compressed size
    monkeypatch.setattr(sm, "MAX_IMAGE_BYTES", 2**20)
    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match=r"bomb\.zip.*'huge\.png'.*larger than the limit.*1,048,576 bytes"
        ):
            load_byod_dataset(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < size / 4


def test_a_folder_image_over_the_cap_is_refused_naming_it(tmp_path, monkeypatch):
    folder = folder_of(tmp_path, ["a.png", "b.png"], "file,text\na.png,x\nb.png,y\n")
    (folder / "b.png").write_bytes(png(1) + b"\0" * 4096)
    monkeypatch.setattr(sm, "MAX_IMAGE_BYTES", 4000)
    with pytest.raises(
        ValueError, match=r"'b\.png' is larger than the limit: an image file may hold at most 4,000"
    ):
        load_byod_dataset(folder)


def test_the_total_read_is_capped(tmp_path, monkeypatch):
    zipped = archive_of(tmp_path / "total.zip", 12)
    folder = tmp_path / "unzipped"
    with zipfile.ZipFile(zipped) as archive:
        archive.extractall(folder)
    one = len(png(0))
    monkeypatch.setattr(sm, "MAX_TOTAL_BYTES", 3 * one)
    for source in (zipped, folder):
        with pytest.raises(ValueError, match=r"past the limit of [\d,]+ bytes read in all"):
            load_byod_dataset(source)
    monkeypatch.setattr(sm, "MAX_TOTAL_BYTES", 1024**3)
    assert len(load_byod_dataset(zipped)) == 12 and len(load_byod_dataset(folder)) == 12


def test_transcripts_csv_over_its_cap_is_refused(tmp_path, monkeypatch):
    folder = folder_of(tmp_path, ["a.png"], "file,text\na.png," + "x" * 300 + "\n")
    monkeypatch.setattr(sm, "MAX_CSV_BYTES", 100)
    with pytest.raises(
        ValueError, match=r"'transcripts\.csv' is larger than the limit: transcripts\.csv may hold"
    ):
        load_byod_dataset(folder)
    zipped = archive_of(tmp_path / "csv.zip", 12)
    with pytest.raises(ValueError, match=r"csv\.zip.*transcripts\.csv.*larger than the limit"):
        load_byod_dataset(zipped)


def test_the_read_limits_are_the_stated_values():
    assert (sm.MAX_IMAGE_BYTES, sm.MAX_CSV_BYTES, sm.MAX_TOTAL_BYTES) == (20 * 2**20, 16 * 2**20, 2**30)
    stated = " ".join((REPO_ROOT / "tutorials" / "README.md").read_text(encoding="utf-8").split())
    assert (
        f"at most {sm.MAX_RECORDS:,} images, each image file at most 20 MiB, "
        "`transcripts.csv` at most 16 MiB "
        "and 1 GiB in all" in stated
    )
