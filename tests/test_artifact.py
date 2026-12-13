"""Saving an adapter, refusing a damaged one, and loading it again. The model is tiny, random and trained on
drawn lines, but it is saved and loaded as a complete, verified snapshot, as the real one is."""

import contextlib
import copy
import getpass
import hashlib
import importlib.util
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from granite_docling_v2_document_extraction_pipeline import (
    VARIANTS,
    GraniteDoclingV2Pipeline,
    adaptation,
    artifact,
    default_weights_dir,
    pipeline,
    verify_artifact,
    weight_digest,
)
from granite_docling_v2_document_extraction_pipeline.pages import Page
from tiny import tiny_pipeline, write_snapshot

ROOT = Path(__file__).parents[1]
BASE = VARIANTS["500m"]
WEIGHTS, CONFIG, MANIFEST = "adapter_model.safetensors", "adapter_config.json", "manifest.json"
RESULTS = {"test": {"cer": 0.25, "n": 2}, "note": "café", "rows": [1, None, True]}


def picture(text, width=100, height=100):
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((10, 10), text, fill="black", font=ImageFont.load_default(24))
    return image


def line(index):
    return {"id": f"secret-line-{index}", "image": picture(f"no {index}"), "text": f"Geheim {index}"}


def page(page_id, group="rendered"):
    doclang = f"<doclang><text>Body of {page_id}</text></doclang>" if group == "rendered" else None
    pdf_text = f"Body of {page_id}" if group == "real" else None
    return Page(page_id, picture(page_id, 200, 200), doclang, group, None, "drawn by this test", pdf_text)


LINES = [picture("Le 4 mai"), picture("Vu", 200, 64)]
PAGE = picture("Report", 200, 200)


def train(pipe):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "LINE_TOKENS", 8)
        patch.setattr(pipeline, "PAGE_TOKENS", 10)
        patch.setattr(adaptation, "MIN_REPLAY_PAGES", 0)  # 10 tokens cut every frozen output off
        return pipe.adapt(
            [line(i) for i in range(8)],
            [line(8), line(9)],
            pages={"train": [page("p-train")], "validation": [page("p-val")]},
            real_pages={"validation": [page("r-val", "real")], "replay": [page("r-replay", "real")]},
            epochs=2,
            lr=0.02,
        )


def outputs(pipe, **options):
    return pipe.transcribe(LINES, max_new_tokens=8, **options)


def base_weights(pipe):
    return {n: p.detach().clone() for n, p in pipe.model.named_parameters() if ".lora_" not in n}


def same(one, two):
    return one.keys() == two.keys() and all(torch.equal(one[name], two[name]) for name in one)


def contents(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return write_snapshot(tiny_pipeline(), tmp_path_factory.mktemp("base"))


@pytest.fixture(scope="module")
def adapted(base):
    """The tiny model, loaded from its snapshot and trained."""
    pipe = GraniteDoclingV2Pipeline.from_pretrained(device="cpu", weights_dir=base)
    train(pipe)
    return pipe


@pytest.fixture(scope="module")
def saved(adapted, tmp_path_factory):
    return adapted.save_artifact(tmp_path_factory.mktemp("saved") / "adapter", results=RESULTS)


@pytest.fixture
def damaged(saved, tmp_path):
    """A copy that a test may change."""
    return Path(shutil.copytree(saved, tmp_path / "copy"))


def manifest(folder):
    return json.loads((folder / MANIFEST).read_text("utf-8"))


def edit(folder, change):
    """Change the parsed manifest in place."""
    values = manifest(folder)
    change(values)
    (folder / MANIFEST).write_text(json.dumps(values), encoding="utf-8")
    return folder


def replace(folder, name, data):
    """New content for a file, with the right size and digest in the manifest, as a forger would do it."""
    (folder / name).write_bytes(data)

    def update(values):
        entry = next(entry for entry in values["files"] if entry["path"] == name)
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    return edit(folder, update)


def split_weights(data):
    size = struct.unpack("<Q", data[:8])[0]
    return json.loads(data[8 : 8 + size]), data[8 + size :]


def join_weights(header, body):
    text = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + body


# --- what is saved ---


def test_contents(saved):
    assert sorted(p.name for p in saved.iterdir()) == [CONFIG, WEIGHTS, MANIFEST]


def test_config_names_the_hub_model_not_a_local_path(saved):
    cfg = json.loads((saved / CONFIG).read_text("utf-8"))
    assert cfg["base_model_name_or_path"] == "ibm-granite/granite-docling-v2-500m"
    assert cfg["revision"] == "5c755096c2bda47ca448794fb842f758dd959a58"


def test_the_expected_config_is_what_peft_gives():
    """`artifact.adapter_config` is written out, because checking it must not import PEFT."""
    given = adaptation.lora_config().to_dict()
    given |= {"base_model_name_or_path": BASE.model_id, "revision": BASE.revision, "inference_mode": True}
    given["peft_type"] = given["peft_type"].value
    assert json.dumps(artifact.adapter_config(), sort_keys=True) == json.dumps(given, sort_keys=True)


def test_manifest(saved, adapted, base):
    values = manifest(saved)
    assert set(values) == {
        *("artifactSpec", "format", "formatVersion", "artifactClass", "producer", "baseModel", "files"),
        *("training", "sampleDigest", "results", "retention", "retainedData"),
    }
    fixed = [values[key] for key in ("artifactSpec", "format", "formatVersion", "artifactClass")]
    assert fixed == ["2.0", "peft_adapter", 1, "ADAPTER"]
    assert values["baseModel"] == {
        "id": BASE.model_id,
        "revision": BASE.revision,
        "weightSha256": hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest(),
    }
    assert values["files"] == [
        {
            "path": name,
            "bytes": (saved / name).stat().st_size,
            "sha256": hashlib.sha256((saved / name).read_bytes()).hexdigest(),
        }
        for name in (CONFIG, WEIGHTS)
    ]
    record = adapted.adapter
    assert values["sampleDigest"] == record["sample_digest"]
    assert values["retention"] == record["retention"]
    rest = {k: v for k, v in record.items() if k not in ("sample_digest", "retention")}
    assert values["training"] == rest and "page_digest" in rest and rest["settings"]["lr"] == 0.02
    assert values["results"] == RESULTS
    assert len(values["retainedData"]) == 2 and set(values["retainedData"].values()) == {False}


@pytest.mark.parametrize("passed", [False, True])
def test_the_retention_verdict_is_recorded(adapted, base, tmp_path, monkeypatch, passed):
    record = copy.deepcopy(adapted.adapter)
    epoch = record["selected_epoch"]
    checked = [{"epoch": e, "passed": passed and e == epoch} for e in ([epoch] if passed else [1, 2])]
    record["retention"] = {"passed": passed, "checked": checked}
    monkeypatch.setattr(adapted, "adapter", record)
    folder = adapted.save_artifact(tmp_path / "a")
    assert manifest(folder)["retention"]["passed"] is passed
    found = verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)
    assert found["retention"] == record["retention"]


def test_nothing_private_is_saved(saved, base):
    """No local path, user or machine name, and neither the text nor the ids of the training lines."""
    paths = [str(Path.home()), str(base), str(ROOT), tempfile.gettempdir()]
    paths += [path.replace("\\", "/") for path in paths] + [path.replace("\\", "\\\\") for path in paths]
    for name, data in contents(saved).items():
        for text in [*paths, getpass.getuser(), socket.gethostname(), "Geheim", "secret-line"]:
            assert text.lower().encode() not in data.lower(), (name, text)


def test_saving_twice_gives_the_same_bytes(adapted, saved, tmp_path):
    again = adapted.save_artifact(str(tmp_path / "new" / "adapter"), results=RESULTS)
    assert again == tmp_path / "new" / "adapter"
    assert contents(again) == contents(saved)


def test_plain_peft_reads_it(adapted, saved):
    """PEFT's own loader gives the same weights, so the names in the file are the usual ones."""
    from peft import PeftModel

    plain = tiny_pipeline()
    PeftModel.from_pretrained(plain.model, saved)
    assert same(adaptation.lora_state(plain.model), adaptation.lora_state(adapted.model))


# --- what cannot be saved ---


def test_nothing_is_saved_without_an_adapter(tmp_path, forbid_model_imports):
    pipe = GraniteDoclingV2Pipeline(None, None)
    with pytest.raises(ValueError, match="no adapter"):
        pipe.save_artifact(tmp_path / "a")
    pipe.adapter = {}
    with pytest.raises(ValueError, match="from_pretrained"):  # the digest of its base is not known
        pipe.save_artifact(tmp_path / "a")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", ["empty folder", "folder", "file"])
def test_an_existing_output_is_left_alone(adapted, tmp_path, monkeypatch, kind):
    """Refused before anything is written: on Linux a rename may replace an empty folder."""
    target = tmp_path / "a"
    if kind == "file":
        target.write_text("mine")
    else:
        target.mkdir()
    if kind == "folder":
        (target / "mine.txt").write_text("mine")
    before = sorted(tmp_path.rglob("*"))
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: pytest.fail("something was written"))
    with pytest.raises(FileExistsError, match="exists"):
        adapted.save_artifact(target)
    assert sorted(tmp_path.rglob("*")) == before


CYCLE = {}
CYCLE["self"] = CYCLE
BAD_RESULTS = {
    "nan": {"cer": math.nan},
    "infinity": {"rows": [1, -math.inf]},
    "object": {"path": Path("x")},
    "tensor": {"cer": torch.tensor(1.0)},
    "same key twice": {1: "a", "1": "b"},
    "cycle": CYCLE,
    "half a character": {"text": "\ud800"},
    "list": [1],
    "text": "0.2",
}


@pytest.mark.parametrize("results", BAD_RESULTS.values(), ids=BAD_RESULTS)
def test_results_that_are_not_strict_json_are_refused(adapted, tmp_path, results, monkeypatch):
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: pytest.fail("something was written"))
    with pytest.raises(ValueError, match="results"):
        adapted.save_artifact(tmp_path / "a", results=results)


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_interrupted_export_leaves_nothing(adapted, tmp_path, monkeypatch, error):
    write, names = Path.write_bytes, []

    def break_second_write(path, data):
        names.append(path.name)
        if len(names) == 2:
            write(path, data[:5])
            raise error("disk full")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", break_second_write)
    with pytest.raises(error):
        adapted.save_artifact(tmp_path / "a")
    assert len(names) == 2 and list(tmp_path.iterdir()) == []


def test_a_bad_copy_is_never_published(adapted, tmp_path, monkeypatch):
    """The staged folder is read back from the disk and checked before it gets its name."""
    write = Path.write_bytes

    def flip(path, data):
        return write(path, data[:-1] + bytes([data[-1] ^ 1]) if path.name == WEIGHTS else data)

    monkeypatch.setattr(Path, "write_bytes", flip)
    with pytest.raises(ValueError, match="sha256"):
        adapted.save_artifact(tmp_path / "a")
    assert list(tmp_path.iterdir()) == []


def test_an_output_that_appears_during_the_export_is_not_overwritten(adapted, tmp_path, monkeypatch):
    read = artifact.read

    def meanwhile(folder):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "mine.txt").write_text("mine")
        return read(folder)

    monkeypatch.setattr(artifact, "read", meanwhile)
    with pytest.raises(OSError):
        adapted.save_artifact(tmp_path / "a")
    assert [p.relative_to(tmp_path).as_posix() for p in sorted(tmp_path.rglob("*"))] == ["a", "a/mine.txt"]


# --- what is refused ---


def flip_weights_byte(folder):
    data = bytearray((folder / WEIGHTS).read_bytes())
    data[-1] ^= 1
    (folder / WEIGHTS).write_bytes(data)
    return folder


def cut_weights(folder):
    (folder / WEIGHTS).write_bytes((folder / WEIGHTS).read_bytes()[:-1])
    return folder


def remove(name):
    def damage(folder):
        (folder / name).unlink()
        return folder

    return damage


def add(name):
    def damage(folder):
        (folder / name).write_bytes(b"x")
        return folder

    return damage


def add_folder(folder):
    (folder / "more").mkdir()
    return folder


def folder_as_file(folder):
    (folder / CONFIG).unlink()
    (folder / CONFIG).mkdir()
    return folder


def put(*keys, value):
    """Set one value of the manifest, or delete it with `...`."""

    def damage(folder):
        def change(values):
            for key in keys[:-1]:
                values = values[key]
            if value is ...:
                del values[keys[-1]]
            else:
                values[keys[-1]] = value

        return edit(folder, change)

    return damage


def raw(data, name=MANIFEST):
    def damage(folder):
        if name == MANIFEST:
            (folder / name).write_bytes(data)
            return folder
        return replace(folder, name, data)

    return damage


def reports(*epochs):
    """None of these epochs passed."""
    return put(
        "retention", value={"passed": False, "checked": [{"epoch": e, "passed": False} for e in epochs]}
    )


def others_checked(folder):
    selected = manifest(folder)["training"]["selected_epoch"]
    return reports(3 - selected)(folder)


DAMAGE = {
    "weights byte": (flip_weights_byte, f"{WEIGHTS}: sha256"),
    "weights cut": (cut_weights, f"{WEIGHTS}: size"),
    "no weights": (remove(WEIGHTS), f"missing.*{WEIGHTS}"),
    "no config": (remove(CONFIG), f"missing.*{CONFIG}"),
    "no manifest": (remove(MANIFEST), f"missing.*{MANIFEST}"),
    "pickle": (add("adapter_model.bin"), "unexpected file.*adapter_model.bin"),
    "readme": (add("README.md"), "unexpected file.*README.md"),
    "subfolder": (add_folder, "unexpected file.*more"),
    "folder as file": (folder_as_file, f"{CONFIG}: not a regular file"),
    "path up": (put("files", 0, "path", value="../adapter_config.json"), f"{MANIFEST}: .*path"),
    "absolute path": (put("files", 0, "path", value="C:\\adapter_config.json"), f"{MANIFEST}: .*path"),
    "path twice": (put("files", 0, "path", value=WEIGHTS), f"{MANIFEST}: .*path"),
    "path type": (put("files", 0, "path", value=["x"]), f"{MANIFEST}: .*path"),
    "one file": (put("files", 0, value=...), f"{MANIFEST}: .*files"),
    "files type": (put("files", value={"a": 1}), f"{MANIFEST}: .*files"),
    "file entry type": (put("files", 0, value="x"), f"{MANIFEST}: .*files"),
    "size type": (put("files", 0, "bytes", value="12"), f"{MANIFEST}: .*bytes"),
    "size bool": (put("files", 0, "bytes", value=True), f"{MANIFEST}: .*bytes"),
    "digest type": (put("files", 0, "sha256", value=None), f"{MANIFEST}: .*sha256"),
    "base digest": (put("baseModel", "weightSha256", value="0" * 64), "base weights"),
    "base digest type": (put("baseModel", "weightSha256", value=3), "weightSha256"),
    "base id": (put("baseModel", "id", value=VARIANTS["2b"].model_id), "baseModel"),
    "base revision": (put("baseModel", "revision", value="main"), "baseModel"),
    "base type": (put("baseModel", value="x"), "baseModel"),
    "spec": (put("artifactSpec", value="1.0"), "artifactSpec"),
    "format": (put("format", value="pickle"), "format"),
    "version": (put("formatVersion", value=2), "formatVersion"),
    "version bool": (put("formatVersion", value=True), "formatVersion"),
    "version float": (put("formatVersion", value=1.0), "formatVersion"),
    "class": (put("artifactClass", value="MODEL"), "artifactClass"),
    "retained": (put("retainedData", "containsTrainingRecords", value=True), "retainedData"),
    "producer": (put("producer", value=[]), "producer"),
    "producer version": (put("producer", "version", value=1), "producer"),
    "key missing": (put("training", value=...), "training"),
    "key added": (put("extra", value=1), "extra"),
    "training type": (put("training", value=[]), "training"),
    "training key": (put("training", "history", value=...), "history"),
    "rank": (put("training", "settings", "rank", value=8), "rank"),
    "settings type": (put("training", "settings", value=None), "settings"),
    "parameters": (put("training", "settings", "parameters", value=7), "parameters"),
    "data type": (put("training", "data", "train_lines", value="8"), "data"),
    "history type": (put("training", "history", value=[1]), "history"),
    "history gap": (put("training", "history", 1, value=...), "history"),
    "history empty": (put("training", "history", value=[]), "history"),
    "history CER": (put("training", "history", 1, "val_cer", value="low"), "history"),
    "epoch 0": (put("training", "selected_epoch", value=0), "selected_epoch"),
    "epoch type": (put("training", "selected_epoch", value=[1]), "selected_epoch"),
    "no data": (put("training", "data", value={}), "data"),
    "negative seconds": (put("training", "seconds", value=-1), "seconds"),
    "page digest": (put("training", "page_digest", value="x"), "page_digest"),
    "replay type": (put("training", "replay", value=[]), "replay"),
    "training key unknown": (put("training", "notes", value="x"), "training has .*notes"),
    "replay key": (put("training", "replay", "dropped", value=...), "replay"),
    "replay ids": (put("training", "replay", "pages", value=[1]), "replay"),
    "replay digest": (put("training", "replay", "targets_sha256", value="x"), "replay"),
    "seconds": (put("training", "seconds", value="1"), "seconds"),
    "sample digest": (put("sampleDigest", value=1), "sampleDigest"),
    "results type": (put("results", value=None), "results"),
    "retention type": (put("retention", value=True), "retention"),
    "retention verdict type": (put("retention", "passed", value="no"), "retention"),
    "retention reports": (put("retention", "checked", value=[2]), "retention"),
    "retention forged": (
        put("retention", value={"passed": True, "checked": [{"epoch": 1, "passed": False}]}),
        "retention",
    ),
    "retention epoch 0": (reports(0, 1), "retention"),
    "retention epoch unknown": (reports(1, 2, 3), "retention"),
    "retention epoch twice": (reports(1, 2, 2), "retention"),
    "retention without the selected epoch": (others_checked, "retention"),
    "half a character": (put("training", "settings", "note", value=chr(0xD800)), f"{MANIFEST}: .*JSON"),
    "not JSON": (raw(b"{"), f"{MANIFEST}: .*JSON"),
    "empty": (raw(b""), f"{MANIFEST}: .*JSON"),
    "not UTF-8": (raw(b'{"a": "\xff"}'), f"{MANIFEST}: .*JSON"),
    "list": (raw(b"[]"), f"{MANIFEST}: .*object"),
    "NaN": (raw(b'{"a": NaN}'), f"{MANIFEST}: .*JSON"),
    "too large number": (raw(b'{"a": 1e999}'), f"{MANIFEST}: .*JSON"),
    "key twice": (raw(b'{"a": 1, "a": 2}'), f"{MANIFEST}: .*JSON"),
    "deep": (raw(b"[" * 200_000), f"{MANIFEST}: .*JSON"),
    "huge": (raw(b" " * (artifact.MAX_JSON + 1)), f"{MANIFEST}: .*larger"),
    "config not JSON": (raw(b"{", CONFIG), f"{CONFIG}: .*JSON"),
    "config list": (raw(b"[]", CONFIG), f"{CONFIG}: .*object"),
}


@pytest.mark.parametrize("damage, message", DAMAGE.values(), ids=DAMAGE)
def test_refuses_damage_before_loading_a_model(damaged, base, damage, message, forbid_model_imports):
    folder = damage(damaged)
    with pytest.raises(ValueError, match=message):
        GraniteDoclingV2Pipeline.from_artifact(folder, weights_dir=base)
    with pytest.raises(ValueError, match=message):
        verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)


def test_a_manifest_from_before_replay_pages_is_read_as_without_them(damaged, base, adapted):
    """An adapter saved before the change has no `training.replay`; it is read as a run without replay pages.
    Any other missing training key is still refused (`training key` above)."""
    folder = put("training", "replay", value=...)(damaged)
    assert "replay" not in manifest(folder)["training"]
    checked = verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)
    assert checked["training"]["replay"] is None
    pipe = GraniteDoclingV2Pipeline.from_artifact(folder, device="cpu", weights_dir=base)
    assert pipe.adapter["replay"] is None
    assert same(adaptation.lora_state(pipe.model), adaptation.lora_state(adapted.model))
    snapshot = pipe.adapter_snapshot()
    pipe.restore_adapter(snapshot)  # the record has every key of `adapt`
    assert pipe.adapter["replay"] is None


def replay_counts(pages, replay_pages, train_pages):
    """The used replay pages and the two counts of the training data, set together."""

    def change(values):
        training = values["training"]
        training["replay"]["pages"] = pages
        training["data"].update(replay_pages=replay_pages, train_pages=train_pages)

    return lambda folder: edit(folder, change)


def test_a_replay_record_that_agrees_with_its_counts_is_accepted(saved, damaged, base):
    training = manifest(saved)["training"]
    assert training["replay"] is not None
    assert (
        len(training["replay"]["pages"])
        == training["data"]["replay_pages"]
        <= training["data"]["train_pages"]
    )
    verify_artifact(saved, base_sha256=weight_digest(base), weights_dir=base)
    folder = replay_counts(["r-a", "r-b"], 2, 3)(damaged)
    checked = verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)
    assert checked["training"]["replay"]["pages"] == ["r-a", "r-b"]


REPLAY_COUNTS = {
    "count mismatch": (replay_counts(["r-a", "r-b"], 1, 3), "lists 2 replay pages, but replay_pages is 1"),
    "count missing": (put("training", "data", "replay_pages", value=...), "replay_pages is None"),
    "more than trained": (
        replay_counts(["r-a", "r-b"], 2, 1),
        "2 replay pages, more than the 1 training pages",
    ),
}


@pytest.mark.parametrize("damage, message", REPLAY_COUNTS.values(), ids=REPLAY_COUNTS)
def test_a_replay_record_that_disagrees_with_its_counts_is_refused(
    damaged, base, damage, message, forbid_model_imports
):
    folder = damage(damaged)
    with pytest.raises(ValueError, match=message):
        verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)
    with pytest.raises(ValueError, match=message):
        GraniteDoclingV2Pipeline.from_artifact(folder, weights_dir=base)


def test_an_old_record_without_replay_or_its_count_still_loads(damaged, base, adapted):
    """Adapters saved before replay pages had neither `training.replay` nor a `replay_pages` count, so no
    count is compared for them."""
    folder = put("training", "data", "replay_pages", value=...)(put("training", "replay", value=...)(damaged))
    training = manifest(folder)["training"]
    assert "replay" not in training and "replay_pages" not in training["data"]
    checked = verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)
    assert checked["training"]["replay"] is None
    pipe = GraniteDoclingV2Pipeline.from_artifact(folder, device="cpu", weights_dir=base)
    assert pipe.adapter["replay"] is None
    assert same(adaptation.lora_state(pipe.model), adaptation.lora_state(adapted.model))


def test_the_first_unexpected_file_ends_the_reading(damaged, monkeypatch):
    """A folder can hold any number of files."""
    seen = []

    @contextlib.contextmanager
    def many(path):
        def entries():
            for index in range(1000):
                seen.append(index)
                yield SimpleNamespace(name=f"x{index}", is_file=lambda follow_symlinks: True)

        yield entries()

    monkeypatch.setattr(artifact.os, "scandir", many)
    with pytest.raises(ValueError, match="unexpected file.*x0"):
        artifact.read(damaged)
    assert seen == [0]


def test_checking_json_needs_little_memory():
    """Indented text would be hundreds of times longer than this nested list."""
    data = b'{"a": ' + b"[" * 800 + b"1," * 20_000 + b"1" + b"]" * 800 + b"}"
    tracemalloc.start()
    try:
        artifact._parse_object("x", data)
        assert tracemalloc.get_traced_memory()[1] < 20 * len(data)
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", ["the folder", WEIGHTS, MANIFEST])
def test_what_cannot_be_read_is_refused(damaged, base, monkeypatch, name, forbid_model_imports):
    def denied(path, *_, **__):
        if name == "the folder" or Path(path).name == name:
            raise PermissionError(13, "Permission denied", str(path))
        return open(path, *_, **__)

    if name == "the folder":
        monkeypatch.setattr(artifact.os, "scandir", denied)
    else:
        monkeypatch.setattr(artifact, "open", denied, raising=False)
    with pytest.raises(ValueError, match=f"{'copy' if name == 'the folder' else name}.*cannot be read"):
        GraniteDoclingV2Pipeline.from_artifact(damaged, weights_dir=base)


def test_a_long_header_is_refused_before_it_is_parsed(damaged, base, monkeypatch):
    """Millions of small JSON objects need far more memory than the file has bytes."""
    _, body = split_weights((damaged / WEIGHTS).read_bytes())
    header = b'{"a": 1' + b" " * artifact.MAX_HEADER + b"}"
    replace(damaged, WEIGHTS, join_weights(header, body))
    parse, parsed = artifact._parse_object, []
    monkeypatch.setattr(
        artifact, "_parse_object", lambda name, data: parsed.append(name) or parse(name, data)
    )
    with pytest.raises(ValueError, match=f"{WEIGHTS}: not a safetensors file"):
        verify_artifact(damaged, base_sha256=weight_digest(base), weights_dir=base)
    assert WEIGHTS not in parsed


def test_verifying_imports_no_torch(saved, base):
    """In a new process, because this one has torch already."""
    code = (
        "import sys\n"
        "from granite_docling_v2_document_extraction_pipeline import verify_artifact, weight_digest\n"
        "folder, base = sys.argv[1:]\n"
        "verify_artifact(folder, base_sha256=weight_digest(base), weights_dir=base)\n"
        "assert not {'torch', 'transformers', 'peft'} & set(sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code, saved, base], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_missing_folder_is_refused(tmp_path, base, forbid_model_imports):
    with pytest.raises(ValueError, match="no artifact folder"):
        GraniteDoclingV2Pipeline.from_artifact(tmp_path / "none", weights_dir=base)


@pytest.mark.parametrize("name", [WEIGHTS, CONFIG, MANIFEST])
def test_a_link_is_refused(damaged, base, tmp_path, name):
    """Also when what it points to is right."""
    outside = (damaged / name).rename(tmp_path / "outside")
    try:
        (damaged / name).symlink_to(outside)
    except OSError:
        pytest.skip("this account may not create symbolic links")
    with pytest.raises(ValueError, match=f"{name}: not a regular file"):
        verify_artifact(damaged, base_sha256=weight_digest(base), weights_dir=base)


def test_a_link_is_refused_also_where_none_can_be_made(saved, monkeypatch):
    """The same check where the test above is skipped."""
    scan = os.scandir

    class Link:
        def __init__(self, entry):
            self.name = entry.name

        def is_file(self, *, follow_symlinks=True):
            return follow_symlinks or self.name != WEIGHTS

    class Listing:
        def __init__(self, path):
            self.found = scan(path)

        def __enter__(self):
            return [Link(entry) for entry in self.found]

        def __exit__(self, *_):
            self.found.close()

    with monkeypatch.context() as patch:
        patch.setattr(artifact.os, "scandir", Listing)
        with pytest.raises(ValueError, match=f"{WEIGHTS}: not a regular file"):
            artifact.read(saved)


def other_value(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    return "other" if value is None or isinstance(value, str) else {"model.text_model.layers.0": 1}


@pytest.mark.parametrize("key", sorted(artifact.adapter_config()))
def test_no_field_of_the_config_can_be_changed(damaged, base, key, forbid_model_imports):
    """With a matching digest, so only the comparison of the config can see it."""
    config, digest = artifact.adapter_config(), weight_digest(base)
    without = {k: v for k, v in config.items() if k != key}
    for changed in (config | {key: other_value(config[key])}, without):
        replace(damaged, CONFIG, json.dumps(changed).encode())
        with pytest.raises(ValueError, match=f"{CONFIG}: .*{key}"):
            verify_artifact(damaged, base_sha256=digest, weights_dir=base)


@pytest.mark.parametrize("change", [{"r": 16.0}, {"lora_dropout": 0}, {"use_dora": 0}, {"new_field": None}])
def test_the_types_of_the_config_count(damaged, base, change):
    replace(damaged, CONFIG, json.dumps(artifact.adapter_config() | change).encode())
    with pytest.raises(ValueError, match=f"{CONFIG}: .*{next(iter(change))}"):
        verify_artifact(damaged, base_sha256=weight_digest(base), weights_dir=base)


FIRST = "base_model.model.model.text_model.layers.0.self_attn.q_proj.lora_A.weight"


def header_change(change):
    def damage(data):
        header, body = split_weights(data)
        return join_weights(*(change(header, body) or (header, body)))

    return damage


def rename(header, body):
    header["model.visual.lora_A.weight"] = header.pop(FIRST)


def drop(header, body):
    """Leave out the tensor at the end, with its data."""
    last = max(header, key=lambda name: header[name].get("data_offsets", [0])[0])
    start = header.pop(last)["data_offsets"][0]
    return header, body[:start]


def append(header, body):
    end = len(body)
    header["model.lm_head.weight"] = {"dtype": "F32", "shape": [1, 2], "data_offsets": [end, end + 8]}
    return header, body + bytes(8)


def field(name, value):
    def change(header, body):
        header[FIRST][name] = value

    return change


def transpose(header, body):
    header[FIRST]["shape"].reverse()


def overlap(header, body):
    """Two tensors of one shape that share their data; the data of one is never read."""
    other = FIRST.replace("q_proj", "k_proj")
    header[FIRST]["data_offsets"] = header[other]["data_offsets"]


def half_precision(header, body):
    """float16 with twice the width, so that the sizes still fit."""
    header[FIRST].update(dtype="F16", shape=[16, 128])


HEADER_DAMAGE = {
    "name": header_change(rename),
    "left out": header_change(drop),
    "added": header_change(append),
    "shape": header_change(transpose),
    "dtype": header_change(half_precision),
    "dtype only": header_change(field("dtype", "I32")),
    "dtype type": header_change(field("dtype", ["F32"])),
    "shape type": header_change(field("shape", "16x64")),
    "shape bool": header_change(field("shape", [True, 1024])),
    "shape negative": header_change(field("shape", [-16, -64])),
    "offsets type": header_change(field("data_offsets", [0, "x"])),
    "offsets count": header_change(field("data_offsets", [0])),
    "overlap": header_change(overlap),
    "more data": header_change(lambda header, body: (header, body + bytes(4))),
    "not finite": header_change(lambda header, body: (header, body[:-4] + struct.pack("<f", math.nan))),
    "entry type": header_change(lambda header, body: header.update({FIRST: 3})),
    "extra field": header_change(field("note", "x")),
    "metadata": header_change(lambda header, body: header.update(__metadata__={"user": "me"})),
    "no metadata": header_change(lambda header, body: header.pop("__metadata__") and None),
    "header not JSON": header_change(lambda header, body: (b"{", body)),
    "header a list": header_change(lambda header, body: (b"[]", body)),
    "header length": lambda data: struct.pack("<Q", 2**63) + data[8:],
    "empty": lambda data: b"",
    "pickle": lambda data: b"\x80\x04K\x01.",
}


@pytest.mark.parametrize("damage", HEADER_DAMAGE.values(), ids=HEADER_DAMAGE)
def test_other_tensors_are_refused(damaged, base, damage, forbid_model_imports):
    """With a matching size and digest, so only reading the header can see it."""
    replace(damaged, WEIGHTS, damage((damaged / WEIGHTS).read_bytes()))
    with pytest.raises(ValueError, match=f"{WEIGHTS}: (?!sha256|size)"):
        GraniteDoclingV2Pipeline.from_artifact(damaged, weights_dir=base)


def test_the_tensors_of_the_real_model():
    """From the committed configuration of the 500M."""
    config = json.loads((default_weights_dir("500m") / "config.json").read_text("utf-8"))["text_config"]
    shapes = artifact.tensor_shapes(config)
    assert len(shapes) == 28 * 7 * 2
    assert sum(math.prod(shape) for shape in shapes.values()) == adaptation.LORA_PARAMETERS


def test_an_adapter_of_another_size_does_not_fit_the_real_base(damaged):
    """Without `weights_dir` the shapes are those of the real 500M."""
    digest = weight_digest(default_weights_dir("500m"))
    put("baseModel", "weightSha256", value=digest)(damaged)
    with pytest.raises(ValueError, match=f"{WEIGHTS}: "):
        verify_artifact(damaged, base_sha256=digest)


# --- loading ---


def test_round_trip(adapted, saved, base):
    """Adapter on, off, on again, and removed."""
    expected_on, expected_off = outputs(adapted), outputs(adapted, use_adapter=False)
    assert [r["doclang"] for r in expected_on] != [r["doclang"] for r in expected_off]
    plain = GraniteDoclingV2Pipeline.from_pretrained(device="cpu", weights_dir=base)
    original = outputs(plain)

    pipe = GraniteDoclingV2Pipeline.from_artifact(saved, device="cpu", weights_dir=base)
    assert pipe.adapter == adapted.adapter
    assert same(adaptation.lora_state(pipe.model), adaptation.lora_state(adapted.model))
    assert not pipe.model.training and not any(p.requires_grad for p in pipe.model.parameters())
    assert outputs(pipe) == expected_on and all(r["adapted"] for r in expected_on)
    assert outputs(pipe, use_adapter=False) == expected_off == original
    assert outputs(pipe) == expected_on

    pipe.remove_adapter()
    assert pipe.adapter is None and pipe._peft is None
    assert same(dict(pipe.model.named_parameters()), dict(plain.model.named_parameters()))
    assert outputs(pipe) == original


def test_a_loaded_adapter_can_be_saved_and_replaced(adapted, saved, base, tmp_path):
    """Training again gives the first adapter, so the loaded one left nothing behind."""
    pipe = GraniteDoclingV2Pipeline.from_artifact(saved, device="cpu", weights_dir=base)
    assert contents(pipe.save_artifact(tmp_path / "again", results=RESULTS)) == contents(saved)
    train(pipe)
    assert same(adaptation.lora_state(pipe.model), adaptation.lora_state(adapted.model))
    assert same(base_weights(pipe), base_weights(adapted))


def test_what_was_checked_is_what_is_loaded(adapted, damaged, base, monkeypatch):
    """The files are swapped after the check, while the base is being loaded."""
    load = GraniteDoclingV2Pipeline.from_pretrained.__func__

    def swap(cls, *args, **kwargs):
        for path in damaged.iterdir():
            path.write_bytes(b"swapped")
        return load(cls, *args, **kwargs)

    monkeypatch.setattr(GraniteDoclingV2Pipeline, "from_pretrained", classmethod(swap))
    pipe = GraniteDoclingV2Pipeline.from_artifact(damaged, device="cpu", weights_dir=base)
    assert (damaged / WEIGHTS).read_bytes() == b"swapped"
    assert same(adaptation.lora_state(pipe.model), adaptation.lora_state(adapted.model))


def test_another_base_is_refused_before_it_is_fetched(
    saved, base, tmp_path, monkeypatch, forbid_model_imports
):
    """The manifest of this base names other weights, which are not there yet."""
    values = json.loads((base / "dimer-base-manifest.json").read_text("utf-8"))
    next(e for e in values["files"] if e["path"] == "model.safetensors")["sha256"] = "1" * 64
    (tmp_path / "dimer-base-manifest.json").write_text(json.dumps(values), encoding="utf-8")
    shutil.copyfile(base / "config.json", tmp_path / "config.json")
    monkeypatch.setattr(pipeline, "_hub_download", lambda *_: pytest.fail("the base was fetched"))
    with pytest.raises(ValueError, match="base weights"):
        GraniteDoclingV2Pipeline.from_artifact(saved, weights_dir=tmp_path, allow_download=True)


def test_a_damaged_base_is_refused(saved, base, tmp_path, forbid_model_imports):
    root = Path(shutil.copytree(base, tmp_path / "base"))
    flipped = bytearray((root / "model.safetensors").read_bytes())
    flipped[-1] ^= 1
    (root / "model.safetensors").write_bytes(flipped)
    with pytest.raises(ValueError, match="model.safetensors: sha256"):
        GraniteDoclingV2Pipeline.from_artifact(saved, weights_dir=root)


def test_the_base_is_compared_again_after_loading(saved, base, monkeypatch):
    load = GraniteDoclingV2Pipeline.from_pretrained.__func__

    def other(cls, *args, **kwargs):
        pipe = load(cls, *args, **kwargs)
        pipe.weight_sha256 = "2" * 64
        return pipe

    monkeypatch.setattr(GraniteDoclingV2Pipeline, "from_pretrained", classmethod(other))
    with pytest.raises(ValueError, match="base weights"):
        GraniteDoclingV2Pipeline.from_artifact(saved, device="cpu", weights_dir=base)


# --- the check in a new process ---


@pytest.fixture(scope="module")
def expected_json(adapted, tmp_path_factory):
    """Written as the notebook writes it; see tools/reload_check.py."""
    folder = tmp_path_factory.mktemp("expected")
    for name, image in {"line-0.png": LINES[0], "line-1.png": LINES[1], "page.png": PAGE}.items():
        image.save(folder / name)
    expected = {
        "transcribe": {
            "images": ["line-0.png", "line-1.png"],
            "options": {"max_new_tokens": 8},
            "results": outputs(adapted),
            "frozen": outputs(adapted, use_adapter=False),
        },
        "convert": {
            "images": ["page.png"],
            "options": {"max_new_tokens": 6},
            "results": [adapted.convert(PAGE, max_new_tokens=6)],
            "frozen": [adapted.convert(PAGE, max_new_tokens=6, use_adapter=False)],
        },
    }
    path = folder / "expected.json"
    path.write_text(json.dumps(expected), encoding="utf-8")
    return path


def test_reload_in_a_new_process(saved, base, expected_json, tmp_path):
    """The tiny base is given with `--weights-dir`; it goes through the same checks as the real one."""
    command = [sys.executable, ROOT / "tools/reload_check.py", saved, expected_json, "--weights-dir", base]
    done = subprocess.run([*command, "--device", "cpu"], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "3 results are identical" in done.stdout


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("reload_check", ROOT / "tools/reload_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(tool, saved, base, expected_json, change):
    """The exit code for a changed copy of the expected file, next to the same images."""
    expected = json.loads(expected_json.read_text("utf-8"))
    change(expected)
    path = expected_json.with_name("changed.json")
    path.write_text(json.dumps(expected), encoding="utf-8")
    return tool.main([str(saved), str(path), "--weights-dir", str(base), "--device", "cpu"])


def test_the_check_reports_the_first_difference(tool, saved, base, expected_json, capsys):
    def change(expected):
        result = expected["transcribe"]["results"][1]
        result["doclang"] = result["doclang"][:5] + "\u2603" + result["doclang"][6:]
        expected["convert"]["results"][0]["doclang"] = ""

    assert check(tool, saved, base, expected_json, change) == 1
    printed = capsys.readouterr().out
    assert "line-1.png" in printed and "'doclang'" in printed and "character 5" in printed
    assert "page.png" not in printed


def test_the_reload_counts_only_when_an_adapted_output_differs_from_the_frozen_one(
    tool, saved, base, expected_json, capsys
):
    """Final review F9: frozen outputs are recorded and at least one adapted output must differ from them."""
    recorded = json.loads(expected_json.read_text("utf-8"))
    changed, total = tool.differs_from_frozen(recorded)
    assert total == 3 and changed >= 1  # the fixture's adapter changes something on these inputs
    assert check(tool, saved, base, expected_json, lambda expected: None) == 0
    assert f"{changed} of 3 differ from the frozen model" in capsys.readouterr().out

    def all_equal(expected):
        for part in expected.values():
            part["frozen"] = [dict(result, adapted=False) for result in part["results"]]

    assert check(tool, saved, base, expected_json, all_equal) == 1
    printed = capsys.readouterr().out
    assert "0 of 3 differ from the frozen model" in printed
    assert (
        printed.strip().splitlines()[-1].startswith("none of the 3 adapted results differs from the frozen")
    )

    def no_frozen(expected):
        del expected["convert"]["frozen"]

    assert check(tool, saved, base, expected_json, no_frozen) == 1
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1 and "has no 'frozen' outputs" in printed[0]


def test_frozen_outputs_are_checked_like_the_adapted_ones(tool, tmp_path):
    result = {"doclang": "a", "adapted": True}
    part = {"images": ["x.png"], "options": {}, "results": [result]}
    for frozen, message in (
        ([], "one frozen result per image"),
        ([{"adapted": False}], "frozen result of x.png has no 'doclang'"),
        ([{"doclang": "a", "adapted": True}], "made with the adapter"),
    ):
        path = tmp_path / "expected.json"
        path.write_text(json.dumps({"transcribe": part | {"frozen": frozen}}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            tool.read_expected(path)
    same = {"transcribe": part | {"frozen": [{"doclang": "a", "adapted": False}]}}
    other = {"transcribe": part | {"frozen": [{"doclang": "b", "adapted": False}]}}
    assert tool.differs_from_frozen(same) == (0, 1) and tool.differs_from_frozen(other) == (1, 1)


def test_every_field_of_a_result_is_compared(tool):
    result = {"doclang": "a", "truncated": False, "image_size": [1, 2], "new_tokens": 1}
    assert tool.difference(result, result | {"image_size": (1, 2)}) is None
    for change in ({"doclang": "a "}, {"truncated": True}, {"new_tokens": 2}, {"new_tokens": True}, {"x": 1}):
        assert next(iter(change)) in tool.difference(result, result | change)
    assert "truncated" in tool.difference(result, {"doclang": "a"})


BAD_EXPECTED = {
    "nothing to compare": lambda e: e.clear(),
    "no images": lambda e: e["convert"].update(images=[], results=[]),
    "a result too few": lambda e: e["transcribe"]["results"].pop(),
    "unknown section": lambda e: e.update(evaluate={}),
    "unknown option": lambda e: e["convert"]["options"].update(use_adapter=False),
    "no results": lambda e: e["convert"].pop("results"),
    "result type": lambda e: e["convert"].update(results=["<doclang>"]),
    "empty result": lambda e: e["convert"].update(results=[{}]),
    "adapter was off": lambda e: e["convert"]["results"][0].update(adapted=False),
}


@pytest.mark.parametrize("change", BAD_EXPECTED.values(), ids=BAD_EXPECTED)
def test_an_unusable_expected_file_fails_before_loading(
    tool, saved, base, expected_json, change, monkeypatch
):
    monkeypatch.setattr(GraniteDoclingV2Pipeline, "from_artifact", lambda *a, **k: pytest.fail("loaded"))
    assert check(tool, saved, base, expected_json, change) == 1


def test_a_refused_artifact_fails_the_check(tool, damaged, base, expected_json, capsys):
    flip_weights_byte(damaged)
    assert check(tool, damaged, base, expected_json, lambda e: None) == 1
    assert "sha256" in capsys.readouterr().out
