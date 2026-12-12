import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from granite_docling_v2_document_extraction_pipeline.pipeline import (
    MANIFEST_NAME,
    VARIANTS,
    WEIGHTS_FILE,
    Variant,
    default_weights_dir,
    stage_missing_files,
    verify_snapshot,
    weight_digest,
)

REPO = Path(__file__).resolve().parents[1]
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
V500 = VARIANTS["500m"]
V2B = VARIANTS["2b"]


def test_variants():
    assert VARIANTS["500m"].revision == "5c755096c2bda47ca448794fb842f758dd959a58"
    assert VARIANTS["2b"].revision == "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"
    assert VARIANTS["500m"].has_router and not VARIANTS["2b"].has_router
    assert VARIANTS["500m"].trainable and not VARIANTS["2b"].trainable


def test_identity_constants():
    assert set(VARIANTS) == {"500m", "2b"}
    for variant in VARIANTS.values():
        assert isinstance(variant, Variant)
        assert HEX40.match(variant.revision)
        assert variant.license == "apache-2.0"
    assert V500.model_id == "ibm-granite/granite-docling-v2-500m"
    assert V2B.model_id == "ibm-granite/granite-docling-v2-2b"
    assert default_weights_dir() == default_weights_dir("500m") == REPO / "weights" / V500.key
    assert default_weights_dir("2b") == REPO / "weights" / V2B.key
    assert V500.key != V2B.key


def test_variant_is_frozen():
    with pytest.raises(AttributeError):
        V500.revision = "0" * 40  # type: ignore[misc]


def test_unknown_variant_lists_the_valid_ones(tmp_path):
    for call in (
        lambda: default_weights_dir("7b"),
        lambda: verify_snapshot(tmp_path, variant="7b"),
        lambda: stage_missing_files(tmp_path, variant="7b"),
    ):
        with pytest.raises(ValueError, match=r"unknown variant '7b'.*'2b'.*'500m'"):
            call()


def flip_last_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))


def write_snapshot(root: Path, variant: Variant = V500, *, extra: dict | None = None) -> dict:
    """A small fake snapshot: two files, one of them named like the real weights file."""
    config = b'{"model_type": "granite_docling"}'
    weights = b"fake-safetensors-bytes" * 8
    (root / "config.json").write_bytes(config)
    (root / WEIGHTS_FILE).write_bytes(weights)
    manifest = {
        "format": "dimer_hf_snapshot",
        "formatVersion": 1,
        "modelKey": variant.key,
        "modelId": variant.model_id,
        "revision": variant.revision,
        "files": [
            {"path": "config.json", "bytes": len(config), "sha256": hashlib.sha256(config).hexdigest()},
            {"path": WEIGHTS_FILE, "bytes": len(weights), "sha256": hashlib.sha256(weights).hexdigest()},
        ],
        "totalBytes": len(config) + len(weights),
        **(extra or {}),
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def rewrite_manifest(root: Path, **changes) -> None:
    manifest = json.loads((root / MANIFEST_NAME).read_text("utf-8"))
    manifest.update(changes)
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def tiny_snapshot(tmp_path):
    write_snapshot(tmp_path)
    return tmp_path


def test_verify_snapshot_accepts_matching_manifest(tiny_snapshot):
    info = verify_snapshot(tiny_snapshot)
    assert info["revision"] == V500.revision
    assert info["model_id"] == V500.model_id
    assert info["files"] == 2


def test_one_changed_byte_is_refused(tiny_snapshot):
    flip_last_byte(tiny_snapshot / "model.safetensors")
    with pytest.raises(ValueError, match="model.safetensors: sha256"):
        verify_snapshot(tiny_snapshot)


def test_wrong_variant_manifest_is_refused(tiny_snapshot):
    with pytest.raises(ValueError, match="modelId"):
        verify_snapshot(tiny_snapshot, variant="2b")


def test_wrong_size_missing_file_and_revision_are_refused(tiny_snapshot):
    (tiny_snapshot / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match=r"config.json: size 2 != manifest"):
        verify_snapshot(tiny_snapshot)
    write_snapshot(tiny_snapshot)
    rewrite_manifest(tiny_snapshot, revision="0" * 40)
    with pytest.raises(ValueError, match="revision"):
        verify_snapshot(tiny_snapshot)
    write_snapshot(tiny_snapshot)
    (tiny_snapshot / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        verify_snapshot(tiny_snapshot)


def test_missing_manifest_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        verify_snapshot(tmp_path)


@pytest.mark.parametrize(
    "bad", ["../escape.txt", "/etc/passwd", "a/../../b", "C:/x/y", "..\\up", "\\escaped.txt", ".", "a:b"]
)
def test_manifest_paths_must_stay_inside_the_snapshot(tiny_snapshot, bad):
    manifest = json.loads((tiny_snapshot / MANIFEST_NAME).read_text("utf-8"))
    manifest["files"].append({"path": bad, "bytes": 1, "sha256": "0" * 64})
    (tiny_snapshot / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the snapshot"):
        verify_snapshot(tiny_snapshot)
    with pytest.raises(ValueError, match="outside the snapshot"):
        stage_missing_files(tiny_snapshot, allow_download=True, downloader=lambda *_: None)


def test_weight_digest_reads_the_manifest_entry(tiny_snapshot):
    assert weight_digest(tiny_snapshot) == hashlib.sha256(b"fake-safetensors-bytes" * 8).hexdigest()


def test_weight_digest_raises_when_manifest_or_entry_is_missing(tiny_snapshot, tmp_path_factory):
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        weight_digest(tmp_path_factory.mktemp("empty"))
    manifest = json.loads((tiny_snapshot / MANIFEST_NAME).read_text("utf-8"))
    manifest["files"] = [e for e in manifest["files"] if e["path"] != WEIGHTS_FILE]
    (tiny_snapshot / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"no entry for model.safetensors"):
        weight_digest(tiny_snapshot)


def test_stage_missing_files_fetches_only_absent_entries_then_verifies(tiny_snapshot):
    payload = (tiny_snapshot / WEIGHTS_FILE).read_bytes()
    (tiny_snapshot / WEIGHTS_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="allow_download=True"):
        stage_missing_files(tiny_snapshot)
    fetched = []

    def fake_download(relative_path, root):
        fetched.append(relative_path)
        (root / relative_path).write_bytes(payload)

    assert stage_missing_files(tiny_snapshot, allow_download=True, downloader=fake_download) == [WEIGHTS_FILE]
    assert fetched == [WEIGHTS_FILE]
    assert verify_snapshot(tiny_snapshot)["files"] == 2
    assert stage_missing_files(tiny_snapshot, allow_download=True, downloader=fake_download) == []


def test_stage_missing_files_refuses_foreign_manifest(tiny_snapshot):
    rewrite_manifest(tiny_snapshot, modelId="someone/else")
    with pytest.raises(ValueError, match="refusing to stage"):
        stage_missing_files(tiny_snapshot, allow_download=True, downloader=lambda *_: None)
    write_snapshot(tiny_snapshot, V2B)
    with pytest.raises(ValueError, match="refusing to stage"):
        stage_missing_files(tiny_snapshot, allow_download=True, downloader=lambda *_: None)  # 500m default
    write_snapshot(tiny_snapshot)
    rewrite_manifest(tiny_snapshot, revision="0" * 40)  # only the revision differs
    with pytest.raises(ValueError, match="refusing to stage"):
        stage_missing_files(tiny_snapshot, allow_download=True, downloader=lambda *_: None)


def test_two_b_manifest_stages_against_its_own_variant(tmp_path):
    write_snapshot(tmp_path, V2B)
    assert verify_snapshot(tmp_path, variant="2b")["model_id"] == V2B.model_id
    assert stage_missing_files(tmp_path, variant="2b") == []


def test_default_downloader_pins_variant_revision_and_sends_no_token(tmp_path, monkeypatch):
    import huggingface_hub

    seen = {}

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        seen.update(repo_id=repo_id, filename=filename, **kwargs)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    write_snapshot(tmp_path, V2B)
    (tmp_path / "config.json").unlink()
    assert stage_missing_files(tmp_path, variant="2b", allow_download=True) == ["config.json"]
    assert seen["repo_id"] == V2B.model_id
    assert seen["revision"] == V2B.revision
    assert seen["token"] is False
    assert seen["local_dir"] == str(tmp_path)
    assert seen["filename"] == "config.json"


# --- the committed manifests ---

FORBIDDEN_SUFFIXES = (
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".pkl",
    ".pickle",
    ".onnx",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
)


@pytest.mark.parametrize("name", ["500m", "2b"])
def test_committed_manifest_is_well_formed(name):
    variant = VARIANTS[name]
    manifest_path = default_weights_dir(name) / MANIFEST_NAME
    assert manifest_path.is_file(), manifest_path
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["modelId"] == variant.model_id
    assert manifest["revision"] == variant.revision
    assert manifest["modelKey"] == variant.key
    paths = [e["path"] for e in manifest["files"]]
    assert paths == sorted(paths) and len(set(paths)) == len(paths)
    assert WEIGHTS_FILE in paths
    assert not [p for p in paths if p.lower().endswith(FORBIDDEN_SUFFIXES)]
    assert all(HEX64.match(e["sha256"]) and e["bytes"] > 0 for e in manifest["files"])
    assert manifest["totalBytes"] == sum(e["bytes"] for e in manifest["files"])
    assert weight_digest(default_weights_dir(name)) == next(
        e["sha256"] for e in manifest["files"] if e["path"] == WEIGHTS_FILE
    )


def test_committed_weight_entries_match_the_hub_metadata():
    entries = {}
    for name in ("500m", "2b"):
        manifest = json.loads((default_weights_dir(name) / MANIFEST_NAME).read_text("utf-8"))
        entries[name] = next(e for e in manifest["files"] if e["path"] == WEIGHTS_FILE)
    assert entries["500m"]["bytes"] == 1_153_217_716
    assert entries["500m"]["sha256"] == "eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338"
    assert entries["2b"]["bytes"] == 5_367_138_000
    assert entries["2b"]["sha256"] == "c2b92b0eb8d8d94b839f186d4fc6a622dca4e512ca893b5b191439db56cb86a3"


@pytest.mark.parametrize("name", ["500m", "2b"])
def test_committed_small_files_verify_without_the_weights(name):
    """CI has no weights: every other manifest entry must be present, correct and the right size."""
    root = default_weights_dir(name)
    manifest = json.loads((root / MANIFEST_NAME).read_text("utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == WEIGHTS_FILE:
            continue
        data = (root / entry["path"]).read_bytes()
        assert len(data) == entry["bytes"], entry["path"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]


def test_real_500m_snapshot_verifies():
    root = default_weights_dir("500m")
    if not (root / WEIGHTS_FILE).is_file():
        pytest.skip("500M weights are not staged here (git-ignored; CI has none)")
    info = verify_snapshot()
    assert info["model_id"] == V500.model_id and info["revision"] == V500.revision


# --- tools/stage_snapshot.py ---


def load_tool():
    spec = importlib.util.spec_from_file_location("stage_snapshot", REPO / "tools" / "stage_snapshot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FakeHub:
    """A tiny repository listing: two small files, one LFS weights file, one image, one pickle."""

    def __init__(self, tool, *, weights=b"W" * 64):
        self.files = {
            "config.json": b'{"a": 1}',
            "README.md": b"# card\n",
            "model.safetensors": weights,
            "assets/pic.png": b"\x89PNG",
            "legacy.bin": b"pickle",
        }
        self.fetched = []
        self.listing = [
            tool.RepoFile(
                path=path,
                size=len(data),
                lfs_sha256=hashlib.sha256(data).hexdigest()
                if path in {"model.safetensors", "assets/pic.png"}
                else None,
                blob_id=git_blob_id(data),
            )
            for path, data in self.files.items()
        ]

    def fetch(self, relative_path, root):
        self.fetched.append(relative_path)
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[relative_path])


def test_tool_stages_a_variant_and_writes_a_manifest(tmp_path):
    tool = load_tool()
    hub = FakeHub(tool)
    manifest = tool.stage(V500, tmp_path, listing=hub.listing, fetch=hub.fetch)
    assert [e["path"] for e in manifest["files"]] == ["README.md", "config.json", "model.safetensors"]
    assert sorted(hub.fetched) == ["README.md", "config.json", "model.safetensors"]
    excluded = {e["path"] for e in manifest["excludedUpstream"]}
    assert excluded == {"assets/pic.png", "legacy.bin"}
    assert verify_snapshot(tmp_path)["files"] == 3
    assert weight_digest(tmp_path) == hashlib.sha256(hub.files["model.safetensors"]).hexdigest()


def test_tool_takes_the_two_b_weights_from_hub_metadata_without_downloading_them(tmp_path):
    tool = load_tool()
    hub = FakeHub(tool)
    manifest = tool.stage(V2B, tmp_path, listing=hub.listing, fetch=hub.fetch, download_weights=False)
    assert "model.safetensors" not in hub.fetched
    entry = next(e for e in manifest["files"] if e["path"] == "model.safetensors")
    assert entry["bytes"] == 64 and entry["sha256"] == hashlib.sha256(b"W" * 64).hexdigest()
    assert not (tmp_path / "model.safetensors").exists()
    assert manifest["weightsFromHubMetadata"] is True


def test_tool_refuses_a_downloaded_file_that_disagrees_with_the_hub(tmp_path):
    tool = load_tool()
    hub = FakeHub(tool)
    hub.files["model.safetensors"] = b"X" * 64  # the bytes served differ from the listed LFS digest
    listing = hub.listing
    listing[2] = tool.RepoFile(
        "model.safetensors", 64, hashlib.sha256(b"W" * 64).hexdigest(), listing[2].blob_id
    )
    with pytest.raises(ValueError, match=r"model.safetensors: sha256 .* != Hub"):
        tool.stage(V500, tmp_path, listing=listing, fetch=hub.fetch)
    assert not (tmp_path / MANIFEST_NAME).exists()
    assert not (tmp_path / "model.safetensors").exists()  # the file this run fetched is removed again


def test_tool_keeps_a_file_that_was_there_before_the_run(tmp_path):
    tool = load_tool()
    hub = FakeHub(tool)
    (tmp_path / "config.json").write_bytes(b"not what the Hub has")
    with pytest.raises(ValueError, match=r"config.json: size"):
        tool.stage(V500, tmp_path, listing=hub.listing, fetch=hub.fetch)
    assert (tmp_path / "config.json").read_bytes() == b"not what the Hub has"


def test_tool_refuses_to_overwrite_a_different_manifest_unless_told(tmp_path):
    tool = load_tool()
    hub = FakeHub(tool)
    tool.stage(V500, tmp_path, listing=hub.listing, fetch=hub.fetch)
    original = (tmp_path / MANIFEST_NAME).read_bytes()
    tool.stage(V500, tmp_path, listing=hub.listing, fetch=hub.fetch)  # identical content: fine
    assert (tmp_path / MANIFEST_NAME).read_bytes() == original

    changed = FakeHub(tool)
    changed.files["config.json"] = b'{"a": 2}'
    changed.listing[0] = tool.RepoFile("config.json", 8, None, git_blob_id(changed.files["config.json"]))
    (tmp_path / "config.json").unlink()  # a stale local file is refused as a mismatch, not silently replaced
    with pytest.raises(FileExistsError, match="replace-manifest"):
        tool.stage(V500, tmp_path, listing=changed.listing, fetch=changed.fetch)
    assert (tmp_path / MANIFEST_NAME).read_bytes() == original
    tool.stage(V500, tmp_path, listing=changed.listing, fetch=changed.fetch, replace_manifest=True)
    assert (tmp_path / MANIFEST_NAME).read_bytes() != original


# --- completeness, unlisted files, escaping links, malformed manifests ---


def test_manifest_without_the_weights_entry_is_refused(tiny_snapshot):
    rewrite_manifest(tiny_snapshot, files=[])
    with pytest.raises(ValueError, match="model.safetensors is not listed"):
        verify_snapshot(tiny_snapshot)
    rewrite_manifest(tiny_snapshot, files=[{"path": "config.json", "bytes": 1, "sha256": "0" * 64}])
    with pytest.raises(ValueError, match="model.safetensors is not listed"):
        verify_snapshot(tiny_snapshot)


@pytest.mark.parametrize(
    "extra", ["pytorch_model.bin", "adapter_config.json", "sub/deeper/added_tokens.json"]
)
def test_unlisted_file_is_refused_and_named(tiny_snapshot, extra):
    target = tiny_snapshot / extra
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"not in the manifest.*" + re.escape(Path(extra).name)):
        verify_snapshot(tiny_snapshot)


def test_hub_cache_folder_is_allowed(tiny_snapshot):
    cache = tiny_snapshot / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "config.json.metadata").write_bytes(b"x")
    assert verify_snapshot(tiny_snapshot)["files"] == 2


def test_a_link_leading_out_of_the_snapshot_is_refused(tmp_path):
    root, outside = tmp_path / "snap", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "f.txt").write_bytes(b"x")
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links cannot be created here")
    write_snapshot(root)
    manifest = json.loads((root / MANIFEST_NAME).read_text("utf-8"))
    manifest["files"].append({"path": "link/f.txt", "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()})
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the snapshot"):
        verify_snapshot(root)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "not a JSON object"),
        ('{"modelId": "x"}', "no 'files' list"),
        ('{"files": {}}', "no 'files' list"),
        ('{"files": [{"path": "a", "bytes": 1}]}', "sha256"),
        ('{"files": [{"bytes": 1, "sha256": "0"}]}', "path"),
        ('{"files": [{"path": "a", "sha256": "0"}]}', "bytes"),
        ('{"files": ["a"]}', "entry"),
    ],
)
def test_malformed_manifest_is_a_clear_value_error(tmp_path, text, problem):
    (tmp_path / MANIFEST_NAME).write_text(text, encoding="utf-8")
    for call in (
        lambda: verify_snapshot(tmp_path),
        lambda: stage_missing_files(tmp_path),
        lambda: weight_digest(tmp_path),
    ):
        with pytest.raises(ValueError, match=re.escape(MANIFEST_NAME) + ".*" + problem):
            call()


def test_size_and_digest_errors_say_how_to_recover(tiny_snapshot):
    flip_last_byte(tiny_snapshot / WEIGHTS_FILE)
    with pytest.raises(ValueError, match=r"model.safetensors: sha256 .*delete the file and stage it again"):
        verify_snapshot(tiny_snapshot)
    (tiny_snapshot / WEIGHTS_FILE).write_bytes(b"short")
    with pytest.raises(
        ValueError, match=r"model.safetensors: size 5 != manifest .*delete the file and stage"
    ):
        verify_snapshot(tiny_snapshot)
