"""Stage a pinned Hugging Face snapshot under weights/<key>/ and write its DIMER manifest.

    python tools/stage_snapshot.py --variant 500m      # download and hash every kept file
    python tools/stage_snapshot.py --variant 2b        # weights from Hub metadata, rest downloaded

Every downloaded file is checked against the Hub's own record (LFS SHA-256, or the git blob id for plain
files) before it is hashed into the manifest. Pickle, ONNX and image files are left out of the manifest and
listed under ``excludedUpstream``. An existing manifest whose content would change is refused unless
``--replace-manifest`` is given.
No token is sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from granite_docling_v2_document_extraction_pipeline.pipeline import (
    MANIFEST_NAME,
    VARIANTS,
    WEIGHTS_FILE,
    Variant,
    _entry_path,
    _hub_download,
    _sha256,
    default_weights_dir,
    get_variant,
)

EXCLUDED_SUFFIXES = (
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
EXCLUDED_NAMES = (".gitattributes",)


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int
    lfs_sha256: str | None
    blob_id: str  # git blob id (SHA-1) of the file's content


def is_excluded(path: str) -> bool:
    return path.lower().endswith(EXCLUDED_SUFFIXES) or PurePosixPath(path).name in EXCLUDED_NAMES


def list_hub_files(variant: Variant) -> list[RepoFile]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(variant.model_id, revision=variant.revision, files_metadata=True, token=False)
    if info.sha != variant.revision:
        raise ValueError(f"Hub resolved {variant.revision} to {info.sha}")
    return [RepoFile(s.rfilename, s.size, s.lfs.sha256 if s.lfs else None, s.blob_id) for s in info.siblings]


def _git_blob_id(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_entry(root: Path, item: RepoFile) -> dict[str, Any]:
    """Hash a downloaded file and compare it with what the Hub recorded for it."""
    path = _entry_path(root, item.path)
    size = path.stat().st_size
    if size != item.size:
        raise ValueError(f"{item.path}: size {size} != Hub {item.size}")
    digest = _sha256(path)
    if item.lfs_sha256 is not None and digest != item.lfs_sha256:
        raise ValueError(f"{item.path}: sha256 {digest} != Hub {item.lfs_sha256}")
    if item.lfs_sha256 is None and _git_blob_id(path) != item.blob_id:
        raise ValueError(f"{item.path}: git blob id {_git_blob_id(path)} != Hub {item.blob_id}")
    return {"path": item.path, "bytes": size, "sha256": digest}


def stage(
    variant: Variant,
    root: Path,
    *,
    listing: Sequence[RepoFile],
    fetch: Callable[[str, Path], None],
    download_weights: bool = True,
    replace_manifest: bool = False,
) -> dict[str, Any]:
    """Fetch and hash the kept files, then write the manifest. Returns the manifest."""
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for item in sorted(listing, key=lambda f: f.path):
        if is_excluded(item.path):
            continue
        if item.path == WEIGHTS_FILE and not download_weights:
            if item.lfs_sha256 is None:
                raise ValueError(
                    f"{item.path}: the Hub gives no LFS SHA-256, so it cannot be recorded unfetched"
                )
            files.append({"path": item.path, "bytes": item.size, "sha256": item.lfs_sha256})
            continue
        target = _entry_path(root, item.path)
        fetched_now = not target.is_file()
        if fetched_now:
            fetch(item.path, root)
        try:
            files.append(_checked_entry(root, item))
        except ValueError:
            if fetched_now:  # a file that fails the Hub comparison must not block the next run
                target.unlink(missing_ok=True)
            raise
    if not any(entry["path"] == WEIGHTS_FILE for entry in files):
        raise ValueError(f"{variant.model_id}@{variant.revision} lists no {WEIGHTS_FILE}")
    manifest = {
        "format": "dimer_hf_snapshot",
        "formatVersion": 1,
        "modelKey": variant.key,
        "modelId": variant.model_id,
        "revision": variant.revision,
        "license": variant.license,
        "files": files,
        "excludedUpstream": [
            {"path": f.path, "bytes": f.size}
            for f in sorted(listing, key=lambda f: f.path)
            if is_excluded(f.path)
        ],
        "weightsFromHubMetadata": not download_weights,
        "totalBytes": sum(entry["bytes"] for entry in files),
    }
    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_file() and not replace_manifest:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise FileExistsError(
                f"{manifest_path} exists with different content; review the difference and pass "
                "--replace-manifest to overwrite it"
            )
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="500m")
    parser.add_argument(
        "--weights", choices=["download", "metadata"], help="default: download for 500m, metadata for 2b"
    )
    parser.add_argument(
        "--replace-manifest", action="store_true", help="overwrite a manifest whose content would differ"
    )
    args = parser.parse_args(argv)
    variant = get_variant(args.variant)
    download_weights = (args.weights or ("download" if variant.trainable else "metadata")) == "download"
    manifest = stage(
        variant,
        default_weights_dir(args.variant),
        listing=list_hub_files(variant),
        fetch=lambda relative, root: _hub_download(relative, root, variant),
        download_weights=download_weights,
        replace_manifest=args.replace_manifest,
    )
    count, total = len(manifest["files"]), manifest["totalBytes"]
    print(f"{variant.model_id}@{variant.revision}: {count} files, {total} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
