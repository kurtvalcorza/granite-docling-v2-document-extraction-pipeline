"""Verified weight snapshots, model loading, page conversion, line transcription and fine-tuning.

Importing this module loads no model library. torch, transformers and ``huggingface_hub`` are imported only
inside the functions that use them.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import ExifTags, Image

from granite_docling_v2_document_extraction_pipeline import adaptation, artifact
from granite_docling_v2_document_extraction_pipeline.doclang import (
    build_prompt,
    clean_output,
    doclang_to_text,
    export_document,
)

if TYPE_CHECKING:
    import torch

    from granite_docling_v2_document_extraction_pipeline.pages import Page

MANIFEST_NAME = "dimer-base-manifest.json"
WEIGHTS_FILE = "model.safetensors"
REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTES = ("auto", "coarse", "fine")
PAGE_TOKENS = 4096  # token budget of `convert`
LINE_TOKENS = 192  # token budget of `transcribe`
LINE_BATCH = 8  # images that `transcribe` decodes together
# What undoes each EXIF orientation; 1 means upright.
_EXIF_TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


@dataclass(frozen=True)
class Variant:
    """One pinned upstream checkpoint."""

    key: str  # folder under weights/ and the manifest's modelKey
    model_id: str
    revision: str
    license: str
    has_router: bool  # the density router exists on the 500M only
    trainable: bool  # only the 500M is adapted


VARIANTS: dict[str, Variant] = {
    "500m": Variant(
        key="granite-docling-v2-500m",
        model_id="ibm-granite/granite-docling-v2-500m",
        revision="5c755096c2bda47ca448794fb842f758dd959a58",
        license="apache-2.0",
        has_router=True,
        trainable=True,
    ),
    "2b": Variant(
        key="granite-docling-v2-2b",
        model_id="ibm-granite/granite-docling-v2-2b",
        revision="1188de9c73d1944d15bbd03ea8691fffe9d1ac09",
        license="apache-2.0",
        has_router=False,
        trainable=False,
    ),
}


def get_variant(name: str) -> Variant:
    try:
        return VARIANTS[name]
    except (KeyError, TypeError):
        valid = ", ".join(repr(key) for key in sorted(VARIANTS))
        raise ValueError(f"unknown variant {name!r}; valid variants: {valid}") from None


def default_weights_dir(variant: str = "500m") -> Path:
    return REPO_ROOT / "weights" / get_variant(variant).key


_REPAIR = "delete the file and stage it again (stage_missing_files does not replace existing files)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(root: Path) -> dict[str, Any]:
    """The parsed manifest; raises ValueError naming the file when it is not a usable manifest."""
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:  # includes UnicodeDecodeError and JSONDecodeError
        raise ValueError(f"{manifest_path} is not valid JSON: {error}") from None
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} is not a JSON object")
    if not isinstance(manifest.get("files"), list):
        raise ValueError(f"{manifest_path} has no 'files' list")
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError(f"{manifest_path} has a files entry that is not an object: {entry!r}")
        for field, kind in (("path", str), ("bytes", int), ("sha256", str)):
            if not isinstance(entry.get(field), kind):
                raise ValueError(f"{manifest_path} has a files entry without a valid {field!r}: {entry!r}")
    return manifest


def _entry_path(root: Path, relative: str) -> Path:
    """The file an entry names; refuses a path that is not strictly inside the snapshot directory."""
    if not relative or "\\" in relative or ":" in relative:
        raise ValueError(f"manifest path {relative!r} is outside the snapshot directory")
    base = root.resolve()
    if base not in (root / relative).resolve().parents:
        raise ValueError(f"manifest path {relative!r} is outside the snapshot directory")
    return root / relative


def _unlisted_files(root: Path, listed: set[str]) -> list[str]:
    """Files under root that the manifest does not list; the manifest itself and .cache/ are allowed."""
    found = []
    for folder, dirs, files in os.walk(root):
        here = Path(folder).relative_to(root)
        if here == Path("."):
            dirs[:] = [d for d in dirs if d != ".cache"]
        found += [(here / name).as_posix() for name in files]
        found += [(here / name).as_posix() for name in dirs if (Path(folder) / name).is_symlink()]
    return sorted(set(found) - listed - {MANIFEST_NAME})


def verify_snapshot(path: str | Path | None = None, *, variant: str = "500m") -> dict[str, Any]:
    """Check a local snapshot against its DIMER manifest; raise naming the first mismatch."""
    pinned = get_variant(variant)
    root = Path(path) if path is not None else default_weights_dir(variant)
    manifest = _read_manifest(root)
    if manifest.get("modelId") != pinned.model_id:
        raise ValueError(f"manifest modelId {manifest.get('modelId')!r} != {pinned.model_id!r}")
    if manifest.get("revision") != pinned.revision:
        raise ValueError(f"manifest revision {manifest.get('revision')!r} != {pinned.revision!r}")
    listed = {entry["path"] for entry in manifest["files"]}
    if WEIGHTS_FILE not in listed:
        raise ValueError(f"manifest lists no weights file: {WEIGHTS_FILE} is not listed")
    for entry in manifest["files"]:
        file_path = _entry_path(root, entry["path"])
        if not file_path.is_file():
            raise FileNotFoundError(f"snapshot file missing: {file_path}")
        size = file_path.stat().st_size
        if size != entry["bytes"]:
            raise ValueError(f"{entry['path']}: size {size} != manifest {entry['bytes']}; {_REPAIR}")
        digest = _sha256(file_path)
        if digest != entry["sha256"]:
            raise ValueError(f"{entry['path']}: sha256 {digest} != manifest {entry['sha256']}; {_REPAIR}")
    extra = _unlisted_files(root, listed)
    if extra:
        raise ValueError(f"files in {root} that are not in the manifest: {extra}")
    return {
        "path": str(root),
        "model_id": manifest["modelId"],
        "revision": manifest["revision"],
        "files": len(manifest["files"]),
        "total_bytes": manifest.get("totalBytes"),
    }


def weight_digest(root: Path) -> str:
    """The manifest's SHA-256 for the weights file; raises when the manifest or its entry is missing."""
    entries = _read_manifest(Path(root)).get("files", [])
    for entry in entries:
        if entry["path"] == WEIGHTS_FILE:
            return entry["sha256"]
    raise ValueError(f"manifest in {root} has no entry for {WEIGHTS_FILE}")


def _hub_download(relative_path: str, root: Path, variant: Variant) -> None:
    """Fetch one manifest-listed file at the variant's pinned revision into the snapshot directory."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        variant.model_id, relative_path, revision=variant.revision, local_dir=str(root), token=False
    )


def stage_missing_files(
    path: str | Path | None = None,
    *,
    variant: str = "500m",
    allow_download: bool = False,
    downloader: Callable[[str, Path], None] | None = None,
) -> list[str]:
    """Fetch manifest-listed files that are absent locally (a fresh clone commits the manifest and the small
    files but git-ignores the weights). Returns the relative paths fetched; `verify_snapshot` still runs
    after."""
    pinned = get_variant(variant)
    root = Path(path) if path is not None else default_weights_dir(variant)
    manifest = _read_manifest(root)
    if manifest.get("modelId") != pinned.model_id or manifest.get("revision") != pinned.revision:
        raise ValueError(
            f"manifest names {manifest.get('modelId')}@{manifest.get('revision')}, "
            f"package pins {pinned.model_id}@{pinned.revision}; refusing to stage"
        )
    missing = [e["path"] for e in manifest["files"] if not _entry_path(root, e["path"]).is_file()]
    if not missing:
        return []
    if not allow_download:
        raise FileNotFoundError(
            f"snapshot at {root} is missing {missing}; "
            f"pass allow_download=True to fetch them at {pinned.revision}"
        )
    fetch = downloader or (lambda relative, target: _hub_download(relative, target, pinned))
    for relative_path in missing:
        fetch(relative_path, root)
    return missing


# --- requests and images ---


def _check_positive_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _check_route(route: object, has_router: bool) -> None:
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, got {route!r}")
    if route != "auto" and not has_router:
        raise ValueError(f"route {route!r} cannot be forced: this model has one route only; use 'auto'")


def check_request(*, variant: str, tasks: Sequence[str] | None, route: str, max_new_tokens: int) -> str:
    """The prompt for a valid request; raises ValueError for anything the model does not support."""
    pinned = get_variant(variant)
    _check_route(route, pinned.has_router)
    _check_positive_int("max_new_tokens", max_new_tokens)
    return build_prompt(tasks)


def prepare_image(image: Image.Image) -> Image.Image:
    """A new RGB image that looks as a viewer shows the original: rotated by its EXIF tag, on white."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"expected a PIL image, got {type(image).__name__}; open files with PIL.Image.open")
    if 0 in image.size:
        raise ValueError(f"the image has no pixels: its size is {image.size}")
    shown = _upright_copy(image)
    if shown.mode in {"I", "F"} or shown.mode.startswith("I;16"):
        return _deep_grey_to_rgb(shown)
    if shown.has_transparency_data:
        canvas = Image.new("RGBA", shown.size, "white")
        canvas.alpha_composite(shown.convert("RGBA"))
        shown = canvas
    return shown.convert("RGB")


def _upright_copy(image: Image.Image) -> Image.Image:
    """A copy rotated by its EXIF tag, or as stored when the EXIF block cannot be read."""
    image.load()  # first, so that an error below can only come from the EXIF block
    try:
        turn = _EXIF_TURNS.get(image.getexif().get(ExifTags.Base.Orientation))
    except (SyntaxError, struct.error, ValueError):
        turn = None
    # Not ImageOps.exif_transpose: it writes the EXIF block again, which fails when another tag is damaged.
    upright = image.copy() if turn is None else image.transpose(turn)
    # The rotation is done, and a damaged block must not be passed on.
    for name in ("exif", "Raw profile type exif"):
        upright.info.pop(name, None)
    return upright


def _deep_grey_to_rgb(image: Image.Image) -> Image.Image:
    """Scale 16-bit grey to 8 bits. Pillow's own conversion clips it, which turns nearly every grey white.

    Pillow also uses mode "I" for some 16-bit files. An "I" image without values above 255 is taken as 8-bit.
    Values outside 16 bits are refused, and so is mode "F", whose range is unknown.
    """
    import numpy as np

    values = np.asarray(image)
    if image.mode == "F" or values.min() < 0 or values.max() > 65535:
        raise ValueError(
            f"cannot tell the grey range of this image (mode {image.mode!r}, values {values.min()} to "
            f"{values.max()}); convert the image to 8-bit first"
        )
    scale = 1 if image.mode == "I" and values.max() <= 255 else 257
    grey = np.clip(np.rint(values / scale), 0, 255).astype(np.uint8)
    if "transparency" in image.info:  # the one grey value that is transparent
        grey[values == image.info["transparency"]] = 255
    return Image.fromarray(grey).convert("RGB")


def _prepare_images(images: Iterable[Image.Image]) -> list[Image.Image]:
    if isinstance(images, (Image.Image, str, bytes)) or not isinstance(images, Iterable):
        raise TypeError(f"images must be a list of PIL images, got {type(images).__name__}")
    prepared = []
    for index, image in enumerate(images):
        try:
            prepared.append(prepare_image(image))
        except (TypeError, ValueError) as error:
            kind = TypeError if isinstance(error, TypeError) else ValueError
            raise kind(f"images[{index}]: {error}") from error
        except OSError as error:  # a damaged file
            raise type(error)(f"images[{index}]: {error}") from error
    return prepared


# --- model calls ---


@dataclass
class Encoded:
    """One prompt with its image features. `input_ids` has the image tokens of the route that was taken."""

    input_ids: torch.Tensor  # one dimension, on the CPU
    fine: bool
    pooled: torch.Tensor
    deepstack: list[torch.Tensor]  # one per decoder layer that gets image features


def encode(model, processor, image: Image.Image, prompt: str, route: str = "auto") -> Encoded:
    """Run the vision encoder once on a prepared image. With "auto" the density router picks the route, or
    the coarse route is taken when the model has no router."""
    import torch

    has_router = model.model.density_router is not None
    _check_route(route, has_router)
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    inputs = processor(images=image, text=text, return_tensors="pt")
    with torch.no_grad():
        output = model.model.get_image_features(
            inputs["pixel_values"].to(model.device),
            inputs["pixel_attention_mask"].to(model.device),
            fine_route="auto" if route == "auto" and has_router else route == "fine",
            return_dict=True,
        )
    fine = bool(output.fine_route_mask[0])
    input_ids = inputs["input_ids"][0]
    if fine:  # the processor wrote the coarse prompt; the fine route has four times as many image tokens
        input_ids = input_ids.repeat_interleave(torch.where(input_ids == model.config.image_token_id, 4, 1))
    return Encoded(
        input_ids=input_ids,
        fine=fine,
        pooled=output.pooler_output[0],
        deepstack=[layer[0] for layer in output.deepstack_features],
    )


def feature_batch(items: Sequence[Encoded], device: torch.device) -> dict[str, Any]:
    """The model's `mm_encoder_outputs` for a batch. Each item keeps its own route."""
    import torch
    from transformers.models.granite_docling.modeling_granite_docling import GraniteDoclingImageFeaturesOutput

    return {
        "image": GraniteDoclingImageFeaturesOutput(
            pooler_output=tuple(item.pooled.to(device) for item in items),
            deepstack_features=[
                tuple(features.to(device) for features in layer)
                for layer in zip(*(item.deepstack for item in items), strict=True)
            ],
            fine_route_mask=torch.tensor([item.fine for item in items], device=device),
        )
    }


def left_pad(
    sequences: Sequence[torch.Tensor], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids and attention mask of a batch, with the padding on the left."""
    import torch

    longest = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, sequence in enumerate(sequences):
        ids[row, longest - len(sequence) :] = sequence
        mask[row, longest - len(sequence) :] = 1
    return ids.to(device), mask.to(device)


def generate(model, processor, items: Sequence[Encoded], max_new_tokens: int) -> list[tuple[list[int], bool]]:
    """Greedy decoding of one batch: for each item its new tokens, without the end token and the padding after
    it, and whether the model wrote the end token."""
    import torch

    ids, mask = left_pad([item.input_ids for item in items], model.config.pad_token_id, model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=ids,
            attention_mask=mask,
            mm_encoder_outputs=feature_batch(items, model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    end = processor.tokenizer.eos_token_id
    rows = output[:, ids.shape[1] :].tolist()
    return [(row[: row.index(end)], True) if end in row else (row, False) for row in rows]


# --- the pipeline ---


class GraniteDoclingV2Pipeline:
    """Converts page images to DocLang and transcribes handwritten lines.

    `adapter` describes the loaded adapter (see `adapt`); it is None while the model is the original one.
    `model` is always the base model. The LoRA layers of an adapter sit inside it, and `_peft` is the PEFT
    wrapper around it that can switch them off. While a request decodes with the adapter, it is merged into
    the decoder weights, which is faster; the original weights are put back afterwards, bit for bit.
    `weight_sha256` is the digest of the verified weights file, or None when the model came from elsewhere.
    """

    def __init__(self, model, processor, variant: str = "500m") -> None:
        get_variant(variant)
        self.model = model
        self.processor = processor
        self.variant = variant
        self.weight_sha256: str | None = None
        self.adapter: dict[str, Any] | None = None
        self._peft = None

    @property
    def device(self) -> torch.device:
        return self.model.device

    @classmethod
    def from_pretrained(
        cls,
        device: str | torch.device | None = None,
        weights_dir: str | Path | None = None,
        allow_download: bool = False,
        variant: str = "500m",
    ) -> GraniteDoclingV2Pipeline:
        """Load a snapshot in float32 after checking every file against its manifest.

        Missing files are fetched at the pinned revision only with `allow_download=True`; otherwise they are
        an error. `device=None` means CUDA when available, otherwise the CPU.
        """
        root = Path(weights_dir) if weights_dir is not None else default_weights_dir(variant)
        stage_missing_files(root, variant=variant, allow_download=allow_download)
        verify_snapshot(root, variant=variant)

        import torch
        from transformers import AutoProcessor, GraniteDoclingForConditionalGeneration

        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        local = {"local_files_only": True, "trust_remote_code": False}
        processor = AutoProcessor.from_pretrained(root, **local)
        model = GraniteDoclingForConditionalGeneration.from_pretrained(
            root, dtype=torch.float32, use_safetensors=True, **local
        )
        pipe = cls(model.to(target).eval().requires_grad_(False), processor, variant)
        pipe.weight_sha256 = weight_digest(root)
        return pipe

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        weights_dir: str | Path | None = None,
        allow_download: bool = False,
    ) -> GraniteDoclingV2Pipeline:
        """Load the original model together with an adapter that `save_artifact` wrote.

        The folder is checked first (see `artifact.verify_artifact`, also for what the digests do not prove).
        Then the base snapshot is verified and loaded as in `from_pretrained`, which takes the same arguments,
        and its weights must be the ones the adapter was made for. `adapter` is again the record of `adapt`.
        Anything wrong with the folder is a `ValueError`.
        """
        return artifact.load(
            cls, artifact_dir, device=device, weights_dir=weights_dir, allow_download=allow_download
        )

    def convert(
        self,
        image: Image.Image,
        *,
        tasks: Sequence[str] | None = None,
        route: str = "auto",
        max_new_tokens: int = PAGE_TOKENS,
        use_adapter: bool = True,
    ) -> dict[str, Any]:
        """Convert one page image. `tasks` limits the output to the named elements (see `doclang.TASKS`).

        The result holds the raw `doclang`, its plain `text`, the `prompt`, the `route` taken ("coarse" or
        "fine"), `image_size` as (width, height) after rotation, `model_id`, `model_revision`, `adapted`, and
        `new_tokens`, which does not count the end token. `ended` is true when the model wrote its end token;
        `truncated` is true when the token budget ran out first.
        """
        prompt = check_request(variant=self.variant, tasks=tasks, route=route, max_new_tokens=max_new_tokens)
        return self._convert_prepared([prepare_image(image)], prompt, route, max_new_tokens, use_adapter)[0]

    def convert_batch(
        self,
        images: Iterable[Image.Image],
        *,
        tasks: Sequence[str] | None = None,
        route: str = "auto",
        max_new_tokens: int = PAGE_TOKENS,
        batch_size: int = 1,
        use_adapter: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert images `batch_size` at a time. Returns what `convert` returns, in input order.

        All images are checked before any model work, so an RGB copy of each is in memory during the call.
        """
        prompt = check_request(variant=self.variant, tasks=tasks, route=route, max_new_tokens=max_new_tokens)
        _check_positive_int("batch_size", batch_size)
        prepared = _prepare_images(images)
        results = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            results += self._convert_prepared(batch, prompt, route, max_new_tokens, use_adapter)
        return results

    def transcribe(
        self,
        images: Iterable[Image.Image],
        *,
        max_new_tokens: int = LINE_TOKENS,
        batch_size: int = LINE_BATCH,
        use_adapter: bool = True,
    ) -> list[dict[str, Any]]:
        """Read images of single text lines with the text-only prompt. Returns the same as `convert_batch`."""
        return self.convert_batch(
            images,
            tasks=["ocr"],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_adapter=use_adapter,
        )

    def evaluate(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = LINE_BATCH,
        max_new_tokens: int = LINE_TOKENS,
        use_adapter: bool = True,
    ) -> dict[str, Any]:
        """Transcribe handwritten lines and score the text of each result against the record's transcript.

        The records are checked first (`samples.validate_dataset`), so a bad one is refused before any model
        work. One record is enough. Returns what `metrics.ocr_metrics` returns plus `hypotheses` (the `text`
        of each result), `truncated` (how many ran out of tokens), `mean_hypothesis_chars` (after whitespace
        is collapsed, as scored) and `adapted`.
        """
        from granite_docling_v2_document_extraction_pipeline.metrics import ocr_metrics
        from granite_docling_v2_document_extraction_pipeline.samples import validate_dataset

        checked = validate_dataset(records, min_records=1)["records"]
        results = self.transcribe(
            [record["image"] for record in checked],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_adapter=use_adapter,
        )
        hypotheses = [result["text"] for result in results]
        scored = ocr_metrics(hypotheses, checked)
        scored.update(
            hypotheses=hypotheses,
            truncated=sum(result["truncated"] for result in results),
            mean_hypothesis_chars=scored["hyp_chars"] / scored["n"],
            adapted=bool(use_adapter and self.adapter is not None),
        )
        return scored

    def adapt(
        self,
        train: Sequence[Mapping[str, Any]],
        val: Sequence[Mapping[str, Any]],
        *,
        pages: Mapping[str, Sequence[Page]] | None = None,
        real_pages: Mapping[str, Sequence[Page]] | None = None,
        epochs: int = adaptation.EPOCHS,
        lr: float = adaptation.LEARNING_RATE,
        seed: int = 42,
        progress: Callable[[dict[str, Any]], object] | None = None,
    ) -> dict[str, Any]:
        """Fine-tune the decoder on handwritten lines with LoRA, and load the resulting adapter.

        `train` and `val` are line records as `samples.validate_dataset` takes them. `pages` has the shape of
        `pages.build_rendered_pages()` and `real_pages` that of `pages.fetch_real_pages()`, which are also the
        defaults. Their `train` pages are trained on, and their `validation` pages decide whether page
        conversion survived. The `replay` pages of `real_pages`, when it has that split, are trained on too,
        with the frozen model's own output as the target (see `adaptation.replay_targets`). A `test` split is
        not read.

        Returns a record that can be written as JSON, and keeps a copy in `adapter`: `settings`, `data` (how
        many lines and pages), `history` (per epoch `loss_lines`, `loss_pages`, `val_cer` and `seconds`; epoch
        0 is the untuned model), `selected_epoch`, `retention` (`passed`, and under `checked` the
        `metrics.retention_report` of each epoch that was checked, in that order), `sample_digest` (over the
        training and validation lines together), `page_digest`, `replay` (the ids of the replay pages that
        were used and of those that were dropped, and `targets_sha256` over their targets; None without replay
        pages) and `seconds`.

        `progress` is called with a small dict. Its `stage` is one of:

        - `"encode"`, with the number of `images`, before the vision encoder runs;
        - `"replay"`, with the numbers of `pages` used and `dropped`, after the frozen model converted the
          replay pages (only with replay pages);
        - `"score"`, with the numbers of `lines` and `pages`, before the untuned model is scored;
        - `"epoch"`, with `epochs` and the entry of `history`, at the end of every epoch from 0 on;
        - `"retention"`, with `epoch` and `passed`, after the pages of an epoch were checked.

        A request that cannot work is refused with a `ValueError` before the model is touched, so a loaded
        adapter stays. Otherwise the run starts from the original model, and after any error or interruption,
        also one in `progress`, the pipeline holds the original model without an adapter.
        """
        data = adaptation.check_data(
            self.variant, train, val, pages, real_pages, epochs=epochs, lr=lr, seed=seed, progress=progress
        )
        adaptation.check_targets(self.processor, data.train)
        self.remove_adapter()
        try:
            record = adaptation.run(self, data, epochs=epochs, lr=lr, seed=seed, progress=progress)
            self.adapter = copy.deepcopy(record)
        except BaseException as error:  # a KeyboardInterrupt too
            self.remove_adapter()
            adaptation.release_frames(error)  # before the memory is given back below
            raise
        finally:
            adaptation.free_memory()
        return record

    def remove_adapter(self) -> None:
        """Go back to the original model. Without an adapter this changes nothing."""
        self.adapter = None
        adaptation.detach_lora(self.model)
        self._peft = None
        self.model.eval().requires_grad_(False)

    def adapter_snapshot(self) -> dict[str, Any] | None:
        """A copy of the loaded adapter, for `restore_adapter`, or None without an adapter.

        It holds the record of `adapt` and the LoRA weights in CPU memory (about 28 MB for the 500M), so a
        second adapter can be trained on the same model and the first put back afterwards without a second
        model.
        """
        if self.adapter is None:
            return None
        return {"record": copy.deepcopy(self.adapter), "weights": adaptation.lora_state(self.model)}

    def restore_adapter(self, snapshot: Mapping[str, Any] | None) -> None:
        """Load an `adapter_snapshot` again, in place of any adapter; None leaves the original model.

        The adapter is then the same bits as when the snapshot was taken. A snapshot whose weights differ in
        name, shape or dtype from this model's LoRA weights, or whose record lacks or adds a key of the record
        `adapt` returns, is refused with a `ValueError`. After an error the pipeline holds the original model
        without an adapter.
        """
        self.remove_adapter()
        if snapshot is None:
            return
        try:
            self._peft = adaptation.attach_lora(self.model, seed=0)  # every first value is replaced
            weights, record = snapshot["weights"], snapshot["record"]
            if not isinstance(record, Mapping) or set(record) != adaptation.RECORD_KEYS:
                raise ValueError(
                    "the snapshot's record is not one of `adapt`: it needs the keys "
                    f"{sorted(adaptation.RECORD_KEYS)}"
                )
            expected = {name: p for name, p in self.model.named_parameters() if ".lora_" in name}
            if set(weights) != set(expected):
                raise ValueError("the snapshot does not hold the LoRA weights of this model")
            for name, parameter in expected.items():
                value = weights[name]
                if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
                    raise ValueError(
                        f"the snapshot's {name} is {value.dtype} {tuple(value.shape)}, the model's "
                        f"{parameter.dtype} {tuple(parameter.shape)}"
                    )
            adaptation.load_lora_state(self.model, weights)
            self.model.eval().requires_grad_(False)
            self.adapter = copy.deepcopy(dict(record))
        except BaseException:
            self.remove_adapter()
            raise

    def save_artifact(self, output_dir: str | Path, *, results: Mapping[str, Any] | None = None) -> Path:
        """Write the loaded adapter to a new folder, for `from_artifact`. Returns the folder.

        It holds the LoRA weights, the PEFT configuration and a manifest with the base model, the digests and
        the record of `adapt`. `results` is copied into the manifest as it is and must be possible to write as
        strict JSON. Pass metrics only: no page or line text and no local paths, because the manifest says
        that it holds no training data.

        An output folder that exists already is refused. The files are written to a temporary folder next to
        it, read back and checked, and only then is that folder renamed; after an error nothing is left.
        """
        return artifact.save(self, output_dir, results)

    def export(self, result: dict[str, Any], stem: str | Path) -> dict[str, Path]:
        """Write a result as `<stem>.md`, `<stem>.html` and `<stem>.json`; see `doclang.export_document`."""
        return export_document(result["doclang"], stem, truncated=result["truncated"])

    def _convert_prepared(
        self, images: list[Image.Image], prompt: str, route: str, max_new_tokens: int, use_adapter: bool
    ) -> list[dict[str, Any]]:
        """One generation batch. Its image features are released on return."""
        self.model.eval()
        adapted = bool(use_adapter and self.adapter is not None)
        items = [encode(self.model, self.processor, image, prompt, route) for image in images]
        with self._adapter_switched(adapted):
            sizes = [image.size for image in images]
            return self._generate_results(items, sizes, prompt, max_new_tokens, adapted)

    @contextlib.contextmanager
    def _adapter_switched(self, on: bool) -> Iterator[None]:
        """Inside the block the LoRA layers, if there are any, are merged into the weights or switched off."""
        if self._peft is None:
            yield
            return
        if on:
            with adaptation.merged_adapter(self.model):
                yield
            return
        # PEFT makes the LoRA weights trainable when it switches them on again, whatever they were before.
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        try:
            with self._peft.disable_adapter():
                yield
        finally:
            self.model.requires_grad_(False)
            for parameter in trainable:
                parameter.requires_grad_(True)

    def _generate_results(
        self,
        items: Sequence[Encoded],
        image_sizes: Sequence[tuple[int, int]],
        prompt: str,
        max_new_tokens: int,
        adapted: bool,
    ) -> list[dict[str, Any]]:
        """Decode one batch of encoded images with the model as it is now. `adapted` goes into the results."""
        self.model.eval()
        outputs = generate(self.model, self.processor, items, max_new_tokens)
        pinned = get_variant(self.variant)
        results = []
        for size, item, (tokens, ended) in zip(image_sizes, items, outputs, strict=True):
            doclang = clean_output(self.processor.decode(tokens, skip_special_tokens=False))
            results.append(
                {
                    "doclang": doclang,
                    "text": doclang_to_text(doclang),
                    "truncated": not ended,
                    "ended": ended,
                    "route": "fine" if item.fine else "coarse",
                    "new_tokens": len(tokens),
                    "prompt": prompt,
                    "image_size": size,
                    "model_id": pinned.model_id,
                    "model_revision": pinned.revision,
                    "adapted": adapted,
                }
            )
        return results
