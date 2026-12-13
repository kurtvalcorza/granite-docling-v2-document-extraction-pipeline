"""The saved form of an adapter: a folder with `adapter_model.safetensors`, `adapter_config.json` and
`manifest.json`. `GraniteDoclingV2Pipeline.save_artifact` writes it and `from_artifact` loads it.

A folder is treated as untrusted input. Nothing in it decides what is built: the LoRA layers come from
`adaptation.lora_config`, and a folder is refused when it describes anything else. Its files are read once,
and the bytes that were checked are the bytes that are loaded.

The folder can also be read with PEFT alone. Importing this module loads no model library.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

# The modules, not their names: pipeline.py imports this module while it is being imported itself.
from granite_docling_v2_document_extraction_pipeline import adaptation, pipeline

if TYPE_CHECKING:
    from granite_docling_v2_document_extraction_pipeline.pipeline import GraniteDoclingV2Pipeline

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
MANIFEST = "manifest.json"
PAYLOAD = (CONFIG, WEIGHTS)  # the files that the manifest lists, in this order
VARIANT = "500m"  # the only one that is adapted

MAX_JSON = 4 * 2**20  # bytes of the manifest or the config; a real manifest has well under 1 MB
MAX_HEADER = 2**20  # bytes of the header of the weights file; a real one has about 60 kB
MAX_WEIGHTS = 4 * adaptation.LORA_PARAMETERS + MAX_HEADER  # the tensors in float32 and the header

FIXED = {
    "artifactSpec": "2.0",
    "format": "peft_adapter",
    "formatVersion": 1,
    "artifactClass": "ADAPTER",
    "retainedData": {"containsTrainingRecords": False, "containsSupportRecords": False},
}
MANIFEST_KEYS = {*FIXED, "producer", "baseModel", "files", "training", "sampleDigest", "results", "retention"}
TRAINING_KEYS = {"settings", "data", "history", "selected_epoch", "page_digest", "replay", "seconds"}
REPLAY_KEYS = {"pages", "dropped", "targets_sha256"}
LIBRARIES = ("torch", "transformers", "peft")
PEFT_PREFIX = "base_model.model."  # what PEFT puts before the names of the model's own parameters
TENSOR_METADATA = {"format": "pt"}


@dataclass(frozen=True)
class Artifact:
    """A folder that passed every check that needs no base model."""

    manifest: dict[str, Any]
    weights: bytes  # the checked content of the weights file
    shapes: dict[str, tuple[int, ...]]  # of the tensors in it


# --- what a folder must contain ---


def adapter_config() -> dict[str, Any]:
    """The only accepted content of `adapter_config.json`: `adaptation.lora_config()` as PEFT writes it, with
    the Hub name of the base. It is written out here because importing PEFT imports torch.

    It includes the PEFT version. After a change of that pin, adapters saved before it are refused until
    someone decides here that they still mean the same.
    """
    base = pipeline.get_variant(VARIANT)
    unused = (
        *("task_type", "auto_mapping", "exclude_modules", "modules_to_save", "layers_to_transform"),
        *("layers_pattern", "megatron_config", "trainable_token_indices", "eva_config", "corda_config"),
        *("astra_config", "lora_ga_config", "velora_config", "alora_invocation_tokens", "monteclora_config"),
        *("layer_replication", "target_parameters", "use_bdlora", "arrow_config", "kasa_config"),
    )
    off = (*("fan_in_fan_out", "use_rslora", "use_dora", "use_qalora", "lora_bias", "ensure_weight_tying"),)
    return {
        "peft_type": "LORA",
        "peft_version": "0.22.0",
        "base_model_name_or_path": base.model_id,
        "revision": base.revision,
        "inference_mode": True,
        "r": adaptation.RANK,
        "lora_alpha": adaptation.ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": adaptation.LORA_TARGETS,
        "init_lora_weights": True,
        "rank_pattern": {},
        "alpha_pattern": {},
        "loftq_config": {},
        "megatron_core": "megatron.core",
        "qalora_group_size": 16,
        **dict.fromkeys(unused),
        **dict.fromkeys(off, False),
    }


def tensor_shapes(text_config: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """Name and shape of every LoRA tensor for a base with this `text_config`. Raises `ValueError` when a size
    is missing or not a positive integer."""
    needed = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads")
    for name in (*needed, "num_hidden_layers"):
        pipeline._check_positive_int(name, text_config.get(name))
    hidden, inner, heads, key_heads = (text_config[name] for name in needed)
    head = text_config.get("head_dim") or hidden // heads
    sizes = {  # inputs and outputs of each layer that gets LoRA
        "self_attn.q_proj": (hidden, heads * head),
        "self_attn.k_proj": (hidden, key_heads * head),
        "self_attn.v_proj": (hidden, key_heads * head),
        "self_attn.o_proj": (heads * head, hidden),
        "mlp.gate_proj": (hidden, inner),
        "mlp.up_proj": (hidden, inner),
        "mlp.down_proj": (inner, hidden),
    }
    shapes = {}
    for layer in range(text_config["num_hidden_layers"]):
        for module, (inputs, outputs) in sizes.items():
            name = f"{PEFT_PREFIX}model.text_model.layers.{layer}.{module}"
            shapes[f"{name}.lora_A.weight"] = (adaptation.RANK, inputs)
            shapes[f"{name}.lora_B.weight"] = (outputs, adaptation.RANK)
    return shapes


def _file_name(parameter: str) -> str:
    """The name in the file of a LoRA parameter of the model. PEFT leaves out the name of the adapter."""
    return PEFT_PREFIX + parameter.replace(".default.", ".")


def base_text_config(weights_dir: str | Path | None = None) -> dict[str, Any]:
    """The decoder sizes from the `config.json` of a base snapshot, or from the committed one when the folder
    has none yet. `from_pretrained` checks the digest of that file later."""
    folders = [pipeline.default_weights_dir(VARIANT)]
    if weights_dir is not None:
        folders.insert(0, Path(weights_dir))
    path = next((f / "config.json" for f in folders if (f / "config.json").is_file()), None)
    if path is None:
        raise FileNotFoundError(f"no config.json of the base model in {folders[-1]}")
    config = _parse_object(str(path), path.read_bytes()).get("text_config")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: no 'text_config' object")
    return config


# --- strict JSON ---


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("a key occurs twice")
    return values


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a finite number")
    return value


def _parse_object(name: str, data: bytes) -> dict[str, Any]:
    """A JSON object without NaN, infinity, repeated keys or half characters. Every error is a `ValueError`
    with the name."""
    try:
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
        # Half of a surrogate pair can be read from an escape, but not be written again. Not indented: that
        # could be many times longer.
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as error:  # ValueError includes the decoding errors
        raise ValueError(f"{name}: not valid JSON: {error}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name}: not a JSON object")
    return value


def _to_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _equal(one: object, two: object) -> bool:
    """Equal as JSON, where 1, 1.0 and true are three different values."""
    return json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


# --- checks ---


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"{MANIFEST}: {message}")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _check_keys(where: str, value: object, keys: set[str]) -> None:
    _require(isinstance(value, dict), f"{where} is not an object")
    wrong = sorted(value.keys() ^ keys)
    _require(not wrong, f"{where} has missing or unknown keys: {wrong}")


def _check_manifest(manifest: dict[str, Any]) -> None:
    """Every key and type, and the values that do not depend on the other files or the base weights."""
    _check_keys("the manifest", manifest, MANIFEST_KEYS)
    for key, value in FIXED.items():
        _require(_equal(manifest[key], value), f"{key} is {manifest[key]!r}, not {value!r}")
    producer = manifest["producer"]
    _check_keys("producer", producer, {"pipelineId", "version", *LIBRARIES})
    _require(
        all(isinstance(text, str) for text in producer.values()), "producer has a value that is not text"
    )

    pinned, base = pipeline.get_variant(VARIANT), manifest["baseModel"]
    _check_keys("baseModel", base, {"id", "revision", "weightSha256"})
    for key, value in (("id", pinned.model_id), ("revision", pinned.revision)):
        _require(base[key] == value, f"baseModel {key} is {base[key]!r}, not {value!r}")
    _require(_is_digest(base["weightSha256"]), "baseModel weightSha256 is not a SHA-256 digest")

    files = manifest["files"]
    _require(isinstance(files, list) and len(files) == len(PAYLOAD), f"files must list {PAYLOAD}")
    for entry, name in zip(files, PAYLOAD, strict=True):
        _check_keys("an entry of files", entry, {"path", "bytes", "sha256"})
        # Only these two names are accepted, so no path can lead out of the folder.
        _require(entry["path"] == name, f"path {entry['path']!r} in files is not {name!r}")
        _require(_is_count(entry["bytes"]), f"bytes of {name} is not a size")
        _require(_is_digest(entry["sha256"]), f"sha256 of {name} is not a SHA-256 digest")

    _require(_is_digest(manifest["sampleDigest"]), "sampleDigest is not a SHA-256 digest")
    _require(isinstance(manifest["results"], dict), "results is not an object")
    _check_training(manifest["training"])
    training = manifest["training"]
    _check_retention(manifest["retention"], training["selected_epoch"], len(training["history"]) - 1)


def _check_training(training: object) -> None:
    if isinstance(training, dict) and "replay" not in training:
        training["replay"] = None  # saved before replay pages existed (2026-12-13): a run without them
    _check_keys("training", training, TRAINING_KEYS)
    settings = training["settings"]
    _require(isinstance(settings, dict), "training settings is not an object")
    used = {
        "rank": adaptation.RANK,
        "alpha": adaptation.ALPHA,
        "target_modules": adaptation.LORA_TARGETS,
    }
    for key, value in used.items():
        _require(_equal(settings.get(key), value), f"training settings: {key} is not {value!r}")
    data, history = training["data"], training["history"]
    counts = isinstance(data, dict) and data and all(map(_is_count, data.values()))
    _require(bool(counts), "training data has no counts")
    _require(
        isinstance(history, list)
        and len(history) >= 2
        and all(isinstance(entry, dict) for entry in history)
        and _equal([entry.get("epoch") for entry in history], list(range(len(history))))
        and all(_is_number(entry.get("val_cer")) for entry in history),
        "training history must have an entry with a val_cer for epoch 0, 1 and so on",
    )
    epoch = training["selected_epoch"]
    _require(_is_count(epoch) and 1 <= epoch < len(history), "selected_epoch is not a trained epoch")
    _require(_is_digest(training["page_digest"]), "page_digest is not a SHA-256 digest")
    replay = training["replay"]  # None for a run without replay pages
    if replay is not None:
        _check_keys("training replay", replay, REPLAY_KEYS)
        ids = (
            [*replay["pages"], *replay["dropped"]]
            if all(isinstance(replay[k], list) for k in ("pages", "dropped"))
            else None
        )
        _require(
            ids is not None and all(isinstance(i, str) for i in ids) and len(set(ids)) == len(ids),
            "training replay must list the ids of the replay pages that were used and dropped, once each",
        )
        _require(
            _is_digest(replay["targets_sha256"]), "training replay targets_sha256 is not a SHA-256 digest"
        )
        used, counted, trained = len(replay["pages"]), data.get("replay_pages"), data.get("train_pages")
        _require(
            _equal(counted, used),
            f"training replay lists {used} replay pages, but replay_pages is {counted!r}",
        )
        _require(
            _is_count(trained) and used <= trained,
            f"training replay lists {used} replay pages, more than the {trained!r} training pages",
        )
    seconds = training["seconds"]
    _require(_is_number(seconds) and seconds >= 0, "training seconds is not a duration")


def _check_retention(retention: object, selected: int, epochs: int) -> None:
    """The verdict must agree with the reports it is based on. One of them is about the selected epoch, and no
    trained epoch has two."""
    _check_keys("retention", retention, {"passed", "checked"})
    passed, checked = retention["passed"], retention["checked"]
    _require(isinstance(passed, bool), "retention passed is not true or false")
    _require(
        isinstance(checked, list)
        and checked
        and all(isinstance(r, dict) and _is_count(r.get("epoch")) for r in checked)
        and all(isinstance(r.get("passed"), bool) for r in checked),
        "retention checked must list reports with an epoch and a verdict",
    )
    reported = [report["epoch"] for report in checked]
    _require(
        selected in reported
        and len(set(reported)) == len(reported)
        and min(reported) >= 1
        and max(reported) <= epochs,
        "retention checked must have one report for the selected epoch, and at most one for the others",
    )
    passing = [report["epoch"] for report in checked if report["passed"]]
    _require(passing == ([selected] if passed else []), "retention passed does not agree with its reports")


def _check_config(data: bytes) -> None:
    config, expected = _parse_object(CONFIG, data), adapter_config()
    missing = object()
    for key in sorted(config.keys() | expected.keys()):
        found, wanted = config.get(key, missing), expected.get(key, missing)
        if missing in (found, wanted) or not _equal(found, wanted):
            was = "missing" if found is missing else repr(found)
            should = "unknown to this package" if wanted is missing else f"should be {wanted!r}"
            raise ValueError(f"{CONFIG}: {key} is {was}; it {should}")


def _read_tensors(data: bytes) -> dict[str, tuple[int, ...]]:
    """The names and shapes of the tensors in a safetensors file.

    Refuses anything but finite float32 matrices that fill the file one after the other, as this package
    writes them. Whether they are the right ones is checked against the base later.
    """
    import numpy as np

    size = struct.unpack("<Q", data[:8])[0] if len(data) >= 8 else 0
    if not 0 < size <= min(MAX_HEADER, len(data) - 8):
        raise ValueError(f"{WEIGHTS}: not a safetensors file")
    header, body = _parse_object(WEIGHTS, data[8 : 8 + size]), memoryview(data)[8 + size :]
    if not _equal(header.pop("__metadata__", None), TENSOR_METADATA):
        raise ValueError(f"{WEIGHTS}: the metadata is not {TENSOR_METADATA}")
    shapes, spans = {}, []
    for name, entry in header.items():
        if not isinstance(entry, dict) or entry.keys() != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{WEIGHTS}: the entry of {name!r} is malformed")
        shape, span = entry["shape"], entry["data_offsets"]
        for pair in (shape, span):
            if not isinstance(pair, list) or len(pair) != 2 or not all(map(_is_count, pair)):
                raise ValueError(f"{WEIGHTS}: the shape or position of {name!r} is malformed")
        if entry["dtype"] != "F32":
            raise ValueError(f"{WEIGHTS}: the dtype of {name!r} is {entry['dtype']!r}, not 'F32'")
        if span[1] - span[0] != 4 * shape[0] * shape[1]:
            raise ValueError(f"{WEIGHTS}: the shape of {name!r} does not fit its data")
        shapes[name] = tuple(shape)
        spans.append(span)
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError(f"{WEIGHTS}: the tensors overlap or leave a gap")
        end = stop
    if end != len(body):
        raise ValueError(f"{WEIGHTS}: the tensors take {end} bytes, the file has {len(body)}")
    if not np.isfinite(np.frombuffer(body, dtype="<f4")).all():
        raise ValueError(f"{WEIGHTS}: a weight is not a finite number")
    return shapes


def _read_file(folder: Path, name: str, limit: int) -> bytes:
    try:
        with open(folder / name, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError as error:
        raise ValueError(f"{name}: cannot be read: {error}") from error
    if len(data) > limit:
        raise ValueError(f"{name}: larger than {limit} bytes")
    return data


def read(path: str | Path) -> Artifact:
    """Read a folder once and make every check that needs no base model. Raises `ValueError`."""
    folder = Path(path)
    if not folder.is_dir():
        raise ValueError(f"there is no artifact folder at {folder}")
    names, regular = {MANIFEST, *PAYLOAD}, {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name not in names:  # at once: there may be any number of them
                    raise ValueError(f"unexpected file in the artifact: {entry.name!r}")
                regular[entry.name] = entry.is_file(follow_symlinks=False)
    except OSError as error:
        raise ValueError(f"{folder}: cannot be read: {error}") from error
    if names - regular.keys():
        raise ValueError(f"missing from the artifact: {sorted(names - regular.keys())}")
    for name in sorted(names):
        if not regular[name]:
            raise ValueError(f"{name}: not a regular file; links and folders are refused")

    manifest = _parse_object(MANIFEST, _read_file(folder, MANIFEST, MAX_JSON))
    _check_manifest(manifest)
    data = {}
    for entry, limit in zip(manifest["files"], (MAX_JSON, MAX_WEIGHTS), strict=True):
        name = entry["path"]
        data[name] = _read_file(folder, name, limit)
        if len(data[name]) != entry["bytes"]:
            raise ValueError(f"{name}: size {len(data[name])} != manifest {entry['bytes']}")
        digest = hashlib.sha256(data[name]).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"{name}: sha256 {digest} != manifest {entry['sha256']}")
    _check_config(data[CONFIG])
    return Artifact(manifest, data[WEIGHTS], _read_tensors(data[WEIGHTS]))


def check_base(checked: Artifact, base_sha256: str, text_config: Mapping[str, Any]) -> None:
    """Refuse an adapter that was made for other base weights, or whose tensors are not exactly the LoRA set
    of a base with these sizes."""
    recorded = checked.manifest["baseModel"]["weightSha256"]
    if recorded != base_sha256:
        raise ValueError(f"{MANIFEST}: made for base weights {recorded}, but the base has {base_sha256}")
    expected = tensor_shapes(text_config)
    wrong = sorted(checked.shapes.keys() ^ expected.keys())
    if wrong:
        raise ValueError(f"{WEIGHTS}: {len(wrong)} tensors are missing or unknown, the first is {wrong[0]!r}")
    for name, shape in expected.items():
        if checked.shapes[name] != shape:
            raise ValueError(f"{WEIGHTS}: {name!r} has shape {checked.shapes[name]}, not {shape}")
    count = sum(math.prod(shape) for shape in expected.values())
    found = checked.manifest["training"]["settings"].get("parameters")
    _require(_equal(found, count), f"training settings: parameters is {found!r}, not {count}")


def verify_artifact(
    path: str | Path, *, base_sha256: str, weights_dir: str | Path | None = None
) -> dict[str, Any]:
    """Check a saved adapter against the base weights with this SHA-256, and return its manifest.

    Any difference from what `save_artifact` writes is a `ValueError` that names the file: other files, links,
    sizes, digests or values, another base, another LoRA configuration, other tensors. torch is not imported.
    The expected tensor shapes come from the `config.json` in `weights_dir`, the folder of the base snapshot;
    the default is the committed one of the 500M.

    The digests show that nothing changed by accident. They do not show who made the folder: whoever changes a
    file can write a new digest too. Load adapters only from a source you trust, or compare the digest of
    `manifest.json` with one that you got in another way.
    """
    checked = read(path)
    check_base(checked, base_sha256, base_text_config(weights_dir))
    return checked.manifest


# --- saving and loading ---


def _results_json(results: Mapping[str, Any] | None) -> dict[str, Any]:
    """The caller's results as they will be read back."""
    if results is not None and not isinstance(results, Mapping):
        raise ValueError(f"results must be a mapping or None, got {type(results).__name__}")
    try:
        return _parse_object("results", _to_json(dict(results or {})))
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"results cannot be written as strict JSON: {error}") from None


def save(pipe: GraniteDoclingV2Pipeline, output_dir: str | Path, results: Mapping[str, Any] | None) -> Path:
    """See `GraniteDoclingV2Pipeline.save_artifact`."""
    target = Path(output_dir)
    if pipe.adapter is None:
        raise ValueError("there is no adapter to save; call adapt first")
    if pipe.weight_sha256 is None:
        raise ValueError("the base weights are not known; only a model from from_pretrained can be saved")
    if os.path.lexists(target):
        raise FileExistsError(f"{target} exists already; choose a new folder")
    given = _results_json(results)
    from safetensors.torch import save as tensor_bytes

    from granite_docling_v2_document_extraction_pipeline import __version__

    state = {_file_name(name): value for name, value in adaptation.lora_state(pipe.model).items()}
    files = {CONFIG: _to_json(adapter_config()), WEIGHTS: tensor_bytes(state, metadata=TENSOR_METADATA)}
    base = pipeline.get_variant(pipe.variant)
    training = dict(pipe.adapter)
    sample_digest, retention = training.pop("sample_digest"), training.pop("retention")
    manifest = FIXED | {
        "producer": {
            "pipelineId": "granite-docling-v2-document-extraction-pipeline",
            "version": __version__,
            **{name: metadata.version(name) for name in LIBRARIES},
        },
        "baseModel": {"id": base.model_id, "revision": base.revision, "weightSha256": pipe.weight_sha256},
        "files": [
            {"path": name, "bytes": len(files[name]), "sha256": hashlib.sha256(files[name]).hexdigest()}
            for name in PAYLOAD
        ],
        "training": training,
        "sampleDigest": sample_digest,
        "results": given,
        "retention": retention,
    }
    files[MANIFEST] = _to_json(manifest)

    target.parent.mkdir(parents=True, exist_ok=True)
    # Next to the target, so that the rename stays on one disk. Not `tempfile.mkdtemp`, whose folders only
    # their owner can read.
    staging = target.parent / f".{target.name}.{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        for name, data in files.items():
            (staging / name).write_bytes(data)
        check_base(read(staging), pipe.weight_sha256, pipe.model.config.text_config.to_dict())
        os.rename(staging, target)  # fails when someone put files there in the meantime
    except BaseException:  # a KeyboardInterrupt too
        with contextlib.suppress(OSError):
            shutil.rmtree(staging)
        raise
    return target


def load(
    cls: type[GraniteDoclingV2Pipeline],
    artifact_dir: str | Path,
    *,
    device: Any,
    weights_dir: str | Path | None,
    allow_download: bool,
) -> GraniteDoclingV2Pipeline:
    """See `GraniteDoclingV2Pipeline.from_artifact`."""
    checked = read(artifact_dir)
    # Against what the manifest of the base promises, so that a wrong base is not downloaded first.
    root = Path(weights_dir) if weights_dir is not None else pipeline.default_weights_dir(VARIANT)
    check_base(checked, pipeline.weight_digest(root), base_text_config(root))
    pipe = cls.from_pretrained(
        device=device, weights_dir=weights_dir, allow_download=allow_download, variant=VARIANT
    )
    # And against the snapshot that was verified and loaded.
    check_base(checked, pipe.weight_sha256, pipe.model.config.text_config.to_dict())

    from safetensors.torch import load as tensors_from

    pipe._peft = adaptation.attach_lora(pipe.model, seed=0)  # every first value is replaced
    names = {_file_name(name): name for name in adaptation.lora_state(pipe.model)}
    tensors = tensors_from(checked.weights)
    if names.keys() != tensors.keys():
        raise ValueError(f"{WEIGHTS}: the tensors are not those of the loaded model")
    adaptation.load_lora_state(pipe.model, {names[name]: value for name, value in tensors.items()})
    pipe.model.eval().requires_grad_(False)
    manifest = checked.manifest
    pipe.adapter = manifest["training"] | {
        "sample_digest": manifest["sampleDigest"],
        "retention": manifest["retention"],
    }
    return pipe
