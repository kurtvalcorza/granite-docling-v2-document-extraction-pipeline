"""LoRA fine-tuning of the decoder on handwritten lines, with full pages mixed in so that page conversion
survives. `GraniteDoclingV2Pipeline.adapt` is the entry point.

- The vision encoder is frozen, so it runs once per image. Its features go to a temporary folder on disk
  (`FeatureStore`) and are read again for every batch, in training and in scoring.
- Training is float32 without gradient checkpointing. A batch is computed in parts whose gradients are added
  up. A part that does not fit in GPU memory is halved and the batch is repeated.
- After each epoch the validation lines are scored with the adapter merged into the decoder
  (`merged_adapter`), in the same batches and with the same token budget as `transcribe`. The validation pages
  are decoded in pairs.
- The trained epoch with the lowest character error rate that passes the retention check is kept
  (`select_epoch`, `metrics.retention_report`).
- Real pages of the split "replay", when given, are trained on with the frozen model's own output as the
  target, so that tuning holds real-page conversion where the untuned model has it (`replay_targets`). The
  frozen model converts them once before the training, as `convert` would. An output that cannot be trained
  on drops its page, and fewer than `MIN_REPLAY_PAGES` usable pages stop the run.

The measurements behind these choices are in docs/feasibility.md. Importing this module loads no model
library.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

# The module, not its names: pipeline.py imports this module while it is being imported itself. For the same
# reason samples.py and pages.py are imported inside the functions that use them.
from granite_docling_v2_document_extraction_pipeline import pipeline
from granite_docling_v2_document_extraction_pipeline.doclang import (
    ELEMENTS,
    END_OF_TEXT,
    DocLangParseError,
    build_prompt,
    doclang_to_text,
    line_target,
    to_document,
)
from granite_docling_v2_document_extraction_pipeline.metrics import (
    _check_comparison,
    ocr_metrics,
    retention_report,
)

if TYPE_CHECKING:
    import torch
    from peft import LoraConfig, PeftModel

    from granite_docling_v2_document_extraction_pipeline.pages import Page

# The full path, because the vision encoder uses some of the same module names.
LORA_TARGETS = r"model\.text_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
LORA_MODULES = 7  # per decoder layer
LORA_PARAMETERS = 7_110_656  # in the 28 layers of the 500M
RANK = 16
ALPHA = 32

EPOCHS = 4
LEARNING_RATE = 1e-4
BATCH_LINES = 8
BATCH_PAGES = 2
PART_LINES = 2  # samples computed at once; the gradients of the parts are added up
PART_PAGES = 1
SCORED_PAGES = 2  # validation pages decoded together: a pair takes about as long as one page
GRADIENT_CLIP = 1.0
MAX_PAGE_TARGET = 1536  # tokens, end token included: the longest target measured on a T4
MIN_REPLAY_PAGES = 16  # replay pages with a usable frozen output; fewer stop the run
IGNORE = -100  # label of a token that does not count in the loss
DELETE_WAITS = (0.0, 0.2, 0.5, 1.0)  # seconds before each attempt to delete the stored features

Progress = Callable[[dict[str, Any]], object]


# --- LoRA layers ---


def lora_config() -> LoraConfig:
    """LoRA on the attention and MLP projections of every decoder layer."""
    from peft import LoraConfig

    return LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS)


def attach_lora(model, seed: int) -> PeftModel:
    """Put new LoRA layers into the decoder of `model`, in place. They are the only trainable parameters.

    Returns PEFT's wrapper, which can switch the layers off; `model` itself stays the one to call. After an
    error the model has no LoRA layers.
    """
    import torch
    from peft import get_peft_model
    from peft.tuners.lora import LoraLayer

    try:
        # The first values are the only random numbers of a run that torch draws: there is no dropout.
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(seed)
            wrapper = get_peft_model(model, lora_config())
        found = sum(isinstance(module, LoraLayer) for module in model.modules())
        expected = LORA_MODULES * len(model.model.text_model.layers)
        stray = [n for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
        if found != expected or stray:
            raise ValueError(f"{found} LoRA layers instead of {expected}; other trainable weights: {stray}")
    except BaseException:
        detach_lora(model)
        raise
    return wrapper


def detach_lora(model) -> None:
    """Remove all LoRA layers and what PEFT added to the model. Does nothing to a model without them.

    This does not use PEFT's `unload`, because that needs the wrapper, and there is none when an error came
    while the layers were being replaced.
    """
    if "peft" not in sys.modules:  # then there are no LoRA layers; importing it takes seconds
        return
    from peft.tuners.lora import LoraLayer

    for name, module in list(model.named_modules()):
        if isinstance(module, LoraLayer):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, module.get_base_layer())
    if hasattr(model, "peft_config"):  # set only after all layers have been replaced
        del model.peft_config


# The keys of the record `run` returns (and `adapt` keeps in `adapter`).
RECORD_KEYS = frozenset(
    {
        "settings",
        "data",
        "history",
        "selected_epoch",
        "retention",
        "sample_digest",
        "page_digest",
        "replay",
        "seconds",
    }
)


def lora_state(model) -> dict[str, torch.Tensor]:
    """A copy of the LoRA weights in CPU memory, about 28 MB for the 500M."""
    return {
        name: parameter.detach().to("cpu", copy=True)
        for name, parameter in model.named_parameters()
        if ".lora_" in name
    }


def load_lora_state(model, state: Mapping[str, torch.Tensor]) -> None:
    import torch

    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


@contextlib.contextmanager
def merged_adapter(model) -> Iterator[None]:
    """Inside the block the adapter is part of the decoder weights, which makes generation faster.

    The weights are the same bits again afterwards, also after an error. Each merge goes into a copy, and the
    untouched original tensor is put back. PEFT's `unmerge` subtracts the delta instead, and in floating point
    (w + d) - d is not always w, so errors would build up over the epochs. The price is the memory of one more
    copy of these weights while the block runs.
    """
    import torch
    from peft.tuners.lora import LoraLayer

    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    if not layers or any(layer.merged for layer in layers):
        raise ValueError("merging needs LoRA layers, and they must not be merged already")
    originals = [layer.get_base_layer().weight.data for layer in layers]
    try:
        with torch.no_grad():
            for layer, original in zip(layers, originals, strict=True):
                layer.get_base_layer().weight.data = original.clone()
                layer.merge()
        yield
    finally:
        for layer, original in zip(layers, originals, strict=True):
            layer.get_base_layer().weight.data = original
            layer.merged_adapters.clear()


# --- training data ---


@dataclass
class Example:
    """One image with its prompt and target. `group` is "lines" or "pages". An image that is only scored has
    an empty target."""

    id: str
    image: Image.Image
    prompt: str
    target: str
    group: str


@dataclass
class Dataset:
    """The checked input of a run. The ids of the examples start with their split and group, for example
    "train/lines/7", so they are unique even when a line and a page have the same id."""

    train: list[Example]
    val_lines: list[Example]
    val_pages: list[Example]
    records: list[dict[str, Any]]  # the validation lines, in the order of `val_lines`
    pages: list[Page]  # the validation pages, in the order of `val_pages`: rendered, then real
    sample_digest: str
    page_digest: str
    # The replay pages, with empty targets until the frozen model has converted them; None without a split
    # "replay".
    replay: list[Example] | None = None


def _check_settings(variant: str, epochs: object, lr: object, seed: object, progress: object) -> None:
    if not pipeline.get_variant(variant).trainable:
        trainable = [name for name, pinned in pipeline.VARIANTS.items() if pinned.trainable]
        raise ValueError(f"variant {variant!r} cannot be adapted; only {', '.join(trainable)} can")
    pipeline._check_positive_int("epochs", epochs)
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not 0 < lr < math.inf:
        raise ValueError(f"lr must be a positive number, got {lr!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError(f"seed must be an integer from 0 to 2**63 - 1, got {seed!r}")
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be None or callable, got {progress!r}")


def _checked_lines(name: str, records: Sequence[Mapping[str, Any]], **limits: int) -> list[dict[str, Any]]:
    from granite_docling_v2_document_extraction_pipeline.samples import validate_dataset

    try:
        return validate_dataset(records, **limits)["records"]
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _page_split(name: str, pages: object, split: str) -> list[Page]:
    """One split of a set of pages. The other splits are not read."""
    from granite_docling_v2_document_extraction_pipeline.pages import Page

    if not isinstance(pages, Mapping) or split not in pages:
        raise ValueError(f"{name} must be a mapping with the split {split!r}")
    chosen = pages[split]
    if not isinstance(chosen, (list, tuple)) or not chosen or not all(isinstance(p, Page) for p in chosen):
        raise ValueError(f"{name}[{split!r}] must be a non-empty list of Page objects")
    return list(chosen)


def _page_example(split: str, page: Page, target: str) -> Example:
    try:
        image = pipeline.prepare_image(page.image)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"page {page.id!r}: {error}") from error
    return Example(f"{split}/pages/{page.id}", image, build_prompt(), target, "pages")


def check_data(
    variant: str,
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    pages: Mapping[str, Sequence[Page]] | None,
    real_pages: Mapping[str, Sequence[Page]] | None,
    *,
    epochs: int,
    lr: float,
    seed: int,
    progress: Progress | None,
) -> Dataset:
    """Everything that can be checked without the model. Raises `ValueError` before torch is imported.

    Only the `train` and `validation` splits of the pages, and the `validation` and `replay` splits of the
    real pages, are used. A `test` split is not read.
    """
    _check_settings(variant, epochs, lr, seed, progress)
    from granite_docling_v2_document_extraction_pipeline import pages as page_sets
    from granite_docling_v2_document_extraction_pipeline.samples import check_split_disjoint, dataset_digest

    lines, records = _checked_lines("train", train), _checked_lines("val", val, min_records=1)
    shared = sorted({r["id"] for r in lines} & {r["id"] for r in records})
    if shared:
        raise ValueError(f"line {shared[0]!r} is in both train and val")
    check_split_disjoint({"train": lines, "val": records})

    pages = page_sets.build_rendered_pages() if pages is None else pages
    real_pages = page_sets.fetch_real_pages() if real_pages is None else real_pages
    train_pages, rendered = (_page_split("pages", pages, split) for split in ("train", "validation"))
    real = _page_split("real_pages", real_pages, "validation")
    replay = _page_split("real_pages", real_pages, "replay") if "replay" in real_pages else []
    # The retention check would refuse unsuitable pages only after the training, so its own check runs now.
    # The training pages need the same: known DocLang with text, and ids that are used once. Replay pages are
    # real pages with a PDF text, and none of them is also a validation page.
    blank = {"doclang": "", "truncated": False}
    off, on = blank | {"adapted": False}, blank | {"adapted": True}
    _check_comparison([(p, off, on) for p in train_pages + rendered], [(p, off, on) for p in real + replay])
    examples = {
        "train": [_page_example("train", page, page.doclang) for page in train_pages],
        "replay": [_page_example("replay", page, "") for page in replay],
        "validation": [_page_example("validation", page, "") for page in rendered + real],
    }
    trained = examples["train"] + examples["replay"]
    check_split_disjoint(
        {
            s: [{"id": e.id, "image": e.image} for e in part]
            for s, part in (("train", trained), ("validation", examples["validation"]))
        }
    )
    for page in train_pages:  # last, because reading DocLang imports docling-core
        try:
            to_document(page.doclang)
        except DocLangParseError as error:
            raise ValueError(f"training page {page.id!r}: {error}") from error

    def line_example(split: str, record: Mapping[str, Any], target: str) -> Example:
        example_id = f"{split}/lines/{record['id']}"
        return Example(example_id, record["image"], build_prompt(["ocr"]), target, "lines")

    return Dataset(
        train=[line_example("train", r, line_target(r["text"])) for r in lines] + examples["train"],
        val_lines=[line_example("validation", r, "") for r in records],
        val_pages=examples["validation"],
        records=records,
        pages=rendered + real,
        sample_digest=dataset_digest(lines + records),
        page_digest=page_sets.pages_digest({"train": train_pages, "validation": rendered + real}),
        replay=examples["replay"] if "replay" in real_pages else None,
    )


def target_ids(processor, target: str) -> list[int]:
    """The tokens the model should write for a target, with the end token."""
    return processor.tokenizer(target + END_OF_TEXT, add_special_tokens=False)["input_ids"]


def check_targets(processor, examples: Iterable[Example]) -> None:
    """Refuse a target that is too long, or that holds a control token which is not DocLang markup.

    The text in a target is escaped, so only wrong markup can contain such a token, for example `<image>`.
    """
    foreign = {}
    for index, token in processor.tokenizer.added_tokens_decoder.items():
        name = re.match(r"</?([a-z_]+)[\s/>]", token.content)
        doclang = token.content in ("<![CDATA[", "]]>") or (name and name[1] in ELEMENTS)
        # The vocabulary also has whole words as added tokens; those are "normalized".
        if not token.normalized and token.content.startswith("<") and not doclang:
            foreign[index] = token.content
    for example in examples:
        ids = target_ids(processor, example.target)
        found = next((foreign[i] for i in ids[:-1] if i in foreign), None)
        if found:
            raise ValueError(f"{example.id!r}: the target contains the control token {found}")
        if len(ids) > MAX_PAGE_TARGET:
            raise ValueError(f"{example.id!r}: the target has {len(ids)} tokens, above {MAX_PAGE_TARGET}")


def _drop_page_cache(path: Path, *, written: bool) -> None:
    """Forget a file's cached pages (Linux only). `written` says that the file is new: it is then written to
    the disk first, because only then can they go. The features of a full run take about 10 GB, and a Colab
    machine has 12 GB of memory."""
    if not hasattr(os, "posix_fadvise"):
        return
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


@dataclass
class _Stored:
    """One encoded example. Its image features are in the file at `path`."""

    path: Path
    input_ids: torch.Tensor
    target: torch.Tensor  # empty for an image that is only scored
    fine: bool
    prompt: str
    image_size: tuple[int, int]


class FeatureStore:
    """The encoded examples of a run. Image features are kept on disk, in a temporary folder that `close`
    deletes; the rest is small and stays in memory. Use it as a context manager."""

    def __init__(self, model, processor) -> None:
        self.model, self.processor = model, processor
        self.bytes_on_disk = 0
        self._entries: dict[str, _Stored] = {}
        self._folder = Path(tempfile.mkdtemp(prefix="granite-docling-features-"))

    def __enter__(self) -> FeatureStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Delete the files. Features that were loaded before stay usable.

        When another program has a file open, Windows refuses to delete it. After a few attempts this only
        warns: an error here would throw away a finished run, or hide the error that ended it.
        """
        self._entries.clear()
        for wait in DELETE_WAITS:
            if not self._folder.exists():
                return
            if wait:
                time.sleep(wait)
            # With `ignore_errors` it goes on after a file in use, so that only that one is left.
            with contextlib.suppress(OSError):
                shutil.rmtree(self._folder, ignore_errors=True)
        if self._folder.exists():
            warnings.warn(
                f"could not delete the stored image features; delete this folder yourself: {self._folder}",
                stacklevel=2,
            )

    @property
    def ids(self) -> list[str]:
        return list(self._entries)

    def add(self, example: Example) -> None:
        """Run the vision encoder on the image, on the route that the router picks, and store the features."""
        import torch
        from safetensors.torch import save_file

        if example.id in self._entries:
            raise ValueError(f"{example.id!r} is in the store already")
        item = pipeline.encode(self.model, self.processor, example.image, example.prompt)
        features = {"pooled": item.pooled} | {f"deep_{i}": layer for i, layer in enumerate(item.deepstack)}
        path = self._folder / f"{len(self._entries)}.safetensors"  # an id may not be a valid file name
        save_file(
            {name: value.to("cpu", torch.float32).contiguous() for name, value in features.items()}, path
        )
        _drop_page_cache(path, written=True)
        self.bytes_on_disk += path.stat().st_size
        target = target_ids(self.processor, example.target) if example.target else []
        self._entries[example.id] = _Stored(
            path=path,
            input_ids=item.input_ids,
            target=torch.tensor(target, dtype=torch.long),
            fine=item.fine,
            prompt=example.prompt,
            image_size=example.image.size,
        )

    def load(self, example_id: str) -> pipeline.Encoded:
        """What `pipeline.encode` returned for this example, with the features in CPU memory."""
        from safetensors.torch import load

        entry = self._entries[example_id]
        # From bytes, so that no file stays open or mapped: Windows can refuse to delete such a file.
        features = load(entry.path.read_bytes())
        _drop_page_cache(entry.path, written=False)
        return pipeline.Encoded(
            input_ids=entry.input_ids,
            fine=entry.fine,
            pooled=features["pooled"],
            deepstack=[features[f"deep_{i}"] for i in range(len(features) - 1)],
        )

    def set_target(self, example_id: str, target: str) -> None:
        """Give a stored example the target it gets only after it was encoded (a replay page)."""
        import torch

        self._entries[example_id].target = torch.tensor(target_ids(self.processor, target), dtype=torch.long)

    def target_tokens(self, ids: Iterable[str]) -> int:
        return sum(len(self._entries[example_id].target) for example_id in ids)

    def batch(self, ids: Sequence[str]) -> dict[str, Any]:
        """Model inputs for training on these examples, on the model's device.

        `labels` has the length of `input_ids`, and only the targets are not masked. `logits_to_keep` is the
        longest target plus one, because the last prompt token predicts the first target token.
        """
        import torch

        entries, device = [self._entries[example_id] for example_id in ids], self.model.device
        longest = max(len(entry.target) for entry in entries)
        if min(len(entry.target) for entry in entries) == 0:
            raise ValueError("an example without a target cannot be trained on")
        input_ids, mask = pipeline.left_pad(
            [torch.cat([entry.input_ids, entry.target]) for entry in entries],
            self.model.config.pad_token_id,
            device,
        )
        labels = torch.full(input_ids.shape, IGNORE, dtype=torch.long)
        for row, entry in enumerate(entries):
            labels[row, -len(entry.target) :] = entry.target
        return {
            "input_ids": input_ids,
            "attention_mask": mask,
            # As `generate` counts them: the padding on the left takes no positions.
            "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
            "mm_encoder_outputs": pipeline.feature_batch(
                [self.load(example_id) for example_id in ids], device
            ),
            "labels": labels.to(device),
            "logits_to_keep": longest + 1,
        }


# --- replay pages ---


def targets_digest(targets: Sequence[tuple[str, str]]) -> str:
    """SHA-256 over the `(page id, target)` pairs of the replay pages, in their order, as JSON in UTF-8."""
    text = json.dumps([list(pair) for pair in targets], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def replay_targets(
    processor, examples: Sequence[Example], results: Sequence[Mapping[str, Any]]
) -> tuple[list[Example], list[str]]:
    """The replay examples whose frozen output can be trained on, with that output as the target, and the ids
    of the pages that were dropped. One line is printed per dropped page.

    An output is dropped when it was cut off by the token budget, when docling-core cannot read it, when it
    has no text, or when `check_targets` refuses it (too long, or another control token). Fewer than
    `MIN_REPLAY_PAGES` usable pages raise a `RuntimeError` with one line.
    """
    usable, dropped = [], []
    for example, result in zip(examples, results, strict=True):
        page_id, doclang = example.id.split("/", 2)[2], result["doclang"]
        reason = None
        if result["truncated"]:
            reason = "the frozen output was truncated"
        else:
            try:
                to_document(doclang)
            except DocLangParseError:
                reason = "the frozen output does not parse"
        if reason is None and not doclang_to_text(doclang).strip():
            reason = "the frozen output has no text"
        if reason is None:
            target = Example(example.id, example.image, example.prompt, doclang, example.group)
            try:
                check_targets(processor, [target])
            except ValueError as error:
                reason = str(error).split(": ", 1)[-1]  # the whole message when it has no ": "
        if reason is None:
            usable.append(target)
        else:
            dropped.append(page_id)
            print(f"replay page {page_id} dropped: {reason}", flush=True)
    if len(usable) < MIN_REPLAY_PAGES:
        raise RuntimeError(
            f"only {len(usable)} of {len(examples)} replay pages have a usable frozen output, and "
            f"{MIN_REPLAY_PAGES} are needed; the run is stopped"
        )
    return usable, dropped


# --- training steps ---


def batch_loss(model, batch: dict[str, Any]) -> torch.Tensor:
    """The model's own loss: the mean over the target tokens of a `FeatureStore.batch`."""
    labels = batch["labels"][:, -batch["logits_to_keep"] :]
    return model(**batch | {"labels": labels, "use_cache": False}).loss


def accumulate_gradients(model, store: FeatureStore, ids: Sequence[str], part: int) -> float:
    """The gradients of the mean loss over the target tokens of a batch, computed `part` examples at a time.

    Returns that loss. Each part counts by its number of target tokens, which makes the sum equal to the
    gradients of the whole batch. Stops without gradients at the first loss that is not finite.
    """
    model.train()  # scoring and the pipeline's own methods leave it in eval mode
    model.zero_grad(set_to_none=True)
    tokens, total = store.target_tokens(ids), 0.0
    for start in range(0, len(ids), part):
        chosen = ids[start : start + part]
        loss = batch_loss(model, store.batch(chosen)) * (store.target_tokens(chosen) / tokens)
        total += loss.item()
        if not math.isfinite(total):
            model.zero_grad(set_to_none=True)
            break
        loss.backward()
    return total


def release_frames(error: BaseException) -> None:
    """Drop the local variables of the functions that an error went through, and of those of the errors it
    came from. They hold the tensors of the failed batch for as long as someone keeps the error, as a notebook
    does. The traceback itself stays readable."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is not None and id(current) not in seen:
            seen.add(id(current))
            traceback.clear_frames(current.__traceback__)
            pending += [current.__context__, current.__cause__]


def free_memory() -> None:
    """Give unused GPU memory back. Tensors in reference cycles live until the garbage collector runs."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def batch_gradients(
    model, store: FeatureStore, kind: str, ids: Sequence[str], parts: dict[str, int]
) -> float:
    """`accumulate_gradients` with the part size of this kind. When the GPU memory runs out, the size is
    halved for the rest of the run and the whole batch is repeated. When only one example was computed at a
    time, the error is raised."""
    import torch

    while True:
        used = min(parts[kind], len(ids))  # the last batch of an epoch can be smaller than a part
        try:
            return accumulate_gradients(model, store, ids, used)
        except torch.OutOfMemoryError:
            if used == 1:
                raise
        # Outside the handler: inside it the error still holds the tensors of the failed attempt.
        model.zero_grad(set_to_none=True)
        free_memory()
        parts[kind] = used // 2


def plan_epoch(groups: Mapping[str, Sequence[str]], sizes: Mapping[str, int], rng: random.Random) -> list:
    """Every id once, as `(kind, ids)` batches of one kind, in random order."""
    batches = []
    for kind, ids in groups.items():
        order = rng.sample(ids, len(ids))
        batches += [(kind, order[i : i + sizes[kind]]) for i in range(0, len(order), sizes[kind])]
    rng.shuffle(batches)
    return batches


def train_epoch(
    model,
    store: FeatureStore,
    optimiser: torch.optim.Optimizer,
    batches: Sequence[tuple[str, Sequence[str]]],
    parts: dict[str, int],
    epoch: int,
) -> dict[str, float]:
    """One optimiser step per batch. Returns the mean loss per target token for each kind of batch."""
    import torch

    parameters = [p for group in optimiser.param_groups for p in group["params"]]
    losses, tokens = dict.fromkeys(parts, 0.0), dict.fromkeys(parts, 0)
    for kind, ids in batches:
        loss = batch_gradients(model, store, kind, ids, parts)
        if not math.isfinite(loss):
            raise RuntimeError(
                f"the loss of a batch of {kind} in epoch {epoch} is {loss}; the run is stopped"
            )
        norm = torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP).item()
        if not math.isfinite(norm):
            raise RuntimeError(f"the gradient norm of a batch of {kind} in epoch {epoch} is {norm}")
        optimiser.step()
        count = store.target_tokens(ids)
        losses[kind] += loss * count
        tokens[kind] += count
    model.zero_grad(set_to_none=True)
    return {kind: losses[kind] / tokens[kind] for kind in losses}


# --- scoring and selection ---


def generate_stored(
    pipe, store: FeatureStore, ids: Sequence[str], *, lines: bool, adapted: bool
) -> list[dict]:
    """The results of `transcribe` (for lines) or of `convert_batch` with a batch size of `SCORED_PAGES` (for
    pages), from stored features and with the default token budgets of those methods.

    `adapted` says whether the adapter is merged now; it is only written into the results.
    """
    if lines:
        size, budget = pipeline.LINE_BATCH, pipeline.LINE_TOKENS
    else:
        size, budget = SCORED_PAGES, pipeline.PAGE_TOKENS
    results = []
    for start in range(0, len(ids), size):
        chosen = ids[start : start + size]
        entries = [store._entries[example_id] for example_id in chosen]
        results += pipe._generate_results(
            [store.load(example_id) for example_id in chosen],
            [entry.image_size for entry in entries],
            entries[0].prompt,
            budget,
            adapted,
        )
    return results


def select_epoch(cer: Mapping[int, float], pages_pass: Callable[[int], bool]) -> tuple[int, bool]:
    """The epoch to keep, and whether it passed the retention check.

    Trained epochs are checked from the lowest error rate up (the earlier one when equal) until one passes. If
    none does, the one with the lowest rate is kept. Epoch 0, the untuned model, is never chosen: a run cannot
    pass with an adapter that does nothing.
    """
    order = sorted((epoch for epoch in cer if epoch != 0), key=lambda epoch: (cer[epoch], epoch))
    if not order:
        raise ValueError("there is no trained epoch to choose from")
    for epoch in order:
        if pages_pass(epoch):
            return epoch, True
    return order[0], False


# --- the run ---


def run(
    pipe, data: Dataset, *, epochs: int, lr: float, seed: int, progress: Progress | None
) -> dict[str, Any]:
    """Train on checked data and leave the selected adapter attached. Returns the record of the run.

    `pipe` must have no adapter. The caller removes the LoRA layers after an error.
    """
    import torch

    model, started = pipe.model, time.perf_counter()
    notify = progress or (lambda event: None)
    with FeatureStore(model, pipe.processor) as store:
        examples = [*data.train, *data.val_lines, *data.val_pages, *(data.replay or [])]
        notify({"stage": "encode", "images": len(examples)})
        for example in examples:
            store.add(example)
        line_ids, page_ids = ([e.id for e in part] for part in (data.val_lines, data.val_pages))
        train = list(data.train)
        replay = None
        if data.replay is not None:
            # Before any training: the frozen model's own output becomes the target of each replay page.
            outputs = generate_stored(pipe, store, [e.id for e in data.replay], lines=False, adapted=False)
            usable, dropped = replay_targets(pipe.processor, data.replay, outputs)
            for example in usable:
                store.set_target(example.id, example.target)
            train += usable
            pairs = [(example.id.split("/", 2)[2], example.target) for example in usable]
            replay = {
                "pages": [p for p, _ in pairs],
                "dropped": dropped,
                "targets_sha256": targets_digest(pairs),
            }
            notify({"stage": "replay", "pages": len(usable), "dropped": len(dropped)})

        def line_cer(adapted: bool) -> float:
            results = generate_stored(pipe, store, line_ids, lines=True, adapted=adapted)
            return ocr_metrics([result["text"] for result in results], data.records)["cer"]

        history: list[dict[str, Any]] = []

        def end_epoch(losses: Mapping[str, float], cer: float, start: float) -> None:
            entry = {
                "epoch": len(history),
                "loss_lines": losses.get("lines"),
                "loss_pages": losses.get("pages"),
                "val_cer": cer,
                "seconds": time.perf_counter() - start,
            }
            history.append(entry)
            notify({"stage": "epoch", "epochs": epochs, **entry})

        notify({"stage": "score", "lines": len(line_ids), "pages": len(page_ids)})
        start = time.perf_counter()
        frozen_cer = line_cer(adapted=False)
        frozen_pages = generate_stored(pipe, store, page_ids, lines=False, adapted=False)
        end_epoch({}, frozen_cer, start)

        pipe._peft = attach_lora(model, seed)
        trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimiser = torch.optim.AdamW(trained, lr=lr, weight_decay=0.0)
        groups = {kind: [e.id for e in train if e.group == kind] for kind in ("lines", "pages")}
        sizes = {"lines": BATCH_LINES, "pages": BATCH_PAGES}
        first_parts = {"lines": PART_LINES, "pages": PART_PAGES}
        parts = dict(first_parts)  # halved when the memory runs out
        rng = random.Random(seed)
        states = {}
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            losses = train_epoch(model, store, optimiser, plan_epoch(groups, sizes, rng), parts, epoch)
            states[epoch] = lora_state(model)
            with merged_adapter(model):
                cer = line_cer(adapted=True)
            end_epoch(losses, cer, start)

        checked: list[dict[str, Any]] = []

        def pages_pass(epoch: int) -> bool:
            load_lora_state(model, states[epoch])
            with merged_adapter(model):
                adapted_pages = generate_stored(pipe, store, page_ids, lines=False, adapted=True)
            compared = list(zip(data.pages, frozen_pages, adapted_pages, strict=True))
            report = retention_report(
                [entry for entry in compared if entry[0].group == "rendered"],
                [entry for entry in compared if entry[0].group == "real"],
            )
            checked.append({"epoch": epoch, **report})
            notify({"stage": "retention", "epoch": epoch, "passed": report["passed"]})
            return report["passed"]

        selected, passed = select_epoch({entry["epoch"]: entry["val_cer"] for entry in history}, pages_pass)
        load_lora_state(model, states[selected])
    model.eval().requires_grad_(False)
    return {
        "settings": {
            "rank": RANK,
            "alpha": ALPHA,
            "target_modules": LORA_TARGETS,
            "parameters": sum(parameter.numel() for parameter in trained),
            "lr": lr,
            "epochs": epochs,
            "seed": seed,
            "gradient_clip": GRADIENT_CLIP,
            **{f"batch_{kind}": size for kind, size in sizes.items()},
            **{f"part_{kind}": size for kind, size in first_parts.items()},
            **{f"part_{kind}_used": size for kind, size in parts.items()},
        },
        "data": {
            "train_lines": len(groups["lines"]),
            "train_pages": len(groups["pages"]),
            "replay_pages": len(replay["pages"]) if replay else 0,
            "val_lines": len(line_ids),
            "val_rendered_pages": sum(page.group == "rendered" for page in data.pages),
            "val_real_pages": sum(page.group == "real" for page in data.pages),
        },
        "history": history,
        "selected_epoch": selected,
        "retention": {"passed": passed, "checked": checked},
        "sample_digest": data.sample_digest,
        "page_digest": data.page_digest,
        "replay": replay,
        "seconds": time.perf_counter() - started,
    }
