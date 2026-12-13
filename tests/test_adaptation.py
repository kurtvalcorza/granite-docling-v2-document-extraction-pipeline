"""LoRA training on a tiny random model. Its text is meaningless, so nothing here shows how well it learns."""

import contextlib
import inspect
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
import weakref

import numpy as np
import pytest
import torch
from peft.tuners.lora import LoraLayer
from PIL import Image, ImageDraw, ImageFont

from granite_docling_v2_document_extraction_pipeline import GraniteDoclingV2Pipeline, adaptation, pipeline
from granite_docling_v2_document_extraction_pipeline import pages as pages_module
from granite_docling_v2_document_extraction_pipeline.adaptation import (
    LORA_PARAMETERS,
    MAX_PAGE_TARGET,
    Example,
    FeatureStore,
    attach_lora,
    batch_loss,
    lora_config,
    merged_adapter,
    select_epoch,
)
from granite_docling_v2_document_extraction_pipeline.doclang import line_target
from granite_docling_v2_document_extraction_pipeline.pages import Page, pages_digest
from granite_docling_v2_document_extraction_pipeline.samples import dataset_digest
from tiny import tiny_pipeline

OCR_PROMPT = "<doclang> [<ocr>]"
LR = 0.01  # large enough to change the output of the tiny model in one epoch
TEXTS = [
    *("Le 4 mai", "R&D <text> à 5 %", "Séance du conseil municipal", "Vu", "La ville de Belfort", "mai"),
    *("Total des dépenses pour", "1893", "le maire", "Approuvé", "Budget de la voirie"),
]


def picture(text, width=100, height=100):
    """A square becomes one tile (67 prompt tokens) and 200 x 64 becomes four (266), which keeps this fast."""
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((10, 10), text, fill="black", font=ImageFont.load_default(24))
    return image


def record(index):
    size = (200, 64) if index % 4 == 1 else (100, 100)
    return {"id": f"line-{index}", "image": picture(TEXTS[index], *size), "text": TEXTS[index]}


def page(page_id, text, group="rendered"):
    markup = f'<doclang><heading level="2">{text}</heading><text>Body of {text}</text></doclang>'
    doclang = markup if group == "rendered" else None
    pdf_text = f"{text} Body of {text}" if group == "real" else None  # what a PDF text layer would hold
    return Page(page_id, picture(text, 200, 200), doclang, group, None, "drawn by this test", pdf_text)


class NoTestSplit(dict):
    """Splits whose test part must stay unseen: every way to reach it is an error."""

    def __getitem__(self, key):
        assert key != "test", "the test split was read"
        return super().__getitem__(key)

    def _refuse(self, *_):
        raise AssertionError("the splits were not read by name")

    get = values = items = _refuse


TRAIN, VAL = [record(i) for i in range(9)], [record(i) for i in (9, 10)]
LINES = [r["image"] for r in VAL]
PAGES = NoTestSplit(
    train=[page("p-train-0", "Roads"), page("p-train-1", "Water supply"), page("p-train-2", "Schools")],
    validation=[page("p-val-0", "Markets")],
    test=[page("p-test-0", "Never read")],
)
REAL_PAGES = NoTestSplit(
    validation=[page("r-val-0", "Report", "real")],
    replay=[page("r-replay-0", "Annual accounts", "real"), page("r-replay-1", "Harbour dues", "real")],
    test=[page("r-test-0", "Never read either", "real")],
)
REPLAY_IDS = [f"replay/pages/{p.id}" for p in REAL_PAGES["replay"]]
NEVER_READ = [page("r-test-1", "Never read at all", "real")]
DATA = {"pages": PAGES, "real_pages": REAL_PAGES, "lr": LR}


def state_of(model):
    """What `adapt` must leave as it was when it fails."""
    hook_tables = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    return {
        "modules": [(name, type(module)) for name, module in model.named_modules()],
        "hooks": {n: [len(getattr(m, t)) for t in hook_tables] for n, m in model.named_modules()},
        "training": [m.training for m in model.modules()],
        "requires_grad": [p.requires_grad for p in model.parameters()],
        "gradients": [p.grad is not None for p in model.parameters()],
        "attributes": sorted(vars(model)),
        "config": model.config.to_dict(),
        "generation_config": model.generation_config.to_dict(),
    }


def changes(model, before):
    now = state_of(model)
    return {key: (before[key], now[key]) for key in before if now[key] != before[key]}


def base_weights(pipe):
    return [p.detach().clone() for n, p in pipe.model.named_parameters() if ".lora_" not in n]


def same(one, two):
    return len(one) == len(two) and all(torch.equal(a, b) for a, b in zip(one, two, strict=True))


def same_state(one, two):
    return one.keys() == two.keys() and all(torch.equal(one[name], two[name]) for name in one)


@pytest.fixture(scope="module")
def original():
    """The tiny pipeline, its weights and its state."""
    pipe = tiny_pipeline()
    return pipe, base_weights(pipe), state_of(pipe.model)


@pytest.fixture
def tiny(original, tmp_path):
    """The tiny pipeline with short outputs. After every test, removing the adapter must be enough to get the
    original model back."""
    pipe, weights, state = original
    # Not the `monkeypatch` fixture: a test's own patches must be undone before the checks below.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "LINE_TOKENS", 8)
        patch.setattr(pipeline, "PAGE_TOKENS", 10)
        # With 10 tokens every frozen output of a replay page is cut off, so none is usable.
        patch.setattr(adaptation, "MIN_REPLAY_PAGES", 0)
        patch.setattr(tempfile, "tempdir", str(tmp_path))
        yield pipe
    pipe.remove_adapter()
    assert same(base_weights(pipe), weights)
    assert changes(pipe.model, state) == {}
    assert list(tmp_path.glob("**/*.safetensors")) == [], "stored features were left behind"


def transcribe(pipe, **options):
    return pipe.transcribe(LINES, max_new_tokens=8, **options)


def transcribe_attached(pipe):
    """The lines decoded with the LoRA layers as they are, without merging or switching anything."""
    items = [pipeline.encode(pipe.model, pipe.processor, image, OCR_PROMPT) for image in LINES]
    return pipe._generate_results(items, [image.size for image in LINES], OCR_PROMPT, 8, True)


def examples(count=8):
    return [Example(r["id"], r["image"], OCR_PROMPT, line_target(r["text"]), "lines") for r in TRAIN[:count]]


def start_lora(pipe, spread=0.05):
    """LoRA layers as training starts with them, or with values that change the output."""
    pipe._peft = attach_lora(pipe.model, seed=0)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        for name, parameter in pipe.model.named_parameters():
            if ".lora_B." in name and spread:
                parameter.normal_(std=spread)
    pipe.adapter = {}


@contextlib.contextmanager
def stored(pipe, items=None):
    with FeatureStore(pipe.model, pipe.processor) as store:
        for example in examples() if items is None else items:
            store.add(example)
        yield store


def gradients(pipe, part, ids=None):
    with stored(pipe) as store:
        loss = adaptation.accumulate_gradients(pipe.model, store, ids or store.ids, part)
    found = [p.grad.clone() for p in pipe.model.parameters() if p.requires_grad]
    pipe.model.zero_grad(set_to_none=True)
    return loss, found


def without_times(history):
    return [{k: v for k, v in entry.items() if k != "seconds"} for entry in history]


def raise_on_epoch(number, error=RuntimeError):
    def progress(event):
        if event["stage"] == "epoch" and event["epoch"] == number:
            raise error("boom")

    return progress


# --- LoRA layers ---


def test_parameter_count_matches_spec():
    q, kv, mlp = 16 * (1024 + 1024), 16 * (1024 + 256), 16 * (1024 + 2048)
    assert 28 * (2 * q + 2 * kv + 3 * mlp) == LORA_PARAMETERS == 7_110_656


def test_fixed_values():
    config = lora_config()
    assert (config.r, config.lora_alpha, config.lora_dropout, config.bias) == (16, 32, 0.0, "none")
    values = [adaptation.EPOCHS, adaptation.LEARNING_RATE, adaptation.BATCH_LINES, adaptation.BATCH_PAGES]
    assert values == [4, 1e-4, 8, 2]
    assert (adaptation.PART_LINES, adaptation.PART_PAGES, MAX_PAGE_TARGET) == (2, 1, 1536)
    defaults = {n: p.default for n, p in inspect.signature(GraniteDoclingV2Pipeline.adapt).parameters.items()}
    assert (defaults["epochs"], defaults["lr"], defaults["seed"]) == (4, 1e-4, 42)


def test_scoring_uses_the_budgets_of_transcribe_and_convert():
    def default(method, name):
        return inspect.signature(getattr(GraniteDoclingV2Pipeline, method)).parameters[name].default

    assert pipeline.LINE_TOKENS == default("transcribe", "max_new_tokens") == 192
    assert pipeline.LINE_BATCH == default("transcribe", "batch_size") == 8
    assert pipeline.PAGE_TOKENS == default("convert", "max_new_tokens") == 4096
    assert adaptation.SCORED_PAGES == 2 and default("convert_batch", "batch_size") == 1


def test_the_batches_and_budgets_that_reach_the_model(tiny, monkeypatch):
    """Scoring against the public methods, by the calls of `pipeline.generate`. Nothing is decoded here, so
    the real budgets cost no time."""
    monkeypatch.setattr(pipeline, "LINE_TOKENS", 192)
    monkeypatch.setattr(pipeline, "PAGE_TOKENS", 4096)
    calls = []

    def fake(model, processor, items, max_new_tokens):
        calls.append((len(items), max_new_tokens))
        return [([], True) for _ in items]

    monkeypatch.setattr(pipeline, "generate", fake)

    def taken():
        seen = list(calls)
        calls.clear()
        return seen

    images = [r["image"] for r in TRAIN]
    with stored(tiny, examples(9)) as store:
        adaptation.generate_stored(tiny, store, store.ids, lines=True, adapted=False)
        lines = taken()
        adaptation.generate_stored(tiny, store, store.ids[:3], lines=False, adapted=False)
        pages = taken()
    tiny.transcribe(images)
    assert lines == taken() == [(8, 192), (1, 192)]
    tiny.convert_batch(images[:3], batch_size=2)
    assert pages == taken() == [(2, 4096), (1, 4096)]
    # And in a whole run: the original model, one epoch, and its retention check.
    more = with_pages(validation=[*PAGES["validation"], page("p-val-1", "Harbour")])
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA | more)
    replay, scoring = [(2, 4096)], [(2, 192), (2, 4096), (1, 4096)]
    assert calls == replay + scoring + [(2, 192), (2, 4096), (1, 4096)]


def test_only_decoder_lora_is_trainable(tiny):
    start_lora(tiny)
    names = [n for n, p in tiny.model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ".text_model.layers." in n for n in names)
    assert {int(re.search(r"layers\.(\d+)", n)[1]) for n in names} == set(range(4))
    assert len(names) == 4 * 7 * 2  # seven modules per layer, each with an A and a B
    assert {p.dtype for p in tiny.model.parameters()} == {torch.float32}


def test_attaching_leaves_the_callers_random_state(tiny):
    torch.manual_seed(5)
    before = torch.get_rng_state()
    start_lora(tiny)
    assert torch.equal(torch.get_rng_state(), before)


# --- stored features and the loss ---


@pytest.mark.parametrize("route", ["coarse", "fine"])
def test_cached_loss_equals_uncached(tiny, monkeypatch, route):
    """Against a plain forward pass from pixels, with the official processor call and full-length labels."""
    monkeypatch.setattr(tiny.model.config, "density_router_threshold", 0.0 if route == "fine" else 1.0)
    items, fine = examples(3), route == "fine"
    tokenizer = tiny.processor.tokenizer
    total, count = 0.0, 0
    with stored(tiny, items) as store, torch.no_grad():
        for example in items:
            message = {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": example.prompt}],
            }
            prompt = tiny.processor.apply_chat_template([message], add_generation_prompt=True)
            text = prompt + example.target + tokenizer.eos_token
            inputs = tiny.processor(images=example.image, text=text, return_tensors="pt", fine_route=fine)
            size = len(tokenizer(example.target + tokenizer.eos_token, add_special_tokens=False)["input_ids"])
            labels = inputs["input_ids"].clone()
            labels[:, :-size] = -100
            plain = tiny.model(**inputs, fine_route=fine, labels=labels).loss.item()
            batch = store.batch([example.id])
            assert "pixel_values" not in batch
            assert batch_loss(tiny.model, batch).item() == pytest.approx(plain, abs=1e-5)
            batch["mm_encoder_outputs"]["image"].deepstack_features.reverse()
            assert abs(batch_loss(tiny.model, batch).item() - plain) > 2e-4  # the features matter
            total, count = total + plain * size, count + size
        whole = store.batch([example.id for example in items])
        assert (whole["attention_mask"] == 0).any()  # rows of different lengths
        assert batch_loss(tiny.model, whole).item() == pytest.approx(total / count, abs=1e-5)


def test_prompt_and_image_tokens_are_masked(tiny):
    items = examples(3)
    with stored(tiny, items) as store:
        batch = store.batch(store.ids)
    for row, example in enumerate(items):
        labels, ids = batch["labels"][row], batch["input_ids"][row]
        target = tiny.processor.decode(labels[labels != -100], skip_special_tokens=False)
        assert target == example.target + "<|end_of_text|>"
        assert torch.equal(ids[labels != -100], labels[labels != -100])
        assert (ids[labels == -100] == tiny.model.config.image_token_id).any()


def test_transcripts_never_become_control_tokens(tiny):
    """Review focus 1. Every control token of the vocabulary is written as text in one transcript."""
    tokenizer = tiny.processor.tokenizer
    control = {i: t.content for i, t in tokenizer.added_tokens_decoder.items() if not t.normalized}
    assert {"<image>", "<|end_of_text|>", "<text>", "]]>"} <= set(control.values())
    ids = adaptation.target_ids(tiny.processor, line_target(" ".join(control.values())))
    found = [control[i] for i in ids if i in control]
    assert found == ["<doclang>", "<text>", "</text>", "</doclang>", "<|end_of_text|>"]


@pytest.mark.parametrize("token", ["<image>", "<|end_of_text|>", "<|pad|>", "<row_1_col_1>", "<think>"])
def test_a_page_target_with_another_control_token_is_refused(tiny, token):
    bad = Page("p-bad", picture("x"), f"<doclang><text>a {token}</text></doclang>", "rendered", None, "test")
    with pytest.raises(ValueError, match="p-bad"):
        tiny.adapt(TRAIN, VAL, **DATA | with_pages(train=[bad]))
    # docling-core refuses some of these first, but not all.
    example = Example(bad.id, bad.image, "<doclang>", bad.doclang, "pages")
    with pytest.raises(ValueError, match="p-bad.*control token " + re.escape(token)):
        adaptation.check_targets(tiny.processor, [example])


def test_the_longest_page_target(tiny):
    def example(words):
        target = f"<doclang><text>{' a' * words}</text></doclang>"
        return Example("p-long", picture("x"), "<doclang>", target, "pages")

    size = len(adaptation.target_ids(tiny.processor, example(0).target))
    fits = example(MAX_PAGE_TARGET - size)
    assert len(adaptation.target_ids(tiny.processor, fits.target)) == MAX_PAGE_TARGET
    adaptation.check_targets(tiny.processor, [fits])
    with pytest.raises(ValueError, match="p-long.*1537.*1536"):
        adaptation.check_targets(tiny.processor, [example(MAX_PAGE_TARGET - size + 1)])


def test_the_generators_pages_are_accepted(tiny):
    train = pages_module.build_rendered_pages()["train"]
    items = [Example(p.id, p.image, "<doclang>", p.doclang, "pages") for p in train]
    assert len(items) == 48
    adaptation.check_targets(tiny.processor, items)


def test_the_store_keeps_features_on_disk(tiny, tmp_path):
    with stored(tiny, examples(3)) as store:
        files = list(tmp_path.glob("**/*.safetensors"))
        assert len(files) == 3 and store.bytes_on_disk == sum(f.stat().st_size for f in files) > 0
        direct = pipeline.encode(tiny.model, tiny.processor, TRAIN[0]["image"], OCR_PROMPT)
        item = store.load("line-0")  # still in use when the folder is deleted
        assert torch.equal(item.pooled, direct.pooled) and same(item.deepstack, direct.deepstack)
        assert torch.equal(item.input_ids, direct.input_ids) and item.fine == direct.fine
        with pytest.raises(ValueError, match="line-0"):
            store.add(examples(1)[0])
    assert list(tmp_path.iterdir()) == []
    store.close()
    assert item.pooled.isfinite().all()


def test_only_a_new_file_is_synced(tiny, monkeypatch):
    """With stand-ins for the calls that only Linux has."""
    synced, dropped = [], []
    monkeypatch.setattr(os, "fsync", synced.append)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", lambda *call: dropped.append(call[1:]), raising=False)
    with stored(tiny, examples(1)) as store:
        assert len(synced) == 1 and dropped == [(0, 0, 4)]
        store.load("line-0")
        store.load("line-0")
        assert len(synced) == 1 and dropped == [(0, 0, 4)] * 3


@pytest.fixture
def undeletable(monkeypatch):
    """`shutil.rmtree` fails as on Windows while another program has a file open. Returns the attempts."""

    def failing(path, *args, **options):
        attempts.append(path)
        raise PermissionError(13, "in use", str(path))

    attempts, rmtree = [], shutil.rmtree
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(shutil, "rmtree", failing)
    yield attempts
    for path in set(attempts):
        rmtree(path)


def test_a_folder_that_cannot_be_deleted_keeps_the_result(tiny, undeletable, tmp_path):
    with pytest.warns(UserWarning, match="granite-docling-features-") as caught:
        result = tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    [folder] = tmp_path.iterdir()
    assert [str(folder) in str(w.message) for w in caught] == [True]
    assert len(undeletable) > 1  # it tried again
    assert tiny.adapter == result
    assert transcribe(tiny) != transcribe(tiny, use_adapter=False)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_folder_that_cannot_be_deleted_does_not_hide_the_error(tiny, undeletable, error):
    with pytest.warns(UserWarning, match="granite-docling-features-"), pytest.raises(error, match="boom"):
        tiny.adapt(TRAIN, VAL, epochs=1, progress=fail("boom", error), **DATA)
    assert tiny.adapter is None


def test_deleting_is_tried_again_and_spares_only_the_file_in_use(tiny, monkeypatch, tmp_path, recwarn):
    """One file is in use at first and free at the second attempt."""
    waits, unlink = [], os.unlink

    def busy(path, *args, **options):
        if str(path).endswith("0.safetensors") and not waits:
            raise PermissionError(13, "in use", str(path))
        return unlink(path, *args, **options)

    def sleep(seconds):
        waits.append(seconds)
        assert [f.name for f in tmp_path.glob("**/*.safetensors")] == ["0.safetensors"]

    with stored(tiny, examples(3)) as store:
        monkeypatch.setattr(os, "unlink", busy)
        monkeypatch.setattr(time, "sleep", sleep)
        store.close()
    assert len(waits) == 1 and 0 < waits[0] < 2
    assert list(tmp_path.iterdir()) == [] and len(recwarn) == 0


# --- gradients ---


def test_parts_give_the_same_gradients(tiny):
    """The targets have different lengths, so a plain mean over the parts would be wrong."""
    start_lora(tiny)
    loss, whole = gradients(tiny, part=8)
    assert max(g.abs().max() for g in whole) > 1e-4
    for part in (3, 2, 1):
        other, found = gradients(tiny, part=part)
        assert other == pytest.approx(loss, abs=1e-5)
        for a, b in zip(whole, found, strict=True):
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-3)


def test_gradients_of_the_batch_before_are_dropped(tiny):
    start_lora(tiny)
    with stored(tiny) as store:
        found = []
        for ids in (store.ids[:2], store.ids[4:], store.ids[:2]):
            adaptation.accumulate_gradients(tiny.model, store, ids, 2)
            found.append([p.grad.clone() for p in tiny.model.parameters() if p.requires_grad])
    for a, b in zip(found[0], found[2], strict=True):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-4)


def out_of_memory(monkeypatch, limit, on_call=1):
    """`batch_loss` that fails like a GPU for parts above `limit`, from its `on_call`-th such call in a batch.

    Returns the part sizes in order. At each call it checks that nothing of a failed attempt is alive."""
    sizes, failed, large = [], [], [0]

    def fake(model, batch):
        rows = len(batch["input_ids"])
        sizes.append(rows)
        if failed:
            assert all(reference() is None for reference in failed), "the failed attempt is still in memory"
            assert all(p.grad is None for p in model.parameters()), "its gradients were kept"
            failed.clear()
        if rows > limit:
            large[0] += 1
            if large[0] >= on_call:
                large[0] = 0
                failed.append(weakref.ref(batch["labels"]))
                raise torch.OutOfMemoryError("simulated")
        return batch_loss(model, batch)

    monkeypatch.setattr(adaptation, "batch_loss", fake)
    return sizes


def test_out_of_memory_halves_the_part_and_repeats_the_batch(tiny, monkeypatch):
    """It fails on the second part, when the first one has left gradients already."""
    start_lora(tiny)
    _, expected = gradients(tiny, part=1)
    sizes = out_of_memory(monkeypatch, limit=1, on_call=2)
    parts = {"lines": 4, "pages": 1}
    with stored(tiny) as store:
        adaptation.batch_gradients(tiny.model, store, "lines", store.ids, parts)
    found = [p.grad for p in tiny.model.parameters() if p.requires_grad]
    assert sizes == [4, 4, 2, 2, *[1] * 8] and parts == {"lines": 1, "pages": 1}
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-3) for a, b in zip(expected, found, strict=True))


def test_out_of_memory_with_one_sample_is_an_error(tiny, monkeypatch):
    before = transcribe(tiny)
    sizes = out_of_memory(monkeypatch, limit=0)
    with pytest.raises(torch.OutOfMemoryError, match="simulated"):
        tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert sizes in ([2, 1], [1]) and tiny.adapter is None and transcribe(tiny) == before


@pytest.mark.parametrize(("count", "part", "attempts"), [(1, 2, [1]), (3, 8, [3, 1]), (5, 8, [5, 2, 1])])
def test_no_attempt_is_repeated_with_the_same_examples(tiny, monkeypatch, count, part, attempts):
    start_lora(tiny)
    sizes = out_of_memory(monkeypatch, limit=0)
    with stored(tiny, examples(count)) as store, pytest.raises(torch.OutOfMemoryError):
        adaptation.batch_gradients(tiny.model, store, "lines", store.ids, {"lines": part})
    assert sizes == attempts


def test_the_smaller_part_is_kept_and_recorded(tiny, monkeypatch):
    plain = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    monkeypatch.setattr(adaptation, "PART_PAGES", 2)
    sizes = out_of_memory(monkeypatch, limit=1)
    result = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    assert sizes.count(2) == 2  # one failure for lines and one for pages in the whole run
    used = ("part_lines", "part_lines_used", "part_pages", "part_pages_used")
    assert [result["settings"][key] for key in used] == [2, 1, 2, 1]
    assert [plain["settings"][key] for key in used] == [2, 2, 1, 1]
    for a, b in zip(plain["history"], result["history"], strict=True):
        assert a["val_cer"] == b["val_cer"]
        if a["epoch"]:
            assert a["loss_lines"] == pytest.approx(b["loss_lines"], rel=1e-3)


# --- merging ---


def lora_calls(pipe):
    """Grows with every use of a LoRA layer that is not merged."""
    calls = []
    for module in pipe.model.modules():
        if isinstance(module, LoraLayer):
            module.lora_A["default"].register_forward_pre_hook(lambda *_: calls.append(1))
    return calls


def test_merging_changes_nothing_after_it(tiny):
    frozen = transcribe(tiny)
    start_lora(tiny)
    before, attached = base_weights(tiny), transcribe_attached(tiny)
    assert [r["doclang"] for r in attached] != [r["doclang"] for r in frozen]
    calls = lora_calls(tiny)
    with merged_adapter(tiny.model):
        assert transcribe_attached(tiny) == attached and not calls
        assert not same(before, base_weights(tiny))
    assert same(before, base_weights(tiny))
    assert transcribe_attached(tiny) == attached and calls


def test_requests_merge_the_adapter_while_they_decode(tiny, monkeypatch):
    start_lora(tiny)
    attached = transcribe_attached(tiny)
    weights, lora, state = base_weights(tiny), adaptation.lora_state(tiny.model), state_of(tiny.model)
    merged, calls = {"encode": [], "generate": []}, lora_calls(tiny)

    def watch(name):
        def watching(*args):
            layers = [m for m in tiny.model.modules() if isinstance(m, LoraLayer)]
            merged[name].append({layer.merged for layer in layers})
            return function(*args)

        function = getattr(pipeline, name)
        monkeypatch.setattr(pipeline, name, watching)

    watch("encode")
    watch("generate")

    def unchanged():
        found = adaptation.lora_state(tiny.model)
        assert same(base_weights(tiny), weights)
        assert found.keys() == lora.keys() and all(torch.equal(found[n], lora[n]) for n in lora)
        assert {k for k in changes(tiny.model, state)} <= {"hooks"}  # those of `lora_calls`

    assert transcribe(tiny) == attached
    unchanged()
    assert tiny.evaluate(VAL, max_new_tokens=8)["hypotheses"] == [r["text"] for r in attached]
    one = tiny.convert(LINES[0], tasks=["ocr"], max_new_tokens=8)
    assert [one, *tiny.convert_batch(LINES[1:], tasks=["ocr"], max_new_tokens=8)] == attached
    assert not calls and merged == {"encode": [{False}] * 6, "generate": [{True}] * 4}
    unchanged()
    for error in (RuntimeError, KeyboardInterrupt):
        with monkeypatch.context() as patch, pytest.raises(error, match="stopped"):
            patch.setattr(pipeline, "generate", fail("stopped", error))
            transcribe(tiny)
        unchanged()
    assert transcribe(tiny) == attached


def test_merging_is_undone_exactly_after_errors(tiny):
    start_lora(tiny)
    before = base_weights(tiny)
    for error in (RuntimeError, KeyboardInterrupt):
        with pytest.raises(error), merged_adapter(tiny.model):
            raise error
    assert same(before, base_weights(tiny))
    layers = [m for m in tiny.model.modules() if isinstance(m, LoraLayer)]
    assert not any(layer.merged for layer in layers)
    # Control: PEFT's own way back subtracts, and that is not exact.
    kept = [layer.get_base_layer().weight.detach().clone() for layer in layers]
    for layer in layers:
        layer.merge()
        layer.unmerge()
    assert not same(kept, [layer.get_base_layer().weight for layer in layers])
    for layer, weight in zip(layers, kept, strict=True):
        layer.get_base_layer().weight.data = weight


def test_merging_needs_an_unmerged_adapter(tiny):
    with pytest.raises(ValueError, match="LoRA"), merged_adapter(tiny.model):
        pass
    start_lora(tiny)
    again = merged_adapter(tiny.model)
    with merged_adapter(tiny.model), pytest.raises(ValueError, match="merged"), again:
        pass


# --- choosing the epoch ---


def test_epoch_selection():
    checked = []

    def pages_pass(epoch):
        checked.append(epoch)
        return epoch in {1, 3}

    assert select_epoch({0: 0.5, 1: 0.9, 2: 0.3, 3: 0.8}, pages_pass) == (3, True)  # 2 fails retention
    assert checked == [2, 3]  # lowest CER first, and it stops at the first pass
    assert select_epoch({0: 0.5, 1: 0.4, 2: 0.3}, lambda epoch: False) == (2, False)
    assert select_epoch({0: 0.1, 1: 0.9}, lambda epoch: True) == (1, True)  # epoch 0 never wins
    assert select_epoch({0: 0.1, 2: 0.4, 1: 0.4}, lambda epoch: True) == (1, True)  # equal: the earlier one
    with pytest.raises(ValueError, match="epoch"):
        select_epoch({0: 0.1}, lambda epoch: True)


# --- a whole run ---


@pytest.fixture
def count_vision_calls(monkeypatch):
    calls = []

    def counting(model, processor, image, *rest):
        calls.append(image.tobytes())
        return encode(model, processor, image, *rest)

    encode = pipeline.encode
    monkeypatch.setattr(pipeline, "encode", counting)
    return calls


def test_scored_images_are_encoded_once(tiny, count_vision_calls):
    tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    images = [r["image"] for r in TRAIN + VAL]
    images += [p.image for p in PAGES["train"] + PAGES["validation"] + REAL_PAGES["validation"]]
    images += [p.image for p in REAL_PAGES["replay"]]
    assert sorted(count_vision_calls) == sorted(image.tobytes() for image in images)


def test_adapter_off_is_the_original_model(tiny):
    before = transcribe(tiny)
    assert transcribe(tiny, use_adapter=False) == before
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    on = transcribe(tiny)
    assert [r["doclang"] for r in on] != [r["doclang"] for r in before]
    assert all(r["adapted"] is True for r in on)
    assert transcribe(tiny, use_adapter=False) == before and not before[0]["adapted"]
    assert transcribe(tiny) == on  # and it is on again
    with pytest.raises(RuntimeError, match="stopped"), pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "generate", fail("stopped"))
        transcribe(tiny, use_adapter=False)
    assert transcribe(tiny) == on
    assert not tiny.model.training and not any(p.requires_grad for p in tiny.model.parameters())
    tiny.remove_adapter()
    assert tiny.adapter is None and transcribe(tiny) == before
    tiny.remove_adapter()
    assert transcribe(tiny) == before


def test_a_snapshot_puts_the_first_adapter_back_after_a_second(tiny):
    """What the notebook's own-data section does: a second adapter on the same model, then the first again,
    also after the second training was interrupted."""
    before = transcribe(tiny)
    assert tiny.adapter_snapshot() is None
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    first_weights, first_record, first_output = (
        adaptation.lora_state(tiny.model),
        dict(tiny.adapter),
        transcribe(tiny),
    )
    kept = tiny.adapter_snapshot()
    tiny.adapt(TRAIN, VAL, epochs=1, seed=7, **DATA)
    assert not same_state(adaptation.lora_state(tiny.model), first_weights)
    tiny.restore_adapter(kept)
    assert same_state(adaptation.lora_state(tiny.model), first_weights)
    assert tiny.adapter == first_record and transcribe(tiny) == first_output
    assert transcribe(tiny, use_adapter=False) == before
    assert not tiny.model.training and not any(p.requires_grad for p in tiny.model.parameters())
    with pytest.raises(KeyboardInterrupt):
        tiny.adapt(TRAIN, VAL, epochs=1, seed=7, progress=raise_on_epoch(1, KeyboardInterrupt), **DATA)
    assert tiny.adapter is None
    tiny.restore_adapter(kept)
    assert tiny.adapter == first_record and transcribe(tiny) == first_output
    kept["record"]["selected_epoch"] = -1  # the restored record is a copy
    assert tiny.adapter == first_record
    tiny.restore_adapter(None)
    assert tiny.adapter is None and transcribe(tiny) == before


def test_a_snapshot_of_another_model_is_refused(tiny):
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    kept = tiny.adapter_snapshot()
    kept["weights"].pop(next(iter(kept["weights"])))
    with pytest.raises(ValueError, match="LoRA weights of this model"):
        tiny.restore_adapter(kept)
    assert tiny.adapter is None and tiny._peft is None


def test_a_snapshot_with_wrong_shapes_or_record_is_refused(tiny):
    """Final review F-A2: a broadcastable (1, 64) lora_A used to load as a different adapter."""
    from granite_docling_v2_document_extraction_pipeline import artifact

    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert set(tiny.adapter) == adaptation.RECORD_KEYS
    assert artifact.TRAINING_KEYS | {"sample_digest", "retention"} == adaptation.RECORD_KEYS
    good = tiny.adapter_snapshot()
    narrow = {
        name: (value[:1].clone().fill_(0.5) if ".lora_A." in name else value)
        for name, value in good["weights"].items()
    }
    assert any(tuple(v.shape)[0] == 1 for v in narrow.values())
    cases = [
        ({"record": good["record"], "weights": narrow}, r"lora_A.*\(1, "),
        (
            {"record": good["record"], "weights": {k: v.double() for k, v in good["weights"].items()}},
            "float64",
        ),
        ({"record": {"selected_epoch": 1}, "weights": good["weights"]}, "record is not one of `adapt`"),
        (
            {"record": dict(good["record"], extra=1), "weights": good["weights"]},
            "record is not one of `adapt`",
        ),
        ({"record": [1, 2], "weights": good["weights"]}, "record is not one of `adapt`"),
    ]
    for snapshot, message in cases:
        tiny.restore_adapter(good)
        with pytest.raises(ValueError, match=message):
            tiny.restore_adapter(snapshot)
        assert tiny.adapter is None and tiny._peft is None
    tiny.restore_adapter(good)
    assert same_state(adaptation.lora_state(tiny.model), good["weights"])


def test_the_scores_are_those_of_the_public_methods(tiny, monkeypatch):
    """Two epochs, and no epoch passes, so both are checked. The weights of each epoch are taken in
    `progress` and put back after the run; every score must be what they give then."""
    compared, weights = [], {}

    def failing_report(rendered, real):
        compared.append(rendered + real)
        return report(rendered, real) | {"passed": False}

    def keep_weights(event):
        if event["stage"] == "epoch" and event["epoch"]:
            weights[event["epoch"]] = adaptation.lora_state(tiny.model)

    report = adaptation.retention_report
    monkeypatch.setattr(adaptation, "retention_report", failing_report)
    frozen = tiny.evaluate(VAL, max_new_tokens=8)["cer"]
    sets = with_pages(validation=[*PAGES["validation"], page("p-val-1", "Harbour")])
    result = tiny.adapt(TRAIN, VAL, epochs=2, progress=keep_weights, **DATA | sets)
    assert result["history"][0]["val_cer"] == frozen
    checked = [entry["epoch"] for entry in result["retention"]["checked"]]
    assert sorted(checked) == [1, 2] and len(compared) == 2
    shown = sets["pages"]["validation"] + REAL_PAGES["validation"]
    images, options = [p.image for p in shown], {"max_new_tokens": 10, "batch_size": 2}
    untuned = tiny.convert_batch(images, use_adapter=False, **options)
    outputs = []
    for epoch, entries in zip(checked, compared, strict=True):
        adaptation.load_lora_state(tiny.model, weights[epoch])
        assert result["history"][epoch]["val_cer"] == tiny.evaluate(VAL, max_new_tokens=8)["cer"]
        assert [entry[0] for entry in entries] == shown
        assert [entry[1] for entry in entries] == untuned
        assert [entry[2] for entry in entries] == tiny.convert_batch(images, **options)
        outputs.append([entry[2]["doclang"] for entry in entries])
    assert outputs[0] != outputs[1]  # so the weights of another epoch would be noticed
    assert all(output != [r["doclang"] for r in untuned] for output in outputs)


def test_one_epoch_against_a_loop_written_by_hand(tiny, monkeypatch):
    """The run's own batches again, with the settings of the specification written out."""
    batches = record_batches(monkeypatch)
    result = tiny.adapt(TRAIN, VAL, epochs=1, seed=3, **DATA)
    found, batches = adaptation.lora_state(tiny.model), list(batches)
    tiny.remove_adapter()

    attach_lora(tiny.model, seed=3)
    weights = {n: p for n, p in tiny.model.named_parameters() if p.requires_grad}
    optimiser = torch.optim.AdamW(weights.values(), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    norms, sums, counts = [], {"lines": 0.0, "pages": 0.0}, {"lines": 0, "pages": 0}
    items = [
        Example(f"train/lines/{r['id']}", r["image"], OCR_PROMPT, line_target(r["text"]), "lines")
        for r in TRAIN
    ]
    items += [
        Example(f"train/pages/{p.id}", p.image, "<doclang>", p.doclang, "pages") for p in PAGES["train"]
    ]
    with stored(tiny, items) as store:
        for kind, ids in batches:
            tokens = store.target_tokens(ids)
            optimiser.zero_grad()
            size = {"lines": 2, "pages": 1}[kind]
            for start in range(0, len(ids), size):
                part = ids[start : start + size]
                total = batch_loss(tiny.model, store.batch(part)) * store.target_tokens(part)
                sums[kind] += total.item()
                (total / tokens).backward()
            counts[kind] += tokens
            norms.append(math.sqrt(sum(p.grad.double().square().sum().item() for p in weights.values())))
            for p in weights.values():
                p.grad *= min(1.0, 1.0 / norms[-1])
            optimiser.step()
    assert max(norms) > 1.1  # so clipping matters
    epoch = result["history"][1]
    for kind in sums:
        assert epoch[f"loss_{kind}"] == pytest.approx(sums[kind] / counts[kind], rel=1e-6)
    assert weights.keys() == found.keys()
    for name, value in weights.items():
        # The mean, because AdamW turns the rounding of a gradient near zero into a visible step of one value.
        assert (value - found[name]).abs().mean() < 1e-6, name


def test_one_epoch_with_replay_pages_against_a_loop_written_by_hand(tiny, monkeypatch):
    """As above, but two replay pages are usable, so the batches hold lines, drawn pages and replay pages
    whose targets are the frozen outputs."""
    frozen = {i: GOOD.replace("Accounts", word) for i, word in zip(REPLAY_IDS, ("One", "Two"), strict=True)}
    original = adaptation.generate_stored

    def generate(pipe, store, ids, *, lines, adapted):
        if list(ids) != REPLAY_IDS:
            return original(pipe, store, ids, lines=lines, adapted=adapted)
        return [{"doclang": frozen[i], "truncated": False} for i in ids]

    monkeypatch.setattr(adaptation, "generate_stored", generate)
    batches = record_batches(monkeypatch)
    result = tiny.adapt(TRAIN, VAL, epochs=1, seed=3, **DATA)
    found, batches = adaptation.lora_state(tiny.model), list(batches)
    tiny.remove_adapter()
    assert result["data"]["replay_pages"] == 2 and result["replay"]["pages"] == ["r-replay-0", "r-replay-1"]
    taken = {kind: {i for k, ids in batches if k == kind for i in ids} for kind in ("lines", "pages")}
    assert taken["lines"] and set(REPLAY_IDS) <= taken["pages"], "lines and replay pages are both trained on"

    attach_lora(tiny.model, seed=3)
    weights = {n: p for n, p in tiny.model.named_parameters() if p.requires_grad}
    optimiser = torch.optim.AdamW(weights.values(), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    norms, sums, counts = [], {"lines": 0.0, "pages": 0.0}, {"lines": 0, "pages": 0}
    items = [
        Example(f"train/lines/{r['id']}", r["image"], OCR_PROMPT, line_target(r["text"]), "lines")
        for r in TRAIN
    ]
    items += [
        Example(f"train/pages/{p.id}", p.image, "<doclang>", p.doclang, "pages") for p in PAGES["train"]
    ]
    items += [
        Example(f"replay/pages/{p.id}", p.image, "<doclang>", frozen[f"replay/pages/{p.id}"], "pages")
        for p in REAL_PAGES["replay"]
    ]
    with stored(tiny, items) as store:
        for kind, ids in batches:
            tokens = store.target_tokens(ids)
            optimiser.zero_grad()
            size = {"lines": 2, "pages": 1}[kind]
            for start in range(0, len(ids), size):
                part = ids[start : start + size]
                total = batch_loss(tiny.model, store.batch(part)) * store.target_tokens(part)
                sums[kind] += total.item()
                (total / tokens).backward()
            counts[kind] += tokens
            norms.append(math.sqrt(sum(p.grad.double().square().sum().item() for p in weights.values())))
            for p in weights.values():
                p.grad *= min(1.0, 1.0 / norms[-1])
            optimiser.step()
    assert max(norms) > 1.1  # so clipping matters
    epoch = result["history"][1]
    for kind in sums:
        assert epoch[f"loss_{kind}"] == pytest.approx(sums[kind] / counts[kind], rel=1e-6)
    assert weights.keys() == found.keys()
    for name, value in weights.items():
        assert (value - found[name]).abs().mean() < 1e-6, name


def test_a_line_and_a_page_may_have_the_same_id(tiny):
    """In both splits. The adapter that is loaded must not be lost to it either."""
    train = [renamed(0, "p-train-0"), *TRAIN[1:]]
    val = [renamed(9, "p-val-0"), renamed(10, "r-val-0")]
    result = tiny.adapt(train, val, epochs=1, **DATA)
    plain = tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert without_times(result["history"]) == without_times(plain["history"])
    assert result["retention"] == plain["retention"]


def test_second_run_starts_from_the_original(tiny):
    random.seed(1)
    first = tiny.adapt(TRAIN, VAL, epochs=1, seed=1, **DATA)
    output = transcribe(tiny)
    random.seed(2)
    torch.manual_seed(99)
    second = tiny.adapt(TRAIN, VAL, epochs=1, seed=1, **DATA)
    assert without_times(first["history"]) == without_times(second["history"])
    assert transcribe(tiny) == output
    other = tiny.adapt(TRAIN, VAL, epochs=1, seed=2, **DATA)
    assert without_times(other["history"]) != without_times(first["history"])


@pytest.fixture
def start_of_run(tiny, monkeypatch):
    """What a run with a given seed starts with: the LoRA weights, and the batches of two epochs. Nothing is
    trained or decoded."""

    def start(seed):
        starts, epochs = [], []

        def fake_epoch(model, store, optimiser, batches, parts, epoch):
            starts.append(adaptation.lora_state(model))
            epochs.append(batches)
            return {"lines": 1.0, "pages": 1.0}

        with monkeypatch.context() as patch:
            patch.setattr(adaptation, "train_epoch", fake_epoch)
            patch.setattr(
                pipeline, "generate", lambda model, processor, items, budget: [([], True)] * len(items)
            )
            tiny.adapt(TRAIN, VAL, epochs=2, seed=seed, **DATA)
        return [value for name, value in starts[0].items() if ".lora_A." in name], epochs

    return start


def test_the_seed_decides_the_first_lora_weights(start_of_run):
    first, again, other = (start_of_run(seed)[0] for seed in (1, 1, 2))
    assert same(first, again) and not any(torch.equal(a, b) for a, b in zip(first, other, strict=True))


def test_the_seed_decides_the_order(start_of_run):
    first, again, other = (start_of_run(seed)[1] for seed in (1, 1, 2))
    assert first == again and first != other


def test_the_selected_epoch_is_loaded(tiny, monkeypatch):
    """Epoch 1 of a run of two, against a run that ends after one epoch."""
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    expected = adaptation.lora_state(tiny.model)
    monkeypatch.setattr(adaptation, "select_epoch", lambda cer, pages_pass: (1, pages_pass(2)))
    result = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    found = adaptation.lora_state(tiny.model)
    assert result["selected_epoch"] == 1 and result["retention"]["checked"][0]["epoch"] == 2
    assert expected.keys() == found.keys() and all(torch.equal(expected[n], found[n]) for n in expected)


def record_batches(monkeypatch):
    """The `(kind, ids)` of every training batch from now on, in order."""
    batches = []

    def recording(model, store, kind, ids, parts):
        batches.append((kind, list(ids)))
        return gradients_of(model, store, kind, ids, parts)

    gradients_of = adaptation.batch_gradients
    monkeypatch.setattr(adaptation, "batch_gradients", recording)
    return batches


def test_every_epoch_takes_every_line_and_page_once(tiny, monkeypatch):
    batches = record_batches(monkeypatch)
    tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    assert len(batches) == 2 * (2 + 2)  # nine lines in batches of 8, three pages in batches of 2
    epochs = batches[:4], batches[4:]
    for epoch in epochs:
        taken = {kind: [i for k, ids in epoch for i in ids if k == kind] for kind in ("lines", "pages")}
        assert len(taken["lines"]) == len(set(taken["lines"])) == 9
        assert len(taken["pages"]) == len(set(taken["pages"])) == 3
        assert all(len(ids) <= {"lines": 8, "pages": 2}[kind] for kind, ids in epoch)
    assert epochs[0] != epochs[1]


def test_training_mode_returns_after_scoring(tiny, monkeypatch):
    training, scoring = [], []

    def watched_loss(model, batch):
        training.append(all(m.training for m in model.modules()) and torch.is_grad_enabled())
        loss = batch_loss(model, batch)
        assert loss.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
        return loss

    def watched_generate(model, *rest):
        scoring.append(not any(m.training for m in model.modules()))
        return generate(model, *rest)

    generate = pipeline.generate
    monkeypatch.setattr(adaptation, "batch_loss", watched_loss)
    monkeypatch.setattr(pipeline, "generate", watched_generate)
    tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    assert all(training) and all(scoring) and len(training) == 2 * (5 + 3)


def test_the_result(tiny):
    result = tiny.adapt(TRAIN, VAL, epochs=2, seed=7, **DATA)
    text = json.dumps(result)
    assert json.loads(text) == result == tiny.adapter
    assert not any(r["text"] in text for r in TRAIN + VAL if len(r["text"]) > 5)
    assert "Body of" not in text and "doclang>" not in text
    expected = {"rank": 16, "alpha": 32, "lr": LR, "epochs": 2, "seed": 7, "batch_lines": 8, "batch_pages": 2}
    assert expected.items() <= result["settings"].items()
    assert result["settings"]["parameters"] == sum(
        p.numel() for n, p in tiny.model.named_parameters() if ".lora_" in n
    )
    history = result["history"]
    assert [entry["epoch"] for entry in history] == [0, 1, 2]
    assert history[0]["loss_lines"] is None and history[0]["loss_pages"] is None
    for entry in history:
        assert set(entry) == {"epoch", "loss_lines", "loss_pages", "val_cer", "seconds"}
        assert entry["val_cer"] >= 0 and entry["seconds"] > 0
    assert all(math.isfinite(e["loss_lines"]) and math.isfinite(e["loss_pages"]) for e in history[1:])
    retention = result["retention"]
    assert retention["passed"] is any(entry["passed"] for entry in retention["checked"])
    assert all(len(entry["rules"]) == 4 for entry in retention["checked"])
    assert result["selected_epoch"] in {1, 2}
    assert result["sample_digest"] == dataset_digest(TRAIN + VAL)
    used = {"train": PAGES["train"], "validation": PAGES["validation"] + REAL_PAGES["validation"]}
    assert result["page_digest"] == pages_digest(used)
    assert result["replay"] == {
        "pages": [],
        "dropped": ["r-replay-0", "r-replay-1"],
        "targets_sha256": adaptation.targets_digest([]),
    }
    assert result["data"]["train_pages"] == 3 and result["data"]["replay_pages"] == 0
    result["history"].clear()
    assert tiny.adapter["history"], "the caller shares the pipeline's record"


# --- replay pages ---

GOOD = '<doclang><heading level="2">Accounts</heading><text>Body of the accounts</text></doclang>'


def replay_case(processor):
    """Five replay pages and frozen outputs: one usable, four that cannot be trained on."""
    pages = [page(f"r-{index}", f"Page {index}", "real") for index in range(5)]
    examples = [adaptation._page_example("replay", p, "") for p in pages]
    results = [
        {"doclang": GOOD, "truncated": False},
        {"doclang": GOOD, "truncated": True},
        {"doclang": "<doclang><text>open", "truncated": False},
        {"doclang": "<doclang><text>" + "word " * 3000 + "</text></doclang>", "truncated": False},
        {"doclang": "<doclang></doclang>", "truncated": False},
    ]
    return examples, results


def test_replay_outputs_that_cannot_be_trained_on_are_dropped(tiny, capsys, monkeypatch):
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 1)
    examples, results = replay_case(tiny.processor)
    usable, dropped = adaptation.replay_targets(tiny.processor, examples, results)
    assert [(e.id, e.target, e.group) for e in usable] == [("replay/pages/r-0", GOOD, "pages")]
    assert dropped == ["r-1", "r-2", "r-3", "r-4"]
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 4 and all(f"r-{i}" in line for i, line in enumerate(printed, 1))
    assert (
        "truncated" in printed[0]
        and "parse" in printed[1]
        and "tokens" in printed[2]
        and "text" in printed[3]
    )
    assert all(e.target == "" for e in examples), "the given examples are not changed"


def test_too_few_usable_replay_pages_stop_with_one_line(tiny, monkeypatch):
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 2)
    examples, results = replay_case(tiny.processor)
    with pytest.raises(RuntimeError, match=r"1 of 5 replay pages .* 2 are needed") as error:
        adaptation.replay_targets(tiny.processor, examples, results)
    assert "\n" not in str(error.value)


def test_a_run_without_enough_replay_pages_stops_and_keeps_the_original(tiny, monkeypatch):
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 1)  # the 10-token outputs are all cut off
    with pytest.raises(RuntimeError, match="0 of 2 replay pages"):
        tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert tiny.adapter is None and tiny._peft is None
    assert not any(isinstance(module, LoraLayer) for module in tiny.model.modules())


def test_the_minimum_and_the_budget_of_the_frozen_replay_outputs():
    assert adaptation.MIN_REPLAY_PAGES == 16 and pages_module.REPLAY_PAGES == 24
    assert pipeline.PAGE_TOKENS == 4096


def test_usable_replay_pages_are_trained_on_with_the_frozen_output(tiny, monkeypatch):
    """The frozen outputs are replaced, since the tiny model writes no DocLang."""
    batches, original, replayed = record_batches(monkeypatch), adaptation.generate_stored, []

    def generate(pipe, store, ids, *, lines, adapted):
        if list(ids) != REPLAY_IDS:
            return original(pipe, store, ids, lines=lines, adapted=adapted)
        assert pipe._peft is None and not adapted and not lines, "the frozen model, with the page budget"
        replayed.append(original(pipe, store, ids, lines=lines, adapted=adapted))
        return [{"doclang": GOOD.replace("Accounts", i), "truncated": False} for i in ("One", "Two")]

    monkeypatch.setattr(adaptation, "generate_stored", generate)
    trained_on, batch = {}, FeatureStore.batch

    def watched_batch(store, ids):
        for example_id in ids:
            if example_id in REPLAY_IDS:
                trained_on.setdefault(example_id, []).append(store._entries[example_id].target.tolist())
        return batch(store, ids)

    monkeypatch.setattr(FeatureStore, "batch", watched_batch)
    result = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    assert len(replayed) == 1, "one frozen pass, before the training"
    # The tokens the store trains on are those of the frozen DocLang, in every batch of every epoch.
    for example_id, frozen in zip(REPLAY_IDS, ("One", "Two"), strict=True):
        expected = adaptation.target_ids(tiny.processor, GOOD.replace("Accounts", frozen))
        assert trained_on[example_id] and all(tokens == expected for tokens in trained_on[example_id])
    targets = [
        ("r-replay-0", GOOD.replace("Accounts", "One")),
        ("r-replay-1", GOOD.replace("Accounts", "Two")),
    ]
    assert result["replay"] == {
        "pages": ["r-replay-0", "r-replay-1"],
        "dropped": [],
        "targets_sha256": adaptation.targets_digest(targets),
    }
    assert result["data"]["train_pages"] == 5 and result["data"]["replay_pages"] == 2
    for epoch in (batches[: len(batches) // 2], batches[len(batches) // 2 :]):
        taken = [i for kind, ids in epoch for i in ids if kind == "pages"]
        assert sorted(taken) == sorted([f"train/pages/{p.id}" for p in PAGES["train"]] + REPLAY_IDS)
    used = {"train": PAGES["train"], "validation": PAGES["validation"] + REAL_PAGES["validation"]}
    assert result["page_digest"] == pages_digest(used), "the digest of the checked pages is unchanged"


@pytest.mark.parametrize("token", ["<|pad|>", "<|end_of_text|>"])
def test_a_frozen_output_that_parses_but_holds_a_control_token_is_dropped(tiny, capsys, monkeypatch, token):
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 1)
    doclang = f"<doclang><text>a {token}</text></doclang>"
    adaptation.to_document(doclang)  # docling-core reads it, so only check_targets can drop it
    pages = [page(f"r-{index}", f"Page {index}", "real") for index in range(2)]
    examples = [adaptation._page_example("replay", p, "") for p in pages]
    results = [{"doclang": GOOD, "truncated": False}, {"doclang": doclang, "truncated": False}]
    usable, dropped = adaptation.replay_targets(tiny.processor, examples, results)
    assert [e.id for e in usable] == ["replay/pages/r-0"] and dropped == ["r-1"]
    printed = capsys.readouterr().out.splitlines()
    assert printed == [f"replay page r-1 dropped: the target contains the control token {token}"]


def test_a_refusal_without_a_colon_drops_the_page_with_the_whole_message(tiny, capsys, monkeypatch):
    """The reason is what follows the first ': ' of the refusal, or the whole refusal when it has none."""
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 0)

    def refuse(processor, examples):
        raise ValueError("refused without a colon")

    monkeypatch.setattr(adaptation, "check_targets", refuse)
    examples = [adaptation._page_example("replay", page("r-0", "Page 0", "real"), "")]
    usable, dropped = adaptation.replay_targets(
        tiny.processor, examples, [{"doclang": GOOD, "truncated": False}]
    )
    assert usable == [] and dropped == ["r-0"]
    assert capsys.readouterr().out.splitlines() == ["replay page r-0 dropped: refused without a colon"]


@pytest.mark.parametrize("usable", [15, 16])
def test_the_minimum_of_usable_replay_pages_is_16(tiny, monkeypatch, usable):
    """The tiny fixture sets the minimum to 0; here it is the real value."""
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 16)
    pages = [page(f"r-{index}", f"Page {index}", "real") for index in range(17)]
    examples = [adaptation._page_example("replay", p, "") for p in pages]
    results = [{"doclang": GOOD, "truncated": index >= usable} for index in range(17)]
    if usable < 16:
        with pytest.raises(RuntimeError, match=r"only 15 of 17 replay pages .* 16 are needed"):
            adaptation.replay_targets(tiny.processor, examples, results)
    else:
        found, dropped = adaptation.replay_targets(tiny.processor, examples, results)
        assert len(found) == 16 and dropped == ["r-16"]


def test_a_run_with_usable_and_dropped_replay_pages(tiny, monkeypatch):
    """Of three replay pages one is usable; the two dropped ones never reach a batch."""
    monkeypatch.setattr(adaptation, "MIN_REPLAY_PAGES", 1)
    replay = [*REAL_PAGES["replay"], page("r-replay-2", "Tide tables", "real")]
    real = NoTestSplit(validation=REAL_PAGES["validation"], replay=replay, test=NEVER_READ)
    ids = [f"replay/pages/{p.id}" for p in replay]
    batches, original = record_batches(monkeypatch), adaptation.generate_stored
    frozen = [
        {"doclang": GOOD, "truncated": False},
        {"doclang": GOOD, "truncated": True},
        {"doclang": "<doclang><text>a <|pad|></text></doclang>", "truncated": False},
    ]

    def generate(pipe, store, wanted, *, lines, adapted):
        if list(wanted) != ids:
            return original(pipe, store, wanted, lines=lines, adapted=adapted)
        return frozen

    monkeypatch.setattr(adaptation, "generate_stored", generate)
    seen, batch = set(), FeatureStore.batch

    def watched_batch(store, wanted):
        seen.update(wanted)
        return batch(store, wanted)

    monkeypatch.setattr(FeatureStore, "batch", watched_batch)
    result = tiny.adapt(TRAIN, VAL, epochs=2, **DATA | {"real_pages": real})
    assert result["replay"] == {
        "pages": ["r-replay-0"],
        "dropped": ["r-replay-1", "r-replay-2"],
        "targets_sha256": adaptation.targets_digest([("r-replay-0", GOOD)]),
    }
    assert result["data"]["train_pages"] == 4 and result["data"]["replay_pages"] == 1
    trained = {i for _, taken in batches for i in taken}
    assert ids[0] in trained and ids[0] in seen
    assert not {ids[1], ids[2]} & (trained | seen), "a dropped page was trained on"


def test_the_target_digest_depends_on_ids_and_targets():
    digest = adaptation.targets_digest
    assert digest([("a", "x")]) != digest([("b", "x")]) != digest([("b", "y")])
    assert digest([("a", "x"), ("b", "y")]) != digest([("b", "y"), ("a", "x")])
    assert re.fullmatch("[0-9a-f]{64}", digest([]))


def test_replay_pages_come_from_their_own_split_and_the_test_split_is_not_read():
    data = adaptation.check_data(
        "500m", TRAIN, VAL, PAGES, REAL_PAGES, epochs=1, lr=LR, seed=1, progress=None
    )
    assert [(e.id, e.target, e.group) for e in data.replay] == [(i, "", "pages") for i in REPLAY_IDS]
    assert [p.id for p in data.pages] == ["p-val-0", "r-val-0"]
    without = NoTestSplit(validation=REAL_PAGES["validation"], test=NEVER_READ)
    data = adaptation.check_data("500m", TRAIN, VAL, PAGES, without, epochs=1, lr=LR, seed=1, progress=None)
    assert data.replay is None


def test_a_run_without_a_replay_split_records_none(tiny):
    real = NoTestSplit(validation=REAL_PAGES["validation"], test=NEVER_READ)
    events = []
    result = tiny.adapt(TRAIN, VAL, epochs=1, progress=events.append, **DATA | {"real_pages": real})
    assert result["replay"] is None and result["data"]["replay_pages"] == 0
    assert "replay" not in [event["stage"] for event in events]


@pytest.mark.parametrize("passing", [1, 2])
def test_checking_stops_at_the_first_epoch_that_passes(tiny, monkeypatch, passing):
    """The check is replaced: the outputs of a random model pass only by chance."""
    calls = []

    def fake(rendered, real):
        calls.append(1)
        return {"passed": len(calls) == passing, "rules": [], "pages": []}

    monkeypatch.setattr(adaptation, "retention_report", fake)
    result = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    ranked = sorted(result["history"][1:], key=lambda entry: entry["val_cer"])
    assert [c["epoch"] for c in result["retention"]["checked"]] == [e["epoch"] for e in ranked[:passing]]
    assert result["retention"]["passed"] is True
    assert result["selected_epoch"] == ranked[passing - 1]["epoch"]


def test_progress_events(tiny):
    events = []
    result = tiny.adapt(TRAIN, VAL, epochs=2, progress=events.append, **DATA)
    stages = [event["stage"] for event in events]
    checked = result["retention"]["checked"]
    assert stages == ["encode", "replay", "score", "epoch", "epoch", "epoch", *["retention"] * len(checked)]
    assert events[0] == {"stage": "encode", "images": 9 + 2 + 3 + 1 + 1 + 2}
    assert events[1] == {"stage": "replay", "pages": 0, "dropped": 2}
    assert events[2] == {"stage": "score", "lines": 2, "pages": 2}
    assert events[3:6] == [{"stage": "epoch", "epochs": 2, **entry} for entry in result["history"]]
    assert [(e["epoch"], e["passed"]) for e in events[6:]] == [(c["epoch"], c["passed"]) for c in checked]


def test_the_pipeline_can_be_used_inside_progress(tiny):
    """It is the original model until the run ends, and using it does not disturb the training."""
    plain = tiny.adapt(TRAIN, VAL, epochs=2, **DATA)
    tiny.remove_adapter()
    before, seen = transcribe(tiny), []
    result = tiny.adapt(TRAIN, VAL, epochs=2, progress=lambda event: seen.append(transcribe(tiny)), **DATA)
    assert len(seen) >= 7 and all(output == before for output in seen)
    assert without_times(result["history"]) == without_times(plain["history"])


def test_default_pages(tiny, monkeypatch):
    monkeypatch.setattr(pages_module, "build_rendered_pages", lambda: PAGES)
    monkeypatch.setattr(pages_module, "fetch_real_pages", lambda: REAL_PAGES)
    given = tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    default = tiny.adapt(TRAIN, VAL, epochs=1, lr=LR)
    assert default["page_digest"] == given["page_digest"]
    assert without_times(default["history"]) == without_times(given["history"])


def test_random_states_are_left_alone(tiny):
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    before = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
    tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert random.getstate() == before[0]
    assert (np.random.get_state()[1] == before[1]).all() and torch.equal(torch.get_rng_state(), before[2])


# --- failures ---


def fail(message, error=RuntimeError, after=0):
    """A function that raises. Given the keyword `original`, it calls that for the first `after` calls."""
    calls = []

    def failing(*args, original=None, **kwargs):
        calls.append(1)
        if original is not None and len(calls) <= after:
            return original(*args, **kwargs)
        raise error(message)

    return failing


def fails_in_progress(monkeypatch):
    return {"progress": raise_on_epoch(1)}


def fails_before_encoding(monkeypatch):
    return {"progress": fail("boom")}


def interrupted(monkeypatch):
    return {"progress": raise_on_epoch(1, KeyboardInterrupt)}


def fails_while_encoding(monkeypatch):
    encode, failing = pipeline.encode, fail("boom", after=4)
    monkeypatch.setattr(pipeline, "encode", lambda *args: failing(*args, original=encode))
    return {}


def fails_while_attaching(monkeypatch):
    """After some of the layers have been replaced, so there is no PEFT wrapper to unload."""
    update, failing = LoraLayer.update_layer, fail("boom", KeyboardInterrupt, after=5)
    monkeypatch.setattr(LoraLayer, "update_layer", lambda *a, **k: failing(*a, original=update, **k))
    return {}


def fails_while_training(monkeypatch):
    failing = fail("boom", after=3)
    monkeypatch.setattr(adaptation, "batch_loss", lambda *args: failing(*args, original=batch_loss))
    return {}


def fails_while_merged(monkeypatch):
    """The frozen model makes two calls: one batch of lines and one pair of pages."""
    generate, failing = pipeline.generate, fail("boom", after=2)
    monkeypatch.setattr(pipeline, "generate", lambda *args: failing(*args, original=generate))
    return {}


def fails_in_the_retention_check(monkeypatch):
    monkeypatch.setattr(adaptation, "retention_report", fail("boom"))
    return {}


FAILURES = [fails_in_progress, fails_before_encoding, interrupted, fails_while_encoding]
FAILURES += [fails_while_attaching, fails_while_training, fails_while_merged, fails_in_the_retention_check]


@pytest.mark.parametrize("failure", FAILURES)
def test_failure_restores_the_original(tiny, original, monkeypatch, tmp_path, failure):
    """An adapter is loaded when the run starts. Neither it nor a part of the new one may be left."""
    _, weights, state = original
    before = transcribe(tiny)
    start_lora(tiny)
    assert transcribe(tiny) != before
    with monkeypatch.context() as patch:
        options = failure(patch)
        with pytest.raises((RuntimeError, KeyboardInterrupt), match="boom"):
            tiny.adapt(TRAIN, VAL, epochs=2, **DATA, **options)
    assert tiny.adapter is None
    assert same(base_weights(tiny), weights)
    assert changes(tiny.model, state) == {}
    assert list(tmp_path.iterdir()) == []
    assert transcribe(tiny) == before


def raise_chained(error, how):
    """Raise a ValueError. `error` is raised first, with a tensor in the frame of its own traceback."""

    def first():
        tensor = torch.ones(3)
        alive.append(weakref.ref(tensor))
        raise error("first")

    alive = raise_chained.alive
    try:
        first()
    except BaseException as caught:
        if how == "context":
            raise ValueError("boom")  # noqa: B904
        earlier = caught
    # Outside the handler, so that the first error is only the cause and not also the context.
    raise ValueError("boom") from earlier


@pytest.mark.parametrize("case", ["memory", "interrupt", "cause", "context"])
def test_an_error_does_not_keep_the_batch_in_memory(tiny, monkeypatch, case):
    """A notebook keeps the last error, and with it the local variables of every function it went through."""
    alive, at_the_end = [], []

    def fake(model, batch):
        loss = batch_loss(model, batch)
        alive.extend(weakref.ref(value) for value in (loss, batch["labels"], batch["input_ids"]))
        if len(alive) >= 9:  # the third part; the parts before it have left gradients
            if case in ("cause", "context"):
                raise_chained(RuntimeError, case)
            raise {"memory": torch.OutOfMemoryError, "interrupt": KeyboardInterrupt}[case]("boom")
        return loss

    def watched():
        free()
        at_the_end.append(sum(reference() is not None for reference in alive))

    raise_chained.alive = alive
    free = adaptation.free_memory
    monkeypatch.setattr(adaptation, "batch_loss", fake)
    monkeypatch.setattr(adaptation, "free_memory", watched)
    monkeypatch.setattr(adaptation, "PART_LINES", 1)
    with pytest.raises((RuntimeError, KeyboardInterrupt, ValueError), match="boom") as caught:
        tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert len(alive) >= 9 and caught.value.__traceback__ is not None
    if case in ("cause", "context"):
        chained = {"cause": caught.value.__cause__, "context": caught.value.__context__}
        assert [name for name, error in chained.items() if error is not None] == [case]
    assert at_the_end == [0]  # and not only after the memory was given back


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_loss_that_is_not_finite_stops_the_run(tiny, monkeypatch, value):
    calls = []

    def fake(model, batch):
        calls.append(1)
        loss = batch_loss(model, batch)
        return loss * value if len(calls) == 12 else loss  # eight parts per epoch

    monkeypatch.setattr(adaptation, "batch_loss", fake)
    with pytest.raises(RuntimeError, match="epoch 2"):
        tiny.adapt(TRAIN, VAL, epochs=3, **DATA)
    assert tiny.adapter is None and len(calls) == 12


def test_a_gradient_that_is_not_finite_stops_the_run(tiny, monkeypatch):
    def fake(model, batch):
        loss = batch_loss(model, batch)
        loss.register_hook(lambda gradient: gradient * math.nan)
        return loss

    monkeypatch.setattr(adaptation, "batch_loss", fake)
    with pytest.raises(RuntimeError, match="gradient norm.*epoch 1"):
        tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    assert tiny.adapter is None and tiny._peft is None
    assert not any(isinstance(module, LoraLayer) for module in tiny.model.modules())


# --- refusals ---


def renamed(index, new_id):
    return record(index) | {"id": new_id}


def with_pages(**splits):
    return {"pages": {"train": PAGES["train"], "validation": PAGES["validation"]} | splits}


NO_DOCLANG = Page("p-x", picture("x"), None, "rendered", None, "test")
REFUSALS = {
    "2b": ({"variant": "2b"}, "500m"),
    "no epochs": ({"epochs": 0}, "epochs"),
    "epochs as bool": ({"epochs": True}, "epochs"),
    "epochs as float": ({"epochs": 1.0}, "epochs"),
    "lr zero": ({"lr": 0}, "lr"),
    "lr nan": ({"lr": math.nan}, "lr"),
    "lr infinite": ({"lr": math.inf}, "lr"),
    "lr text": ({"lr": "1e-4"}, "lr"),
    "seed negative": ({"seed": -1}, "seed"),
    "seed float": ({"seed": 1.5}, "seed"),
    "seed too large": ({"seed": 2**64}, "seed"),
    "progress": ({"progress": "yes"}, "progress"),
    "few lines": ({"train": TRAIN[:7]}, "train: .*8"),
    "no validation lines": ({"val": []}, "val: "),
    "bad record": ({"val": [{"id": "x", "text": "x"}]}, "val: .*image"),
    "same id": ({"val": [renamed(10, "line-3")]}, "line-3.*train"),
    "same image": ({"val": [renamed(3, "other")]}, "other.*both"),
    "pages as list": ({"pages": PAGES["train"]}, "pages"),
    "no training pages": (with_pages(train=[]), "train"),
    "missing split": ({"pages": {"train": PAGES["train"]}}, "validation"),
    "no real pages": ({"real_pages": {"test": []}}, "real_pages.*validation"),
    "not a page": (with_pages(train=["p.png"]), "Page"),
    "wrong group": ({"real_pages": PAGES}, "p-val-0.*real"),
    "drawn replay page": (
        {"real_pages": NoTestSplit(validation=REAL_PAGES["validation"], replay=[page("p-z", "Harbour")])},
        "p-z.*real",
    ),
    "no replay pages": (
        {"real_pages": NoTestSplit(validation=REAL_PAGES["validation"], replay=[])},
        "replay",
    ),
    "replay page is a validation page": (
        {"real_pages": NoTestSplit(validation=REAL_PAGES["validation"], replay=REAL_PAGES["validation"])},
        "r-val-0.*twice",
    ),
    # A fresh id, so only the image check can see it: the same picture as validation page r-val-0.
    "replay page with the image of a validation page": (
        {
            "real_pages": NoTestSplit(
                validation=REAL_PAGES["validation"], replay=[page("r-dup", "Report", "real")]
            )
        },
        "appears in both train and validation",
    ),
    "real page in training": (with_pages(train=REAL_PAGES["validation"]), "r-val-0.*rendered"),
    "page without target": (with_pages(train=[NO_DOCLANG]), "p-x"),
    "page id twice": (with_pages(validation=PAGES["train"][:1]), "p-train-0.*twice"),
    "page image twice": (with_pages(validation=[page("p-y", "Roads")]), "p-y.*both"),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_refusals_before_the_model_is_touched(forbid_model_imports, name):
    """There is no model here, so any model work would fail in another way."""
    change, message = REFUSALS[name]
    request = {"train": TRAIN, "val": VAL, "epochs": 1, **DATA} | change
    pipe = GraniteDoclingV2Pipeline(None, None, request.pop("variant", "500m"))
    with pytest.raises(ValueError, match=message):
        pipe.adapt(request.pop("train"), request.pop("val"), **request)


@pytest.mark.parametrize(
    "target", ["plain words", "<doclang><text>open", "<doclang><text>a</text></doclang>" * 2]
)
def test_a_training_page_that_cannot_be_read_is_refused(target):
    """There is no model here either. docling-core is needed for this one check."""
    bad = Page("p-bad", picture("x"), target, "rendered", None, "test")
    with pytest.raises(ValueError, match="training page 'p-bad'.*docling-core"):
        GraniteDoclingV2Pipeline(None, None).adapt(
            TRAIN, VAL, **DATA | with_pages(train=[PAGES["train"][0], bad])
        )


def test_a_refused_request_keeps_the_loaded_adapter(tiny):
    result = tiny.adapt(TRAIN, VAL, epochs=1, **DATA)
    output = transcribe(tiny)
    with pytest.raises(ValueError, match="epochs"):
        tiny.adapt(TRAIN, VAL, epochs=0, **DATA)
    assert tiny.adapter == result and transcribe(tiny) == output
