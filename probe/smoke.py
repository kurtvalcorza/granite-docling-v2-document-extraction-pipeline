"""CPU smoke test of `probe.py`: the probe's own functions, end to end, on a tiny random model.

It needs the real processor files (about 14 MB, pinned) but no model weights and no line images. It shows that
the code runs and that the cached-feature path is correct. It says nothing about memory, speed or accuracy on
a T4.

Run: CUDA_VISIBLE_DEVICES=-1 python probe/smoke.py
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, GraniteDoclingConfig, GraniteDoclingForConditionalGeneration

import probe

REQUIRED = """
peak_gpu_gb peak_ram_gb feature_store_gb_projected projected_minutes frozen_cer_validation loss_first_epoch
loss_last_epoch cer_after line_forms line_routes doclang_roundtrip batch_lines batch_pages versions
inference_batch_lines inference_batch_pages loss_lines_first_epoch loss_lines_last_epoch
""".split()  # noqa: SIM905
TOLERANCE = 1e-5
TINY_LORA = 4 * 16 * (2 * (64 + 64) + 2 * (64 + 32) + 3 * (64 + 128))  # rank 16 on the tiny decoder


def drawn_line(index: int, words: int) -> dict:
    text = " ".join(f"mot{index}{n}" for n in range(words)) + " R&D <5"
    image = Image.new("RGB", (120 * words + 200, 128), "white")
    ImageDraw.Draw(image).text((10, 30), text, fill="black", font=ImageFont.load_default(40))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return {"id": f"line-{index}", "jpeg": buffer.getvalue(), "text": text}


def tiny_model(folder: Path) -> GraniteDoclingForConditionalGeneration:
    """The real configuration with small widths and depths. The vocabulary keeps its real size. The
    weights are drawn much wider than usual: with the normal spread the logits barely depend on the image, and
    the checks below would pass even with the wrong features."""
    values = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    text = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4}
    vision = {"hidden_size": 48, "intermediate_size": 96, "num_hidden_layers": 3, "num_attention_heads": 4}
    wide = {"initializer_range": 0.2, "embedding_multiplier": 1.0, "attention_multiplier": 0.25}
    values["text_config"] |= text | wide | {"num_key_value_heads": 2, "residual_multiplier": 1.0}
    values["vision_config"] |= vision | {"out_hidden_size": 64, "deepstack_visual_indexes": [0, 1, 2]}
    values["vision_config"]["initializer_range"] = 0.1
    values["density_router_hidden_size"] = 16
    torch.manual_seed(0)
    model = GraniteDoclingForConditionalGeneration(GraniteDoclingConfig(**values)).float().eval()
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.text_config.eos_token_id
    return model.requires_grad_(False)


def calibrate_router(model, processor, records: list[dict]) -> None:
    """Move the router threshold so that about half of the records take the fine route."""
    scores = []
    for record in records:
        inputs = processor(images=probe.open_line(record), text="<image>", return_tensors="pt")
        with torch.no_grad():
            pixels, mask = inputs["pixel_values"], inputs["pixel_attention_mask"]
            logits = model.model.get_image_features(pixels, mask, return_dict=True).router_logits
        scores.append(torch.sigmoid(logits).item())
    model.config.density_router_threshold = sorted(scores)[len(scores) // 2]


def check_roundtrip_metadata(tags: set[str]) -> None:
    """Labels are markup; docling-core keeps chart cells and picture descriptions as metadata."""
    chart = (
        '<doclang><picture class="chart"><label value="bar_chart"/><caption>Cap</caption><tabular><ched/>Year'
        "<ched/>Count<nl/><fcel/>2020<fcel/><bold>7</bold> k<nl/></tabular></picture></doclang>"
    )
    kept = {
        "labelled picture": '<doclang><picture><label value="logo"/></picture><text>a</text></doclang>',
        "labelled code": '<doclang><code><label value="Python"/>x = 1</code></doclang>',
        "chart": chart,
        "description": "<doclang><picture><description>A red logo</description></picture></doclang>",
        "summary": "<doclang><picture><summary>A logo</summary></picture></doclang>",
        "table in a picture": "<doclang><picture><table><ched/>Q<nl/></table></picture></doclang>",
    }
    found = {name: probe.doclang_roundtrip(doclang, tags) for name, doclang in kept.items()}
    assert set(found.values()) == {"ok"}, found
    assert probe.doclang_to_text(chart, tags) == "Cap Year Count 2020 7 k"
    # docling-core does drop this one, so the check must still say so.
    lost = "<doclang><text><description>foo</description>bar</text></doclang>"
    assert "missing" in probe.doclang_roundtrip(lost, tags)


def check_bare_location(tags: set[str]) -> None:
    """A `<location/>` without a value is copied as it is; it is not taken for a position."""
    bare = "<doclang><text><location/><handwriting>{text}</handwriting></text></doclang>"
    outputs = [bare.replace("{text}", text) for text in ("a", "b")]
    assert probe.choose_line_doclang(outputs, [False, False], tags)[0] == bare


def check_text_functions(tags: set[str]) -> None:
    to_text = probe.doclang_to_text
    page = (
        '<doclang><heading level="1"><location value="1"/>A &amp; B</heading><text>x < 5 and 2<superscript>nd'
        "</superscript> <handwriting>Le</handwriting></text><table><ched/>H<fcel/>1<nl/></table></doclang>"
    )
    assert to_text(page, tags) == "A & B x < 5 and 2nd Le H 1"
    assert probe.doclang_roundtrip(page, tags) == "ok"
    rich = "<doclang><table><ched/>H<nl/><fcel/><bold>b</bold> c<nl/></table></doclang>"
    assert probe.doclang_roundtrip(rich, tags) == "ok", probe.doclang_roundtrip(rich, tags)
    listed = "<doclang><list><ldiv><marker>a)</marker></ldiv><text>one</text><ldiv/>two</list></doclang>"
    assert probe.doclang_roundtrip(listed, tags) == "ok", probe.doclang_roundtrip(listed, tags)
    assert probe.doclang_roundtrip("<doclang></doclang>", tags) == "ok"
    assert "missing" in probe.doclang_roundtrip("<doclang>bare text</doclang>", tags)  # docling-core drops it
    assert "Error" in probe.doclang_roundtrip("<doclang><text>cut", tags)

    assert probe.edit_distance("kitten", "sitting") == 3
    assert probe.corpus_cer(["ab  c", "xy"], ["ab c", ""]) == 2 / 6

    def located(values: list[int], text: str) -> str:
        boxes = "".join(f'<location value="{v}"/>' for v in values)
        return f"<doclang><text>{boxes}<handwriting>{text}</handwriting></text></doclang>"

    assert probe.line_form(located([1, 2, 3, 4], "a"), tags) == (
        "<doclang><text><handwriting></handwriting></text></doclang>"
    )
    outputs = [located([1, 2, 3, 4], "a"), located([3, 2, 3, 9], "b"), located([9, 2, 3, 5], "c")]
    choose, empty = probe.choose_line_doclang, "<doclang></doclang>"
    template, reason = choose([*outputs, empty, empty, empty, empty], [False] * 7, tags)
    assert template == located([3, 2, 3, 5], "{text}") and "3 of 3" in reason
    fallback = probe.FALLBACK_LINE_DOCLANG
    assert choose([empty], [False], tags)[0] == fallback
    assert choose(["<doclang><text>a</text><text>b</text></doclang>"], [False], tags)[0] == fallback
    assert choose(["<doclang><text>loop"], [True], tags)[0] == fallback
    mixed = [f"<doclang><{t}>a</{t}></doclang>" for t in ("text", "title", "footnote")]
    assert choose(mixed, [False] * 3, tags)[0] == fallback
    assert probe.line_target("<text>{text}</text>", " a  & <b> ") == "<text>a &amp; &lt;b&gt;</text>"


def check_real_lora_count(folder: Path) -> None:
    """The LoRA pattern on the real architecture, without weights: the count and the module list."""
    config = GraniteDoclingConfig.from_pretrained(folder)
    with torch.device("meta"):
        model = GraniteDoclingForConditionalGeneration(config).requires_grad_(False)
        probe.add_lora(model, probe.Sizes())  # raises unless exactly 7,110,656 decoder parameters train
    layers = {name.split(".")[3] for name, p in model.named_parameters() if p.requires_grad}
    assert len(layers) == 28


def official_inputs(processor, image: Image.Image, target: str, fine: bool) -> dict:
    text = probe.prompt_text(processor, probe.LINE_PROMPT) + target + processor.tokenizer.eos_token
    return processor(images=image, text=text, return_tensors="pt", fine_route=fine)


def target_ids(processor, target: str) -> torch.Tensor:
    text = target + processor.tokenizer.eos_token
    return torch.tensor(processor.tokenizer(text, add_special_tokens=False)["input_ids"])


def check_cached_loss(model, processor, records: list[dict], folder: Path) -> None:
    """Features stored on disk, left padding and `logits_to_keep` give the loss of a plain forward pass."""
    for route in (False, True):
        pairs, plain, tokens = [], 0.0, 0
        for record in records:
            image, target = (
                probe.open_line(record),
                probe.line_target(probe.FALLBACK_LINE_DOCLANG, record["text"]),
            )
            item, ids = (
                probe.encode(model, processor, image, probe.LINE_PROMPT, route=route),
                target_ids(processor, target),
            )
            probe.store_features(item, folder / f"{route}-{record['id']}.safetensors")
            assert item.features is None  # so `training_batch` has to load the file
            inputs = official_inputs(processor, image, target, route)
            assert torch.equal(inputs["input_ids"][0], torch.cat([item.input_ids, ids])), "prompt differs"
            labels = inputs["input_ids"].clone()
            labels[:, : -len(ids)] = probe.IGNORE
            with torch.no_grad():
                full = model(**inputs, fine_route=route, labels=labels).loss.item()
                cached = model(**probe.training_batch(model, [(item, ids)])).loss.item()
                # Control: with the DeepStack layers in the wrong order the loss must move.
                wrong = probe.training_batch(model, [(item, ids)])
                wrong["mm_encoder_outputs"]["image"].deepstack_features.reverse()
                control = model(**wrong).loss.item()
            assert abs(full - cached) < TOLERANCE, (route, full, cached)
            assert abs(full - control) > 100 * TOLERANCE, "the loss does not depend on the features"
            pairs.append((item, ids))
            plain, tokens = plain + full * len(ids), tokens + len(ids)
        with torch.no_grad():
            batched = model(**probe.training_batch(model, pairs)).loss.item()
        assert abs(plain / tokens - batched) < TOLERANCE, (route, plain / tokens, batched)
        print(f"  route {probe.route_name(route)}: full {plain / tokens:.6f}, cached batch {batched:.6f}")


def check_generation(model, processor, records: list[dict]) -> None:
    """Batched, single and official generation agree, on each route and in a batch that mixes them."""
    images = [probe.open_line(record) for record in records]
    for routes in ([False] * len(images), [True] * len(images), [i % 2 == 0 for i in range(len(images))]):
        pairs = zip(images, routes, strict=True)
        items = [probe.encode(model, processor, image, probe.LINE_PROMPT, route=r) for image, r in pairs]
        batched = [out["ids"] for out in probe.generate(model, processor, items, 12)]
        single = [probe.generate(model, processor, [item], 12)[0]["ids"] for item in items]
        assert batched == single, (routes, batched, single)
        assert len({tuple(ids) for ids in single}) == len(single), "the outputs do not depend on the image"
        assert len({len(item.input_ids) for item in items}) > 1, "the batch has no padding to test"
    calibrate_router(model, processor, records)
    routes = {probe.encode(model, processor, image, probe.LINE_PROMPT).fine for image in images}
    assert routes == {False, True}, "the official path is checked on one route only"
    assert all(
        probe.matches_official_path(model, processor, image, probe.LINE_PROMPT, 12) for image in images
    )


class FakeGpu:
    """Stands in for the `torch.cuda` memory counters."""

    def __init__(self) -> None:
        self.peak = 0.0

    def use(self, gigabytes: float) -> None:
        self.peak = max(self.peak, gigabytes * probe.GB)

    def reset(self) -> None:
        self.peak = 0.0

    def patched(self):
        nothing, read = (lambda: None), (lambda: self.peak)
        return mock.patch.multiple(
            torch.cuda,
            is_available=lambda: True,
            synchronize=nothing,
            empty_cache=nothing,
            max_memory_allocated=read,
            max_memory_reserved=read,
            reset_peak_memory_stats=self.reset,
        )


def check_peak_survives_retry(folder: Path) -> None:
    """13.5 GB works, 15.5 GB fails, 9 GB works: the stage peak is 13.5 GB."""
    recorder, gpu = probe.Recorder(folder), FakeGpu()
    limits = probe.BatchLimits(recorder, lines=8, pages=2)

    def pages(size: int) -> None:
        gpu.use(15.5 if size == 2 else 9.0)
        if size == 2:
            raise torch.OutOfMemoryError("simulated")

    with gpu.patched(), recorder.stage("training"):
        limits.run("lines", lambda size: gpu.use(13.5))
        limits.run("pages", pages)
    assert recorder.result["peak_gpu_gb_by_stage"] == {"training": 13.5}, recorder.result
    assert recorder.result["peak_gpu_gb"] == recorder.result["peak_gpu_reserved_gb"] == 13.5


def check_retry_time(folder: Path) -> None:
    """The time of a failed attempt is not part of the measured time."""
    limits = probe.BatchLimits(probe.Recorder(folder), lines=2, pages=1)

    def work(size: int) -> str:
        if size == 2:
            time.sleep(0.5)
            raise torch.OutOfMemoryError("simulated")
        return "done"

    value, seconds = limits.run("lines", work)
    assert value == "done" and seconds < 0.25, seconds


def check_page_cache_hint(folder: Path) -> None:
    """Files are flushed after a write only, and a file system that refuses either call is not an error."""
    folder.mkdir()
    (folder / "file").write_bytes(b"x")
    flushed, dropped = [], []

    def refuse(descriptor: int) -> None:
        flushed.append(descriptor)
        raise OSError("not supported")

    hint = mock.patch.multiple(
        probe.os, create=True, fsync=refuse, posix_fadvise=lambda *a: dropped.append(a), POSIX_FADV_DONTNEED=4
    )
    with hint:
        probe.drop_page_cache(folder / "file")
        assert (len(flushed), len(dropped)) == (0, 1)
        probe.drop_page_cache(folder / "file", written=True)
        assert (len(flushed), len(dropped)) == (1, 2)


def check_memory_retry(model, processor, records: list[dict], folder: Path) -> None:
    """After an out-of-memory error the batch is halved and the gradients stay the same."""
    model = copy.deepcopy(model)
    probe.add_lora(model, probe.Sizes(), expected=None)
    pairs = []
    for record in records:
        item = probe.encode(model, processor, probe.open_line(record), probe.LINE_PROMPT)
        probe.store_features(item, folder / f"{record['id']}.safetensors")
        pairs.append((item, target_ids(processor, probe.line_target("<text>{text}</text>", record["text"]))))

    def gradients() -> torch.Tensor:
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])

    whole_loss = probe.accumulate_gradients(model, pairs, len(pairs))
    whole = gradients()
    recorder = probe.Recorder(folder)
    limits = probe.BatchLimits(recorder, lines=len(pairs), pages=1)

    def work(size: int) -> float:
        if size > 1:
            raise torch.OutOfMemoryError("simulated")
        return probe.accumulate_gradients(model, pairs, size)

    split_loss, _ = limits.run("lines", work)
    assert limits.size["lines"] == 1 and len(recorder.result["oom_events"]) == 2
    assert abs(whole_loss - split_loss) < TOLERANCE
    assert whole.abs().max() > 0 and torch.allclose(whole, gradients(), atol=1e-6, rtol=1e-3)


def running_stage(folder: Path) -> str:
    return json.loads((folder / "result.json").read_text(encoding="utf-8"))["stage"]


def run_tiny_probe(model, processor, records: list[dict], folder: Path, **other_sizes) -> dict:
    """Every stage of the probe with both routes in play. Returns the saved result."""
    model = copy.deepcopy(model)
    calibrate_router(model, processor, records)
    sizes = probe.Sizes(
        val_lines=4, train_lines=7, val_pages=1, train_pages=2, batch_lines=3, batch_pages=1,
        line_max_new_tokens=8, page_max_new_tokens=10, learning_rate=1e-2,
    )  # fmt: skip
    sizes = replace(sizes, **other_sizes)
    recorder = probe.Recorder(folder)
    recorder.result["versions"] = probe.versions()
    lines = {"validation": records[:5], "train": records[5:]}
    page, _ = probe.draw_page(1)
    setup = {"install": 1.0, "import": 1.0, "download": 1.0, "verify": 1.0, "data": 1.0, "load": 1.0}
    probe.run_probe(model, processor, lines, page, sizes, recorder, setup, folder / "cache", TINY_LORA)

    def refuse(value: str):
        raise ValueError(f"{value} is not valid JSON")

    result = json.loads((folder / "result.json").read_text(encoding="utf-8"), parse_constant=refuse)
    missing = [key for key in REQUIRED if key not in result]
    assert not missing, missing
    assert result["stage"] == "done" and result["error"] is None
    return result


def check_whole_probe(model, processor, records: list[dict], folder: Path) -> None:
    result = run_tiny_probe(model, processor, records, folder)
    assert result["cached_generation_matches_official_path"] == {"coarse": True, "fine": True}
    assert result["trainable_parameters"] == TINY_LORA
    assert sum(result["line_routes"].values()) == 4 and all(result["line_routes"].values())
    assert (result["batch_lines"], result["batch_pages"]) == (3, 1)
    assert (result["inference_batch_lines"], result["inference_batch_pages"]) == (3, 1)
    assert result["unit_time_batch"] == {"train_line": 3, "train_page": 1}
    assert "retime_training" not in result["stage_seconds"]

    # Losses: every sample counts once, whatever the size of its batch.
    for epoch in result["training"]:
        steps = epoch["steps"]
        assert sum(s["samples"] for s in steps if s["kind"] == "lines") == 7
        assert sum(s["samples"] for s in steps if s["kind"] == "pages") == 2
        assert len({s["samples"] for s in steps if s["kind"] == "lines"}) > 1, "equal batches prove nothing"
        for key, kinds in (
            ("loss", ("lines", "pages")),
            ("loss_lines", ("lines",)),
            ("loss_pages", ("pages",)),
        ):
            chosen = [s for s in steps if s["kind"] in kinds]
            by_hand = sum(s["loss"] * s["samples"] for s in chosen) / sum(s["samples"] for s in chosen)
            assert abs(epoch[key] - by_hand) < TOLERANCE, (key, epoch)
    first, last = result["training"][0], result["training"][-1]
    assert (result["loss_first_epoch"], result["loss_last_epoch"]) == (first["loss"], last["loss"])
    assert result["loss_lines_first_epoch"] == first["loss_lines"]
    assert result["loss_lines_last_epoch"] == last["loss_lines"]
    assert last["loss"] < first["loss"], result["training"]

    heavy, page = result["heaviest_line_batch"], result["longest_page_batch"]
    assert heavy["fits"] and heavy["batch"] == 3 and heavy["fine_route_forced"]
    assert heavy["weights"] == sorted(heavy["weights"], reverse=True)
    assert heavy["weights"] == [
        256 * tiles + target for tiles, target in zip(heavy["tiles"], heavy["target_tokens"], strict=True)
    ]
    assert page["fits"] and page["batch"] == 1 and page["target_tokens"] == [1536]
    assert (heavy["fine"], page["fine"]) == (3, 1)
    assert result["page_targets_cut"] == 0

    frozen, adapted = (
        json.loads((folder / name).read_text(encoding="utf-8"))
        for name in ("outputs.json", "outputs_adapted.json")
    )
    assert set(frozen) == set(adapted) == {"pages", "lines"}
    assert set(frozen["pages"]) == {"docling_technical_report_p1", "drawn_0"}
    assert set(adapted["pages"]) == {"drawn_0"}  # the sample page is not transcribed again
    assert set(frozen["lines"]) == set(adapted["lines"]) == {record["id"] for record in records[:4]}
    assert set(result["doclang_roundtrip"]) == set(frozen["pages"]) | set(frozen["lines"])
    print("  routes", result["line_routes"], "| loss", [round(e["loss"], 3) for e in result["training"]])


def check_late_reduction(model, processor, records: list[dict], folder: Path) -> None:
    """The heaviest lines fit only one at a time: lines are timed again at that size, pages are not, and
    inference keeps its own batch size. The longest page fits nowhere, and the projection still appears."""
    original, saved = probe.accumulate_gradients, probe.save_file
    adapters = []

    def limited(model, pairs, size: int) -> float:
        longest = max(len(target) for _, target in pairs)
        if longest == probe.MAX_PAGE_TARGET or (heaviest_is_running() and size > 1):
            raise torch.OutOfMemoryError("simulated")
        if heaviest_is_running():
            adapters.append({n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
        return original(model, pairs, size)

    def heaviest_is_running() -> bool:
        return running_stage(folder) == "heaviest_line_batch"

    def keep_adapter(tensors: dict, path: Path) -> None:
        if path.name == "adapter_model.safetensors":
            adapters.append(tensors)
        saved(tensors, path)

    freed = mock.Mock()
    changes = {"accumulate_gradients": limited, "save_file": keep_adapter, "free_cached_memory": freed}
    with mock.patch.multiple(probe, **changes):
        result = run_tiny_probe(model, processor, records, folder)
    assert freed.call_count == 1  # after the longest page
    assert result["heaviest_line_batch"]["fits"] and result["heaviest_line_batch"]["batch"] == 1
    assert result["longest_page_batch"]["fits"] is False
    assert (result["batch_lines"], result["inference_batch_lines"]) == (1, 3)
    assert result["unit_time_batch"] == {"train_line": 1, "train_page": 1}
    assert list(result["retimed"]) == ["train_line"]
    assert result["retimed"]["train_line"]["batch_before"] == 3
    assert result["unit_seconds"]["train_line"] != result["retimed"]["train_line"]["seconds_before"]
    before, exported = adapters
    assert len(before) == len(exported)
    assert all(
        torch.equal(a, b) for a, b in zip(sorted_tensors(before), sorted_tensors(exported), strict=True)
    ), "timing again changed the adapter"


def check_retiming_failure(model, processor, records: list[dict], folder: Path) -> None:
    """Timing again fails even at batch 1: the earlier time stays, marked with its own batch size, and the
    projection still appears."""
    original, freed = probe.accumulate_gradients, []

    def limited(model, pairs, size: int) -> float:
        stage = running_stage(folder)
        if stage == "retime_training" or (stage == "heaviest_line_batch" and size > 1):
            raise torch.OutOfMemoryError("simulated")
        return original(model, pairs, size)

    def free() -> None:
        freed.append(running_stage(folder))

    counted = mock.patch.object(probe, "free_cached_memory", free, create=True)
    with counted, mock.patch.object(probe, "accumulate_gradients", limited):
        result = run_tiny_probe(model, processor, records, folder, train_lines=1)
    report = result["retimed"]["train_line"]
    assert report["error"] == "simulated" and report["batch_before"] == 3
    assert result["unit_seconds"]["train_line"] == report["seconds_before"]
    assert (result["unit_time_batch"]["train_line"], result["batch_lines"]) == (3, 1)
    assert result["projected_minutes"] > 0
    assert freed == ["retime_training"], freed


def check_page_target_cap(model, processor, records: list[dict], folder: Path) -> None:
    """Page outputs of up to 10 tokens against a cap of 6."""
    with mock.patch.object(probe, "MAX_PAGE_TARGET", 6):
        result = run_tiny_probe(model, processor, records, folder, train_lines=1)
    assert result["target_tokens_max"]["pages"] == 6, result["target_tokens_max"]
    assert result["page_targets_cut"] == 2

    # 9 is an image token and 0 is the end token.
    target = probe.page_target
    with mock.patch.object(probe, "MAX_PAGE_TARGET", 4):
        cases = [target({"ids": ids, "truncated": cut}, 9, 0) for ids, cut in CAP_CASES]
    assert [(ids.tolist(), cut) for ids, cut in cases] == CAP_RESULTS, cases


CAP_CASES = [
    ([1, 9, 2], False),
    ([1, 2, 3], False),
    ([1, 2, 3, 4], False),
    ([1, 2, 3, 4, 5], True),
    ([9], True),
]
CAP_RESULTS = [
    ([1, 2, 0], False),
    ([1, 2, 3, 0], False),
    ([1, 2, 3, 0], True),
    ([1, 2, 3, 4], True),
    ([0], False),
]


def check_unseen_fine_line(model, processor, records: list[dict], folder: Path) -> None:
    """No line seen so far is fine, but one of the heaviest is: the whole batch then takes the fine route."""
    original, widest = probe.encode, max(probe.open_line(record).width for record in records)

    def encode(model, processor, image, prompt, route="auto"):
        return original(model, processor, image, prompt, image.width == widest if route == "auto" else route)

    with mock.patch.object(probe, "encode", encode):
        result = run_tiny_probe(model, processor, records, folder, train_lines=1)
    heavy = result["heaviest_line_batch"]
    assert result["line_routes"]["fine"] == result["cache_lines"]["fine"] == 0
    assert heavy["fine_route_forced"] is True, heavy
    assert heavy["fine"] == 3 and heavy["fits"]
    assert heavy["weights"] == [
        256 * tiles + target for tiles, target in zip(heavy["tiles"], heavy["target_tokens"], strict=True)
    ]


def sorted_tensors(named: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Tensors ordered by layer, module and matrix; PEFT renames the parameters when it exports them."""

    def key(name: str) -> str:
        return name.removeprefix("base_model.model.").replace(".default", "")

    return [named[name] for name in sorted(named, key=key)]


def check_projection() -> None:
    """The plan's formula, worked by hand with a different value for every unit."""
    unit = {
        "setup": 101, "demo_page": 11, "cache_line": 0.2, "cache_page": 0.7, "train_line": 0.3,
        "train_page": 1.9, "score_line_frozen": 0.9, "score_line_adapted": 0.4, "score_page_frozen": 13,
        "score_page_adapted": 17, "export": 3, "reload": 23,
    }  # fmt: skip
    by_hand = {
        "setup": 101,
        "demo_page": 11,
        "cache": 600 * 0.2 + 48 * 0.7,
        "train": 4 * (600 * 0.3 + 48 * 1.9),
        "score_validation": 60 * 0.9 + 20 * 13 + 4 * (60 * 0.4 + 20 * 17),
        "score_test": 140 * 0.9 + 28 * 13 + 140 * 0.4 + 28 * 17,
        "export_and_reload": 3 + 23,
        "reload_check": 6 * 0.4 + 17,
    }
    found = probe.project_minutes(unit)
    assert found["projected_minutes_breakdown"] == {k: round(v / 60, 2) for k, v in by_hand.items()}, found
    assert found["projected_minutes"] == round(sum(by_hand.values()) / 60, 1), found


def check_failure_record(folder: Path) -> None:
    """A crash inside a stage keeps the earlier evidence; a machine without a GPU is refused at once."""
    recorder = probe.Recorder(folder)
    try:
        with recorder.stage("first"):
            recorder.result["early"] = 1
        with recorder.stage("second"):
            raise RuntimeError("boom")
    except RuntimeError as exc:
        recorder.fail(exc)
    saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert saved["early"] == 1 and saved["stage"] == "second" and saved["error"]["message"] == "boom"

    sys.argv = ["probe.py", "--out", str(folder / "no-gpu"), "--install-seconds", "0"]
    assert probe.main() == 1
    saved = json.loads((folder / "no-gpu" / "result.json").read_text(encoding="utf-8"))
    assert "no CUDA GPU" in saved["error"]["message"]


def main() -> None:
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1"
    names = [name for name in probe.MODEL_FILES if name not in ("model.safetensors", probe.SAMPLE_PAGE)]
    files = Path(
        snapshot_download(probe.MODEL_ID, revision=probe.MODEL_REVISION, allow_patterns=names, token=False)
    )
    processor = AutoProcessor.from_pretrained(files, local_files_only=True)
    model = tiny_model(files)
    records = [drawn_line(index, words) for index, words in enumerate((2, 6, 3, 9, 4, 5, 12, 2, 7, 3, 8, 10))]
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        tags = probe.known_tags(processor)
        checks = {
            "text functions": lambda: check_text_functions(tags),
            "round trip of labels, charts and descriptions": lambda: check_roundtrip_metadata(tags),
            "bare location tag": lambda: check_bare_location(tags),
            "projection formula": check_projection,
            "peak memory survives a retry": lambda: check_peak_survives_retry(folder / "peak"),
            "failed attempts are not timed": lambda: check_retry_time(folder / "time"),
            "page cache hint": lambda: check_page_cache_hint(folder / "hint"),
            "LoRA count on the real architecture": lambda: check_real_lora_count(files),
            "cached loss equals full forward loss": lambda: check_cached_loss(
                model, processor, records[:3], folder / "loss"
            ),
            "batched generation equals single": lambda: check_generation(
                copy.deepcopy(model), processor, records[:4]
            ),
            "out-of-memory retry": lambda: check_memory_retry(model, processor, records[:4], folder / "oom"),
            "failure record": lambda: check_failure_record(folder / "failure"),
            "whole probe": lambda: check_whole_probe(model, processor, records, folder / "run"),
            "late batch reduction": lambda: check_late_reduction(model, processor, records, folder / "late"),
            "failure while timing again": lambda: check_retiming_failure(
                model, processor, records, folder / "retime"
            ),
            "page target cap": lambda: check_page_target_cap(model, processor, records, folder / "cap"),
            "fine line not seen before": lambda: check_unseen_fine_line(
                model, processor, records, folder / "unseen"
            ),
        }
        for name, check in checks.items():
            print(name, flush=True)
            check()
    print(f"smoke test passed: {len(checks)} checks")


if __name__ == "__main__":
    main()
