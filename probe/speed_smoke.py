"""CPU smoke test of `speed.py` on the tiny random model of `smoke.py`.

It shows that the stages run, that merging and restoring are exact, that the training variants compute the
same gradients, and that the estimates and the projection follow from the measured times. For the last point
it replaces the clock. It says nothing about memory, speed or accuracy on a T4.

Run: CUDA_VISIBLE_DEVICES=-1 python probe/speed_smoke.py
"""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import random
import statistics
import sys
import tempfile
import weakref
from pathlib import Path
from unittest import mock

import build_probe_notebook
import smoke
import speed
import torch
from huggingface_hub import snapshot_download
from peft.tuners.lora import LoraLayer
from transformers import AutoProcessor

import probe

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-5
SIZES = probe.Sizes(
    val_lines=4, train_lines=5, val_pages=1, train_pages=3, batch_lines=3, batch_pages=2,
    line_max_new_tokens=8, page_max_new_tokens=10, learning_rate=1e-2,
)  # fmt: skip
SETUP = {"install": 1.0, "import": 2.0, "download": 4.0, "verify": 8.0, "data": 16.0, "load": 32.0}


def read_json(path: Path) -> dict:
    def refuse(value: str):
        raise ValueError(f"{value} is not valid JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


# --- first run, projection, estimates -------------------------------------------------------------


def check_first_run_values() -> None:
    """The embedded constants are those of `result.json`."""
    result = read_json(HERE / "result.json")
    assert result["unit_seconds"] == speed.FIRST_RUN_UNITS
    assert result["projected_minutes"] == speed.FIRST_RUN_MINUTES
    for name, values in speed.FIRST_RUN_SCORING.items():
        stage = result[name]
        assert values == (stage["images"], stage["encode_seconds"], stage["generate_seconds"]), name
    heavy = result["heaviest_line_batch"]
    assert {key: heavy[key] for key in speed.FIRST_RUN_HEAVIEST} == speed.FIRST_RUN_HEAVIEST
    assert result["line_doclang"] == speed.LINE_DOCLANG


def check_projection() -> None:
    """Without any new measurement the projection gives the table in `docs/feasibility.md`."""
    found = speed.project({})
    minutes = found["minutes_by_epochs"]
    assert minutes["first_run"] == {"1": 67.7, "2": 89.8, "3": 111.9, "4": speed.FIRST_RUN_MINUTES}, minutes
    assert minutes["scoring_changes"] == {"1": 55.7, "2": 70.7, "3": 85.7, "4": 100.7}, minutes
    assert probe.FULL_EPOCHS == 4
    assert set(found["missing"]) == {name + end for name in speed.VARIANTS for end in ("", "_grouped")}
    assert found["units"]["merge"]["source"] == "assumed, not measured"
    assert found["units"]["encode_line"]["source"] == "first run"

    # A different value for every unit, worked by hand for two epochs.
    unit = {
        "setup": 101, "demo_page": 11, "cache_line": 0.2, "cache_page": 0.7, "encode_line": 0.6,
        "encode_page": 1.7, "generate_line_frozen": 0.9, "generate_page_frozen": 13,
        "generate_line_merged": 0.4, "generate_page_merged": 17, "reload_check_line": 5,
        "reload_check_page": 29, "merge": 2, "restore": 3,
        "export": 7, "reload": 23, "train_line": 0.3, "train_page": 1.9,
    }  # fmt: skip
    assert unit.keys() == speed.first_run_units().keys()
    estimates = {"random": {"epoch_seconds": [100, 110, 120, 130]}, "grouped": {"epoch_seconds": [60] * 4}}
    result = {
        "unit_seconds": unit,
        "epoch_estimates": {"no_checkpointing": estimates},
        "variants": {"no_checkpointing": {"seconds_per_page": 1.1}},
        "tiles": {"mean_all": 11.0, "mean_cached": 10.0},
    }
    found = speed.project(result)
    assert {entry["source"] for entry in found["units"].values()} == {"this run"}
    by_hand = {
        "setup": 101,
        "demo_page": 11,
        "cache": 600 * 0.2 + 48 * 0.7,
        "encode_scored_images": (60 + 140) * 0.6 + (20 + 28) * 1.7,
        "train": 2 * (600 * 0.3 + 48 * 1.9),
        "score_validation": 60 * 0.9 + 20 * 13 + 2 * 60 * 0.4 + 20 * 17,
        "score_test": 140 * 0.9 + 28 * 13 + 140 * 0.4 + 28 * 17,
        "merge_and_restore": 3 * (2 + 3),
        "export_and_reload": 7 + 23,
        "reload_check": 6 * 5 + 29,
    }
    trained = {
        "scoring_changes": by_hand["train"],
        "no_checkpointing": 100 + 110 + 2 * 48 * 1.1,
        "no_checkpointing_grouped": 60 + 60 + 2 * 48 * 1.1,
    }
    for name, seconds in trained.items():
        expected = by_hand | {"train": seconds}
        one = found["scenarios"][name]["2"]
        assert one["breakdown"] == {k: round(v / 60, 2) for k, v in expected.items()}, (name, one)
        assert one["minutes"] == round(sum(expected.values()) / 60, 1), (name, one)
    assert found["minutes_by_epochs"]["first_run"] == minutes["first_run"]
    assert found["minutes_per_further_page_check"] == round((20 * 17 + 5) / 60, 2)
    assert found["cache_tile_correction_minutes"] == 0.2
    assert set(found["missing"]) == {
        name + end for name in ("checkpointing", "no_checkpointing_fp16") for end in ("", "_grouped")
    }


def line_cost(tiles: list[int], size: int, rate: float = 1.0, part: float = 0.0) -> float:
    """A made-up cost: every part is padded to its widest line, and costs `part` on top."""
    parts = [tiles[start : start + size] for start in range(0, len(tiles), size)]
    return rate * sum(max(one) * len(one) for one in parts) + part * len(parts)


def check_estimates() -> None:
    rng = random.Random(0)
    tiles = [rng.choice([5, 7, 9, 11, 13, 17, 17, 17, 23, 31]) for _ in range(600)]
    knots = speed.choose_knots(tiles)
    assert knots[0] == 5 and knots[-1] == 31 and 17 in knots and len(knots) == 5, knots
    assert speed.choose_knots([1, *[4] * 7, 9, 9, 9]) == [1, 4, 9]
    for knot in knots:
        chosen = speed.lines_like(tiles, knot, 8, seed=1)
        assert len({image for image, _ in chosen}) == 8 and all(image == target for image, target in chosen)
        assert {tiles[image] for image, _ in chosen} == {knot}
    assert speed.lines_like(tiles, 17, 8, seed=1) != speed.lines_like(tiles, 17, 8, seed=2)
    rare = speed.lines_like([4, *range(10, 60), 4], 4, 8, seed=1)  # two lines for a batch of eight
    assert {image for image, _ in rare} == {0, 51} and sorted(rare[:2]) == [(0, 0), (51, 51)]
    assert {target for _, target in rare[2:]} == set(range(1, 7)), "not the targets of the next wider lines"

    for order in (speed.random_order, speed.grouped_order):
        batches = order(tiles, 8, random.Random(42))
        assert len(batches) == 75 and sorted(t for batch in batches for t in batch) == sorted(tiles)
        assert batches == order(tiles, 8, random.Random(42)) != order(tiles, 8, random.Random(43))
    grouped = speed.grouped_order(tiles, 8, random.Random(42))
    assert [max(batch) for batch in grouped] != sorted(max(batch) for batch in grouped), "order not shuffled"
    assert sum(max(b) - min(b) for b in grouped) <= 31 - 5

    # The estimate must be exact for a linear cost plus a fixed cost per part, also when a batch is computed
    # in parts. The curve comes from the batches that would be timed. Some counts occur only once or twice.
    tiles[:3], knots = [2, 29, 37], speed.choose_knots([2, 29, 37, *tiles[3:]])
    assert knots[0] == 2 and knots[-1] == 37

    for size in (8, 4, 2, 1):
        timed = {knot: [tiles[image] for image, _ in speed.lines_like(tiles, knot, 8, 1)] for knot in knots}
        curve = {knot: line_cost(chosen, size, part=3.0) for knot, chosen in timed.items()}
        found = speed.estimate_epochs(curve, tiles, size, 8, seed=42)
        for name, order in (("random", speed.random_order), ("grouped", speed.grouped_order)):
            rng = random.Random(42)
            epochs = [sum(line_cost(b, size, part=3.0) for b in order(tiles, 8, rng)) for _ in range(4)]
            assert all(abs(a - b) < 1e-6 for a, b in zip(found[name]["epoch_seconds"], epochs, strict=True))
            assert abs(found[name]["seconds_per_line"] - statistics.fmean(epochs) / 600) < 1e-9
        assert found["grouped"]["seconds_per_line"] <= found["random"]["seconds_per_line"] + 1e-9


# --- the model ------------------------------------------------------------------------------------


def adapted_model(model):
    """A copy with LoRA layers whose values are large enough to change the output."""
    model = copy.deepcopy(model)
    probe.add_lora(model, SIZES, expected=None)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=0.05)
    return model


def stored_lines(model, processor, records: list[dict], folder: Path) -> list[probe.Encoded]:
    images = [probe.open_line(record) for record in records]
    paths = [folder / f"{record['id']}.safetensors" for record in records]
    return speed.encode_to_disk(model, processor, images, probe.LINE_PROMPT, paths)[0]


def training_pairs(processor, items: list[probe.Encoded], records: list[dict]) -> list[tuple]:
    targets = [probe.line_target(speed.LINE_DOCLANG, record["text"]) for record in records]
    return [(i, smoke.target_ids(processor, text)) for i, text in zip(items, targets, strict=True)]


def gradients(model) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])


def check_merge(model, processor, records: list[dict], folder: Path) -> None:
    """Merged and attached give the same tokens; the restore is exact, also after an error in the block."""
    items = stored_lines(model, processor, records, folder)
    pairs = training_pairs(processor, items, records)
    limits = probe.BatchLimits(speed.SpeedRecorder(folder), 3, 1, "inference")
    frozen, _ = speed.generate_all(model, processor, items, 12, limits, "lines")
    model = adapted_model(model)
    saved = speed.copy_base_weights(model)
    probe.accumulate_gradients(model, pairs, len(pairs))
    before = gradients(model)

    def generate() -> list[list[int]]:
        return [out["ids"] for out in speed.generate_all(model, processor, items, 12, limits, "lines")[0]]

    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    calls: list[int] = []
    for layer in layers:
        layer.lora_A["default"].register_forward_pre_hook(lambda *_: calls.append(1))
    attached = generate()
    assert calls and attached != [out["ids"] for out in frozen], "the adapter changes nothing"
    calls.clear()
    with speed.merged_adapter(model) as seconds:
        assert speed.largest_weight_difference(model, saved) > 1e-3
        merged = generate()
    assert merged == attached and not calls, "the adapter still runs as separate layers"
    assert set(seconds) == {"merge", "restore"}
    for _ in range(5):
        with contextlib.suppress(RuntimeError), speed.merged_adapter(model):
            raise RuntimeError("simulated")
    assert speed.largest_weight_difference(model, saved) == 0.0
    assert generate() == attached
    probe.accumulate_gradients(model, pairs, len(pairs))
    assert torch.equal(before, gradients(model)), "training after the restore differs"

    # Control: PEFT's own merge and unmerge, which subtracts, is not exact, and the check sees it.
    for layer in layers:
        layer.merge()
        layer.unmerge()
    assert speed.largest_weight_difference(model, saved) > 0.0


def check_outputs_comparison(model, processor, records: list[dict], folder: Path) -> None:
    """Features from disk give the tokens of features from memory. Other features are noticed."""
    images, direct = [probe.open_line(record) for record in records], []
    paths = [folder / f"{index}.safetensors" for index in range(len(images))]
    items, _ = speed.encode_to_disk(model, processor, images, probe.LINE_PROMPT, paths, direct)
    assert all(item.features is None for item in items) and all(item.features for item in direct)
    limits = probe.BatchLimits(speed.SpeedRecorder(folder), 3, 1, "inference")
    names = [record["id"] for record in records]
    straight, timing = speed.generate_all(model, processor, direct, 12, limits, "lines")
    from_disk, _ = speed.generate_all(model, processor, items, 12, limits, "lines")
    assert timing["new_tokens"] == sum(len(out["ids"]) for out in straight)
    assert speed.compare_outputs(names, {"a": straight, "b": from_disk})["same"] == len(records)

    wrong = [straight[1], *straight[1:]]
    found = speed.compare_outputs(names, {"a": straight, "b": wrong})
    assert found["same"] == len(records) - 1 and found["rows"][0]["same"] is False
    ids = [{"ids": [1, 2, 3], "doclang": "x"}, {"ids": [1, 2], "doclang": "y"}]
    row = speed.compare_outputs(["n"], {"a": ids[:1], "b": ids[1:]})["rows"][0]
    assert (row["tokens_a"], row["tokens_b"], row["first_difference"]) == (3, 2, 2)


def counted(function, calls: list):
    def called(*args):
        calls.append(1)
        return function(*args)

    return called


def remember(dtypes: set):
    """A forward hook that notes the type of the output."""

    def hook(_module, _inputs, output) -> None:
        dtypes.add(output.dtype)

    return hook


def check_variants(model, processor, records: list[dict], folder: Path) -> None:
    """Without checkpointing the loss and gradients are the same, whole and in two parts. Under autocast the
    forward pass is float16 and the parameters are not. Steps at a learning rate of zero change no weight."""
    model = adapted_model(model)
    pairs = training_pairs(processor, stored_lines(model, processor, records, folder), records)
    layers = model.model.text_model.layers
    found = {}
    for name, (checkpointing, fp16) in speed.VARIANTS.items():
        speed.set_checkpointing(model, checkpointing)
        calls, dtypes = [], set()
        hook = layers[0].mlp.down_proj.register_forward_hook(remember(dtypes))
        for layer in layers:
            if layer.gradient_checkpointing:  # the real state, not the intended one
                layer._gradient_checkpointing_func = counted(layer._gradient_checkpointing_func, calls)
        variant = speed.Variant(model, fp16)
        for size in (len(pairs), 2):
            loss = probe.accumulate_gradients(variant, pairs, size) / variant.scaler.get_scale()
            found[name, size] = loss, gradients(model) / variant.scaler.get_scale()
        hook.remove()
        assert bool(calls) == checkpointing, (name, len(calls))
        assert dtypes == {torch.float16 if fp16 else torch.float32}, (name, dtypes)
        assert {p.dtype for p in model.parameters()} == {torch.float32}
    loss, whole = found["checkpointing", len(pairs)]
    assert whole.abs().max() > 0
    for (name, size), (other, gradient) in found.items():
        loose = name == "no_checkpointing_fp16"
        assert abs(loss - other) < (0.05 if loose else TOLERANCE), (name, size, loss, other)
        if not loose:
            assert torch.allclose(whole, gradient, atol=1e-6, rtol=1e-3), (name, size)

    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    trained = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trained, lr=0.0)
    limits = probe.BatchLimits(speed.SpeedRecorder(folder), len(pairs), 1, "x")
    for fp16 in (False, True):
        step = speed.timed_step(speed.Variant(model, fp16), optimiser, limits, "lines", pairs, 1.0)
        assert step["fits"] and abs(step["loss"] - loss) < 0.05, step
    assert all(torch.equal(before[name], p) for name, p in model.named_parameters()), "a weight changed"


def check_shrinking_batch(folder: Path) -> None:
    """The batch shrinks during the timed steps: all reported times belong to the final size. A batch that
    fits nowhere is recorded, and the peak leaves failed attempts out."""
    gpu, recorder, seen = smoke.FakeGpu(), speed.SpeedRecorder(folder), []
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimiser = torch.optim.AdamW([parameter], lr=0.0)

    def fake(variant, pairs: list, size: int) -> float:
        seen.append((pairs[0], size))
        parameter.grad = torch.ones(1)
        needed = {"small": 1.0, "wide": 2.0, "late": 1.0, "huge": 99.0}[pairs[0]] * size
        if pairs[0] == "late" and len(seen) > 5:
            needed *= 2
        gpu.use(needed)
        if needed > 8:
            raise torch.OutOfMemoryError("simulated")
        return 1.0

    variant = mock.Mock(fp16=False, scaler=torch.amp.GradScaler("cpu", enabled=False))
    batches = {
        "lines": {
            "typical": ["small"] * 8,
            "worst_case": ["wide"] * 4,
            "timed": {"a": ["small"] * 8, "b": ["late"] * 8},
            "rounds": 2,
        },
        "pages": {"typical": ["small"], "worst_case": ["huge"], "timed": {"p": ["small"]}, "rounds": 1},
    }
    report: dict = {}
    with gpu.patched(), mock.patch.object(probe, "accumulate_gradients", fake), recorder.stage("variant"):
        limits = probe.BatchLimits(recorder, lines=8, pages=2, purpose="variant")
        measure = (variant, optimiser, limits, batches, recorder, report, 1.0)
        speed.measure_variant(*measure)
    lines, pages = report["lines"], report["pages"]
    assert lines["typical"]["batch"] == 8 and lines["typical"]["peak_gpu_gb"] == 8.0
    assert "seconds" not in lines["typical"] and lines["typical"]["warm_up_seconds"] > 0
    assert lines["worst_case"]["batch"] == 4 and lines["worst_case"]["peak_gpu_gb"] == 8.0
    assert {step["batch"] for step in lines["steps"]} == {lines["batch"]} and len(lines["steps"]) == 4
    assert lines["steps"][0]["parts"] == 8 // lines["batch"]
    assert set(lines["seconds"]) == {"a", "b"}
    assert pages["worst_case"]["fits"] is False and pages["steps"][0]["fits"] is True
    assert recorder.result["oom_events"], "out-of-memory errors are not recorded"


class Gpu(smoke.FakeGpu):
    """Counters like PyTorch's: a reset sets the peaks to what is held now, and freed memory stays reserved
    until the cache is emptied. Values are in GB."""

    def __init__(self) -> None:
        self.held, self.cached = 0.0, 0.0
        self.reset()

    def use(self, gigabytes: float) -> None:
        """Memory that is needed for a moment, on top of what is held."""
        self.peak = max(self.peak, self.held + gigabytes)
        self.cached = max(self.cached, self.held + gigabytes)
        self.peak_cached = max(self.peak_cached, self.cached)

    def reset(self) -> None:
        self.peak, self.peak_cached = self.held, self.cached

    def empty(self) -> None:
        self.cached = self.held

    def patched(self):
        return mock.patch.multiple(
            torch.cuda,
            is_available=lambda: True,
            synchronize=lambda: None,
            empty_cache=self.empty,
            max_memory_allocated=lambda: self.peak * probe.GB,
            max_memory_reserved=lambda: self.peak_cached * probe.GB,
            reset_peak_memory_stats=self.reset,
        )


class Leak:
    """Holds GPU memory until the garbage collector finds it, like tensors in the traceback of an error."""

    def __init__(self, gpu: Gpu, gigabytes: float) -> None:
        self.gpu, self.gigabytes, self.itself = gpu, gigabytes, self
        gpu.held += gigabytes
        gpu.use(0.0)

    def __del__(self) -> None:
        self.gpu.held -= self.gigabytes


def check_memory_limit(folder: Path) -> None:
    """A batch above 13 GB is too large although it raises no error. `per_sample` holds GB per sample."""
    gpu, recorder = Gpu(), speed.SpeedRecorder(folder)
    per_sample = {"small": 1.0, "wide": 1.75, "late": 3.4, "huge": 13.5, "edge": 13.0}
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimiser = torch.optim.AdamW([parameter], lr=0.0)

    def fake(variant, pairs: list, size: int) -> float:
        parameter.grad = torch.ones(1)
        gpu.use(per_sample[pairs[0]] * size)
        return 1.0

    def measure(timed: str, page: str) -> dict:
        variant = mock.Mock(fp16=False, scaler=torch.amp.GradScaler("cpu", enabled=False))
        pages = {"typical": ["small"], "worst_case": [page], "timed": {"p": ["small"]}, "rounds": 1}
        lines = {"typical": ["small"] * 8, "worst_case": ["wide"] * 8, "rounds": 2}
        lines["timed"] = {"a": ["small"] * 8, "b": [timed] * 8}
        limits, report = probe.BatchLimits(recorder, lines=8, pages=1, purpose="variant"), {}
        batches = {"lines": lines, "pages": pages}
        speed.measure_variant(variant, optimiser, limits, batches, recorder, report, 1.0)
        return report

    with gpu.patched(), mock.patch.object(probe, "accumulate_gradients", fake), recorder.stage("variant"):
        worst, late = measure("small", "huge"), measure("late", "edge")
    lines = worst["lines"]
    assert lines["worst_case"]["batch"] == 4 and lines["worst_case"]["peak_gpu_gb"] == 7.0, lines[
        "worst_case"
    ]
    assert {step["batch"] for step in lines["steps"]} == {4} == {lines["batch"]}
    (above,) = lines["over_limit"]
    assert (above["name"], above["batch"], above["peak_gpu_gb"]) == ("worst_case", 8, 14.0)
    assert lines["problem"] is None and set(lines["seconds"]) == {"a", "b"}
    assert "13.5 GB" in worst["pages"]["problem"] and worst["pages"]["seconds"] == {}
    # The worst case fits at 4, but a timed batch does not: every time is taken again at 2.
    lines = late["lines"]
    assert [(step["name"], step["batch"]) for step in lines["over_limit"]] == [("worst_case", 8), ("b", 4)]
    assert lines["batch"] == 2 and [step["batch"] for step in lines["steps"]] == [2] * 4
    assert late["pages"]["problem"] is None, "13.0 GB is within the limit"


def check_step_details(folder: Path) -> None:
    """The peak covers the optimiser step, and a NaN gradient in float32 never reaches the weights."""
    gpu, recorder = Gpu(), speed.SpeedRecorder(folder)
    parameter = torch.nn.Parameter(torch.ones(1))
    optimiser = torch.optim.AdamW([parameter], lr=0.0)
    optimiser.register_step_pre_hook(lambda *_: gpu.use(3.0))
    gradient = torch.ones(1)

    def fake(variant, pairs: list, size: int) -> float:
        parameter.grad = gradient.clone()
        gpu.use(2.0)
        return 1.0

    variant = mock.Mock(fp16=False, scaler=torch.amp.GradScaler("cpu", enabled=False))
    limits = probe.BatchLimits(recorder, lines=1, pages=1)
    with gpu.patched(), mock.patch.object(probe, "accumulate_gradients", fake):
        step = speed.timed_step(variant, optimiser, limits, "lines", ["a"], 1.0)
        assert (step["peak_gpu_gb"], step["peak_gpu_reserved_gb"]) == (3.0, 3.0), step
        gradient.fill_(float("nan"))
        try:
            speed.timed_step(variant, optimiser, limits, "lines", ["a"], 1.0)
        except ValueError as exc:
            assert "gradient norm nan" in str(exc)
        else:
            raise AssertionError("a NaN gradient was accepted")
    assert parameter.item() == 1.0, "the NaN reached the weights"


def check_shrinking_restart(folder: Path) -> None:
    """The size shrinks only at the last timed batch: the earlier times are taken again."""
    recorder, calls = speed.SpeedRecorder(folder), []
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimiser = torch.optim.AdamW([parameter], lr=0.0)

    def fake(variant, pairs: list, size: int) -> float:
        calls.append((pairs[0], size))
        parameter.grad = torch.ones(1)
        if pairs[0] == "late" and size > 2:
            raise torch.OutOfMemoryError("simulated")
        return 1.0

    variant = mock.Mock(fp16=False, scaler=torch.amp.GradScaler("cpu", enabled=False))
    chosen = {"typical": ["a"] * 4, "worst_case": ["a"] * 4, "rounds": 1}
    chosen["timed"] = {"first": ["a"] * 4, "second": ["late"] * 4}
    report: dict = {}
    with mock.patch.object(probe, "accumulate_gradients", fake), recorder.stage("variant"):
        limits = probe.BatchLimits(recorder, lines=4, pages=1, purpose="variant")
        speed.measure_variant(variant, optimiser, limits, {"lines": chosen}, recorder, report, 1.0)
    assert [step["batch"] for step in report["lines"]["steps"]] == [2, 2], report
    assert calls[-2:] == [("a", 2), ("late", 2)]


# --- whole runs -----------------------------------------------------------------------------------


class Clock:
    """Replaces the clock: only model calls take time, and each takes a known time."""

    RATES = {"checkpointing": 1.0, "no_checkpointing": 0.6, "no_checkpointing_fp16": 0.3}

    def __init__(self, part: float = 0.0, split: bool = False) -> None:
        """With `split` the variants run out of memory at every size above one sample."""
        self.now, self.trained, self.warm = 0.0, [], set()
        self.part, self.split = part, split

    def read(self) -> float:
        return self.now

    def patched(self):
        accumulate, generate, encode = probe.accumulate_gradients, probe.generate, probe.encode
        load = probe.Encoded.load

        def timed_accumulate(model, pairs, size):
            if self.split and isinstance(model, speed.Variant) and size > 1:
                raise torch.OutOfMemoryError("simulated")
            inner = model.model if isinstance(model, speed.Variant) else model
            checkpointing = inner.model.text_model.layers[0].gradient_checkpointing
            fp16 = isinstance(model, speed.Variant) and model.fp16
            (name,) = [n for n, value in speed.VARIANTS.items() if value == (checkpointing, fp16)]
            loss = accumulate(model, pairs, size)
            self.trained.append([item.tiles for item, _ in pairs])
            self.now += line_cost(self.trained[-1], size, self.RATES[name], self.part)
            kind = "pages" if pairs[0][0].path.name.startswith("train-page") else "lines"
            first = type(model).__name__, name, kind
            if first not in self.warm and not (first[0] != "Variant" and kind == "lines"):
                self.now += 1000  # a slow first step; it must not reach any result
            self.warm.add(first)
            return loss

        def timed_generate(model, processor, items, budget):
            layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
            slow = bool(layers) and not layers[0].merged
            self.now += len(items) * (7.0 if slow else 2.0)
            return generate(model, processor, items, budget)

        def timed_encode(*args, **kwargs):
            self.now += 5.0
            return encode(*args, **kwargs)

        def timed_load(item, device):
            self.now += 0.0 if item.features is not None else 0.25
            return load(item, device)

        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(probe.time, "perf_counter", self.read))
        stack.enter_context(
            mock.patch.multiple(
                probe, accumulate_gradients=timed_accumulate, generate=timed_generate, encode=timed_encode
            )
        )
        stack.enter_context(mock.patch.object(probe.Encoded, "load", timed_load))
        return stack


def run_tiny(model, processor, records: list[dict], folder: Path, router: bool) -> dict:
    model = copy.deepcopy(model)
    if router:
        smoke.calibrate_router(model, processor, records)
    else:
        model.config.density_router_threshold = 1.1  # every image takes the coarse route
    recorder = speed.SpeedRecorder(folder)
    lines = {"validation": records[:5], "train": records[5:11]}  # two full batches of lines
    speed.run_speed(model, processor, lines, SIZES, recorder, SETUP, folder / "cache", smoke.TINY_LORA)
    return read_json(folder / "speed.json")


def check_whole_run(model, processor, records: list[dict], folder: Path) -> None:
    """With a known cost for every call, the units, the estimates and the projection are known, too."""
    clock = Clock()
    with clock.patched():
        result = run_tiny(model, processor, records, folder, router=False)
    assert result["stage"] == "done" and result["error"] is None and "errors" not in result, result.get(
        "errors"
    )
    assert [path.name for path in folder.iterdir() if path.is_file()] == ["speed.json"]
    tiles = [probe.tile_count(processor, record) for record in records[5:11]]
    assert result["tiles"]["mean_all"] == statistics.fmean(tiles)
    assert result["tiles"]["mean_cached"] == statistics.fmean(tiles[:5])
    assert result["training_batches"]["fine_lines"] == 0

    def close(a: float, b: float) -> bool:
        return abs(a - b) < 1e-6 * max(1, abs(b))

    def step_cost(tiles: list[int], rate: float = 1.0) -> float:
        return line_cost(tiles, 3, rate) + 0.25 * len(tiles)  # the second part is reading the features

    unit = result["unit_seconds"]
    expected = {
        "setup": 63, "reload": 42, "encode_line": 5, "encode_page": 5, "cache_line": 5, "cache_page": 5,
        "generate_line_frozen": 2.25, "generate_page_frozen": 2.25, "generate_line_attached": 7.25,
        "generate_page_attached": 7.25, "generate_line_merged": 2.25, "generate_page_merged": 2.25,
        "reload_check_line": 12.25, "reload_check_page": 12.25, "merge": 0, "restore": 0,
    }  # fmt: skip
    assert all(close(unit[name], value) for name, value in expected.items()), unit
    stored = result["stored_features"]
    assert (stored["load_seconds_per_line"], stored["load_seconds_per_page"]) == (0.25, 0.25)
    assert stored["agreement"]["same"] == 4

    merged = result["merged_adapter"]
    assert merged["largest_difference_after_restoring"] == 0.0 < merged["largest_change_by_the_merge"]
    assert len(merged["cycles"]) == 4 and merged["lines_changed_by_the_adapter"] > 0
    assert merged["lines_agreement"]["images"] == 4 and merged["pages_agreement"]["images"] == 1

    # The batches rebuilt for the estimate are those the adapter was trained on: after the warm-up gradient,
    # the first two epochs of three page pairs (2 batches) and five line pairs (2 batches) each.
    steps = [step for epoch in result["training"] for step in epoch["steps"]]
    line_steps = [t for t, step in zip(clock.trained[1:], steps, strict=False) if step["kind"] == "lines"]
    check = result["estimator_check"]["same_64_lines"]
    assert len(check["relative_error_by_step"]) == len(line_steps) == 4
    per_line = sum(step_cost(chosen) for chosen in line_steps) / 10
    assert close(check["measured_this_run"], per_line) and close(unit["train_line"], per_line)
    assert close(check["estimated_seconds_per_line"], per_line) and not any(check["relative_error_by_step"])

    page_tiles = statistics.fmean(item for step in clock.trained[:1] for item in step)
    for name, rate in clock.RATES.items():
        report, estimate = result["variants"][name], result["epoch_estimates"][name]
        assert report["lines"]["batch"] == 3 and report["pages"]["batch"] == 2
        assert len(report["lines"]["steps"]) == 2 * len(report["lines"]["seconds"])
        assert close(report["seconds_per_page"], rate * page_tiles + 0.25), report
        assert estimate["mixed_batch_check"]["relative_error"] == 0
        trained = {}
        for order, plan in (("random", speed.random_order), ("grouped", speed.grouped_order)):
            rng = random.Random(42)
            epochs = [sum(step_cost(b, rate) for b in plan(tiles, 3, rng)) for _ in range(4)]
            assert all(close(a, b) for a, b in zip(estimate[order]["epoch_seconds"], epochs, strict=True))
            trained[order] = sum(epochs[:3]) + 3 * 48 * (rate * page_tiles + 0.25)
        for order, end in (("random", ""), ("grouped", "_grouped")):
            found = result["projection"]["scenarios"][name + end]["3"]["breakdown"]["train"]
            assert abs(found - trained[order] / 60) < 0.0051, (name, order, found, trained[order] / 60)
        if name != "checkpointing":
            difference = report["loss_difference_from_checkpointing"]
            limit = 0.05 if name.endswith("fp16") else TOLERANCE
            assert all(d["largest"] < limit and d["batches_compared"] for d in difference.values()), (
                difference
            )
    assert result["projection"]["missing"] == {}
    sources = {name: entry["source"] for name, entry in result["projection"]["units"].items()}
    assert {name for name, source in sources.items() if source != "this run"} == {"demo_page", "export"}
    print(
        "  tiles", sorted(tiles), "| minutes", result["projection"]["minutes_by_epochs"]["no_checkpointing"]
    )


def check_split_batches(model, processor, records: list[dict], folder: Path) -> None:
    """Batches of three lines are computed one line at a time, at a fixed cost per part. The estimates equal
    the real cost, so a timed batch must not hide narrower lines in its parts."""
    clock = Clock(part=3.0, split=True)
    with clock.patched():
        result = run_tiny(model, processor, records, folder, router=False)
    tiles = [probe.tile_count(processor, record) for record in records[5:11]]
    real = {name: sum(rate * count + 3.0 + 0.25 for count in tiles) for name, rate in clock.RATES.items()}
    for name, seconds in real.items():
        assert result["variants"][name]["lines"]["batch"] == 1
        for order in ("random", "grouped"):
            found = result["epoch_estimates"][name][order]["epoch_seconds"]
            assert all(abs(one - seconds) < 1e-6 for one in found), (name, order, found, seconds)
    batches = result["training_batches"]
    assert min(map(int, batches["different_lines"].keys() - {"mixed"})) == min(tiles)
    for name, count in batches["different_lines"].items():
        if name != "mixed":
            assert set(batches["line_tiles"][name]) == {int(name)} and count == min(3, tiles.count(int(name)))


def check_memory_in_a_run(model, processor, records: list[dict], folder: Path) -> None:
    """`checkpointing` crashes and its error keeps 5 GB alive; `no_checkpointing` needs 12 GB, which fits only
    if that memory is gone; `no_checkpointing_fp16` never gets below 13 GB. A crash in the merge stage frees
    the copy of the weights."""
    gpu, accumulate, copies = Gpu(), probe.accumulate_gradients, []
    copy_weights, largest = speed.copy_base_weights, speed.largest_weight_difference

    def limited(model, pairs, size):
        if not isinstance(model, speed.Variant):
            return accumulate(model, pairs, size)
        assert copies and all(reference() is None for reference in copies), "the copy of the weights is alive"
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.zeros_like(parameter)
        if model.fp16:
            gpu.use(13.5)
            return model.scaler.scale(torch.ones(1)).item()
        if model.model.model.text_model.layers[0].gradient_checkpointing:
            gpu.use(15.0)
            Leak(gpu, 5.0)
            raise RuntimeError("simulated crash")
        gpu.use(12.0)
        return 1.0

    def remembered(model) -> dict:
        saved = copy_weights(model)
        copies.extend(weakref.ref(tensor) for tensor in saved.values())
        return saved

    def crash(*args):
        largest(*args)
        raise RuntimeError("simulated crash")

    changes = {"copy_base_weights": remembered, "largest_weight_difference": crash}
    gc.collect()
    gc.disable()  # only the collection that `speed.py` asks for
    try:
        patched = mock.patch.object(probe, "accumulate_gradients", limited)
        with gpu.patched(), mock.patch.multiple(speed, **changes), patched:
            result = run_tiny(model, processor, records, folder, router=False)
    finally:
        gc.enable()
    assert set(result["errors"]) == {"merged_adapter", "variant_checkpointing"}, result["errors"]
    report = result["variants"]["no_checkpointing"]
    for kind, size in (("lines", 3), ("pages", 2)):
        assert report[kind]["batch"] == size and report[kind]["over_limit"] == [], report[kind]
        for label in ("typical", "worst_case"):
            step = report[kind][label]
            assert (step["peak_gpu_gb"], step["peak_gpu_reserved_gb"]) == (12.0, 12.0), step
    for key in ("peak_gpu_gb_by_stage", "peak_gpu_reserved_gb_by_stage"):
        peaks = {name: result[key][f"variant_{name}"] for name in speed.VARIANTS}
        expected = {"checkpointing": 15.0, "no_checkpointing": 12.0, "no_checkpointing_fp16": 13.5}
        assert peaks == expected, (key, peaks)
    assert list(result["epoch_estimates"]) == ["no_checkpointing"]
    missing = result["projection"]["missing"]
    assert set(missing) == {
        n + end for n in ("checkpointing", "no_checkpointing_fp16") for end in ("", "_grouped")
    }
    assert "above the limit of 13.0 GB" in missing["no_checkpointing_fp16"]
    assert "errors" in missing["checkpointing_grouped"]
    assert "no_checkpointing" in result["projection"]["scenarios"]


def check_failures(model, processor, records: list[dict], folder: Path) -> None:
    """Scoring with the merged adapter crashes, one variant fits nowhere and another crashes. The rest is
    still measured with restored weights, and the projection says what is missing. Both routes occur."""
    original, accumulate = speed.generate_all, probe.accumulate_gradients

    def generate_all(model, *args):
        if any(isinstance(m, LoraLayer) and m.merged for m in model.modules()):
            raise RuntimeError("simulated crash")
        return original(model, *args)

    def limited(model, pairs, size):
        if isinstance(model, speed.Variant):
            if model.fp16:
                raise RuntimeError("simulated dtype error")
            if not model.model.model.text_model.layers[0].gradient_checkpointing:
                raise torch.OutOfMemoryError("simulated")
        return accumulate(model, pairs, size)

    changes = mock.patch.object(probe, "accumulate_gradients", limited)
    with mock.patch.object(speed, "generate_all", generate_all), changes:
        result = run_tiny(model, processor, records, folder, router=True)
    assert set(result["errors"]) == {"merged_adapter", "variant_no_checkpointing_fp16"}, result["errors"]
    assert result["stage"] == "done" and result["merged_adapter"]["lines_attached"]["new_tokens"] > 0
    assert result["variants"]["no_checkpointing"]["lines"]["worst_case"]["fits"] is False
    assert list(result["epoch_estimates"]) == ["checkpointing"]
    missing = {
        name + end for name in ("no_checkpointing", "no_checkpointing_fp16") for end in ("", "_grouped")
    }
    assert set(result["projection"]["missing"]) == missing
    assert "out of memory" in result["projection"]["missing"]["no_checkpointing"]
    units = result["projection"]["units"]
    assert units["generate_line_merged"]["source"] == units["merge"]["source"] == "assumed, not measured"
    assert units["generate_line_frozen"]["source"] == "this run"
    assert result["training_batches"]["fine_lines"] > 0


def check_exit_code(folder: Path) -> None:
    """Without a GPU the run is refused; a contained failure still ends in a failing exit code."""
    arguments = ["speed.py", "--out", str(folder), "--install-seconds", "0"]
    with mock.patch.object(sys, "argv", arguments):
        assert speed.main() == 1
        assert "no CUDA GPU" in read_json(folder / "speed.json")["error"]["message"]

        def finish(*args) -> None:
            recorder = args[4]
            if failing:
                with speed.contained(recorder, "part"):
                    raise RuntimeError("boom")

        properties = mock.patch.object(
            torch.cuda, "get_device_properties", lambda _: mock.Mock(total_memory=16e9)
        )
        named = mock.patch.object(probe, "versions", dict)
        parts = mock.patch.multiple(
            probe,
            download_model=lambda: folder,
            verify_files=lambda _: None,
            fetch_belfort=dict,
            load_model=lambda *_: (None, None),
        )
        with (
            smoke.FakeGpu().patched(),
            properties,
            named,
            parts,
            mock.patch.object(speed, "run_speed", finish),
        ):
            failing = False
            assert speed.main() == 0
            failing = True
            assert speed.main() == 1
            assert read_json(folder / "speed.json")["errors"]["part"]["message"] == "boom"


def check_notebooks(folder: Path) -> None:
    """Both notebooks on disk are what the builder writes, and the cells write the sources byte for byte."""
    for name, content in (
        ("probe.ipynb", build_probe_notebook.build_probe()),
        ("speed.ipynb", build_probe_notebook.build_speed()),
    ):
        text = json.dumps(content, indent=1, ensure_ascii=False) + "\n"
        assert (HERE / name).read_bytes() == text.encode("utf-8"), f"{name} is stale"
    folder.mkdir()
    written = [
        "".join(cell["source"]) for cell in content["cells"] if "SOURCE = r'''" in "".join(cell["source"])
    ]
    for cell in written:
        exec(compile(cell, "cell", "exec"), {"WORK": folder})
    assert {path.name for path in folder.iterdir()} == {"probe.py", "speed.py"}
    for path in folder.iterdir():
        assert path.read_bytes() == (HERE / path.name).read_bytes()
    run = "".join(content["cells"][-2]["source"])
    assert (
        "MAX_MINUTES = 40" in run and 'WORK / "speed.py"' in run and "probe" not in run.replace("PROBE", "")
    )


def main() -> None:
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1"
    names = [name for name in probe.MODEL_FILES if name not in ("model.safetensors", probe.SAMPLE_PAGE)]
    files = Path(
        snapshot_download(probe.MODEL_ID, revision=probe.MODEL_REVISION, allow_patterns=names, token=False)
    )
    processor = AutoProcessor.from_pretrained(files, local_files_only=True)
    model = smoke.tiny_model(files)
    words = (2, 6, 3, 9, 4, 5, 12, 2, 7, 3, 8, 10)
    records = [smoke.drawn_line(index, count) for index, count in enumerate(words)]
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        few = records[:4]
        checks = {
            "first run's values": check_first_run_values,
            "projection": check_projection,
            "batch orders and estimates": check_estimates,
            "notebooks": lambda: check_notebooks(folder / "notebooks"),
            "exit code": lambda: check_exit_code(folder / "exit"),
            "shrinking batch": lambda: check_shrinking_batch(folder / "shrink"),
            "shrinking batch at the end": lambda: check_shrinking_restart(folder / "restart"),
            "memory limit": lambda: check_memory_limit(folder / "limit"),
            "peak and gradient of a step": lambda: check_step_details(folder / "step"),
            "merge and restore": lambda: check_merge(model, processor, few, folder / "merge"),
            "stored features": lambda: check_outputs_comparison(model, processor, few, folder / "stored"),
            "training variants": lambda: check_variants(model, processor, few, folder / "variants"),
            "whole run": lambda: check_whole_run(model, processor, records, folder / "run"),
            "split batches": lambda: check_split_batches(model, processor, records, folder / "split"),
            "memory in a run": lambda: check_memory_in_a_run(model, processor, records, folder / "memory"),
            "failures in a run": lambda: check_failures(model, processor, records, folder / "failures"),
        }
        chosen = sys.argv[1:] or list(checks)
        for name in chosen:
            print(name, flush=True)
            checks[name]()
    print(f"speed smoke test passed: {len(chosen)} checks")


if __name__ == "__main__":
    main()
