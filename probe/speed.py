"""T4 speed test for the Granite Docling V2 500M pipeline. It follows `probe.py`, whose full run was too slow.

It measures what three changes save: merging the adapter before scoring, scoring from stored image features,
and cheaper training steps. Model, data, prompts and LoRA settings are the probe's. Throwaway code, too.

`speed.json` is rewritten after every stage. Everything under `epoch_estimates` and `projection` is
arithmetic on measured times, not a measurement.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import itertools
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import torch
from peft.tuners.lora import LoraLayer

import probe

# --- settings and the first run's values ----------------------------------------------------------

LINE_DOCLANG = "<doclang><text>{text}</text></doclang>"  # the form the first run chose
TIMED_ROUNDS = 2  # timed steps per line batch; every batch is run once before any is repeated
MERGE_CYCLES = probe.FULL_EPOCHS  # the full run merges and restores after every epoch
MAX_PEAK_GB = 13.0  # allocated; the same limit as for the first run. Above it a batch counts as too large
VARIANTS = {  # name: (gradient checkpointing, float16 autocast)
    "checkpointing": (True, False),
    "no_checkpointing": (False, False),
    "no_checkpointing_fp16": (False, True),
}

# Copied from `result.json`, which the notebook does not have. The smoke test compares them with that file.
FIRST_RUN_MINUTES = 134.0
FIRST_RUN_UNITS = {
    "setup": 130.6865184954621,
    "demo_page": 22.868701612000052,
    "score_page_frozen": 9.1569593535,
    "score_line_frozen": 2.1658971196500003,
    "cache_line": 1.3422381357499997,
    "cache_page": 1.154505521125003,
    "train_line": 1.2479958614062507,
    "train_page": 2.2098848256874817,
    "score_line_adapted": 2.292837869649998,
    "score_page_adapted": 16.717124259250028,
    "export": 0.26878854200003843,
    "reload": 28.49457600246211,
}
FIRST_RUN_SCORING = {  # images, seconds to encode them, seconds to generate
    "lines_frozen": (20, 28.471, 14.847),
    "pages_frozen": (4, 4.0, 32.628),
    "lines_adapted": (20, 27.989, 17.868),
    "pages_adapted": (4, 4.591, 62.278),
}
FIRST_RUN_HEAVIEST = {"tiles": [31] * 8, "target_tokens": [40, 12, 12, 10, 10, 9, 9, 8]}


# --- recording ------------------------------------------------------------------------------------


class SpeedRecorder(probe.Recorder):
    """The probe's recorder with one output file, `speed.json`."""

    def save(self) -> None:
        self.result["peak_ram_gb"] = round(probe.peak_ram_gb(), 3)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.out_dir / "speed.json.tmp"
        text = json.dumps(self.result, indent=2, ensure_ascii=False) + "\n"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, self.out_dir / "speed.json")


@contextlib.contextmanager
def contained(recorder: SpeedRecorder, name: str):
    """A stage whose failure is recorded under `errors` and does not stop the stages after it."""
    failed = False
    try:
        with recorder.stage(name):
            yield
    except Exception as exc:  # the error is recorded, and the exit code reports it
        failed = True
        trace = "".join(traceback.format_exception(exc))[-6000:]
        error = {"type": type(exc).__name__, "message": str(exc)[:2000], "traceback": trace}
        recorder.result.setdefault("errors", {})[name] = error
        print(trace, flush=True)
    if failed:
        probe.free_cached_memory()
        with contextlib.suppress(Exception):
            recorder.read_gpu_peak(name)
        recorder.save()


def json_number(value: float) -> float | str:
    """JSON has no NaN or infinity, so those are written as text."""
    return value if math.isfinite(value) else repr(value)


def gpu_peak() -> dict[str, float | None]:
    """The allocator peaks since the last reset, in decimal GB."""
    if not torch.cuda.is_available():
        return {"peak_gpu_gb": None, "peak_gpu_reserved_gb": None}
    return {
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / probe.GB, 3),
        "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / probe.GB, 3),
    }


def start_clean(model, recorder: SpeedRecorder) -> None:
    """Leave nothing of the stages before in GPU memory or in its peaks. Call it outside any `except` block.
    An error's traceback can keep tensors alive through reference cycles until the garbage collector runs."""
    recorder.read_gpu_peak(recorder.result["stage"])  # this peak belongs to the stage before
    model.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()  # sets the peaks to the current values, so after emptying


# --- scoring --------------------------------------------------------------------------------------


def encode_to_disk(
    model, processor, images: list, prompt: str, paths: list[Path], kept: list | None = None
) -> tuple[list, float]:
    """Stored features of every image, and the seconds per image for the vision pass and the write. `kept`
    gets the same items with the features still in memory."""
    items = []
    with probe.Timer() as timer:
        for image, path in zip(images, paths, strict=True):
            item = probe.encode(model, processor, image, prompt)
            if kept is not None:
                kept.append(replace(item))  # storing the item empties it, not this copy
            probe.store_features(item, path)
            items.append(item)
    return items, timer.seconds / len(items)


def load_seconds(items: list[probe.Encoded], device) -> float:
    """Seconds per image to read stored features from disk onto the device."""
    with probe.Timer() as timer:
        for item in items:
            item.load(device)
    return timer.seconds / len(items)


def generate_all(model, processor, items: list[probe.Encoded], budget: int, limits, kind: str):
    """Decode encoded images in batches of one route. Returns results in input order, and the timings. The
    time includes reading the features when they are on disk."""
    results: list[dict | None] = [None] * len(items)
    batch_seconds = []
    for fine in (False, True):
        waiting = [index for index, item in enumerate(items) if item.fine == fine]
        while waiting:

            def work(size: int, queue=waiting):
                chosen = queue[:size]
                return chosen, probe.generate(model, processor, [items[i] for i in chosen], budget)

            (done, batch), seconds = limits.run(kind, work)
            batch_seconds.append(seconds)
            for index, result in zip(done, batch, strict=True):
                results[index] = result
            waiting = waiting[len(done) :]
    timing = {
        "images": len(items),
        "batch": limits.size[kind],
        "generate_seconds": sum(batch_seconds),
        "seconds_per_image": sum(batch_seconds) / len(items),
        "batch_seconds": batch_seconds,
        "new_tokens": sum(len(result["ids"]) for result in results),
        "truncated": sum(result["truncated"] for result in results),
    }
    return results, timing


def compare_outputs(names: list[str], outputs: dict[str, list[dict]]) -> dict:
    """Token counts per image for two sets of outputs, and whether the token ids agree."""
    (first_name, first), (second_name, second) = outputs.items()
    rows = []
    for name, one, two in zip(names, first, second, strict=True):
        a, b = one["ids"], two["ids"]
        row = {"name": name, f"tokens_{first_name}": len(a), f"tokens_{second_name}": len(b), "same": a == b}
        if a != b:
            shared = min(len(a), len(b))
            row["first_difference"] = next((i for i in range(shared) if a[i] != b[i]), shared)
            row |= {f"doclang_{first_name}": one["doclang"], f"doclang_{second_name}": two["doclang"]}
        rows.append(row)
    return {"same": sum(row["same"] for row in rows), "images": len(rows), "rows": rows}


# --- merging the adapter --------------------------------------------------------------------------


@contextlib.contextmanager
def merged_adapter(model):
    """Inside the block the adapter is part of the base weights. Yields the seconds of the `merge`; those
    of the `restore` appear in the same dict at the end.

    The merge goes into a copy and the original tensors are put back afterwards, so nothing is subtracted and
    no rounding error can build up. The price is the memory of one more copy of these weights."""
    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    if not layers or any(layer.merged for layer in layers):
        raise ValueError("merging needs LoRA layers that are not merged yet")
    originals = [layer.get_base_layer().weight.data for layer in layers]
    seconds: dict[str, float] = {}
    try:
        with probe.Timer() as timer, torch.no_grad():
            for layer, original in zip(layers, originals, strict=True):
                layer.get_base_layer().weight.data = original.clone()
                layer.merge()
        seconds["merge"] = timer.seconds
        yield seconds
    finally:
        with probe.Timer() as timer:
            for layer, original in zip(layers, originals, strict=True):
                layer.get_base_layer().weight.data = original
                layer.merged_adapters.clear()
        seconds["restore"] = timer.seconds


def copy_base_weights(model) -> dict[str, torch.Tensor]:
    """An independent copy in RAM of every weight that is not part of the adapter."""
    return {
        name: parameter.detach().to("cpu", copy=True)
        for name, parameter in model.named_parameters()
        if ".lora_" not in name
    }


def largest_weight_difference(model, saved: dict[str, torch.Tensor]) -> float:
    found = {name: p.detach() for name, p in model.named_parameters() if ".lora_" not in name}
    if found.keys() != saved.keys():
        raise ValueError("the set of base weights changed")
    return max((p - saved[name].to(p.device)).abs().max().item() for name, p in found.items())


# --- training steps -------------------------------------------------------------------------------


def set_checkpointing(model, active: bool) -> None:
    """Gradient checkpointing with the probe's setting, or none."""
    if active:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.activation_checkpointing_disable()
    if any(layer.gradient_checkpointing != active for layer in model.model.text_model.layers):
        raise ValueError(f"gradient checkpointing is not {'on' if active else 'off'} in every decoder layer")


class Variant:
    """The model as `probe.accumulate_gradients` calls it. With `fp16` the forward pass runs under autocast
    and the loss is scaled; the parameters stay float32. Without `fp16` both are off and change nothing."""

    def __init__(self, model, fp16: bool) -> None:
        self.model, self.fp16 = model, fp16
        self.scaler = torch.amp.GradScaler(model.device.type, enabled=fp16)

    def __getattr__(self, name: str):
        return getattr(self.model, name)

    def __call__(self, **batch):
        with torch.autocast(self.model.device.type, dtype=torch.float16, enabled=self.fp16):
            output = self.model(**batch)
        output.loss = self.scaler.scale(output.loss)
        return output


def timed_step(variant: Variant, optimiser, limits, kind: str, pairs: list, clip: float) -> dict:
    """One optimiser step, halving the batch when memory runs out. If not even one sample at a time fits, the
    record says so. `batch` is the number of samples computed at once; their gradients are added up."""
    parameters = [p for group in optimiser.param_groups for p in group["params"]]
    error = None
    try:
        work = lambda size: probe.accumulate_gradients(variant, pairs, size)  # noqa: E731
        scaled_loss, seconds = limits.run(kind, work)
    except torch.OutOfMemoryError as exc:
        error = str(exc)[:200]
    if error is not None:  # outside the handler, so the failed attempt's tensors are free
        variant.zero_grad(set_to_none=True)
        probe.free_cached_memory()
        return {"fits": False, "batch": limits.size[kind], "message": error}
    loss = scaled_loss / variant.scaler.get_scale()
    with probe.Timer() as timer:
        variant.scaler.unscale_(optimiser)
        norm = torch.nn.utils.clip_grad_norm_(parameters, clip).item()
        if not variant.fp16 and not math.isfinite(norm):  # even at a rate of zero a NaN reaches the weights
            raise ValueError(f"gradient norm {norm} in float32")
        variant.scaler.step(optimiser)  # with float16 it leaves the step out when a gradient is not finite
        variant.scaler.update()
    peak = gpu_peak()
    variant.zero_grad(set_to_none=True)
    size = limits.size[kind]
    record = {"fits": True, "batch": size, "parts": math.ceil(len(pairs) / size)}
    record |= {"seconds": seconds + timer.seconds, "loss": json_number(loss)}
    return record | {"finite_gradients": math.isfinite(norm)} | peak


def over_limit(step: dict) -> bool:
    """Whether a step used more memory than allowed. Without a GPU there is no peak and no limit."""
    return step.get("peak_gpu_gb") is not None and step["peak_gpu_gb"] > MAX_PEAK_GB


def memory_problem(kind: str, entry: dict) -> str | None:
    """Why a variant cannot be used for this kind, or None."""
    for step in (entry["worst_case"], *entry["steps"]):
        name = step.get("name", "worst case")
        if not step["fits"]:
            return f"{kind}, {name}: out of memory even with one sample at a time"
        if over_limit(step):
            peak = step["peak_gpu_gb"]
            return f"{kind}, {name}: {peak} GB with one sample at a time, above the limit of {MAX_PEAK_GB} GB"
    return None


def measure_variant(
    variant: Variant,
    optimiser,
    limits,
    batches: dict[str, dict],
    recorder: SpeedRecorder,
    report,
    clip: float,
) -> None:
    """Fill `report` for lines and pages: the typical batch, the worst case, then the timed steps. All timed
    steps use one batch size, which also keeps the worst case within the memory limit, because the full run
    needs one size. A larger size that worked but used too much memory is kept under `over_limit`."""
    for kind, chosen in batches.items():
        entry = report[kind] = {"over_limit": []}

        def shrink(name: str, step: dict, kind=kind, entry=entry) -> bool:
            """Halve the batch if this step used too much memory. False when it did not, or at size one."""
            if not over_limit(step) or limits.size[kind] == 1:
                return False
            entry["over_limit"].append({"name": name} | step)
            limits.size[kind] //= 2
            print(f"    over {MAX_PEAK_GB} GB: {kind} batch is now {limits.size[kind]}", flush=True)
            return True

        # Each starts with an empty cache, so the reserved memory is its own. The first is the warm-up step.
        probe.free_cached_memory()
        typical = entry["typical"] = timed_step(variant, optimiser, limits, kind, chosen["typical"], clip)
        if "seconds" in typical:
            typical["warm_up_seconds"] = typical.pop("seconds")
        recorder.save()
        while True:
            probe.free_cached_memory()
            worst = timed_step(variant, optimiser, limits, kind, chosen["worst_case"], clip)
            entry["worst_case"] = worst
            repeat = shrink("worst_case", worst)
            recorder.save()
            if not repeat:
                break
        rounds = range(1, chosen["rounds"] + 1)
        while True:
            size, steps = limits.size[kind], []
            for number, (name, pairs) in itertools.product(rounds, chosen["timed"].items()):
                step = timed_step(variant, optimiser, limits, kind, pairs, clip)
                steps.append({"name": name, "round": number, "samples": len(pairs)} | step)
                shrink(name, step)
                if limits.size[kind] != size:
                    break
            if limits.size[kind] == size:
                break  # else the size shrank on the way: time every batch again at the new size
        entry |= {"batch": size, "steps": steps}
        entry["problem"] = memory_problem(kind, entry)
        entry["seconds"] = {}
        if entry["problem"] is None:
            entry["seconds"] = {
                name: statistics.fmean(step["seconds"] for step in steps if step["name"] == name)
                for name in chosen["timed"]
            }
        recorder.save()


def loss_differences(reference: dict, report: dict) -> dict:
    """Largest difference in loss per kind, over the batches that both variants ran, in the first round."""
    found = {}
    for kind in report:
        one, two = (
            {step["name"]: step.get("loss") for step in variant[kind]["steps"] if step["round"] == 1}
            for variant in (reference, report)
        )
        pairs = [(one[name], two[name]) for name in one if isinstance(one[name], float)]
        numbers = [abs(a - b) for a, b in pairs if isinstance(b, float)]
        found[kind] = {
            "largest": max(numbers, default=None),
            "batches_compared": len(numbers),
            "batches_without_a_loss": len(one) - len(numbers),
        }
    return found


# --- choosing and estimating line batches ---------------------------------------------------------


def choose_knots(tiles: list[int]) -> list[int]:
    """Tile counts to time: the smallest, the most common, the largest, and one between each two of these. No
    part of a batch can be narrower than the smallest, so the estimate never leaves the timed range."""
    values = sorted(set(tiles))
    low, common, high = values[0], Counter(tiles).most_common(1)[0][0], values[-1]
    middles = {min(values, key=lambda v: abs(v - (a + b) / 2)) for a, b in ((low, common), (common, high))}
    return sorted({low, common, high} | middles)


def lines_like(tiles: list[int], count: int, batch: int, seed: int) -> list[tuple[int, int]]:
    """`(line for the image, line for the target)` for a batch of lines with exactly `count` tiles, so
    every part of it is equally wide. Lines are repeated when there are too few. A repeat gets the target of
    another line of about that width: with equal lengths there would be no padding, and attention without
    padding can take a faster path."""
    rng = random.Random(seed)
    same = [index for index, value in enumerate(tiles) if value == count]
    rng.shuffle(same)
    chosen = [(index, index) for index in same[:batch]]
    others = [index for index, value in enumerate(tiles) if value != count] or same
    rng.shuffle(others)
    others.sort(key=lambda index: abs(tiles[index] - count))
    repeats = range(batch - len(chosen))
    return chosen + [(same[k % len(same)], others[k % len(others)]) for k in repeats]


def random_order(tiles: list[int], batch: int, rng: random.Random) -> list[list[int]]:
    """Tile counts of one epoch's batches in the first run's order: `probe.plan_batches` itself. It takes
    every line for coarse, because the route is only known after the vision pass."""
    pairs = [(SimpleNamespace(fine=False, tiles=count), None) for count in tiles]
    batches = probe.plan_batches({"lines": pairs}, {"lines": batch}, rng)
    return [[item.tiles for item, _ in chosen] for _, chosen in batches]


def grouped_order(tiles: list[int], batch: int, rng: random.Random) -> list[list[int]]:
    """Batches of lines with similar tile counts. Lines with equal counts, and the batches, are shuffled."""
    order = list(tiles)
    rng.shuffle(order)
    order.sort()
    batches = [order[start : start + batch] for start in range(0, len(order), batch)]
    rng.shuffle(batches)
    return batches


def step_estimate(curve: dict[int, float], tiles: list[int], size: int, batch: int) -> float:
    """Seconds for a step on lines with these tile counts. `curve` maps a tile count to the seconds for
    `batch` lines of that count, computed `size` at a time. Every part is padded to its own widest line."""
    knots = sorted(curve)
    seconds = 0.0
    for start in range(0, len(tiles), size):
        part = tiles[start : start + size]
        seconds += float(np.interp(max(part), knots, [curve[k] for k in knots])) * len(part) / batch
    return seconds


def estimate_epochs(curve: dict[int, float], tiles: list[int], size: int, batch: int, seed: int) -> dict:
    """Seconds of line training for each epoch, in both batch orders."""
    found = {}
    for name, order in (("random", random_order), ("grouped", grouped_order)):
        rng = random.Random(seed)
        epochs = [
            sum(step_estimate(curve, chosen, size, batch) for chosen in order(tiles, batch, rng))
            for _ in range(probe.FULL_EPOCHS)
        ]
        per_line = statistics.fmean(epochs) / len(tiles)
        found[name] = {"epoch_seconds": epochs, "seconds_per_line": per_line}
    return found


def relative_error(estimate: float, measured: float) -> float:
    return round(estimate / measured - 1, 4)


# --- projection -----------------------------------------------------------------------------------


def first_run_units() -> dict[str, float]:
    """The first run's times, split the way the new scoring needs them."""
    units = {name: FIRST_RUN_UNITS[name] for name in ("setup", "demo_page", "cache_line", "cache_page")}
    units |= {name: FIRST_RUN_UNITS[name] for name in ("train_line", "train_page", "export", "reload")}
    for kind in ("line", "page"):
        images, encoding, generating = FIRST_RUN_SCORING[f"{kind}s_frozen"]
        units[f"encode_{kind}"] = encoding / images
        units[f"generate_{kind}_frozen"] = generating / images
        # Not measured there: a merged adapter adds no work, so assume the frozen model's time.
        units[f"generate_{kind}_merged"] = generating / images
        units[f"reload_check_{kind}"] = FIRST_RUN_UNITS[f"score_{kind}_adapted"]
    return units | {"merge": 0.0, "restore": 0.0}


ASSUMED = {"generate_line_merged", "generate_page_merged", "merge", "restore"}  # not in the first run


def choose_units(measured: dict[str, float]) -> dict[str, dict]:
    """Every unit with its source: this run when it measured one, else the first run."""
    units = {}
    for name, value in first_run_units().items():
        source = "assumed, not measured" if name in ASSUMED else "first run"
        units[name] = {"seconds": value, "source": source}
        if name in measured:
            units[name] = {"seconds": measured[name], "source": "this run"}
    return units


def as_minutes(seconds: dict[str, float]) -> dict:
    breakdown = {name: round(value / 60, 2) for name, value in seconds.items()}
    return {"minutes": round(sum(seconds.values()) / 60, 1), "breakdown": breakdown}


def first_run_projection(epochs: int) -> dict:
    """The probe's own formula for another number of epochs."""
    before, probe.FULL_EPOCHS = probe.FULL_EPOCHS, epochs
    try:
        found = probe.project_minutes(FIRST_RUN_UNITS)
    finally:
        probe.FULL_EPOCHS = before
    return {"minutes": found["projected_minutes"], "breakdown": found["projected_minutes_breakdown"]}


def new_scoring_projection(units: dict[str, dict], epochs: int, train_seconds: float) -> dict:
    """The full run with each scored image encoded once, the adapter merged for scoring, and pages checked for
    the best epoch only."""
    unit = {name: entry["seconds"] for name, entry in units.items()}

    def per_image(name: str, lines: int, pages: int) -> float:
        line, page = (unit[name.format(kind)] for kind in ("line", "page"))
        return lines * line + pages * page

    val, test = (probe.VAL_LINES, probe.VAL_PAGE_UNITS), (probe.TEST_LINES, probe.TEST_PAGE_UNITS)
    return as_minutes(
        {
            "setup": unit["setup"],
            "demo_page": unit["demo_page"],
            "cache": per_image("cache_{}", probe.FULL_LINES, probe.FULL_PAGES),
            "encode_scored_images": per_image("encode_{}", *val) + per_image("encode_{}", *test),
            "train": train_seconds,
            "score_validation": per_image("generate_{}_frozen", *val)
            + per_image("generate_{}_merged", epochs * val[0], val[1]),
            "score_test": per_image("generate_{}_frozen", *test) + per_image("generate_{}_merged", *test),
            # After every epoch, and once more for the best epoch's pages and the test set.
            "merge_and_restore": (epochs + 1) * (unit["merge"] + unit["restore"]),
            "export_and_reload": unit["export"] + unit["reload"],
            "reload_check": per_image("reload_check_{}", 6, 1),
        }
    )


ASSUMPTIONS = [
    "A real page counts as two drawn pages, as in the first run.",
    "Pages are checked for the best epoch only, and the first checked epoch passes. Each further check adds "
    "`minutes_per_further_page_check`.",
    "`first_run` and `scoring_changes` use the time per line and page measured on 64 lines and 8 pages. The "
    "variants use the estimate for all 600 lines and the pages timed for that variant.",
    "`first_run` keeps the first run's page training time, which contains the first training step of that "
    "process. This run discards that step.",
    "The feature cache is projected from 64 lines, whose mean tile count differs from that of all 600. "
    "`cache_tile_correction_minutes` is what scaling by tiles would add; it is not included.",
    "The variants change training only. Scoring stays float32. `no_checkpointing_fp16` is a timing "
    "only: nobody has decided to use it.",
]


def project(result: dict) -> dict:
    """The full run's minutes for 1 to 4 epochs in every scenario, from whatever was measured."""
    units = choose_units(result.get("unit_seconds", {}))
    unit = {name: entry["seconds"] for name, entry in units.items()}
    epochs = range(1, probe.FULL_EPOCHS + 1)
    scenarios: dict[str, dict] = {"first_run": {str(n): first_run_projection(n) for n in epochs}}
    one_epoch = probe.FULL_LINES * unit["train_line"] + probe.FULL_PAGES * unit["train_page"]
    scenarios["scoring_changes"] = {str(n): new_scoring_projection(units, n, n * one_epoch) for n in epochs}
    missing = {}
    for name in VARIANTS:
        lines = result.get("epoch_estimates", {}).get(name)
        report = result.get("variants", {}).get(name, {})
        page = report.get("seconds_per_page")
        crashed = f"variant_{name}" in result.get("errors", {})
        reason = "the stage failed, see `errors`" if crashed else "no complete training times"
        reason = report.get("not_projected", reason)
        for order, suffix in (("random", ""), ("grouped", "_grouped")):
            if lines is None or page is None:
                missing[name + suffix] = reason
                continue
            scenarios[name + suffix] = {
                str(n): new_scoring_projection(
                    units, n, sum(lines[order]["epoch_seconds"][:n]) + n * probe.FULL_PAGES * page
                )
                for n in epochs
            }
    further = probe.VAL_PAGE_UNITS * unit["generate_page_merged"] + unit["merge"] + unit["restore"]
    found = {
        "scenarios": scenarios,
        "minutes_by_epochs": {
            name: {n: one["minutes"] for n, one in by_epochs.items()} for name, by_epochs in scenarios.items()
        },
        "missing": missing,
        "units": units,
        "minutes_per_further_page_check": round(further / 60, 2),
        "assumptions": ASSUMPTIONS,
    }
    tiles = result.get("tiles", {})
    if "mean_all" in tiles and "mean_cached" in tiles:
        extra = probe.FULL_LINES * unit["cache_line"] * (tiles["mean_all"] / tiles["mean_cached"] - 1)
        found["cache_tile_correction_minutes"] = round(extra / 60, 2)
    return found


# --- the speed test -------------------------------------------------------------------------------


def run_speed(
    model,
    processor,
    lines: dict[str, list[dict]],
    sizes: probe.Sizes,
    recorder: SpeedRecorder,
    setup: dict[str, float],
    cache_dir: Path,
    expected_lora: int | None = probe.LORA_PARAMETERS,
) -> None:
    """Every stage, in order. `setup` holds the seconds spent before the model is ready."""
    result, tags, tokenizer = recorder.result, probe.known_tags(processor), processor.tokenizer
    result["settings"] = asdict(sizes) | {"line_doclang": LINE_DOCLANG, "timed_rounds": TIMED_ROUNDS}
    unit = result["unit_seconds"] = {"setup": sum(setup.values())}
    unit["reload"] = sum(setup.get(key, 0.0) for key in ("import", "verify", "load"))
    inference = probe.BatchLimits(recorder, sizes.batch_lines, sizes.batch_pages, "inference")
    val_lines, train_lines = lines["validation"][: sizes.val_lines], lines["train"]
    names = {
        "lines": [record["id"] for record in val_lines],
        "pages": [f"drawn_{i}" for i in range(sizes.val_pages)],
    }
    val_images = [probe.open_line(record) for record in val_lines]
    drawn = [probe.draw_page(1000 + index)[0] for index in range(sizes.val_pages + sizes.train_pages)]
    val_page_images, train_page_images = drawn[: sizes.val_pages], drawn[sizes.val_pages :]
    budgets = {"lines": sizes.line_max_new_tokens, "pages": sizes.page_max_new_tokens}

    def generate(kind: str, items: list[probe.Encoded]):
        return generate_all(model, processor, items, budgets[kind], inference, kind)

    def paths(name: str, count: int) -> list[Path]:
        return [cache_dir / f"{name}-{index}.safetensors" for index in range(count)]

    with recorder.stage("warm_up"):  # the first calls in a process are slow; nothing here is recorded
        for image, prompt in ((val_page_images[0], probe.PAGE_PROMPT), (val_images[0], probe.LINE_PROMPT)):
            probe.generate(model, processor, [probe.encode(model, processor, image, prompt)], 8)

    with recorder.stage("encode_scored_images"):
        stored: dict[str, list[probe.Encoded]] = {}
        direct: list[probe.Encoded] = []
        stored["lines"], unit["encode_line"] = encode_to_disk(
            model, processor, val_images, probe.LINE_PROMPT, paths("val-line", len(val_images)), direct
        )
        stored["pages"], unit["encode_page"] = encode_to_disk(
            model, processor, val_page_images, probe.PAGE_PROMPT, paths("val-page", len(val_page_images))
        )

    frozen_lines = None
    with contained(recorder, "stored_features"):
        report = result["stored_features"] = {
            "load_seconds_per_line": load_seconds(stored["lines"], model.device),
            "load_seconds_per_page": load_seconds(stored["pages"], model.device),
        }
        from_memory, report["straight_after_encoding"] = generate("lines", direct)
        frozen_lines, report["from_disk"] = generate("lines", stored["lines"])
        outputs = {"straight": from_memory, "from_disk": frozen_lines}
        report["agreement"] = compare_outputs(names["lines"], outputs)
        unit["generate_line_frozen"] = report["from_disk"]["seconds_per_image"]
    direct.clear()  # their memory must not count in the later peaks

    items: dict[int, probe.Encoded] = {}  # training line number: its stored features

    def store_lines(wanted: list[int]) -> float:
        """Encode these training lines unless they are stored already. Returns the seconds per new line."""
        new = [index for index in wanted if index not in items]
        if not new:
            return 0.0
        images = [probe.open_line(train_lines[index]) for index in new]
        targets_on_disk = [cache_dir / f"train-line-{index}.safetensors" for index in new]
        found, seconds = encode_to_disk(model, processor, images, probe.LINE_PROMPT, targets_on_disk)
        items.update(zip(new, found, strict=True))
        return seconds

    with recorder.stage("feature_cache"):
        unit["cache_line"] = store_lines(list(range(min(sizes.train_lines, len(train_lines)))))
        page_items, unit["cache_page"] = encode_to_disk(
            model,
            processor,
            train_page_images,
            probe.PAGE_PROMPT,
            paths("train-page", sizes.train_pages),
        )
        tiles = [probe.tile_count(processor, record) for record in train_lines]
        result["tiles"] = {
            "lines": len(tiles),
            "counts": {str(count): number for count, number in sorted(Counter(tiles).items())},
            "mean_all": statistics.fmean(tiles),
            "mean_cached": statistics.fmean(item.tiles for item in items.values()),
        }

    with recorder.stage("page_targets"):  # the frozen model's own output, as in the first run
        page_outputs, result["page_targets"] = generate("pages", page_items)
        unit["generate_page_frozen"] = result["page_targets"]["seconds_per_image"]

    def line_ids(record: dict) -> torch.Tensor:
        text = probe.line_target(LINE_DOCLANG, record["text"])
        return torch.tensor([*tokenizer(text, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id])

    targets = [line_ids(record) for record in train_lines]
    image_token, end_token = model.config.image_token_id, tokenizer.eos_token_id
    page_targets = [probe.page_target(output, image_token, end_token)[0] for output in page_outputs]
    pairs = {
        "lines": [(items[index], targets[index]) for index in sorted(items)],
        "pages": list(zip(page_items, page_targets, strict=True)),
    }
    batch_sizes = {"lines": sizes.batch_lines, "pages": sizes.batch_pages}

    with recorder.stage("adapter_training"):  # the first run's epochs, so the two runs can be compared
        probe.add_lora(model, sizes, expected_lora)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(parameters, lr=sizes.learning_rate)
        training = probe.BatchLimits(recorder, sizes.batch_lines, sizes.batch_pages, "adapter_training")
        # The first backward pass in a process is slow. Without an optimiser step it changes no weight.
        warm_up = pairs["pages"][: sizes.batch_pages]
        _, result["first_gradient_seconds"] = training.run(
            "pages", lambda size: probe.accumulate_gradients(model, warm_up, size)
        )
        model.zero_grad(set_to_none=True)
        steps = probe.train(model, optimiser, pairs, sizes, training, recorder)
        replay = result["first_run_training_repeated"] = {}
        for kind, name in probe.TRAIN_UNITS.items():
            seconds, size = probe.unit_time(steps, kind)
            unit[name] = seconds
            replay[name] = {"seconds": seconds, "batch": size, "first_run_seconds": FIRST_RUN_UNITS[name]}
        # From here on steps only measure: with a rate of zero they change no weight.
        for group in optimiser.param_groups:
            group["lr"] = 0.0

    saved = None
    with contained(recorder, "merged_adapter"):
        report = result["merged_adapter"] = {"adapter": f"{sizes.epochs} epochs, as in the first run"}
        outputs: dict[str, dict[str, list]] = {"lines": {}, "pages": {}}

        def score(state: str) -> None:
            for kind in ("lines", "pages"):
                outputs[kind][state], timing = generate(kind, stored[kind])
                report[f"{kind}_{state}"] = timing
                unit[f"generate_{kind[:-1]}_{state}"] = timing["seconds_per_image"]
                recorder.save()

        score("attached")
        if frozen_lines is not None:
            changed = [
                a["ids"] != b["ids"] for a, b in zip(frozen_lines, outputs["lines"]["attached"], strict=True)
            ]
            report["lines_changed_by_the_adapter"] = sum(changed)
        saved = copy_base_weights(model)
        with merged_adapter(model) as seconds:
            report["largest_change_by_the_merge"] = largest_weight_difference(model, saved)
            score("merged")
        cycles = [seconds]
        for kind in ("lines", "pages"):
            report[f"{kind}_agreement"] = compare_outputs(names[kind], outputs[kind])
        for state, found in outputs["lines"].items():
            texts = [probe.doclang_to_text(one["doclang"], tags) for one in found]
            report[f"cer_{state}"] = probe.corpus_cer([record["text"] for record in val_lines], texts)
        for _ in range(MERGE_CYCLES - 1):
            with merged_adapter(model) as seconds:
                pass
            cycles.append(seconds)
        report["cycles"] = cycles
        report["largest_difference_after_restoring"] = largest_weight_difference(model, saved)
        for name in ("merge", "restore"):
            unit[name] = statistics.fmean(cycle[name] for cycle in cycles)
        # The reload check scores with the adapter attached, as in the first run.
        for kind in ("line", "page"):
            unit[f"reload_check_{kind}"] = unit[f"encode_{kind}"] + unit[f"generate_{kind}_attached"]

    saved = None  # 2 GB of RAM, also when the stage failed

    with recorder.stage("training_batches"):
        # The first run's heaviest batch: most image tokens plus target tokens.
        first = items[0]
        per_tile = int((first.input_ids == image_token).sum()) // first.tiles
        weights = [per_tile * count + len(target) for count, target in zip(tiles, targets, strict=True)]
        ranked = sorted(range(len(tiles)), key=lambda index: weights[index], reverse=True)
        heaviest = ranked[: sizes.batch_lines]
        by_tiles = {
            knot: lines_like(tiles, knot, sizes.batch_lines, sizes.seed) for knot in choose_knots(tiles)
        }
        if all(tiles[index] == max(tiles) for index in heaviest):
            by_tiles[max(tiles)] = [(index, index) for index in heaviest]  # already needed for the worst case
        needed = [image for chosen in by_tiles.values() for image, _ in chosen]
        store_lines(list(dict.fromkeys([*heaviest, *needed])))

        def line_pairs(chosen: list[tuple[int, int]]) -> list[tuple]:
            return [(items[image], targets[target]) for image, target in chosen]

        # The batches the adapter was trained on, rebuilt with the same seed.
        rng = random.Random(sizes.seed)
        repeated = [
            [pair[0].tiles for pair in chosen] if kind == "lines" else None
            for _ in range(sizes.epochs)
            for kind, chosen in probe.plan_batches(pairs, batch_sizes, rng)
        ]
        planned = probe.plan_batches(pairs, batch_sizes, random.Random(sizes.seed))
        mixed = max(
            (chosen for kind, chosen in planned if kind == "lines"),
            key=lambda chosen: max(p[0].tiles for p in chosen) - statistics.fmean(p[0].tiles for p in chosen),
        )
        common = min(by_tiles, key=lambda knot: abs(knot - Counter(tiles).most_common(1)[0][0]))
        page_pairs, page_batch = pairs["pages"], sizes.batch_pages
        page_batches = [
            page_pairs[start : start + page_batch] for start in range(0, len(page_pairs), page_batch)
        ]
        longest = [
            (item, target.repeat(probe.MAX_PAGE_TARGET // len(target) + 1)[: probe.MAX_PAGE_TARGET])
            for item, target in page_batches[0]
        ]
        timed_lines = {str(knot): line_pairs(chosen) for knot, chosen in by_tiles.items()}
        batches = {
            "lines": {
                "typical": line_pairs(by_tiles[common]),
                "worst_case": line_pairs([(index, index) for index in heaviest]),
                "timed": timed_lines | {"mixed": mixed},
                "rounds": TIMED_ROUNDS,
            },
            "pages": {
                "typical": page_batches[0],
                "worst_case": longest,
                "timed": {f"pages_{number}": chosen for number, chosen in enumerate(page_batches)},
                "rounds": 1,
            },
        }
        result["training_batches"] = {
            "typical_tiles": common,
            "line_tiles": {
                name: [item.tiles for item, _ in chosen] for name, chosen in batches["lines"]["timed"].items()
            },
            "line_target_tokens": {
                name: [len(target) for _, target in chosen]
                for name, chosen in batches["lines"]["timed"].items()
            },
            "different_lines": {
                name: len({id(item) for item, _ in chosen})
                for name, chosen in batches["lines"]["timed"].items()
            },
            "heaviest": {
                "tiles": [tiles[index] for index in heaviest],
                "target_tokens": [len(targets[index]) for index in heaviest],
                "first_run": FIRST_RUN_HEAVIEST,
            },
            "longest_page_target_tokens": [len(target) for _, target in longest],
            "fine_lines": sum(item.fine for item in items.values()),
            "fine_pages": sum(item.fine for item in page_items),
        }

    variants = result["variants"] = {}
    for name, (checkpointing, fp16) in VARIANTS.items():
        start_clean(model, recorder)
        with contained(recorder, f"variant_{name}"):
            report = variants[name] = {}
            set_checkpointing(model, checkpointing)
            limits = probe.BatchLimits(recorder, sizes.batch_lines, sizes.batch_pages, name)
            variant = Variant(model, fp16)
            measure_variant(variant, optimiser, limits, batches, recorder, report, sizes.grad_clip)
            if fp16:
                report["final_loss_scale"] = variant.scaler.get_scale()
            problems = [report[kind]["problem"] for kind in batches if report[kind]["problem"]]
            if problems:
                report["not_projected"] = "; ".join(problems)
            else:
                page_steps = report["pages"]["steps"]
                total = sum(step["seconds"] for step in page_steps)
                report["seconds_per_page"] = total / sum(step["samples"] for step in page_steps)
            reference = variants.get("checkpointing", {})
            if name != "checkpointing" and "steps" in reference.get("pages", {}):
                report["loss_difference_from_checkpointing"] = loss_differences(
                    {kind: reference[kind] for kind in batches}, {kind: report[kind] for kind in batches}
                )

    with contained(recorder, "epoch_estimates"):
        estimates = result["epoch_estimates"] = {}
        for name, report in variants.items():
            if "seconds_per_page" not in report:
                continue  # it crashed, or a batch needs too much memory at every size
            entry, seconds = report["lines"], report["lines"]["seconds"]
            curve = {knot: seconds[str(knot)] for knot in by_tiles}
            size, batch = entry["batch"], sizes.batch_lines
            found = estimates[name] = estimate_epochs(curve, tiles, size, batch, sizes.seed)
            guess = step_estimate(curve, [item.tiles for item, _ in mixed], size, batch)
            found["mixed_batch_check"] = {
                "estimated_seconds": guess,
                "measured_seconds": seconds["mixed"],
                "relative_error": relative_error(guess, seconds["mixed"]),
            }
            if name != "checkpointing":
                continue
            # The same batches as in the adapter training above, and as in the first run.
            guesses = [step_estimate(curve, chosen, size, batch) for chosen in repeated if chosen]
            per_line = sum(guesses) / sum(len(chosen) for chosen in repeated if chosen)
            measured = [step["seconds"] for step in steps if step["kind"] == "lines"]
            first_run, here = FIRST_RUN_UNITS["train_line"], unit["train_line"]
            spread = [relative_error(g, m) for g, m in zip(guesses, measured, strict=True)]
            all_lines = found["random"]["seconds_per_line"]
            result["estimator_check"] = {
                "same_64_lines": {
                    "estimated_seconds_per_line": per_line,
                    "measured_this_run": here,
                    "measured_first_run": first_run,
                    "relative_error_this_run": relative_error(per_line, here),
                    "relative_error_first_run": relative_error(per_line, first_run),
                    "relative_error_by_step": spread,
                },
                "random_order_all_lines": {
                    "estimated_seconds_per_line": all_lines,
                    "measured_first_run": first_run,
                    "relative_difference": relative_error(all_lines, first_run),
                },
            }

    with recorder.stage("projection"):
        result["projection"] = project(result)
    result["stage"] = "done"
    recorder.save()


# --- entry point ----------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for speed.json")
    parser.add_argument("--cache", type=Path, default=Path("speed_cache"), help="folder for features")
    parser.add_argument("--install-seconds", type=float, required=True, help="measured package install time")
    args = parser.parse_args()
    recorder = SpeedRecorder(args.out)
    result = recorder.result
    try:
        result["model"] = {"id": probe.MODEL_ID, "revision": probe.MODEL_REVISION, "dtype": "float32"}
        result["versions"] = probe.versions()
        print(json.dumps(result["versions"], indent=2), flush=True)
        recorder.save()
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU is visible to torch; the speed test measures a GPU")
        result["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / probe.GB, 2)
        result["ram_total_gb"] = round(psutil.virtual_memory().total / probe.GB, 2)
        setup = result["setup_seconds"] = {"install": args.install_seconds, "import": probe.IMPORT_SECONDS}

        def timed(key: str, action):
            with probe.Timer() as timer:
                value = action()
            setup[key] = timer.seconds
            return value

        with recorder.stage("download"):
            folder = timed("download", lambda: probe.with_retries(probe.download_model))
            timed("verify", lambda: probe.verify_files(folder))
        with recorder.stage("belfort"):
            lines = timed("data", probe.fetch_belfort)
        with recorder.stage("load"):
            model, processor = timed("load", lambda: probe.load_model(folder, "cuda"))
        run_speed(model, processor, lines, probe.Sizes(), recorder, setup, args.cache)
        seconds = args.install_seconds + time.time() - psutil.Process().create_time()
        result["run_minutes_with_install"] = round(seconds / 60, 1)
        recorder.save()
    except BaseException as exc:  # recorded, then reported through the exit code
        recorder.fail(exc)
        traceback.print_exc()
        return 1
    if result.get("errors"):
        print(f"speed test finished, but these stages failed: {', '.join(result['errors'])}", flush=True)
        return 1
    print("speed test finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
