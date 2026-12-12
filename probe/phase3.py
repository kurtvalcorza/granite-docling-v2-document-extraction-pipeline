"""One full-size run of the installed package on a T4: `adapt` with its defaults, then checks of the result.

    python phase3.py --out FOLDER --cache FOLDER --weights FOLDER --reload-check tools/reload_check.py

It trains on all 600 lines and 48 pages and scores **validation data only**. The test part of the data never
reaches the model or an output file; the one thing made from it is the digest over all drawn pages.

`phase3.json` is rewritten after every stage and every progress event of `adapt`, so a late crash keeps the
evidence. The adapter is saved and zipped before anything else is tried. After that, a failure is written
under `errors`, a list for each stage, and the next check still runs. The exit code is 0 only when there is no
error. A failed retention check is a result, not an error, and so is a check that does not agree with `adapt`:
the summary at the end of the log marks it with DIFFERS.

Numbers under `estimate` are calculated from measured times. Everything else is measured.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Iterator, Sequence
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import psutil
import torch
from PIL import features

from granite_docling_v2_document_extraction_pipeline import (
    GraniteDoclingV2Pipeline,
    adaptation,
    pipeline,
    stage_missing_files,
)
from granite_docling_v2_document_extraction_pipeline.metrics import retention_report
from granite_docling_v2_document_extraction_pipeline.pages import (
    PAGES_DIGEST,
    build_rendered_pages,
    fetch_real_pages,
    pages_digest,
)
from granite_docling_v2_document_extraction_pipeline.samples import fetch_sample_dataset

GB = 1e9
LIMIT_MINUTES = 105  # for the whole tutorial
LIMIT_GB = 13.0  # allocated
TEST_SCORING = {"line": 140, "rendered": 12, "real": 8}  # what the tutorial scores and this run must not
RELOAD_LINES, RELOAD_PAGES = 8, 1
TILE_TOKENS = {False: 64, True: 256}  # image tokens of a tile on the coarse and on the fine route
SAMPLE_SECONDS = 2.0  # between two looks at the memory
BEAT_SECONDS = 60.0  # between two lines in the log while a stage runs
LAST_SECONDS = 20.0  # for each of the two things at the end that a broken GPU could block
MODELS = ("frozen", "adapted")
CHECKS_ONLY = ("pages-single-", "retention-")  # stages that no calculated time is made from
PACKAGES = (
    *("granite-docling-v2-document-extraction-pipeline", "torch", "torchvision", "transformers", "peft"),
    *("docling-core", "doclang", "safetensors", "numpy", "pillow", "huggingface-hub", "pyarrow"),
)


# --- recording ------------------------------------------------------------------------------------


class Recorder:
    """`phase3.json`, with the time and the memory peaks of every stage.

    PyTorch's own peaks (`gpu_allocated_gb`, `gpu_reserved_gb`) are exact. The others are the highest of the
    values seen every two seconds: `gpu_used_gb` is the whole GPU, so it includes the process that reloads the
    adapter; `ram_process_gb` is this process and its children; `ram_system_gb` leaves out the file cache.
    A value that cannot be read is left out.
    """

    def __init__(self, out: Path, started: float) -> None:
        self.out, self.started = out, started
        self.result: dict[str, Any] = {"stage": "start", "finished": False, "errors": {}, "progress": []}
        self.result |= {"before_phase3_seconds": time.time() - started, "stages": {}}
        self._begun: float | None = None
        self._lock = threading.Lock()  # for the next two, which the watcher also uses
        self._seen: dict[str, float] = {}
        self._number = 0  # of the stage, so that a sample from the one before is recognised
        self._failing = self._interrupted = self._closing = False
        self._stop = threading.Event()
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()

    def minutes(self) -> float:
        """Since the notebook began its setup."""
        return (time.time() - self.started) / 60

    def say(self, text: str) -> None:
        print(f"[{self.minutes():6.1f} min] {text}", flush=True)

    def save(self) -> None:
        text = json.dumps(self.result, indent=1, ensure_ascii=False) + "\n"
        temporary = self.out / "phase3.json.tmp"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, self.out / "phase3.json")

    def begin(self, name: str) -> None:
        """End the stage that runs now and start the next one."""
        self.end()
        self.result["stage"] = name
        self.say(name)
        with self._lock:
            self._seen, self._number = {}, self._number + 1
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._begun = time.perf_counter()
        self.save()

    def end(self) -> None:
        if self._begun is not None:
            self._write(self._measure(self._begun))

    def _measure(self, begun: float) -> dict[str, float]:
        """The time and the peaks of the stage that began at `begun`. It changes nothing in the record."""
        entry: dict[str, Any] = {"seconds": 0.0}
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()  # before the clock is read
            entry["seconds"] = time.perf_counter() - begun
            with contextlib.suppress(Exception):
                entry["gpu_allocated_gb"] = torch.cuda.max_memory_allocated() / GB
                entry["gpu_reserved_gb"] = torch.cuda.max_memory_reserved() / GB
        else:
            entry["seconds"] = time.perf_counter() - begun
        with contextlib.suppress(Exception):
            self._look()  # a short stage may have had none
        with self._lock:
            entry |= self._seen
        with contextlib.suppress(Exception):
            entry["free_disk_gb"] = shutil.disk_usage(self.out).free / GB
        return entry

    def _write(self, entry: dict[str, float]) -> None:
        self.result["stages"][self.result["stage"]] = {key: round(value, 3) for key, value in entry.items()}
        self._begun = None
        self.save()

    def fail(self, error: BaseException, message: str | None = None) -> None:
        """Write an error under the stage it came from, and free the memory that it holds."""
        self._failing = True  # an interrupt waits until the error is written
        try:
            trace = "".join(traceback.format_exception(error))[-6000:]
            name, text = self.result["stage"], message or str(error)[:2000]
            record = {"type": type(error).__name__, "message": text, "traceback": trace}
            self.result["errors"].setdefault(name, []).append(record)
            self.save()
            self.say(f"ERROR in {name}: {type(error).__name__}: {text}\n{trace}")
            adaptation.release_frames(error)
        finally:
            self._failing = False
        if self._interrupted and not self._closing:
            self.on_interrupt()

    def on_interrupt(self, *_) -> None:
        """The handler of SIGINT. It raises once at most, so nothing can stop the last save after that."""
        self._interrupted = True
        if not self._failing and not self._closing:
            self._interrupted = False
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            raise KeyboardInterrupt

    @contextlib.contextmanager
    def guarded(self) -> Iterator[None]:
        """Checks whose failure must not stop the ones after them. The time limit still does."""
        try:
            yield
        except Exception as error:
            self.fail(error)
        adaptation.free_memory()

    def stop_interrupts(self) -> None:
        """From here on no interrupt is raised, also not one that waited for an error to be written."""
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        self._closing = True

    def close(self) -> None:
        """End the last stage. A GPU that does not answer any more costs its values, not the record.

        The values are measured in another thread, which may hang; only this thread writes the record.
        """
        self._stop.set()
        self._watcher.join(LAST_SECONDS)
        if self._begun is None:
            return
        begun, found = self._begun, {}
        last = threading.Thread(target=lambda: found.update(self._measure(begun)), daemon=True)
        last.start()
        last.join(LAST_SECONDS)
        if last.is_alive() or "seconds" not in found:  # it hangs, or it failed
            found = {"seconds": time.perf_counter() - begun}
        self._write(dict(found))

    def _look(self) -> None:
        number = self._number
        process, system = psutil.Process(), psutil.virtual_memory()
        resident = process.memory_info().rss
        for child in process.children(recursive=True):
            with contextlib.suppress(psutil.Error):  # it may have ended
                resident += child.memory_info().rss
        now = {"ram_process_gb": resident / GB, "ram_system_gb": (system.total - system.available) / GB}
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                free, total = torch.cuda.mem_get_info()
                now["gpu_used_gb"] = (total - free) / GB
        with self._lock:
            if number == self._number:  # else another stage has begun in the meantime
                self._seen |= {key: max(self._seen.get(key, 0.0), value) for key, value in now.items()}

    def _watch(self) -> None:
        beat = time.monotonic() + BEAT_SECONDS
        while not self._stop.wait(SAMPLE_SECONDS):
            with contextlib.suppress(Exception):  # a failed look must not end the run or the log lines
                self._look()
            if time.monotonic() >= beat:
                beat += BEAT_SECONDS
                with self._lock:
                    seen = ", ".join(f"{key} {value:.1f}" for key, value in self._seen.items())
                self.say(f"    still in {self.result['stage']}; peaks so far: {seen}")


def versions() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {name: metadata.version(name) for name in PACKAGES} | {
        "python": sys.version.split()[0],
        "freetype": features.version("freetype2"),  # it draws the text of the pages
        "cuda": torch.version.cuda if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / GB, 2) if cuda else None,
        "ram_total_gb": round(psutil.virtual_memory().total / GB, 2),
        "cpus": os.cpu_count(),
    }


def brief(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in ("doclang", "text", "truncated", "new_tokens", "route")}


# --- the parts of the run -------------------------------------------------------------------------


def load_data(recorder: Recorder, cache: Path) -> SimpleNamespace:
    """The training and validation data. The test part stays behind in this function."""
    lines = fetch_sample_dataset(cache_dir=cache / "belfort")
    drawn = build_rendered_pages()
    real = fetch_real_pages(cache / "real")
    found = pages_digest(drawn)  # over all three splits, as the committed digest is
    same = found == PAGES_DIGEST
    recorder.result["pages_digest"] = {"found": found, "committed": PAGES_DIGEST, "same": same}
    recorder.say(f"the drawn pages have {'the committed digest' if same else 'ANOTHER DIGEST: ' + found}")
    return SimpleNamespace(
        train=lines["train"],
        val=lines["validation"],
        pages={split: drawn[split] for split in ("train", "validation")},
        real={"validation": real["validation"]},
    )


def follow(recorder: Recorder):
    """The `progress` callback of `adapt`. Every event ends a stage, so each has its own time and peaks."""

    def progress(event: dict[str, Any]) -> None:
        recorder.result["progress"].append(event | {"minutes": round(recorder.minutes(), 2)})
        recorder.say(json.dumps(event))
        kind = event["stage"]
        if kind == "score":  # now everything is encoded
            stored = Path(tempfile.gettempdir()).glob("granite-docling-features-*/*")
            recorder.result["feature_store_gb"] = round(sum(f.stat().st_size for f in stored) / GB, 3)
        if kind == "epoch":
            number = event["epoch"] + 1
            name = f"epoch-{number}" if number <= event["epochs"] else "page-check-1"
        elif kind == "retention":
            before = [entry["stage"] for entry in recorder.result["progress"]]
            checks, trained = before.count("retention"), before.count("epoch") - 1  # epoch 0 is untrained
            name = "adapt-end" if event["passed"] or checks == trained else f"page-check-{checks + 1}"
        else:
            name = kind
        recorder.begin(name)

    return progress


@contextlib.contextmanager
def counted_images(recorder: Recorder) -> Iterator[None]:
    """Count the route and the tiles of every image that is encoded inside the block."""
    counts = {kind: {"routes": Counter(), "tiles": Counter()} for kind in ("lines", "pages")}
    original = pipeline.encode

    def encode(model, processor, image, prompt, route="auto"):
        item = original(model, processor, image, prompt, route)
        found = counts["lines" if "<ocr>" in prompt else "pages"]
        tokens = int((item.input_ids == model.config.image_token_id).sum())
        found["routes"]["fine" if item.fine else "coarse"] += 1
        found["tiles"][tokens // TILE_TOKENS[item.fine]] += 1
        return item

    try:
        with mock.patch.object(pipeline, "encode", encode):
            yield
    finally:
        recorder.result["images"] = {
            kind: {name: {str(key): found[name][key] for key in sorted(found[name])} for name in found}
            for kind, found in counts.items()
        }


def save_adapter(pipe: GraniteDoclingV2Pipeline, recorder: Recorder) -> Path:
    """The adapter folder, also as `phase3_adapter.zip`."""
    folder = pipe.save_artifact(recorder.out / "adapter")
    archive = shutil.make_archive(str(recorder.out / "phase3_adapter"), "zip", folder)
    recorder.result["adapter_zip_bytes"] = Path(archive).stat().st_size
    return folder


def first_to_go(command: list[str]) -> list[str]:
    """Let Linux end this command, and not the larger process that starts it, when the RAM runs out."""
    if sys.platform != "linux":
        return command
    return ["sh", "-c", 'echo 1000 > /proc/self/oom_score_adj; exec "$@"', "sh", *command]


def check_reload(pipe, recorder: Recorder, data: SimpleNamespace, adapter: Path, args) -> None:
    """Some validation lines and a page now, and the same ones from `tools/reload_check.py`."""
    recorder.begin("reload-expected")
    folder = recorder.out / "reload"
    folder.mkdir()
    images = {
        "line": [record["image"] for record in data.val[:RELOAD_LINES]],
        "page": [page.image for page in data.pages["validation"][:RELOAD_PAGES]],
    }
    names = {kind: [f"{kind}-{i}.png" for i in range(len(part))] for kind, part in images.items()}
    for kind, part in images.items():
        for name, image in zip(names[kind], part, strict=True):
            image.save(folder / name)
    lines, pages = {"max_new_tokens": pipeline.LINE_TOKENS}, {"max_new_tokens": pipeline.PAGE_TOKENS}
    results = [pipe.convert(image, **pages) for image in images["page"]]
    frozen = [pipe.convert(image, **pages, use_adapter=False) for image in images["page"]]
    expected = {
        "transcribe": {
            "images": names["line"],
            "options": lines,
            "results": pipe.transcribe(images["line"], **lines),
            "frozen": pipe.transcribe(images["line"], **lines, use_adapter=False),
        },
        "convert": {"images": names["page"], "options": pages, "results": results, "frozen": frozen},
    }
    (folder / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
    adaptation.free_memory()  # both processes need the GPU

    recorder.begin("reload-process")
    command = [sys.executable, args.reload_check, adapter, folder / "expected.json"]
    command += ["--weights-dir", args.weights, "--device", args.device]
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "encoding": "utf-8", "timeout": 1200}
    done = subprocess.run(first_to_go([str(part) for part in command]), errors="replace", **options)
    recorder.result["reload"] = {
        "exit_code": done.returncode,
        "compared": {kind: len(part) for kind, part in names.items()},
        "output": done.stdout[-4000:],
    }
    recorder.say(f"reload check: exit code {done.returncode}: {done.stdout.strip()[-400:]}")
    if done.returncode:
        raise RuntimeError(f"the reload check ended with exit code {done.returncode}")


def score_lines(pipe, recorder: Recorder, data: SimpleNamespace, adapted: bool) -> None:
    """`evaluate` on the validation lines. It must give the error rate that `adapt` measured."""
    name = "adapted" if adapted else "frozen"
    recorder.begin(f"evaluate-{name}")
    results: list[dict[str, Any]] = []

    def transcribe(images, **options):  # `evaluate` returns only the texts; this keeps the whole results
        results.extend(GraniteDoclingV2Pipeline.transcribe(pipe, images, **options))
        return results

    with mock.patch.object(pipe, "transcribe", transcribe):
        scored = pipe.evaluate(data.val, max_new_tokens=pipeline.LINE_TOKENS, use_adapter=adapted)
    del scored["hypotheses"]
    record = recorder.result["adapt"]
    in_adapt = record["history"][record["selected_epoch"] if adapted else 0]["val_cer"]
    scored |= {"cer_in_adapt": in_adapt, "same_cer_in_adapt": scored["cer"] == in_adapt}
    recorder.result.setdefault("evaluate", {})[name] = scored
    lines = recorder.result.setdefault("lines", {})
    for line, result in zip(data.val, results, strict=True):
        lines.setdefault(line["id"], {"reference": line["text"]})[name] = brief(result)
    recorder.say(f"{name}: CER {scored['cer']:.4f}, in adapt {in_adapt:.4f}; {scored['truncated']} truncated")


def convert_pages(pipe, recorder: Recorder, pages: Sequence, size: int) -> dict[str, list[dict[str, Any]]]:
    """The validation pages from both models, `size` at a time. Rendered and real pages have separate stages,
    because the test pages have them in another proportion."""
    kind = {1: "single", adaptation.SCORED_PAGES: "pairs"}[size]
    outputs: dict[str, list[dict[str, Any]]] = {"frozen": [], "adapted": []}
    for model, results in outputs.items():
        for group in ("rendered", "real"):
            chosen = [page for page in pages if page.group == group]
            recorder.begin(f"pages-{kind}-{model}-{group}")
            found = pipe.convert_batch(
                [page.image for page in chosen],
                max_new_tokens=pipeline.PAGE_TOKENS,
                batch_size=size,
                use_adapter=model == "adapted",
            )
            results += found
            for page, result in zip(chosen, found, strict=True):
                entry = recorder.result.setdefault("pages", {}).setdefault(page.id, {"group": group})
                entry.setdefault(kind, {})[model] = brief(result)
    return outputs


def retention(pages: Sequence, outputs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The retention check on the results of `convert_batch`, as plain JSON values."""
    entries = list(zip(pages, outputs["frozen"], outputs["adapted"], strict=True))
    groups = ([entry for entry in entries if entry[0].group == group] for group in ("rendered", "real"))
    return json.loads(json.dumps(retention_report(*groups)))


def check_pages(pipe, recorder: Recorder, pages: Sequence) -> None:
    """Does `convert_batch` with pairs give the retention result of `adapt`, and do single pages differ?"""
    pairs = convert_pages(pipe, recorder, pages, adaptation.SCORED_PAGES)
    recorder.begin("retention-pairs")
    record, report = recorder.result["adapt"], retention(pages, pairs)
    own = next(c for c in record["retention"]["checked"] if c["epoch"] == record["selected_epoch"])
    same = {"epoch": record["selected_epoch"], **report} == json.loads(json.dumps(own))
    recorder.result["pairs"] = {"same_as_adapt": same, "passed": report["passed"]}
    if not same:
        recorder.result["pairs"]["report"] = report
    recorder.say(f"retention with convert_batch: passed {report['passed']}, the same report as adapt: {same}")

    singles = convert_pages(pipe, recorder, pages, 1)
    recorder.begin("retention-single")
    result: dict[str, Any] = {"pages": len(pages), "passed": retention(pages, singles)["passed"]}
    for model in pairs:
        compared = zip(pages, pairs[model], singles[model], strict=True)
        result[f"different_{model}"] = [p.id for p, one, two in compared if one["doclang"] != two["doclang"]]
        recorder.say(f"{model}: {len(result[f'different_{model}'])} of {len(pages)} pages differ when single")
    recorder.result["pairs_against_single"] = result


# --- against the plan -----------------------------------------------------------------------------


def estimate(result: dict[str, Any]) -> dict[str, Any]:
    """Minutes of this run, and those of the tutorial.

    The tutorial does what this run does up to the reload, but not the checks after it. It also scores the
    test data with both models and converts one page for show. Those minutes are calculated from this run's
    times per line and per page. One page alone is taken to cost as much as two together. The two retention
    calculations repeat one of `adapt`, so they count as checks; the same calculation on the test pages,
    seconds on the CPU, is not in the calculated time.

    Nothing is calculated when a stage that it needs has failed, or when a line or a page lacks a model.
    """
    seconds = {name: stage["seconds"] for name, stage in result["stages"].items()}
    total = result["before_phase3_seconds"] + sum(seconds.values())
    setup = result["before_phase3_seconds"] + sum(seconds.get(n, 0.0) for n in ("download", "data", "load"))
    extra = sum(
        value
        for name, value in seconds.items()
        if name.startswith(("evaluate-", *CHECKS_ONLY, "pages-pairs-"))
    )
    found = {
        "measured_run": total,
        "measured_run_without_setup": total - setup,
        "measured_tutorial_part": total - extra,
        "measured_tutorial_part_without_setup": total - extra - setup,
    }
    lines, pages = result.get("lines", {}), result.get("pages", {})
    groups = Counter(page["group"] for page in pages.values())
    outputs = [*lines.values(), *(page.get("pairs", {}) for page in pages.values())]
    complete = all(model in output for output in outputs for model in MODELS)
    try:
        if not complete or any(not name.startswith(CHECKS_ONLY) for name in result["errors"]):
            raise KeyError("a stage that failed, or a model")
        each = {"line": sum(seconds[f"evaluate-{model}"] for model in MODELS) / len(lines)}
        for group in ("rendered", "real"):
            each[group] = sum(seconds[f"pages-pairs-{model}-{group}"] for model in MODELS) / groups[group]
        demo = 2 * seconds["pages-pairs-frozen-rendered"] / groups["rendered"]
    except (KeyError, ZeroDivisionError):  # something is missing
        return {"minutes": {key: round(value / 60, 2) for key, value in found.items()}}
    test = sum(TEST_SCORING[kind] * each[kind] for kind in each) + demo
    found |= {"calculated_test_scoring": test, "calculated_tutorial": total - extra + test}
    return {
        "minutes": {key: round(value / 60, 2) for key, value in found.items()},
        "seconds_for_both_models": {key: round(value, 2) for key, value in each.items()},
    }


def agreement(result: dict[str, Any]) -> list[tuple[str, bool | None, str]]:
    """What should be the same when it is done twice: the check, whether it agrees, and the numbers."""
    digest, pairs = result.get("pages_digest", {}), result.get("pairs", {})
    found = [("digest of the drawn pages", digest.get("same"), f"found {digest.get('found')}")]
    for model in MODELS:
        scored = result.get("evaluate", {}).get(model, {})
        numbers = f"{scored.get('cer')}, in adapt {scored.get('cer_in_adapt')}"
        found.append((f"CER of the {model} model", scored.get("same_cer_in_adapt"), numbers))
    found.append(("retention report", pairs.get("same_as_adapt"), f"passed {pairs.get('passed')}"))
    single = result.get("pairs_against_single")
    counts = {model: len(single[f"different_{model}"]) for model in MODELS} if single else {}
    text = ", ".join(f"{model} {count} of {single['pages']} pages differ" for model, count in counts.items())
    found.append(("single pages against pairs", not any(counts.values()) if single else None, text))
    return found


def summary(result: dict[str, Any]) -> str:
    """The run against the plan, for the end of the log."""

    def verdict(value: float, limit: float) -> str:
        return f"{'within' if value <= limit else 'ABOVE'} the limit of {limit:g}"

    minutes, record = result["estimate"]["minutes"], result.get("adapt")
    part, setup_free = (minutes[f"measured_tutorial_part{end}"] for end in ("", "_without_setup"))
    lines = ["", "=== Against the plan ==="]

    def add(kind: str, text: str) -> None:
        lines.append(f"{kind:<12}{text}")

    add("MEASURED", f"whole run: {minutes['measured_run']:.1f} min, with checks the tutorial has not")
    add("MEASURED", f"the part the tutorial also does: {part:.1f} min ({setup_free:.1f} without setup)")
    if "calculated_tutorial" in minutes:
        full = minutes["calculated_tutorial"]
        add("CALCULATED", f"test scoring and demo page: {minutes['calculated_test_scoring']:.1f} min")
        add("CALCULATED", f"the tutorial: {full:.1f} min, {verdict(full, LIMIT_MINUTES)} min")
    else:
        add("CALCULATED", "the tutorial: not possible, a stage that it needs failed or is missing")
    key = "gpu_allocated_gb"
    peaks = {name: stage[key] for name, stage in result["stages"].items() if key in stage}
    if peaks:
        top = max(peaks, key=peaks.get)
        add("MEASURED", f"peak allocated: {peaks[top]:.2f} GB in {top}, {verdict(peaks[top], LIMIT_GB)} GB")
    if record:
        kept = record["retention"]
        checked = ", ".join(str(check["epoch"]) for check in kept["checked"])
        state = "PASSED" if kept["passed"] else "FAILED"
        add("MEASURED", f"retention: {state}; epochs checked: {checked}; kept: {record['selected_epoch']}")
    for event in result["progress"]:
        if event["stage"] == "epoch":
            add("MEASURED", f"epoch {event['epoch']}: validation CER {event['val_cer']:.4f}")
    checks = agreement(result)
    for name, same, numbers in checks:
        kind = {None: "NOT CHECKED", True: "AGREES", False: "DIFFERS"}[same]
        add(kind, name if same is None else f"{name}: {numbers}")
    differ = ", ".join(name for name, same, _ in checks if same is False) or "none"
    failed = ", ".join(result["errors"]) or "none"
    return "\n".join([*lines, f"differences: {differ}", f"errors: {failed}"])


# --- the run --------------------------------------------------------------------------------------


def work(recorder: Recorder, args: argparse.Namespace) -> None:
    recorder.begin("download")
    stage_missing_files(args.weights, allow_download=True)
    recorder.begin("data")
    data = load_data(recorder, args.cache)
    recorder.begin("load")
    pipe = GraniteDoclingV2Pipeline.from_pretrained(device=args.device, weights_dir=args.weights)
    recorder.begin("check-data")
    with counted_images(recorder):
        record = pipe.adapt(
            data.train, data.val, pages=data.pages, real_pages=data.real, progress=follow(recorder)
        )
    recorder.result["adapt"] = record
    data.train = data.pages["train"] = None  # a second process needs RAM soon
    recorder.begin("save")
    adapter = None
    with recorder.guarded():
        adapter = save_adapter(pipe, recorder)
    if adapter:
        with recorder.guarded():
            check_reload(pipe, recorder, data, adapter, args)
    for adapted in (False, True):
        with recorder.guarded():
            score_lines(pipe, recorder, data, adapted)
    with recorder.guarded():
        check_pages(pipe, recorder, data.pages["validation"] + data.real["validation"])


def interrupt() -> None:
    """Raise `KeyboardInterrupt` in the main thread, also while it waits for another process."""
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        signal.raise_signal(signal.SIGINT)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--out", "--cache", "--weights", "--reload-check"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="the CPU is for a smoke test only")
    parser.add_argument("--started", type=float, default=time.time(), help="when the setup began, Unix time")
    parser.add_argument("--max-minutes", type=float, default=145.0, help="counted from --started")
    args = parser.parse_args(arguments)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("torch sees no GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(args.out, args.started)
    recorder.result["versions"] = versions()
    recorder.say(json.dumps(recorder.result["versions"]))
    signal.signal(signal.SIGINT, recorder.on_interrupt)
    timer = threading.Timer(max(0.0, (args.max_minutes - recorder.minutes()) * 60), interrupt)
    timer.daemon = True
    try:
        try:
            timer.start()
            work(recorder, args)
        finally:  # from here on nothing can interrupt, not even before an error is written
            timer.cancel()
            recorder.stop_interrupts()
    except KeyboardInterrupt as error:
        recorder.fail(error, f"stopped from outside or by the limit of {args.max_minutes:g} minutes")
    except Exception as error:
        recorder.fail(error)
    recorder.close()
    recorder.result |= {"finished": True, "estimate": estimate(recorder.result)}
    recorder.save()
    print(summary(recorder.result), flush=True)
    return 1 if recorder.result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
