"""Longer tuning on a T4: `adapt` with the replay pages, as in the tutorial, for more epochs. Validation only.

    python longer.py --out FOLDER --cache FOLDER --weights FOLDER [--epochs 8] [--lr 1e-4]

It trains on all 600 lines, the 48 drawn pages and the 24 replay pages, and scores **validation data only**:
the validation CER after every epoch and the retention check on the validation pages, both inside `adapt`.
The test part of the data never reaches the model, an output file or the log; the one thing made from it is
the digest over all drawn pages. The adapter is not saved, zipped or uploaded, and no reload check is run.

`longer.json` is rewritten after every stage and every progress event of `adapt`, so a late crash keeps the
evidence. Every finished epoch is also printed as one JSON line that begins with `{"longer_epoch":`, so the
log of an executed notebook keeps the curve even when the file is lost. The exit code is 0 only when there is
no error.

It reuses `phase3.py` for the recorder of times and memory peaks, the progress callback of `adapt`, the
image counts and the handling of the time limit and of interrupts. Everything in `longer.json` is measured;
it makes no calculated claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

import granite_docling_v2_document_extraction_pipeline as package
import phase3
from granite_docling_v2_document_extraction_pipeline import GraniteDoclingV2Pipeline, stage_missing_files
from granite_docling_v2_document_extraction_pipeline.pages import (
    PAGES_DIGEST,
    build_rendered_pages,
    fetch_real_pages,
    pages_digest,
)
from granite_docling_v2_document_extraction_pipeline.samples import fetch_sample_dataset

RECORD = "longer.json"
EPOCH_LINE = "longer_epoch"  # the key of the JSON line printed for every finished epoch


class Recorder(phase3.Recorder):
    """The recorder of `phase3.py`, writing `longer.json` instead."""

    def __init__(self, out: Path, started: float) -> None:
        super().__init__(out, started)
        self.result["before_run_seconds"] = self.result.pop("before_phase3_seconds")

    def save(self) -> None:
        text = json.dumps(self.result, indent=1, ensure_ascii=False) + "\n"
        temporary = self.out / f"{RECORD}.tmp"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, self.out / RECORD)


def package_source() -> dict[str, Any]:
    """The version and the digest of the package that ran, read from its installed files.

    `module_sha256` is the SHA-256 over one line `<path> <sha256 of the file>` per `.py` file of the package,
    sorted by path, the paths relative to the package folder. `files` has the digest of each file, so either
    can be compared with `src/`.
    """
    folder = Path(package.__file__).parent
    files = {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    listing = "".join(f"{name} {digest}\n" for name, digest in sorted(files.items()))
    return {
        "version": package.__version__,
        "module_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "files": files,
    }


def load_data(recorder: Recorder, cache: Path) -> SimpleNamespace:
    """The training, validation and replay data. The test part stays behind in this function."""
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
        real_pages={"validation": real["validation"], "replay": real["replay"]},
    )


def follow(recorder: Recorder):
    """The progress callback of `phase3.py`, which also prints one JSON line for every finished epoch."""
    progress = phase3.follow(recorder)

    def each(event: dict[str, Any]) -> None:
        progress(event)
        if event["stage"] == "epoch":
            line = {key: event.get(key) for key in ("epoch", "epochs", "val_cer", "loss_lines", "loss_pages")}
            line |= {"seconds": round(event["seconds"], 1), "minutes": round(recorder.minutes(), 2)}
            print(json.dumps({EPOCH_LINE: line}), flush=True)

    return each


def work(recorder: Recorder, args: argparse.Namespace) -> None:
    recorder.begin("download")
    stage_missing_files(args.weights, allow_download=True)
    recorder.begin("data")
    data = load_data(recorder, args.cache)
    recorder.begin("load")
    pipe = GraniteDoclingV2Pipeline.from_pretrained(device=args.device, weights_dir=args.weights)
    recorder.begin("check-data")
    with phase3.counted_images(recorder):
        record = pipe.adapt(
            data.train,
            data.val,
            pages=data.pages,
            real_pages=data.real_pages,
            epochs=args.epochs,
            lr=args.lr,
            progress=follow(recorder),
        )
    recorder.result["adapt"] = record


def outcome(result: dict[str, Any]) -> dict[str, Any]:
    """The minutes of every stage and the highest memory peaks, from the measured stages."""
    stages = result["stages"]
    minutes = {name: round(stage["seconds"] / 60, 2) for name, stage in stages.items()}
    total = result["before_run_seconds"] + sum(stage["seconds"] for stage in stages.values())
    found: dict[str, Any] = {
        "minutes": {"before_run": round(result["before_run_seconds"] / 60, 2), **minutes},
        "minutes_total": round(total / 60, 2),
        "peak_gpu": {},
    }
    for key in ("gpu_allocated_gb", "gpu_reserved_gb", "gpu_used_gb"):
        peaks = {name: stage[key] for name, stage in stages.items() if key in stage}
        if peaks:
            top = max(peaks, key=peaks.get)
            found["peak_gpu"][key] = {"value": peaks[top], "stage": top}
    return found


def summary(result: dict[str, Any]) -> str:
    """What was measured, for the end of the log."""
    lines = ["", "=== Longer tuning (validation data only) ==="]
    lines.append(f"settings: {json.dumps(result['settings'])}")
    lines.append(f"whole run: {result['minutes_total']:.1f} min")
    for key, peak in result["peak_gpu"].items():
        lines.append(f"peak {key}: {peak['value']:.2f} in {peak['stage']}")
    epochs = [event for event in result["progress"] if event["stage"] == "epoch"]
    for event in epochs:
        lines.append(f"epoch {event['epoch']}: validation CER {event['val_cer']:.4f}")
    trained = [event for event in epochs if event["epoch"] > 0]
    if trained:
        low = min(trained, key=lambda event: event["val_cer"])
        lines.append(f"lowest validation CER after tuning: {low['val_cer']:.4f} at epoch {low['epoch']}")
    record = result.get("adapt")
    if record:
        for check in record["retention"]["checked"]:
            lines.append(f"retention on validation pages, epoch {check['epoch']}: passed {check['passed']}")
        state = "PASSED" if record["retention"]["passed"] else "FAILED"
        lines.append(f"kept epoch: {record['selected_epoch']}; retention {state}")
    lines.append(f"errors: {', '.join(result['errors']) or 'none'}")
    return "\n".join(lines)


def arguments_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--out", "--cache", "--weights"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8, help="passed to adapt")
    parser.add_argument("--lr", type=float, default=1e-4, help="passed to adapt")
    parser.add_argument("--device", default="cuda", help="the CPU is for a smoke test only")
    parser.add_argument("--started", type=float, default=time.time(), help="when the setup began, Unix time")
    parser.add_argument("--max-minutes", type=float, default=230.0, help="counted from --started")
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    parser = arguments_parser()
    args = parser.parse_args(arguments)
    if args.epochs < 1 or args.lr <= 0:
        parser.error("--epochs must be at least 1 and --lr above 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("torch sees no GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(args.out, args.started)
    recorder.result["settings"] = {
        "epochs": args.epochs,
        "lr": args.lr,
        "max_minutes": args.max_minutes,
        "device": args.device,
        "scored": "validation only",
    }
    recorder.result["package"] = package_source()
    recorder.result["versions"] = phase3.versions()
    recorder.say(json.dumps(recorder.result["versions"]))
    signal.signal(signal.SIGINT, recorder.on_interrupt)
    timer = threading.Timer(max(0.0, (args.max_minutes - recorder.minutes()) * 60), phase3.interrupt)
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
    recorder.result |= {"finished": True, **outcome(recorder.result)}
    recorder.save()
    print(summary(recorder.result), flush=True)
    return 1 if recorder.result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
