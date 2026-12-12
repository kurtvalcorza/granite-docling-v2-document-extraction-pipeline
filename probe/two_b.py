"""One page with the 2B model on a T4, and the answer to the open question about its output head.

    python two_b.py --out FOLDER --cache FOLDER --weights FOLDER

It stages the pinned 2B snapshot (about 5.4 GB) into `--weights`, which must hold its DIMER manifest, checks
every file against that manifest, loads it with the package in float32, converts IBM's sample page (the page
of the tutorial's Section 4) and compares the loaded `lm_head.weight` with the input embeddings and with the
tensor stored in the safetensors files.

The config ties the output head to the embeddings; the model card says it is separate. The line that starts
with `lm_head answer:` says which one the files and the loaded model show.

`two_b.json` is rewritten after every stage: its time, PyTorch's GPU peaks and the peak RAM of this process.
A failure, a digest mismatch included, is written under `error` and printed as one line; the exit code is
then 1.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from granite_docling_v2_document_extraction_pipeline import (
    VARIANTS,
    GraniteDoclingV2Pipeline,
    fetch_demo_page,
    stage_missing_files,
    verify_snapshot,
)

GB = 1e9
VARIANT = "2b"
SHOWN_CHARS = 600
PACKAGES = ("granite-docling-v2-document-extraction-pipeline", "torch", "transformers", "safetensors")


def ram_peak_gb() -> float | None:
    """The highest resident memory of this process so far; None where it cannot be read cheaply."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB  # kilobytes on Linux


class Recorder:
    """`two_b.json`, with the wall time and the memory peaks of every stage."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.result: dict[str, Any] = {"variant": VARIANT, "stage": "start", "finished": False, "stages": {}}
        self.result["revision"] = VARIANTS[VARIANT].revision
        self._name: str | None = None
        self._begun = time.perf_counter()
        self.started = time.perf_counter()

    def save(self) -> None:
        text = json.dumps(self.result, indent=1, ensure_ascii=False) + "\n"
        temporary = self.out / "two_b.json.tmp"
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, self.out / "two_b.json")

    def begin(self, name: str) -> None:
        self.end()
        self._name, self._begun = name, time.perf_counter()
        self.result["stage"] = name
        print(f"[{time.perf_counter() - self.started:7.1f} s] {name}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.save()

    def end(self) -> None:
        if self._name is None:
            return
        entry: dict[str, Any] = {"seconds": round(time.perf_counter() - self._begun, 2)}
        if torch.cuda.is_available():
            entry["gpu_allocated_gb"] = round(torch.cuda.max_memory_allocated() / GB, 3)
            entry["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / GB, 3)
        peak = ram_peak_gb()
        if peak is not None:
            entry["ram_process_peak_gb"] = round(peak, 3)  # since the process began, not only this stage
        self.result["stages"][self._name] = entry
        self._name = None
        self.save()


class Caught(logging.Handler):
    """The warnings transformers writes while it loads, such as weights it did not use."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def versions() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {name: metadata.version(name) for name in PACKAGES} | {
        "python": sys.version.split()[0],
        "cuda": torch.version.cuda if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }


def stored_tensors(weights: Path, ending: str) -> dict[str, tuple[str, torch.Tensor]]:
    """Every tensor whose name ends with `ending`, in every safetensors file: name -> (file, tensor)."""
    from safetensors import safe_open

    found = {}
    for file in sorted(weights.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118 -- a safe_open handle is not iterable
                if name.endswith(ending):
                    found[name] = (file.name, handle.get_tensor(name))
    return found


def max_difference(one: torch.Tensor, two: torch.Tensor) -> float | None:
    if one.shape != two.shape:
        return None
    return (one.float() - two.float()).abs().max().item()


def compare_head(model, weights: Path) -> dict[str, Any]:
    """The loaded head against the loaded embeddings and against what the files store."""
    head = model.get_output_embeddings().weight
    embed = model.get_input_embeddings().weight
    loaded_head, loaded_embed = head.detach().cpu(), embed.detach().cpu()
    report: dict[str, Any] = {
        "config_tie_word_embeddings": getattr(model.config, "tie_word_embeddings", None),
        "text_config_tie_word_embeddings": getattr(
            getattr(model.config, "text_config", None), "tie_word_embeddings", None
        ),
        "loaded": {
            "head_shape": list(head.shape),
            "embed_shape": list(embed.shape),
            "same_parameter": head is embed,
            "same_storage": head.untyped_storage().data_ptr() == embed.untyped_storage().data_ptr(),
            "equal": torch.equal(loaded_head, loaded_embed),
            "max_abs_difference": max_difference(loaded_head, loaded_embed),
        },
    }
    heads = stored_tensors(weights, "lm_head.weight")
    embeds = {
        name: found
        for name, found in stored_tensors(weights, "embed_tokens.weight").items()
        if list(found[1].shape) == list(embed.shape)
    }
    report["stored_heads"] = {
        name: {"file": file, "dtype": str(t.dtype)} for name, (file, t) in heads.items()
    }
    report["stored_embeddings"] = {name: file for name, (file, _) in embeds.items()}
    stored_embed = next(iter(embeds.values()))[1] if len(embeds) == 1 else None
    for name, (_, tensor) in heads.items():
        entry = report["stored_heads"][name]
        entry["shape"] = list(tensor.shape)
        entry["equal_to_loaded_head"] = torch.equal(tensor.float(), loaded_head)
        entry["max_abs_difference_to_loaded_head"] = max_difference(tensor, loaded_head)
        if stored_embed is not None:
            entry["equal_to_stored_embeddings"] = torch.equal(tensor, stored_embed)
            entry["max_abs_difference_to_stored_embeddings"] = max_difference(tensor, stored_embed)
    report["answer"] = answer(report)
    return report


def answer(report: dict[str, Any]) -> str:
    loaded = report["loaded"]
    tied_now = (
        "shares storage with" if loaded["same_storage"] else ("equals" if loaded["equal"] else "differs from")
    )
    use = f"the loaded lm_head {tied_now} the input embeddings"
    heads = report["stored_heads"]
    if not heads:
        return f"TIED: no safetensors file stores an lm_head.weight, and {use}."
    if len(heads) > 1:
        return f"UNCLEAR: {len(heads)} stored tensors end in lm_head.weight ({', '.join(heads)}), and {use}."
    ((name, entry),) = heads.items()
    where = f"{entry['file']} stores {name}"
    if entry.get("equal_to_stored_embeddings"):
        return f"TIED IN EFFECT: {where}, identical to the stored embeddings, and {use}."
    if entry["equal_to_loaded_head"]:
        return f"SEPARATE: {where}, which differs from the embeddings; the loaded model uses it, and {use}."
    return (
        f"SEPARATE IN THE FILE, TIED WHEN LOADED: {where}, which differs from the embeddings, but the loaded "
        f"model does not use it: {use}."
    )


def work(recorder: Recorder, args: argparse.Namespace) -> None:
    recorder.begin("stage")
    recorder.result["downloaded"] = stage_missing_files(args.weights, variant=VARIANT, allow_download=True)
    recorder.begin("verify")
    recorder.result["snapshot"] = verify_snapshot(args.weights, variant=VARIANT)
    recorder.begin("load")
    caught = Caught()
    logging.getLogger("transformers").addHandler(caught)
    try:
        pipe = GraniteDoclingV2Pipeline.from_pretrained(
            device=args.device, weights_dir=args.weights, allow_download=True, variant=VARIANT
        )
    finally:
        logging.getLogger("transformers").removeHandler(caught)
    recorder.result["load_warnings"] = caught.lines
    recorder.result["dtype"] = str(next(pipe.model.parameters()).dtype)
    recorder.begin("demo-page")
    demo = fetch_demo_page(args.cache / "demo")
    recorder.result["page_source"] = demo.source
    recorder.begin("convert")
    page = pipe.convert(demo.image)
    recorder.result["page"] = {key: page[key] for key in ("route", "new_tokens", "ended", "truncated")}
    recorder.result["page"] |= {
        "doclang_chars": len(page["doclang"]),
        "doclang_start": page["doclang"][:SHOWN_CHARS],
    }
    print({"variant": VARIANT, "new_tokens": page["new_tokens"], "truncated": page["truncated"]}, flush=True)
    print(page["doclang"][:SHOWN_CHARS], flush=True)
    recorder.begin("lm-head")
    recorder.result["lm_head"] = compare_head(pipe.model, args.weights)
    print(f"lm_head answer: {recorder.result['lm_head']['answer']}", flush=True)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--out", "--cache", "--weights"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="the CPU is for a smoke test only")
    args = parser.parse_args(arguments)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("torch sees no GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(args.out)
    recorder.result["versions"] = versions()
    failed = None
    try:
        work(recorder, args)
    except Exception as error:  # one line in the log, the whole trace in two_b.json
        failed = f"{type(error).__name__}: {' '.join(str(error).split())}"
        recorder.result["error"] = {"stage": recorder.result["stage"], "message": failed}
        recorder.result["error_trace"] = traceback.format_exc()
    recorder.end()
    recorder.result["finished"] = True
    recorder.result["seconds"] = round(time.perf_counter() - recorder.started, 2)
    recorder.save()
    if failed:
        print(f"two_b FAILED in {recorder.result['stage']}: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
