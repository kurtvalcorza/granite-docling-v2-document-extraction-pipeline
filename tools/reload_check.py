"""Load a saved adapter in this new process and compare its output with recorded output.

    python tools/reload_check.py ARTIFACT EXPECTED_JSON [--weights-dir FOLDER] [--device cpu|cuda]

The exit code is 0 only when every result is identical and at least one of them differs from the frozen
model's output for the same input, which shows that the adapter was applied; the count is printed ("k of n
differ from the frozen model"). Otherwise the first difference, or the reason why the comparison could not
be made, is printed and the exit code is 1 (2 for wrong arguments). The base model must be on the disk:
nothing is downloaded. `--weights-dir` names a base snapshot in another folder; it is verified in the same
way.

EXPECTED_JSON holds what the pipeline returned before the adapter was saved, with and without the adapter,
and the names of the image files, relative to the folder of the JSON file:

    {
      "transcribe": {
        "images": ["line-0.png", ...], "options": {"batch_size": 8}, "results": [...], "frozen": [...]
      },
      "convert": {"images": ["page-0.png", ...], "options": {}, "results": [...], "frozen": [...]}
    }

Either part can be left out. `results` is the list that `transcribe` returned, or one `convert` result per
image. `frozen` holds the same calls with `use_adapter=False`; a file without it is refused. `options` are
the arguments of those calls, and must be the same ones: `batch_size` and `max_new_tokens` for
`transcribe`; `tasks`, `route` and `max_new_tokens` for `convert`. A notebook writes it so:

    for name, image in zip(names, images):
        image.save(folder / name)  # as PNG: JPEG changes the pixels
    part = {
        "images": names,
        "options": {},
        "results": pipe.transcribe(images),
        "frozen": pipe.transcribe(images, use_adapter=False),
    }
    (folder / "expected.json").write_text(json.dumps({"transcribe": part}), encoding="utf-8")

Use the same kind of device as for the recorded output: other hardware can round differently.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from granite_docling_v2_document_extraction_pipeline import GraniteDoclingV2Pipeline

OPTIONS = {
    "transcribe": {"batch_size", "max_new_tokens"},
    "convert": {"tasks", "route", "max_new_tokens"},
}


def read_expected(path: Path) -> dict[str, dict[str, Any]]:
    """The parts of the file. Raises `ValueError` when it would compare nothing, or something else than the
    output of the adapter."""
    expected = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or not expected or expected.keys() - OPTIONS.keys():
        raise ValueError(f"{path.name} must be an object with the parts {sorted(OPTIONS)}, or one of them")
    for name, part in expected.items():
        if isinstance(part, dict) and "frozen" not in part:
            raise ValueError(
                f"{name} has no 'frozen' outputs, so the check could not tell an applied adapter from none"
            )
        if not isinstance(part, dict) or part.keys() != {"images", "options", "results", "frozen"}:
            raise ValueError(f"{name} must have 'images', 'options', 'results' and 'frozen'")
        images, options, results = part["images"], part["options"], part["results"]
        if not isinstance(images, list) or not images or not all(isinstance(i, str) for i in images):
            raise ValueError(f"{name}: 'images' must be a list of file names")
        if not isinstance(options, dict) or options.keys() - OPTIONS[name]:
            raise ValueError(f"{name}: 'options' can only have {sorted(OPTIONS[name])}")
        if not isinstance(results, list) or len(results) != len(images):
            raise ValueError(f"{name}: there must be one result per image")
        for image, result in zip(images, results, strict=True):
            if not isinstance(result, dict) or not isinstance(result.get("doclang"), str):
                raise ValueError(f"{name}: the result of {image} has no 'doclang'")
            if result.get("adapted") is not True:
                raise ValueError(f"{name}: the result of {image} was made without the adapter")
        frozen = part["frozen"]
        if not isinstance(frozen, list) or len(frozen) != len(images):
            raise ValueError(f"{name}: there must be one frozen result per image")
        for image, result in zip(images, frozen, strict=True):
            if not isinstance(result, dict) or not isinstance(result.get("doclang"), str):
                raise ValueError(f"{name}: the frozen result of {image} has no 'doclang'")
            if result.get("adapted") is not False:
                raise ValueError(f"{name}: the frozen result of {image} was made with the adapter")
    return expected


def differs_from_frozen(expected: Mapping[str, Any]) -> tuple[int, int]:
    """How many recorded adapted results differ from the frozen result for the same input (every field but
    `adapted`), and how many there are."""
    pairs = [
        (one, two)
        for part in expected.values()
        for one, two in zip(part["results"], part["frozen"], strict=True)
    ]
    strip = lambda result: {key: value for key, value in result.items() if key != "adapted"}  # noqa: E731
    return sum(difference(strip(one), strip(two)) is not None for one, two in pairs), len(pairs)


def difference(expected: Mapping[str, Any], found: Mapping[str, Any]) -> str | None:
    """The first field that is not the same, or None. Everything is compared as JSON, so a tuple equals a list
    and nothing else is converted."""
    for key in [*expected, *(key for key in found if key not in expected)]:
        if key not in expected or key not in found:
            return f"{key!r} is only in the {'expected' if key in expected else 'new'} result"
        one, two = json.dumps(expected[key]), json.dumps(found[key])
        if one == two:
            continue
        if isinstance(expected[key], str) and isinstance(found[key], str):
            one, two = expected[key], found[key]
            pairs = enumerate(zip(one, two, strict=False))
            at = next((i for i, (a, b) in pairs if a != b), min(len(one), len(two)))
            return (
                f"{key!r} differs from character {at} on: "
                f"expected {one[at : at + 60]!r}, got {two[at : at + 60]!r}"
            )
        return f"{key!r} differs: expected {one}, got {two}"
    return None


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return image


def check(args: argparse.Namespace) -> str | None:
    """The first difference, or None."""
    expected = read_expected(args.expected)
    images = {
        name: [open_image(args.expected.parent / image) for image in part["images"]]
        for name, part in expected.items()
    }
    pipe = GraniteDoclingV2Pipeline.from_artifact(
        args.artifact, device=args.device, weights_dir=args.weights_dir
    )
    for name, part in expected.items():
        if name == "transcribe":
            results = pipe.transcribe(images[name], **part["options"])
        else:
            results = [pipe.convert(image, **part["options"]) for image in images[name]]
        for image, one, two in zip(part["images"], part["results"], results, strict=True):
            found = difference(one, two)
            if found:
                return f"{name} of {image}: {found}"
    count = sum(len(part["images"]) for part in expected.values())
    print(f"{count} results are identical")
    changed, total = differs_from_frozen(expected)
    print(f"{changed} of {total} differ from the frozen model")
    if changed == 0:
        return (
            f"none of the {total} adapted results differs from the frozen model's, so this check cannot show "
            "that the adapter was applied"
        )
    return None


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("artifact", type=Path, help="the folder that save_artifact wrote")
    parser.add_argument("expected", type=Path, metavar="EXPECTED_JSON")
    parser.add_argument("--weights-dir", type=Path, help="folder of the base snapshot")
    parser.add_argument("--device", help="default: CUDA when available, otherwise the CPU")
    args = parser.parse_args(arguments)
    try:
        problem = check(args)
    except (OSError, ValueError) as error:
        problem = f"the comparison could not be made: {error}"
    if problem:
        print(problem.encode("ascii", "backslashreplace").decode())  # not every console can print the rest
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
