"""Cut the printed results.json out of an executed notebook, write it, and check its SHA-256.

    python tools/extract_results.py <executed.ipynb> <results.json>

The summary cell of the tutorial (Section 12) prints, after its last write of `outputs/results.json`, a line
`BEGIN`, the file's text exactly as written, a line `END`, and the line `results.json sha256 <digest>`. This
takes the text between the two marker lines from the stdout of the executed notebook, checks it against that
digest and writes it byte for byte. A digest that does not match, markers that are missing, printed twice or
not on a line of their own, or an output path that exists already (a dangling link included), are refused and
nothing is written.

A browser run and a Colab CLI run keep stdout the same way, so both can be recorded like this. Run by hand; it
is not part of the package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

BEGIN = "----- results.json begin -----"
END = "----- results.json end -----"
DIGEST_LINE = re.compile(r"^results\.json sha256 ([0-9a-f]{64})$", re.M)


def _stdout(notebook: dict) -> str:
    """The stdout of every code cell, in order, as one text."""
    parts = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []) if cell.get("cell_type") == "code" else []:
            if output.get("output_type") == "stream" and output.get("name") == "stdout":
                text = output.get("text", "")
                parts.append("".join(text) if isinstance(text, list) else text)
    return "".join(parts)


def cut(notebook: dict) -> tuple[bytes, str]:
    """The printed results.json as UTF-8 bytes, and its SHA-256, after checking it against the printed one."""
    text = _stdout(notebook)
    begin, end = f"{BEGIN}\n", f"{END}\n"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("the markers of results.json must be printed exactly once each")
    for marker in (BEGIN, END):
        if len(re.findall(rf"^{re.escape(marker)}$", text, re.M)) != 1:
            raise ValueError(f"the marker {marker!r} must be printed once on a line of its own")
    start = text.index(begin) + len(begin)
    stop = text.index(end)
    if stop < start or (stop > start and text[stop - 1] != "\n"):
        raise ValueError("the end marker of results.json must follow the text on a line of its own")
    data = text[start:stop].encode("utf-8")
    found = DIGEST_LINE.match(text, stop + len(end))
    if not found:
        raise ValueError("the sha256 line must follow the end marker of results.json")
    digest = hashlib.sha256(data).hexdigest()
    if digest != found.group(1):
        raise ValueError(f"results.json: sha256 {digest} != printed {found.group(1)}")
    return data, digest


def extract(notebook_path: str | Path, out: str | Path) -> str:
    """Write the printed results.json of an executed notebook to `out`. Returns its SHA-256."""
    out = Path(out)
    if os.path.lexists(out):
        raise ValueError(f"{out} exists already; it is not overwritten")
    data, digest = cut(json.loads(Path(notebook_path).read_text(encoding="utf-8")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("notebook", type=Path, help="the executed notebook")
    parser.add_argument("out", type=Path, help="where to write results.json")
    args = parser.parse_args()
    print(f"{args.out}: sha256 {extract(args.notebook, args.out)}")


if __name__ == "__main__":
    main()
