"""Choose the real pages for the retention check and print their pins.

    python tools/pick_real_pages.py --out <folder>                      # print the pins, save the images
    python tools/pick_real_pages.py --out <folder> --skip 3:17 --skip 4:2

From the first row group of three DocLayNet v1.2 test shards it takes, in row order, the first 4 pages per
shard that have both a table and a section header, each from a different document. Shard 0 gives the
validation pages; shards 3 and 4 give the test pages. The images must then be looked at: a page that is not
readable text, that has no visible table, or whose document is already there under another name, is left out
with `--skip <shard>:<row>`, and the next one takes its place. The printed pins
go into `REAL_PAGE_PINS` in `pages.py`. Each pin also carries the SHA-256 of the page's PDF text
(`pages.pdf_text`), which the retention check scores real pages against.

It reads about 117 MB, sends no token and is run by hand. It is not part of the package.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from granite_docling_v2_document_extraction_pipeline.pages import REAL_PAGE_SHARDS, _open_shard, pdf_text

SECTION_HEADER, TABLE = 8, 9  # DocLayNet category ids
PAGES_PER_SHARD = 4
SPLIT_OF_SHARD = {0: "validation", 3: "test", 4: "test"}


def choose(rows: Sequence[Mapping[str, Any]], skip: Collection[int], seen: set[str]) -> list[int]:
    """The rows to take from one shard. `seen` holds the documents already used, and is added to."""
    chosen = []
    for index, row in enumerate(rows):
        document = row["metadata"]["original_filename"]
        wanted = {SECTION_HEADER, TABLE} <= set(row["category_id"])
        if len(chosen) < PAGES_PER_SHARD and wanted and index not in skip and document not in seen:
            seen.add(document)
            chosen.append(index)
    if len(chosen) < PAGES_PER_SHARD:
        raise ValueError(f"only {len(chosen)} pages qualify, {PAGES_PER_SHARD} are needed")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="folder for the images to look at")
    parser.add_argument(
        "--skip", action="append", default=[], metavar="SHARD:ROW", help="a page to leave out"
    )
    args = parser.parse_args()
    skipped = [tuple(int(part) for part in text.split(":")) for text in args.skip]
    args.out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for shard in REAL_PAGE_SHARDS:
        reader = _open_shard(shard)
        rows = reader.read_row_group(0, columns=["category_id", "metadata"]).to_pylist()
        chosen = choose(rows, {row for number, row in skipped if number == shard}, seen)
        found = reader.read_row_group(0, columns=["image", "pdf_cells"])
        images, cells = found.column("image"), found.column("pdf_cells")
        for index in chosen:
            data, about = images[index].as_py()["bytes"], rows[index]["metadata"]
            text = pdf_text(cells[index].as_py()).encode("utf-8")
            (args.out / f"doclaynet-test{shard}-row{index}.png").write_bytes(data)
            pin = {
                "split": SPLIT_OF_SHARD[shard],
                "shard": shard,
                "row": index,
                "document": about["original_filename"],
                "page": about["page_no"],
                "category": about["doc_category"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "text_sha256": hashlib.sha256(text).hexdigest(),
            }
            print(f"    {pin!r},")


if __name__ == "__main__":
    main()
