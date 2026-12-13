"""Choose the real pages for the retention check, or the replay pages for training, and print their pins.

    python tools/pick_real_pages.py --out <folder>                      # print the pins, save the images
    python tools/pick_real_pages.py --out <folder> --skip 3:17 --skip 4:2
    python tools/pick_real_pages.py --out <folder> --replay             # the replay pages instead

From the first row group of three DocLayNet v1.2 test shards it takes, in row order, the first 4 pages per
shard that have both a table and a section header, each from a different document. Shard 0 gives the
validation pages; shards 3 and 4 give the test pages. The images must then be looked at: a page that is not
readable text, that has no visible table, or whose document is already there under another name, is left out
with `--skip <shard>:<row>`, and the next one takes its place. The printed pins
go into `REAL_PAGE_PINS` in `pages.py`. Each pin also carries the SHA-256 of the page's PDF text
(`pages.pdf_text`), which the retention check scores real pages against.

With `--replay` it takes, from the same row groups and in row order, the first 8 pages per shard that have at
least 100 words of PDF text and at most 1,000 tokens of it (the 500M's tokenizer), each from a different
document and none from a document of a validation or test pin. Their split is `replay`: tuning trains on them,
with the frozen model's own output as the target. They are looked at and skipped in the same way.

It reads about 117 MB, sends no token and is run by hand. It is not part of the package.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from granite_docling_v2_document_extraction_pipeline.pages import (
    REAL_PAGE_PINS,
    REAL_PAGE_SHARDS,
    _open_shard,
    pdf_text,
)

SECTION_HEADER, TABLE = 8, 9  # DocLayNet category ids
PAGES_PER_SHARD = 4
SPLIT_OF_SHARD = {0: "validation", 3: "test", 4: "test"}
REPLAY_PER_SHARD = 8
REPLAY_WORDS = 100  # at least: fewer is a near-empty page
REPLAY_TOKENS = 1_000  # at most: with its markup the frozen output must fit `adaptation.MAX_PAGE_TARGET`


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


def choose_replay(
    rows: Sequence[Mapping[str, Any]],
    sizes: Sequence[tuple[int, int]],
    skip: Collection[int],
    seen: set[str],
) -> list[int]:
    """The replay rows to take from one shard. `sizes` holds the words and tokens of each row's PDF text.
    `seen` holds the documents already used, those of the validation and test pins too, and is added to."""
    chosen = []
    for index, (row, (words, tokens)) in enumerate(zip(rows, sizes, strict=True)):
        document = row["metadata"]["original_filename"]
        wanted = words >= REPLAY_WORDS and tokens <= REPLAY_TOKENS
        if len(chosen) < REPLAY_PER_SHARD and wanted and index not in skip and document not in seen:
            seen.add(document)
            chosen.append(index)
    if len(chosen) < REPLAY_PER_SHARD:
        raise ValueError(f"only {len(chosen)} pages qualify, {REPLAY_PER_SHARD} are needed")
    return chosen


def _token_counter() -> Any:
    from tokenizers import Tokenizer

    from granite_docling_v2_document_extraction_pipeline.pipeline import default_weights_dir

    tokenizer = Tokenizer.from_file(str(default_weights_dir("500m") / "tokenizer.json"))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="folder for the images to look at")
    parser.add_argument(
        "--skip", action="append", default=[], metavar="SHARD:ROW", help="a page to leave out"
    )
    parser.add_argument("--replay", action="store_true", help="choose the replay pages")
    args = parser.parse_args()
    skipped = [tuple(int(part) for part in text.split(":")) for text in args.skip]
    args.out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if args.replay:
        seen = {pin["document"] for pin in REAL_PAGE_PINS if pin["split"] != "replay"}
        count = _token_counter()
    for shard in REAL_PAGE_SHARDS:
        reader = _open_shard(shard)
        rows = reader.read_row_group(0, columns=["category_id", "metadata"]).to_pylist()
        found = reader.read_row_group(0, columns=["image", "pdf_cells"])
        images, cells = found.column("image"), found.column("pdf_cells")
        texts = [pdf_text(cells[index].as_py()) for index in range(len(rows))]
        skip = {row for number, row in skipped if number == shard}
        if args.replay:
            sizes = [(len(text.split()), count(text)) for text in texts]
            chosen = choose_replay(rows, sizes, skip, seen)
        else:
            chosen = choose(rows, skip, seen)
        for index in chosen:
            data, about = images[index].as_py()["bytes"], rows[index]["metadata"]
            text = texts[index].encode("utf-8")
            (args.out / f"doclaynet-test{shard}-row{index}.png").write_bytes(data)
            pin = {
                "split": "replay" if args.replay else SPLIT_OF_SHARD[shard],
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
