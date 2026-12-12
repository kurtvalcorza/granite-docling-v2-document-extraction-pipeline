"""Score the saved page outputs of a full-size run again with today's retention check. No model, no GPU.

    python probe/rescore_phase3.py PHASE3_JSON [--cache FOLDER]

`phase3.json` keeps, for every validation page, the frozen and the adapted output of the kept epoch
(`pages.<id>.pairs`). This script rebuilds the validation pages (the drawn ones from the generator, the real
ones from their pins and the cache) and runs `retention_report` on those outputs. It was written when the
real-page rule was replaced on 2026-12-12, to see how the run of 2026-12-11 fares under the new rule.

The saved outputs do not carry the `adapted` flag that `retention_report` checks; it is set from the slot the
output was saved under, `frozen` or `adapted`. Nothing else is added. The script refuses drawn pages whose
digest is not the one the run recorded, and a run whose pages are not exactly the validation pages.

It prints the report as JSON, then one line with the verdict and whether the three rules that did not change
give the report that the run itself recorded for the kept epoch.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from granite_docling_v2_document_extraction_pipeline.metrics import retention_report
from granite_docling_v2_document_extraction_pipeline.pages import (
    PAGE_CACHE_DIR,
    Page,
    build_rendered_pages,
    fetch_real_pages,
    pages_digest,
)

UNCHANGED_RULES = ("rendered_wer", "rendered_structure", "readable")


def saved_entries(record: Mapping[str, Any], pages: Sequence[Page]) -> list[tuple[Page, dict, dict]]:
    """Each page with its saved frozen and adapted output, in the order of `pages`."""
    saved = record["pages"]
    if set(saved) != {page.id for page in pages}:
        raise ValueError(f"the run has pages {sorted(saved)}, expected {sorted(page.id for page in pages)}")
    entries = []
    for page in pages:
        pairs = saved[page.id]["pairs"]
        frozen, adapted = (dict(pairs[name], adapted=name == "adapted") for name in ("frozen", "adapted"))
        entries.append((page, frozen, adapted))
    return entries


def rescore(record: Mapping[str, Any], rendered: Sequence[Page], real: Sequence[Page]) -> dict[str, Any]:
    """The retention report of the saved outputs, and how it compares with the run's own report."""
    entries = saved_entries(record, [*rendered, *real])
    report = json.loads(json.dumps(retention_report(entries[: len(rendered)], entries[len(rendered) :])))
    adapt = record["adapt"]
    own = next(c for c in adapt["retention"]["checked"] if c["epoch"] == adapt["selected_epoch"])
    recorded = {rule["name"]: rule for rule in own["rules"]}
    now = {rule["name"]: rule for rule in report["rules"]}
    same = {name: now[name] == recorded.get(name) for name in UNCHANGED_RULES}
    return {"epoch": adapt["selected_epoch"], "report": report, "unchanged_rules_as_recorded": same}


def verdict(found: Mapping[str, Any]) -> str:
    report = found["report"]
    rules = ", ".join(f"{r['name']} {'passed' if r['passed'] else 'FAILED'}" for r in report["rules"])
    same = all(found["unchanged_rules_as_recorded"].values())
    return (
        f"epoch {found['epoch']}: retention {'PASSED' if report['passed'] else 'FAILED'} ({rules}); "
        f"the unchanged rules give the recorded report: {same}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("phase3_json", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=PAGE_CACHE_DIR / "real", help="folder of the real pages"
    )
    args = parser.parse_args(argv)
    record = json.loads(args.phase3_json.read_text(encoding="utf-8"))
    drawn = build_rendered_pages()
    if pages_digest(drawn) != record["pages_digest"]["found"]:
        raise SystemExit("the drawn pages differ from the ones of the run")
    real = fetch_real_pages(args.cache)["validation"]
    found = rescore(record, drawn["validation"], real)
    sys.stdout.write(json.dumps(found, indent=1) + "\n")
    sys.stdout.write(verdict(found) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
