"""DIMER pipeline for IBM Granite Docling V2. Importing the package loads no model library.

The names below are what the tutorial notebook imports: the pipeline, the pinned data and the scoring of a
run.
"""

from granite_docling_v2_document_extraction_pipeline.doclang import DocLangParseError
from granite_docling_v2_document_extraction_pipeline.pipeline import (
    VARIANTS,
    GraniteDoclingV2Pipeline,
    Variant,
    default_weights_dir,
    stage_missing_files,
    verify_snapshot,
    weight_digest,
)

# isort: split
# After pipeline.py, which artifact.py and adaptation.py import in a circle.
from granite_docling_v2_document_extraction_pipeline.artifact import verify_artifact
from granite_docling_v2_document_extraction_pipeline.metrics import (
    constant_baseline,
    empty_baseline,
    retention_report,
)
from granite_docling_v2_document_extraction_pipeline.pages import (
    PAGES_DIGEST,
    build_rendered_pages,
    fetch_demo_page,
    fetch_real_pages,
    pages_digest,
)
from granite_docling_v2_document_extraction_pipeline.samples import (
    fetch_sample_dataset,
    load_byod_dataset,
    split_dataset,
)

__version__ = "0.1.0"

__all__ = [
    "PAGES_DIGEST",
    "VARIANTS",
    "DocLangParseError",
    "GraniteDoclingV2Pipeline",
    "Variant",
    "build_rendered_pages",
    "constant_baseline",
    "default_weights_dir",
    "empty_baseline",
    "fetch_demo_page",
    "fetch_real_pages",
    "fetch_sample_dataset",
    "load_byod_dataset",
    "pages_digest",
    "retention_report",
    "split_dataset",
    "stage_missing_files",
    "verify_artifact",
    "verify_snapshot",
    "weight_digest",
]
