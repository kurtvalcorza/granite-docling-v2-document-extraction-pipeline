import subprocess
import sys
import tomllib
from pathlib import Path

BLOCKED = ["torch", "transformers", "peft", "docling_core", "huggingface_hub", "pyarrow"]
CHECK = f"""
import sys
import granite_docling_v2_document_extraction_pipeline as pkg
import granite_docling_v2_document_extraction_pipeline.doclang
import granite_docling_v2_document_extraction_pipeline.pipeline
import granite_docling_v2_document_extraction_pipeline.samples
import granite_docling_v2_document_extraction_pipeline.metrics
import granite_docling_v2_document_extraction_pipeline.pages
import granite_docling_v2_document_extraction_pipeline.adaptation
import granite_docling_v2_document_extraction_pipeline.artifact

assert pkg.__version__ == "0.1.0", pkg.__version__
loaded = [name for name in {BLOCKED!r} if name in sys.modules]
assert not loaded, loaded
"""


def test_import_is_light():
    """A fresh process, so an earlier import of the package cannot hide a heavy import."""
    result = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_declared_pins():
    deps = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]["dependencies"]
    assert {"transformers==5.27.0", "peft==0.22.0", "docling-core==2.110.0", "doclang==0.11.0"} <= set(deps)
    assert all("==" in d for d in deps)
