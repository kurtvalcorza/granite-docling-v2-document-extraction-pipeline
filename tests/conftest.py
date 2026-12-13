import builtins
import json
from pathlib import Path

import pytest


@pytest.fixture
def forbid_model_imports(monkeypatch):
    """Rejected requests must stop before importing or initializing model libraries."""
    original_import = builtins.__import__
    guarded = {"torch", "transformers", "peft", "docling_core", "huggingface_hub", "timm", "gliner"}

    def guarded_import(name, *args, **kwargs):
        if name.partition(".")[0] in guarded:
            raise AssertionError(f"model dependency imported before rejection: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


@pytest.fixture(scope="session")
def frozen_outputs():
    """What the untuned model wrote in the Phase 0 probe: DocLang by name, under "pages" and "lines"."""
    path = Path(__file__).parent / "fixtures" / "frozen_outputs.json"
    return json.loads(path.read_text(encoding="utf-8"))
