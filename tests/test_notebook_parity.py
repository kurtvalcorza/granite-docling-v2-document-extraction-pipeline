"""Parity of the generated tutorial notebook with the repository.

NOTEBOOK_SPEC PAR1-PAR3, generator /2.4-gdv2.

The notebook carries every file of the package and `tools/reload_check.py` verbatim; these tests fail when a
carried cell, the inline manifest, the pins or the lock diverge from the repository.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("build_notebook")
TEMPLATE = _load("notebook_template").TEMPLATE
NOTEBOOK = ROOT / "tutorials" / TEMPLATE["notebook_name"]
MANIFEST = ROOT / "weights" / TEMPLATE["weights_key"] / "dimer-base-manifest.json"
CARRY = re.compile(r"^print\(carry\('([^']+)', r'''(.*)''', '([0-9a-f]{64})'\)\)$", re.S)


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code(notebook: dict) -> list[dict]:
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def _source(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def test_par1_every_package_file_is_carried_byte_for_byte(notebook: dict) -> None:
    package = ROOT / "src" / TEMPLATE["package"]
    wanted = {
        f"src/{TEMPLATE['package']}/{path.relative_to(package).as_posix()}": path.read_bytes()
        for path in package.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    wanted |= {name: (ROOT / rel).read_bytes() for name, rel in TEMPLATE["carried_files"].items()}
    found = {}
    for cell in _code(notebook):
        match = CARRY.match(_source(cell))
        if match:
            name, text, digest = match.groups()
            assert hashlib.sha256(text.encode("utf-8")).hexdigest() == digest, name
            found[name] = text.encode("utf-8")
    assert found.keys() == wanted.keys()
    for name, data in wanted.items():
        assert found[name] == data, f"{name} drifted from the repository; run python tools/build_notebook.py"


def test_par1_carried_cells_are_tagged(notebook: dict) -> None:
    tagged = [c["metadata"]["dimer"] for c in _code(notebook) if "dimer" in c["metadata"]]
    ctx = build.load_context(ROOT, TEMPLATE, notebook["metadata"]["dimer"]["generated_from"]["revision"])
    modules = [entry["embedded_module"] for entry in tagged if "embedded_module" in entry]
    assert modules == ctx["module_rels"]
    for entry in tagged:
        if "embedded_module" in entry:
            assert entry["module_sha256"] == ctx["per_module_sha256"][entry["embedded_module"]]


def test_par2_inline_manifest_pins_and_lock_match_repository(notebook: dict) -> None:
    code = "\n".join(_source(c) for c in _code(notebook))
    inline = re.search(r"^MANIFEST = json\.loads\(r'''\n(\{.*?^\})\n'''\)$", code, re.M | re.S)
    assert inline and json.loads(inline.group(1)) == json.loads(MANIFEST.read_text(encoding="utf-8"))
    pins = re.search(r"^PINS = \[(.*?)^\]", code, re.M | re.S)
    assert pins and re.findall(r"'([^']+)'", pins.group(1)) == build._pins(ROOT, TEMPLATE)
    lock = (ROOT / TEMPLATE["lock"]).read_text(encoding="utf-8")
    assert f"LOCK_TEXT = r'''{lock}'''" in code
    meta = notebook["metadata"]["dimer"]
    assert meta["standalone"] is True and meta["notebook_spec"] == build.NOTEBOOK_SPEC == "3.1"
    assert meta["generated_from"]["module_sha256"] == build.load_context(ROOT, TEMPLATE)["module_sha256"]


def test_par3_generator_check_is_clean(notebook: dict) -> None:
    recorded = notebook["metadata"]["dimer"]["generated_from"]["revision"]
    rendered = build.to_bytes(build.render(ROOT, TEMPLATE, recorded))
    assert NOTEBOOK.read_bytes().replace(b"\r\n", b"\n") == rendered, (
        "stale notebook; run tools/build_notebook.py"
    )


def test_lock_covers_every_pin_with_hashes() -> None:
    lock = (ROOT / TEMPLATE["lock"]).read_text(encoding="utf-8")
    build.check_lock(build._pins(ROOT, TEMPLATE), lock)
    locked = build.lock_packages(lock)
    # Imported at run time, some only on first use: docling_core and peft inside the package, matplotlib
    # in a cell.
    for name in (
        "docling-core",
        "doclang",
        "peft",
        "matplotlib",
        "pyarrow",
        "torch",
        "transformers",
        "safetensors",
    ):
        assert name in locked, name


def test_carried_text_is_refused_when_it_cannot_be_carried(tmp_path: Path) -> None:
    for text in ("a = '''x'''\n", "a = 1\r\n", "a = 1\\"):
        path = tmp_path / "m.py"
        path.write_bytes(text.encode("utf-8"))
        with pytest.raises(SystemExit):
            build._carried_text(path)
