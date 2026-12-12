"""The notebook of the full-size T4 run: up to date, carries intact files, leaves the test split alone."""

import io
import os
import shutil
import sys
import time
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.append(str(ROOT / "probe"))  # the two builders are scripts that import each other

import build_phase3_notebook as builder  # noqa: E402

TEXT = builder.NOTEBOOK.read_text(encoding="utf-8")
CELLS = builder.sources(TEXT)
CARRY = slice(2, 6)  # the wheel, phase3.py, reload_check.py and the manifest
# After the run the notebook is evidence of what was run, and the package may change again.
RECORDED = (ROOT / "docs" / "phase3-result.md").exists()


def carried_to(folder):
    """Run the cells that carry files, as Colab will."""
    names = {"WORK": folder}
    for cell in CELLS[CARRY]:
        exec(compile(cell, "cell", "exec"), names)
    return names


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["notebook", "phase3.py", "wheel"])
def test_the_test_split_is_not_named(name):
    """In the cells as they run: in the file itself a double quote is written as `\\"`."""
    wheel = zipfile.ZipFile(io.BytesIO(builder.carried_wheel(TEXT)))
    source = {
        "notebook": "\n".join(CELLS),
        "phase3.py": (ROOT / "probe" / "phase3.py").read_text(encoding="utf-8"),
        "wheel": "\n".join(wheel.read(n).decode() for n in wheel.namelist() if n.endswith("adaptation.py")),
    }[name]
    assert len(source) > 10_000
    assert '["test"]' not in source and "['test']" not in source


@pytest.mark.skipif(RECORDED, reason="the run is recorded; the notebook stays as it was run")
def test_the_committed_notebook_is_up_to_date():
    assert builder.check() == []


@pytest.mark.skipif(RECORDED, reason="the run is recorded; the notebook stays as it was run")
def test_the_install_cell_has_the_pins_of_the_package():
    pins = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    listed = CELLS[1].partition("PINS = [")[2].partition("]")[0]
    assert [line.strip(' ",') for line in listed.strip().splitlines()] == pins


@pytest.mark.skipif(RECORDED, reason="the run is recorded; the notebook stays as it was run")
def test_a_wheel_that_differs_from_the_sources_is_found():
    with zipfile.ZipFile(io.BytesIO(builder.carried_wheel(TEXT))) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    assert builder.wheel_problems(zipped(files)) == []  # other bytes, the same content
    changed, meta = f"{builder.PACKAGE}/pages.py", next(name for name in files if name.endswith("METADATA"))
    assert builder.wheel_problems(zipped(files | {changed: b"x"})) == [f"{changed} differs from src/"]
    less = {name: data for name, data in files.items() if name != changed}
    assert builder.wheel_problems(zipped(less)) == [f"{changed} differs from src/"]
    old = files[meta].replace(b"peft==0.22.0", b"peft==0.21.0")
    assert builder.wheel_problems(zipped(files | {meta: old})) != []


def test_the_cells_write_the_carried_files(tmp_path):
    carried_to(tmp_path)
    assert (tmp_path / builder.WHEEL).read_bytes() == builder.carried_wheel(TEXT)
    written = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {builder.WHEEL, *builder.TEXTS}
    if not RECORDED:
        for name, source in builder.TEXTS.items():
            assert (tmp_path / name).read_bytes() == source.read_bytes()


def test_a_damaged_file_is_refused(tmp_path):
    names = {"WORK": tmp_path}
    with pytest.raises(ValueError, match="is damaged"):
        exec(CELLS[2].replace('b64decode("""\nUEsD', 'b64decode("""\nUEsE'), names)
    assert list(tmp_path.iterdir()) == []


def test_the_run_script_knows_the_run_cell():
    """`run_phase3_colab.sh` decides by the id of that cell whether a lost run can still be working."""
    cells = builder.json.loads(TEXT)["cells"]
    (run,) = [cell["id"] for cell in cells if "subprocess.Popen(" in "".join(cell["source"])]
    assert f"RUN_CELL={run} " in (ROOT / "probe" / "run_phase3_colab.sh").read_text(encoding="utf-8")


def test_the_run_cell_starts_the_script_and_reports_its_failure(tmp_path, capsys):
    """The command line is accepted; without a GPU the script then stops, and the notebook must fail."""
    names = carried_to(tmp_path) | {"PYTHON": sys.executable, "started": time.time()}
    names |= {"os": os, "shutil": shutil, "time": time, "subprocess": __import__("subprocess")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        exec(CELLS[7], names)
    assert names["EXIT_CODE"] == 2
    assert "torch sees no GPU" in (tmp_path / "phase3.log").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="exit code 2"):
        exec(CELLS[8], names)
    assert "phase3.json: not written" in capsys.readouterr().out
