"""The notebook of the 2B page run: up to date, carries intact files, fails with one line without a GPU."""

import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.append(str(ROOT / "probe"))  # the builders are scripts that import each other

import build_two_b_notebook as builder  # noqa: E402

TEXT = builder.NOTEBOOK.read_text(encoding="utf-8")
SOURCES = ["".join(cell["source"]) for cell in json.loads(TEXT)["cells"]]
CARRY = slice(2, 5)  # the wheel, two_b.py and the manifest


def carried_to(folder):
    names = {"WORK": folder}
    for cell in SOURCES[CARRY]:
        exec(compile(cell, "cell", "exec"), names)
    return names


def test_the_committed_notebook_is_up_to_date():
    assert builder.check() == []


def test_the_install_cell_has_the_pins_of_the_package():
    pins = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    listed = SOURCES[1].partition("PINS = [")[2].partition("]")[0]
    assert [line.strip(' ",') for line in listed.strip().splitlines()] == pins
    assert '"--python", "3.12"' in SOURCES[1]


def test_it_has_no_colab_only_calls():
    """It runs under `colab exec`: no download dialog, no Drive, no forms."""
    for word in ("google.colab", "files.download", "drive.mount", "@param"):
        assert word not in "\n".join(SOURCES)


def test_the_cells_write_the_carried_files(tmp_path):
    carried_to(tmp_path)
    assert (tmp_path / builder.WHEEL).read_bytes() == builder.carried_wheel(TEXT)
    written = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {builder.WHEEL, *builder.TEXTS}
    for name, source in builder.TEXTS.items():
        assert (tmp_path / name).read_bytes() == source.read_bytes()


def test_a_damaged_file_is_refused(tmp_path):
    names = {"WORK": tmp_path}
    with pytest.raises(ValueError, match="is damaged"):
        exec(SOURCES[2].replace('b64decode("""\nUEsD', 'b64decode("""\nUEsE'), names)
    assert list(tmp_path.iterdir()) == []


def test_the_run_cell_starts_the_script_and_the_last_cell_fails_with_one_line(tmp_path, capsys):
    """The command line is accepted; without a GPU the script stops, and the notebook must fail."""
    (run,) = [index for index, source in enumerate(SOURCES) if "subprocess.Popen(" in source]
    assert run == len(SOURCES) - 2
    names = carried_to(tmp_path) | {"PYTHON": sys.executable, "started": time.time()}
    names |= {"os": os, "shutil": shutil, "time": time, "subprocess": __import__("subprocess")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        exec(SOURCES[run], names)
    assert names["EXIT_CODE"] == 2
    assert "torch sees no GPU" in (tmp_path / "two_b.log").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"^two_b failed with exit code 2 in \?: see two_b.log$"):
        exec(SOURCES[-1], names)
    assert capsys.readouterr().out.rstrip().endswith("two_b.json: not written")


def test_the_last_cell_prints_the_result_and_names_a_failed_stage(tmp_path, capsys):
    result = {
        "stage": "verify",
        "error": {"stage": "verify", "message": "ValueError: model.safetensors: sha256"},
    }
    (tmp_path / "two_b.json").write_text(json.dumps(result), encoding="utf-8")
    names = {"WORK": tmp_path, "EXIT_CODE": 1}
    with pytest.raises(RuntimeError) as failed:
        exec(SOURCES[-1], names)
    assert (
        str(failed.value) == "two_b failed with exit code 1 in verify: ValueError: model.safetensors: sha256"
    )
    assert json.loads(capsys.readouterr().out) == result
    names["EXIT_CODE"] = 0
    exec(SOURCES[-1], names)
    assert json.loads(capsys.readouterr().out) == result
