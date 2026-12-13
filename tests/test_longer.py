"""The longer-tuning run, `probe/longer.py`, on a tiny model and the CPU, and its notebook. Invented data."""

import contextlib
import hashlib
import importlib.util
import io
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from granite_docling_v2_document_extraction_pipeline import GraniteDoclingV2Pipeline, adaptation, pipeline
from test_phase3 import LINES, REAL, Untouchable, line, page
from tiny import tiny_pipeline, write_snapshot

ROOT = Path(__file__).parents[1]
sys.path.append(str(ROOT / "probe"))  # the scripts import each other as top-level modules

import build_longer_notebook as builder  # noqa: E402
import longer  # noqa: E402
from build_phase3_notebook import sources  # noqa: E402

LR = 0.02  # the tiny model needs a larger rate to learn anything
EPOCHS = 2
DRAWN = {"train": [page("t0"), page("t1")], "validation": [page("v0"), page("v1")], "test": Untouchable()}
REAL_WITH_REPLAY = REAL | {"replay": [page("p0", "real"), page("p1", "real")]}
TEXT = builder.NOTEBOOK.read_text(encoding="utf-8")
CELLS = sources(TEXT)


def load_extractor():
    spec = importlib.util.spec_from_file_location("extract_results", ROOT / "tools" / "extract_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_results = load_extractor()


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return write_snapshot(tiny_pipeline(), tmp_path_factory.mktemp("base"))


def start(weights, out, *more, lines=LINES, drawn=DRAWN, real=REAL_WITH_REPLAY, **patches):
    """`main` with invented data and short outputs. Returns the exit code, the log and what it wrote."""
    handler, log = signal.getsignal(signal.SIGINT), io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "LINE_TOKENS", 8)
        patch.setattr(pipeline, "PAGE_TOKENS", 10)
        # With 10 tokens every frozen output of a replay page is cut off, so none is usable.
        patch.setattr(adaptation, "MIN_REPLAY_PAGES", 0)
        patch.setattr(longer.phase3, "SAMPLE_SECONDS", 0.05)
        patch.setattr(longer.phase3, "BEAT_SECONDS", 0.2)
        patch.setattr(longer, "fetch_sample_dataset", lambda cache_dir: lines)
        patch.setattr(longer, "build_rendered_pages", lambda: drawn)
        patch.setattr(longer, "fetch_real_pages", lambda cache: real)
        # The real one reads the test pages too, so it would meet the trap.
        patch.setattr(longer, "pages_digest", lambda pages: "another digest")
        for name, value in patches.items():
            patch.setattr(longer, name, value)
        arguments = ["--out", out, "--cache", out / "cache", "--weights", weights, "--device", "cpu"]
        arguments += ["--epochs", EPOCHS, "--lr", LR, *more]
        try:
            with contextlib.redirect_stdout(log):
                code = longer.main([str(value) for value in arguments])
        finally:
            signal.signal(signal.SIGINT, handler)
    text = (out / "longer.json").read_text("utf-8")
    return SimpleNamespace(code=code, out=out, log=log.getvalue(), text=text, result=json.loads(text))


@pytest.fixture(scope="module")
def run(weights, tmp_path_factory):
    """One complete run. The test data would have raised an error if anything had touched it."""
    return start(weights, tmp_path_factory.mktemp("run"))


def epoch_lines(log):
    return [json.loads(text)[longer.EPOCH_LINE] for text in log.splitlines() if text.startswith('{"longer_')]


def test_the_defaults_of_the_arguments(tmp_path):
    args = longer.arguments_parser().parse_args(["--out", "o", "--cache", "c", "--weights", "w"])
    assert (args.epochs, args.lr, args.max_minutes, args.device) == (8, 1e-4, 230.0, "cuda")
    assert (args.out, args.cache, args.weights) == (Path("o"), Path("c"), Path("w"))
    given = ["--out", "o", "--cache", "c", "--weights", "w", "--epochs", "4", "--lr", "2e-4"]
    args = longer.arguments_parser().parse_args(given)
    assert (args.epochs, args.lr) == (4, 2e-4)
    for wrong in (["--epochs", "0"], ["--lr", "0"], ["--epochs", "1.5"]):
        with pytest.raises(SystemExit):
            longer.main(["--out", str(tmp_path / "out"), "--cache", "c", "--weights", "w", *wrong])
    assert not (tmp_path / "out").exists()


def test_it_refuses_to_start_without_a_gpu(tmp_path):
    if longer.torch.cuda.is_available():
        pytest.skip("this machine shows a GPU")
    with pytest.raises(SystemExit):
        longer.main(["--out", str(tmp_path / "out"), "--cache", "c", "--weights", "w"])
    assert not (tmp_path / "out").exists()


def test_the_run_completes_with_the_given_epochs_and_rate(run):
    assert run.result["errors"] == {} and run.code == 0 and run.result["finished"]
    assert run.result["settings"] == {
        "epochs": EPOCHS,
        "lr": LR,
        "max_minutes": 230.0,
        "device": "cpu",
        "scored": "validation only",
    }
    record = run.result["adapt"]
    assert (record["settings"]["epochs"], record["settings"]["lr"], record["settings"]["seed"]) == (2, LR, 42)
    assert (record["data"]["train_lines"], record["data"]["val_lines"]) == (8, 3)
    assert (record["data"]["val_rendered_pages"], record["data"]["val_real_pages"]) == (2, 2)
    # The replay pages reached adapt; with 10 tokens their frozen outputs are cut off and dropped.
    assert sorted(record["replay"]["pages"] + record["replay"]["dropped"]) == ["p0", "p1"]
    assert [entry["epoch"] for entry in record["history"]] == [0, 1, 2]
    assert record["retention"]["checked"] and record["selected_epoch"] in (0, 1, 2)


def test_the_stages_and_what_is_measured(run):
    names = list(run.result["stages"])
    checks = [name for name in names if name.startswith("page-check-")]
    assert len(checks) == len(run.result["adapt"]["retention"]["checked"])
    expected = ["download", "data", "load", "check-data", "encode", "replay", "score", "epoch-1", "epoch-2"]
    assert names == [*expected, *checks, "adapt-end"]
    assert list(run.result["minutes"]) == ["before_run", *names]
    assert run.result["minutes_total"] >= 0 and run.result["peak_gpu"] == {}  # the CPU has no GPU peaks
    for stage in run.result["stages"].values():
        assert stage["seconds"] >= 0 and stage["ram_process_gb"] > 0.1


def test_the_package_that_ran_is_recorded(run):
    folder = ROOT / "src" / "granite_docling_v2_document_extraction_pipeline"
    files = {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    listing = "".join(f"{name} {digest}\n" for name, digest in sorted(files.items()))
    assert run.result["package"] == {
        "version": longer.package.__version__,
        "module_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        "files": files,
    }
    assert run.result["versions"]["granite-docling-v2-document-extraction-pipeline"]


def test_every_finished_epoch_is_printed_as_one_json_line(run):
    printed = epoch_lines(run.log)
    history = run.result["adapt"]["history"]
    assert [entry["epoch"] for entry in printed] == [0, 1, 2]
    assert [entry["val_cer"] for entry in printed] == [entry["val_cer"] for entry in history]
    assert all(entry["epochs"] == EPOCHS and entry["minutes"] >= 0 for entry in printed)
    assert "lowest validation CER after tuning" in run.log and "errors: none" in run.log


def executed(run, tmp_path, exit_code=0):
    """The stdout of the run cell and of the last cell, as an executed notebook keeps them."""
    names = {"WORK": run.out, "EXIT_CODE": exit_code, "hashlib": hashlib}
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        exec(compile(CELLS[-1], "cell", "exec"), names)
    outputs = [
        [{"output_type": "stream", "name": "stdout", "text": text}] for text in (run.log, shown.getvalue())
    ]
    cells = [{"cell_type": "code", "source": "", "outputs": output} for output in outputs]
    return {"cells": cells}


def test_the_last_cell_prints_the_record_for_extract_results(run, tmp_path):
    notebook = executed(run, tmp_path)
    data, digest = extract_results.cut(notebook)
    written = (run.out / "longer.json").read_bytes()
    assert data == written and digest == hashlib.sha256(written).hexdigest()
    path = tmp_path / "executed.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    assert extract_results.extract(path, tmp_path / "longer.json") == digest
    assert (tmp_path / "longer.json").read_bytes() == written


def test_the_last_cell_fails_a_failed_run_after_printing(run, tmp_path):
    with pytest.raises(RuntimeError, match="exit code 1"):
        executed(run, tmp_path, exit_code=1)


def test_no_test_item_reaches_adapt_or_an_output(weights, tmp_path):
    """Test splits that can be read, with ids and texts that must appear nowhere."""
    held = [line(i) | {"id": f"HELDOUT-line-{i}", "text": f"HELDOUT text {i}"} for i in (90, 91)]
    lines = {split: part for split, part in LINES.items() if split != "test"} | {"test": held}
    drawn = DRAWN | {"test": [page("HELDOUT-drawn")]}
    real = REAL_WITH_REPLAY | {"test": [page("HELDOUT-real", "real")]}
    seen, original = [], GraniteDoclingV2Pipeline.adapt

    def spy(self, train, val, **options):
        seen.append((train, val, options))
        return original(self, train, val, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(GraniteDoclingV2Pipeline, "adapt", spy)
        done = start(weights, tmp_path, lines=lines, drawn=drawn, real=real)
    assert done.code == 0
    ((train, val, options),) = seen
    assert set(options["pages"]) == {"train", "validation"}
    assert set(options["real_pages"]) == {"validation", "replay"}
    given = [
        *train,
        *val,
        *(p for part in [*options["pages"].values(), *options["real_pages"].values()] for p in part),
    ]
    ids = [item["id"] if isinstance(item, dict) else item.id for item in given]
    assert len(ids) == 8 + 3 + 4 + 4 and not any("HELDOUT" in name for name in ids)
    assert "HELDOUT" not in done.text and "HELDOUT" not in done.log
    assert {path.name for path in tmp_path.iterdir()} <= {"longer.json", "cache"}


def test_a_crash_in_the_training_keeps_the_epochs_so_far(weights, tmp_path):
    original = longer.follow

    def follow(recorder):
        progress = original(recorder)

        def failing(event):
            progress(event)
            if event["stage"] == "epoch" and event["epoch"] == 1:
                raise RuntimeError("injected")

        return failing

    crashed = start(weights, tmp_path, follow=follow)
    assert crashed.code == 1 and list(crashed.result["errors"]) == ["epoch-2"]
    assert [entry["epoch"] for entry in epoch_lines(crashed.log)] == [0, 1]
    assert crashed.result["finished"] and "adapt" not in crashed.result and "minutes_total" in crashed.result


def test_the_committed_notebook_is_up_to_date():
    assert builder.check() == []


def test_the_notebook_says_what_it_needs_and_what_it_scores():
    assert "**Needs a T4 GPU**" in CELLS[0] and "**Only validation data are scored**" in CELLS[0]
    assert '"--epochs", "8", "--lr", "1e-4"' in CELLS[7] and "MAX_MINUTES - 10" in CELLS[7]
    for source in ("\n".join(CELLS), (ROOT / "probe" / "longer.py").read_text(encoding="utf-8")):
        assert '["test"]' not in source and "['test']" not in source


def test_the_cells_write_the_carried_files(tmp_path):
    names = {"WORK": tmp_path}
    for cell in CELLS[2:6]:
        exec(compile(cell, "cell", "exec"), names)
    written = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {builder.WHEEL, *builder.TEXTS}
    for name, source in builder.TEXTS.items():
        assert (tmp_path / name).read_bytes() == source.read_bytes()
