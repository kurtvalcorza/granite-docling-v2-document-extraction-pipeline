"""The full-size T4 run, `probe/phase3.py`, on a tiny model and the CPU: same code path, invented data."""

import importlib.util
import json
import signal
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont

from granite_docling_v2_document_extraction_pipeline import (
    GraniteDoclingV2Pipeline,
    pipeline,
)
from granite_docling_v2_document_extraction_pipeline.pages import PAGES_DIGEST, Page
from tiny import tiny_pipeline, write_snapshot

ROOT = Path(__file__).parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("phase3", ROOT / "probe" / "phase3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


phase3 = load_script()


class Untouchable:
    """The test part of a data set. Everything but carrying it around is an error."""

    def __getattribute__(self, name):
        raise AssertionError(f"the test split was touched: {name}")

    def _refuse(self, *_):
        raise AssertionError("the test split was touched")

    __iter__ = __len__ = __getitem__ = __bool__ = _refuse


def picture(text, width=100, height=100):
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((10, 10), text, fill="black", font=ImageFont.load_default(24))
    return image


def line(index):
    size = (200, 64) if index % 4 == 1 else (100, 100)  # four tiles, or one
    return {"id": f"line-{index}", "image": picture(f"no {index}", *size), "text": f"Ligne {index}"}


def page(page_id, group="rendered"):
    doclang = f"<doclang><text>Body of {page_id}</text></doclang>" if group == "rendered" else None
    pdf_text = f"Body of {page_id}" if group == "real" else None
    return Page(page_id, picture(page_id, 200, 200), doclang, group, None, "drawn by this test", pdf_text)


LINES = {
    "train": [line(i) for i in range(8)],
    "validation": [line(i) for i in (8, 9, 10)],
    "test": Untouchable(),
}
DRAWN = {"train": [page("t0"), page("t1")], "validation": [page("v0"), page("v1")], "test": Untouchable()}
REAL = {"validation": [page("r0", "real"), page("r1", "real")], "test": Untouchable()}
LR = 0.02


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return write_snapshot(tiny_pipeline(), tmp_path_factory.mktemp("base"))


def start(weights, out, *more, **patches):
    """`main` with invented data and short outputs. Returns the exit code and what it wrote."""
    handler = signal.getsignal(signal.SIGINT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "LINE_TOKENS", 8)
        patch.setattr(pipeline, "PAGE_TOKENS", 10)
        # The script must not name a learning rate. The tiny model needs a larger default to learn anything.
        patch.setitem(GraniteDoclingV2Pipeline.adapt.__kwdefaults__, "lr", LR)
        patch.setattr(phase3, "SAMPLE_SECONDS", 0.05)
        patch.setattr(phase3, "BEAT_SECONDS", 0.2)
        patch.setattr(phase3, "fetch_sample_dataset", lambda cache_dir: LINES)
        patch.setattr(phase3, "build_rendered_pages", lambda: DRAWN)
        patch.setattr(phase3, "fetch_real_pages", lambda cache: REAL)
        # The real one reads the test pages too, so it would meet the trap.
        patch.setattr(phase3, "pages_digest", lambda pages: "another digest")
        for name, value in patches.items():
            patch.setattr(phase3, name, value)
        arguments = ["--out", out, "--cache", out / "cache", "--weights", weights, "--device", "cpu"]
        arguments += ["--reload-check", ROOT / "tools" / "reload_check.py", *more]
        try:
            code = phase3.main([str(value) for value in arguments])
        finally:
            signal.signal(signal.SIGINT, handler)
    return SimpleNamespace(code=code, out=out, result=json.loads((out / "phase3.json").read_text("utf-8")))


@pytest.fixture(scope="module")
def run(weights, tmp_path_factory):
    """One complete run. The test data would have raised an error if anything had touched it."""
    return start(weights, tmp_path_factory.mktemp("run"))


def test_the_run_completes_with_the_package_defaults(run):
    assert run.result["errors"] == {} and run.code == 0 and run.result["finished"]
    settings, data = run.result["adapt"]["settings"], run.result["adapt"]["data"]
    assert (settings["epochs"], settings["lr"], settings["seed"]) == (4, LR, 42)
    assert (data["train_lines"], data["train_pages"], data["val_lines"]) == (8, 2, 3)
    assert (data["val_rendered_pages"], data["val_real_pages"]) == (2, 2)


def test_the_stages_in_their_order(run):
    names = list(run.result["stages"])
    checks = [name for name in names if name.startswith("page-check-")]
    assert checks[0] == "page-check-1" and len(checks) == len(run.result["adapt"]["retention"]["checked"])
    expected = ["download", "data", "load", "check-data", "encode", "score", "epoch-1", "epoch-2", "epoch-3"]
    expected += ["epoch-4", *checks, "adapt-end", "save", "reload-expected", "reload-process"]
    expected += ["evaluate-frozen", "evaluate-adapted"]
    for size in ("pairs", "single"):
        expected += [f"pages-{size}-{m}-{g}" for m in ("frozen", "adapted") for g in ("rendered", "real")]
        expected += [f"retention-{size}"]
    assert names == expected
    for stage in run.result["stages"].values():
        assert stage["seconds"] >= 0 and stage["ram_process_gb"] > 0.1
        assert stage["ram_system_gb"] > 0 and stage["free_disk_gb"] > 0


@pytest.mark.parametrize("last_passes", [True, False])
def test_every_page_check_is_a_stage(tmp_path, last_passes):
    """`adapt` checks epoch after epoch until one passes or none is left."""
    recorder = phase3.Recorder(tmp_path, time.time())
    progress = phase3.follow(recorder)
    for epoch in (0, 1, 2):
        progress({"stage": "epoch", "epoch": epoch, "epochs": 2, "val_cer": 0.5})
    progress({"stage": "retention", "epoch": 2, "passed": False})
    progress({"stage": "retention", "epoch": 1, "passed": last_passes})
    recorder.close()
    assert list(recorder.result["stages"]) == [
        "epoch-1",
        "epoch-2",
        "page-check-1",
        "page-check-2",
        "adapt-end",
    ]


def test_what_is_recorded_about_the_data(run):
    assert run.result["pages_digest"] == {"found": "another digest", "committed": PAGES_DIGEST, "same": False}
    assert run.result["feature_store_gb"] > 0
    images = run.result["images"]
    assert sum(images["lines"]["routes"].values()) == 8 + 3
    assert sum(images["pages"]["routes"].values()) == 2 + 4
    assert images["lines"]["tiles"] == {"1": 8, "4": 3}  # lines 1, 5 and 9 are wide
    assert images["pages"]["tiles"] == {"1": 6}


def test_every_validation_line_and_page_has_both_texts(run):
    keys = {"doclang", "text", "truncated", "new_tokens", "route"}
    assert list(run.result["lines"]) == [record["id"] for record in LINES["validation"]]
    for record, entry in zip(LINES["validation"], run.result["lines"].values(), strict=True):
        assert entry["reference"] == record["text"]
        assert entry["frozen"].keys() == entry["adapted"].keys() == keys
    assert list(run.result["pages"]) == ["v0", "v1", "r0", "r1"]
    for entry in run.result["pages"].values():
        assert all(
            entry[kind][model].keys() == keys
            for kind in ("pairs", "single")
            for model in ("frozen", "adapted")
        )


def test_the_checks_agree_with_adapt(run):
    assert run.result["evaluate"]["frozen"]["same_cer_in_adapt"]
    assert run.result["evaluate"]["adapted"]["same_cer_in_adapt"]
    assert run.result["evaluate"]["adapted"]["cer"] != run.result["evaluate"]["frozen"]["cer"]
    assert any(entry["frozen"]["text"] != entry["adapted"]["text"] for entry in run.result["lines"].values())
    assert run.result["pairs"] == {
        "same_as_adapt": True,
        "passed": run.result["adapt"]["retention"]["passed"],
    }
    single = run.result["pairs_against_single"]
    assert single["pages"] == 4 and single["different_frozen"] == single["different_adapted"] == []
    assert run.result["reload"]["exit_code"] == 0
    assert run.result["reload"]["compared"] == {"line": 3, "page": 1}
    assert "4 results are identical" in run.result["reload"]["output"]


def test_the_zip_holds_the_adapter(run):
    """The same bytes as in the folder, which the reload check has just loaded."""
    with zipfile.ZipFile(run.out / "phase3_adapter.zip") as archive:
        zipped = {name: archive.read(name) for name in archive.namelist()}
    assert zipped == {path.name: path.read_bytes() for path in (run.out / "adapter").iterdir()}
    assert len(zipped) == 3 and all(zipped.values())


def test_a_late_crash_keeps_the_evidence_and_the_later_checks(weights, tmp_path, capsys):
    """`evaluate` breaks, and the pages are converted differently from `adapt`."""

    def broken(*_, **__):
        raise RuntimeError("injected")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(GraniteDoclingV2Pipeline, "evaluate", broken)
        crashed = start(weights, tmp_path)
    log = capsys.readouterr().out
    assert crashed.code == 1 and crashed.result["finished"]
    assert list(crashed.result["errors"]) == ["evaluate-frozen", "evaluate-adapted"]
    (error,) = crashed.result["errors"]["evaluate-frozen"]
    assert (error["type"], error["message"]) == ("RuntimeError", "injected") and "broken" in error[
        "traceback"
    ]
    assert len(crashed.result["adapt"]["history"]) == 5 and (tmp_path / "phase3_adapter.zip").stat().st_size
    assert crashed.result["reload"]["exit_code"] == 0 and crashed.result["pairs"]["same_as_adapt"]
    assert "calculated_tutorial" not in crashed.result["estimate"]["minutes"]
    assert "still in" in log and "not possible, a stage that it needs failed or is missing" in log
    assert "NOT CHECKED CER of the adapted model" in log
    assert "errors: evaluate-frozen, evaluate-adapted" in log


def test_a_crash_in_the_training_keeps_the_epochs_so_far(weights, tmp_path):
    original = phase3.follow

    def follow(recorder):
        progress = original(recorder)

        def failing(event):
            progress(event)
            if event["stage"] == "epoch" and event["epoch"] == 1:
                raise RuntimeError("injected")

        return failing

    crashed = start(weights, tmp_path, follow=follow)
    assert crashed.code == 1 and list(crashed.result["errors"]) == ["epoch-2"]
    assert [e["epoch"] for e in crashed.result["progress"] if e["stage"] == "epoch"] == [0, 1]
    assert sum(crashed.result["images"]["lines"]["routes"].values()) == 11
    assert crashed.result["finished"] and "adapt" not in crashed.result


def test_the_time_limit_stops_a_late_stage_and_keeps_the_files(run, weights, tmp_path):
    """The real timer. It gets three times the seconds that the other run needed up to the pages."""
    used = [stage["seconds"] for name, stage in run.result["stages"].items() if not name.startswith("pages-")]

    def endless(pipe, recorder, pages):
        recorder.begin("pages-pairs-frozen-rendered")
        while True:
            time.sleep(0.01)

    limit = round((3 * sum(used) + 5) / 60, 4)
    stopped = start(weights, tmp_path, "--max-minutes", limit, check_pages=endless)
    assert stopped.code == 1 and stopped.result["finished"]
    assert list(stopped.result["errors"]) == ["pages-pairs-frozen-rendered"]
    (error,) = stopped.result["errors"]["pages-pairs-frozen-rendered"]
    assert error["type"] == "KeyboardInterrupt" and f"limit of {limit:g} minutes" in error["message"]
    assert (tmp_path / "phase3_adapter.zip").is_file() and stopped.result["reload"]["exit_code"] == 0
    assert stopped.result["evaluate"].keys() == {"frozen", "adapted"}
    assert stopped.result["estimate"]["minutes"]["measured_run"] >= limit * 0.9


def test_the_time_limit_counts_from_the_start_of_the_setup(weights, tmp_path):
    began = time.time() - 60 * 145 + 3
    stopped = start(weights, tmp_path, "--started", began, load_data=lambda *_: time.sleep(30))
    ((error,),) = stopped.result["errors"].values()
    assert error["type"] == "KeyboardInterrupt" and stopped.result["before_phase3_seconds"] > 60 * 144


def raising(*_, **__):
    raise RuntimeError("CUDA error: the GPU is gone")


def hanging(*_, **__):
    threading.Event().wait()


@pytest.mark.parametrize("broken", [raising, hanging])
def test_the_last_save_needs_no_gpu(tmp_path, broken):
    with pytest.MonkeyPatch.context() as patch:

        def work(recorder, args):
            recorder.begin("encode")
            patch.setattr(phase3.torch.cuda, "is_available", lambda: True)
            for name in ("synchronize", "max_memory_allocated", "max_memory_reserved", "mem_get_info"):
                patch.setattr(phase3.torch.cuda, name, broken)
            time.sleep(0.2)  # the watcher meets it too
            raising()

        ended = start(tmp_path, tmp_path, work=work, LAST_SECONDS=0.3)
    assert ended.code == 1 and ended.result["finished"] and "minutes" in ended.result["estimate"]
    assert [error["type"] for error in ended.result["errors"]["encode"]] == ["RuntimeError"]
    stage = ended.result["stages"]["encode"]
    assert stage["seconds"] >= 0.2 and not any(key.startswith("gpu_") for key in stage)
    assert broken is hanging or stage["ram_process_gb"] > 0.1


def test_no_interrupt_stops_the_last_save(tmp_path):
    """One ends the work. The next ones come while it is written down and while the end is calculated."""
    release, estimate = phase3.adaptation.release_frames, phase3.estimate

    def work(recorder, args):
        recorder.begin("encode")
        phase3.interrupt()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(phase3.adaptation, "release_frames", lambda e: (phase3.interrupt(), release(e)))
        ended = start(
            tmp_path, tmp_path, work=work, estimate=lambda result: (phase3.interrupt(), estimate(result))[1]
        )
    assert ended.result["finished"] and "estimate" in ended.result
    assert [error["type"] for error in ended.result["errors"]["encode"]] == ["KeyboardInterrupt"]


def test_an_interrupt_while_an_error_is_written_keeps_both(tmp_path):
    release = phase3.adaptation.release_frames

    def work(recorder, args):
        recorder.begin("save")
        with recorder.guarded():
            raise ValueError("the first one")
        recorder.begin("not reached")

    for number, (module, name) in enumerate(
        [(phase3.adaptation, "release_frames"), (phase3.traceback, "format_exception")]
    ):
        original, calls = getattr(module, name), []

        def interrupting(error, original=original, calls=calls):
            calls.append(error)
            if len(calls) == 1:
                phase3.interrupt()
            return original(error)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, name, interrupting)
            ended = start(tmp_path, tmp_path / str(number), work=work)
        errors = ended.result["errors"]
        assert list(errors) == ["save"] and ended.result["finished"], name
        assert [error["type"] for error in errors["save"]] == ["ValueError", "KeyboardInterrupt"], name
        assert errors["save"][0]["message"] == "the first one"
    assert phase3.adaptation.release_frames is release


def test_an_interrupt_and_a_failing_save_while_an_error_is_written(tmp_path):
    """The interrupt waits for the error, the save fails, and the next error must not raise it again."""
    save, format_exception, failed = phase3.Recorder.save, phase3.traceback.format_exception, []

    def work(recorder, args):
        recorder.begin("save")
        with recorder.guarded():
            raise ValueError("the first one")

    def interrupting(error):
        if not failed:
            phase3.interrupt()
        return format_exception(error)

    def saving(recorder):
        if not failed and recorder.result["errors"]:
            failed.append(True)
            raise OSError("the disk is full")
        return save(recorder)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(phase3.traceback, "format_exception", interrupting)
        patch.setattr(phase3.Recorder, "save", saving)
        ended = start(tmp_path, tmp_path, work=work)
    assert failed and ended.result["finished"] and "estimate" in ended.result
    assert [error["type"] for error in ended.result["errors"]["save"]] == ["ValueError", "OSError"]


def test_a_last_stage_that_does_not_end_in_time_is_written_once(tmp_path):
    """Only this thread writes the record; the one that measures the last stage may still hang."""
    save = phase3.Recorder.save

    def saving(recorder):
        if threading.current_thread() is not threading.main_thread():
            hanging()
        return save(recorder)

    def work(recorder, args):
        recorder.begin("encode")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(phase3.Recorder, "save", saving)
        patch.setattr(phase3.shutil, "disk_usage", hanging)
        ended = start(tmp_path, tmp_path, work=work, LAST_SECONDS=0.3)
    assert ended.code == 0 and ended.result["finished"]
    stage = ended.result["stages"]["encode"]
    assert set(stage) == {"seconds"} and stage["seconds"] == round(stage["seconds"], 3)


def test_a_last_stage_whose_measuring_fails_still_has_its_time(tmp_path):
    def work(recorder, args):
        recorder.begin("encode")
        phase3.shutil.disk_usage = raising

    disk_usage = phase3.shutil.disk_usage
    try:
        ended = start(tmp_path, tmp_path, work=work)
    finally:
        phase3.shutil.disk_usage = disk_usage
    assert ended.code == 0 and ended.result["finished"] and "minutes" in ended.result["estimate"]
    assert ended.result["stages"]["encode"]["seconds"] >= 0


def test_a_sample_from_the_stage_before_does_not_count(tmp_path):
    """The watcher starts to look in one stage, and is ready only in the next one."""
    recorder = phase3.Recorder(tmp_path, time.time())
    recorder.close()  # no watcher: this test takes its place
    looking, begun = threading.Event(), threading.Event()
    real = phase3.psutil.virtual_memory

    def slow():
        if threading.current_thread() is watcher:
            looking.set()
            begun.wait(10)
            return SimpleNamespace(total=9e15, available=0)
        return real()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(phase3.psutil, "virtual_memory", slow)
        watcher = threading.Thread(target=recorder._look)
        recorder.begin("epoch-4")
        watcher.start()
        assert looking.wait(10)
        recorder.begin("page-check-1")
        begun.set()
        watcher.join()
        recorder.end()
    assert recorder.result["stages"]["page-check-1"]["ram_system_gb"] < 1e6


def test_linux_would_end_the_reload_process_first(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    command = phase3.first_to_go(["python", "a b.py"])
    assert command[0] == "sh" and "oom_score_adj" in command[2] and command[-2:] == ["python", "a b.py"]
    monkeypatch.setattr(sys, "platform", "win32")
    assert phase3.first_to_go(["python"]) == ["python"]


def test_a_failed_reload_is_an_error_with_its_output(weights, tmp_path):
    script = tmp_path / "check.py"
    script.write_text("print('line-0.png differs')\nraise SystemExit(1)\n", encoding="utf-8")
    failed = start(weights, tmp_path, "--reload-check", script)
    assert failed.code == 1 and list(failed.result["errors"]) == ["reload-process"]
    assert failed.result["reload"]["exit_code"] == 1 and "differs" in failed.result["reload"]["output"]
    assert failed.result["pairs"]["same_as_adapt"]


def measured():
    """The times of a complete run, as `estimate` gets them."""
    stages = {"download": 10, "data": 20, "load": 30, "encode": 600, "save": 1, "reload-process": 39}
    stages |= {"evaluate-frozen": 60, "evaluate-adapted": 120}
    stages |= {"pages-pairs-frozen-rendered": 24, "pages-pairs-adapted-rendered": 36}
    stages |= {"pages-pairs-frozen-real": 10, "pages-pairs-adapted-real": 30, "pages-single-frozen-real": 500}
    stages |= {"retention-pairs": 7, "retention-single": 8}
    groups, both = ["rendered"] * 12 + ["real"] * 4, {"frozen": {}, "adapted": {}}
    return {
        "before_phase3_seconds": 100,
        "stages": {name: {"seconds": value} for name, value in stages.items()},
        "lines": {i: {"reference": "", **both} for i in range(60)},
        "pages": {i: {"group": group, "pairs": dict(both)} for i, group in enumerate(groups)},
        "errors": {},
    }


def test_the_estimate_is_arithmetic_on_the_measured_times():
    found = phase3.estimate(measured())
    assert found["seconds_for_both_models"] == {"line": 3, "rendered": 5, "real": 10}
    extra, test = 60 + 120 + 24 + 36 + 10 + 30 + 500 + 7 + 8, 140 * 3 + 12 * 5 + 8 * 10 + 2 * 2
    assert found["minutes"] == {
        "measured_run": round((800 + extra) / 60, 2),
        "measured_run_without_setup": round((640 + extra) / 60, 2),
        "measured_tutorial_part": round(800 / 60, 2),
        "measured_tutorial_part_without_setup": round(640 / 60, 2),
        "calculated_test_scoring": round(test / 60, 2),
        "calculated_tutorial": round((800 + test) / 60, 2),
    }


STAGES = ("encode", "reload-process", "evaluate-adapted", "pages-pairs-adapted-real")


@pytest.mark.parametrize("stage", STAGES)
def test_no_tutorial_time_from_a_failed_stage(stage):
    """A stage that failed after a second still has a time. It must not make the tutorial look fast."""
    minutes = phase3.estimate(measured() | {"errors": {stage: [{}]}})["minutes"]
    assert "measured_run" in minutes and not any(key.startswith("calculated") for key in minutes)


@pytest.mark.parametrize("stage", ["pages-single-frozen-real", "retention-pairs", "retention-single"])
def test_a_failed_extra_check_does_not_matter_for_the_tutorial_time(stage):
    assert phase3.estimate(measured() | {"errors": {stage: [{}]}}) == phase3.estimate(measured())


@pytest.mark.parametrize("model", ["frozen", "adapted"])
def test_no_tutorial_time_without_both_models(model):
    for kind in ("lines", "pages"):
        result = measured()
        entry = result[kind][3]
        del (entry["pairs"] if kind == "pages" else entry)[model]
        assert "calculated_tutorial" not in phase3.estimate(result)["minutes"]


def test_the_summary_shows_every_agreement_check(run):
    agreed = phase3.summary(run.result)
    assert "DIFFERS     digest of the drawn pages: found another digest" in agreed
    assert "differences: digest of the drawn pages\n" in agreed and agreed.count("AGREES ") == 4
    cer = run.result["evaluate"]["adapted"]["cer"]
    assert f"AGREES      CER of the adapted model: {cer}, in adapt {cer}" in agreed
    assert "frozen 0 of 4 pages differ, adapted 0 of 4 pages differ" in agreed

    result = json.loads(json.dumps(run.result))
    result["pages_digest"]["same"] = True
    result["evaluate"]["frozen"]["same_cer_in_adapt"] = result["pairs"]["same_as_adapt"] = False
    result["pairs_against_single"]["different_adapted"] = ["v0", "r1"]
    text = phase3.summary(result)
    assert "DIFFERS     CER of the frozen model" in text and "DIFFERS     retention report" in text
    assert "DIFFERS     single pages against pairs: frozen 0 of 4 pages differ, adapted 2 of 4" in text
    assert "differences: CER of the frozen model, retention report, single pages against pairs\n" in text


def test_the_summary_names_a_broken_limit():
    minutes = {
        "measured_run": 130.0,
        "measured_tutorial_part": 100.0,
        "measured_tutorial_part_without_setup": 97.0,
    }
    minutes |= {"calculated_test_scoring": 11.0, "calculated_tutorial": 111.0}
    epoch = {"stage": "epoch", "epoch": 0, "val_cer": 0.61234}
    result = {
        "estimate": {"minutes": minutes},
        "stages": {"encode": {"gpu_allocated_gb": 4.0}, "epoch-2": {"gpu_allocated_gb": 13.5}},
        "adapt": {
            "selected_epoch": 4,
            "retention": {"passed": False, "checked": [{"epoch": 4}, {"epoch": 3}]},
        },
        "progress": [epoch],
        "errors": {},
    }
    text = phase3.summary(result)
    assert (
        "111.0 min, ABOVE the limit of 105 min" in text
        and "13.50 GB in epoch-2, ABOVE the limit of 13 GB" in text
    )
    assert "retention: FAILED; epochs checked: 4, 3; kept: 4" in text
    assert "epoch 0: validation CER 0.6123" in text and "errors: none" in text


def test_it_refuses_to_start_without_a_gpu(tmp_path):
    arguments = [
        "--out",
        tmp_path / "out",
        "--cache",
        tmp_path,
        "--weights",
        tmp_path,
        "--reload-check",
        tmp_path,
    ]
    if phase3.torch.cuda.is_available():
        pytest.skip("this machine shows a GPU")
    with pytest.raises(SystemExit):
        phase3.main([str(value) for value in arguments])
    assert not (tmp_path / "out").exists()
