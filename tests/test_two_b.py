"""`probe/two_b.py` on the CPU with a tiny 2B model: stages, page, lm_head answer, a bad digest."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from granite_docling_v2_document_extraction_pipeline import VARIANTS, default_weights_dir, pipeline
from granite_docling_v2_document_extraction_pipeline.pages import Page
from tiny import tiny_pipeline

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("two_b", ROOT / "probe" / "two_b.py")
two_b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(two_b)

STAGES = ["stage", "verify", "load", "demo-page", "convert", "lm-head"]


def snapshot(root, tied=True):
    """A tiny 2B as a complete snapshot that `from_pretrained(variant='2b')` accepts."""
    pipe = tiny_pipeline("2b")
    if not tied:
        pipe.model.config.tie_word_embeddings = pipe.model.config.text_config.tie_word_embeddings = False
        head = pipe.model.get_output_embeddings()
        head.weight = torch.nn.Parameter(head.weight.detach().clone() + 1.0)
    pipe.model.save_pretrained(root)
    for name in ("chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(default_weights_dir("2b") / name, root / name)
    files = [
        {"path": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted(root.iterdir())
    ]
    manifest = {"modelId": VARIANTS["2b"].model_id, "revision": VARIANTS["2b"].revision, "files": files}
    (root / "dimer-base-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def demo_page(cache_dir):
    image = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(image).text((10, 10), "Title", fill="black")
    return Page("demo", image, None, "demo", None, "drawn by this test")


def start(weights, out):
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(pipeline.GraniteDoclingV2Pipeline.convert.__kwdefaults__, "max_new_tokens", 10)
        patch.setattr(two_b, "fetch_demo_page", demo_page)
        arguments = ["--out", out, "--cache", out / "cache", "--weights", weights, "--device", "cpu"]
        code = two_b.main([str(value) for value in arguments])
    return SimpleNamespace(code=code, result=json.loads((out / "two_b.json").read_text("utf-8")))


@pytest.fixture(scope="module")
def tied(tmp_path_factory):
    return snapshot(tmp_path_factory.mktemp("tied"))


def test_a_tied_model_runs_every_stage_and_answers_tied(tied, tmp_path, capsys):
    run = start(tied, tmp_path)
    assert run.code == 0
    assert run.result["finished"] and "error" not in run.result
    assert list(run.result["stages"]) == STAGES
    assert all(stage["seconds"] >= 0 for stage in run.result["stages"].values())
    assert run.result["downloaded"] == [] and run.result["snapshot"]["model_id"] == VARIANTS["2b"].model_id
    assert run.result["dtype"] == "torch.float32"
    page = run.result["page"]
    assert set(page) == {"route", "new_tokens", "ended", "truncated", "doclang_chars", "doclang_start"}
    assert len(page["doclang_start"]) <= two_b.SHOWN_CHARS
    head = run.result["lm_head"]
    assert head["loaded"]["same_storage"] and head["loaded"]["equal"]
    assert head["stored_heads"] == {} and head["answer"].startswith("TIED: no safetensors file")
    out = capsys.readouterr().out
    assert "'new_tokens'" in out and "'truncated'" in out
    assert f"lm_head answer: {head['answer']}" in out


def test_a_separate_head_is_found_in_the_file(tmp_path):
    (tmp_path / "w").mkdir()
    run = start(snapshot(tmp_path / "w", tied=False), tmp_path / "out")
    assert run.code == 0
    head = run.result["lm_head"]
    assert not head["loaded"]["same_storage"] and not head["loaded"]["equal"]
    ((name, entry),) = head["stored_heads"].items()
    assert name.endswith("lm_head.weight") and entry["file"] == "model.safetensors"
    assert entry["equal_to_loaded_head"] and entry["equal_to_stored_embeddings"] is False
    assert head["answer"].startswith("SEPARATE: model.safetensors stores")


@pytest.mark.parametrize(
    ("stored", "loaded", "starts"),
    [
        ({"equal_to_loaded_head": True, "equal_to_stored_embeddings": True}, True, "TIED IN EFFECT"),
        (
            {"equal_to_loaded_head": False, "equal_to_stored_embeddings": False},
            True,
            "SEPARATE IN THE FILE, TIED",
        ),
    ],
)
def test_the_other_answers(stored, loaded, starts):
    report = {
        "loaded": {"same_storage": loaded, "equal": loaded},
        "stored_heads": {"lm_head.weight": {"file": "model.safetensors", **stored}},
    }
    assert two_b.answer(report).startswith(starts)


def test_a_digest_mismatch_fails_with_one_line(tied, tmp_path, capsys):
    weights = tmp_path / "w"
    shutil.copytree(tied, weights)
    with open(weights / "config.json", "a", encoding="utf-8") as file:
        file.write(" ")
    run = start(weights, tmp_path / "out")
    assert run.code == 1
    assert run.result["error"]["stage"] == "verify" and "load" not in run.result["stages"]
    assert "config.json: size" in run.result["error"]["message"]
    failed = [line for line in capsys.readouterr().out.splitlines() if "FAILED" in line]
    assert failed == [f"two_b FAILED in verify: {run.result['error']['message']}"]


def test_no_gpu_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(SystemExit) as stopped, pytest.MonkeyPatch.context() as patch:
        patch.setattr(two_b.torch.cuda, "is_available", lambda: False)
        two_b.main(["--out", str(tmp_path / "out"), "--cache", str(tmp_path), "--weights", str(tmp_path)])
    assert stopped.value.code == 2
    assert not (tmp_path / "out").exists()
