"""The real 500M model on the CPU. Left out of the default run because it takes minutes:

CUDA_VISIBLE_DEVICES=-1 pytest tests/test_model_backed.py -m model_backed -s
"""

import time

import pytest
from PIL import Image, ImageDraw, ImageFont

from granite_docling_v2_document_extraction_pipeline import (
    VARIANTS,
    GraniteDoclingV2Pipeline,
    default_weights_dir,
)
from granite_docling_v2_document_extraction_pipeline.doclang import structure

WEIGHTS = default_weights_dir("500m") / "model.safetensors"
pytestmark = [
    pytest.mark.model_backed,
    pytest.mark.skipif(not WEIGHTS.is_file(), reason=f"no weights at {WEIGHTS}"),
]


@pytest.fixture(scope="module")
def pipe():
    return GraniteDoclingV2Pipeline.from_pretrained(device="cpu")


@pytest.fixture(scope="module")
def sample_page():
    """IBM's sample page, from the Hugging Face cache or the Hub. It is not part of this repository."""
    from huggingface_hub import hf_hub_download

    pinned = VARIANTS["500m"]
    try:
        path = hf_hub_download(
            repo_id=pinned.model_id,
            filename="docling_technical_report_p1.png",
            revision=pinned.revision,
            token=False,
        )
    except Exception as error:
        pytest.skip(f"the sample page cannot be fetched: {error}")
    with Image.open(path) as image:
        return image.copy()


def line(text):
    image = Image.new("RGB", (40 + 22 * len(text), 90), "white")
    ImageDraw.Draw(image).text((20, 20), text, fill="black", font=ImageFont.load_default(40))
    return image


def test_the_loaded_weights_are_the_stored_ones(pipe):
    import torch
    from safetensors import safe_open

    with safe_open(WEIGHTS, "pt") as stored:
        names = list(stored.keys())
        head = "lm_head.weight" if "lm_head.weight" in names else "model.text_model.embed_tokens.weight"
        expected = stored.get_tensor(head).float()
    assert torch.equal(pipe.model.lm_head.weight, expected)
    assert {value.dtype for value in pipe.model.parameters()} == {torch.float32}


def test_tokens_equal_the_model_cards_recipe(pipe, sample_page):
    from recipe import card_tokens

    fine, _, tokens = card_tokens(pipe, sample_page, "<doclang>", 48)
    result = pipe.convert(sample_page, max_new_tokens=48)
    assert result["route"] == ("fine" if fine else "coarse") and result["new_tokens"] == len(tokens) == 48
    assert result["doclang"] == pipe.processor.decode(tokens, skip_special_tokens=False).rstrip()


def test_fine_route_tokens_equal_the_model_cards_recipe(pipe, monkeypatch):
    """A short line, with the router's threshold at zero so that it takes the fine route."""
    from recipe import card_tokens

    monkeypatch.setattr(pipe.model.config, "density_router_threshold", 0.0)
    image = line("Paris, 4 mai")
    fine, _, tokens = card_tokens(pipe, image, "<doclang> [<ocr>]", 48)
    [result] = pipe.transcribe([image], max_new_tokens=48)
    assert fine and result["route"] == "fine" and result["text"] == "Paris, 4 mai"
    assert result["doclang"] == pipe.processor.decode(tokens, skip_special_tokens=False).rstrip()


def test_sample_page_converts_and_exports(pipe, sample_page, tmp_path):
    start = time.perf_counter()
    result = pipe.convert(sample_page)
    seconds = time.perf_counter() - start
    markdown = pipe.export(result, tmp_path / "page")["md"].read_text(encoding="utf-8")
    first = "\n".join(markdown.splitlines()[:8])
    print(f"\n{seconds:.0f} s, route {result['route']}, {result['new_tokens']} tokens\n{first}")
    assert result["ended"] and not result["truncated"]
    assert structure(result["doclang"]).headings
    assert markdown.strip()


def test_lines_in_one_batch_equal_single_lines(pipe):
    """Lines of different lengths, so one row is padded on the left and another ends first."""
    images = [line("Paris"), line("The meeting starts at nine in the morning on Monday")]
    batched = pipe.transcribe(images, batch_size=2)
    assert [r["text"] for r in batched] == ["Paris", "The meeting starts at nine in the morning on Monday"]
    assert batched == pipe.transcribe(images, batch_size=1)


def test_lora_size_and_the_cached_loss(pipe, tmp_path, monkeypatch):
    """A drawn line and a drawn training page: the loss from stored features against a plain forward pass from
    pixels. Then the size of the adapter, and that gradients reach every layer of it."""
    import tempfile

    import torch

    from granite_docling_v2_document_extraction_pipeline import adaptation
    from granite_docling_v2_document_extraction_pipeline.doclang import line_target
    from granite_docling_v2_document_extraction_pipeline.pages import build_rendered_pages

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    page = build_rendered_pages()["train"][0]
    examples = [
        adaptation.Example(
            "line", line("Paris, 4 mai"), "<doclang> [<ocr>]", line_target("Vu & lu"), "lines"
        ),
        adaptation.Example("page", page.image, "<doclang>", page.doclang, "pages"),
    ]
    model, processor = pipe.model, pipe.processor
    try:
        with adaptation.FeatureStore(model, processor) as store:
            for example in examples:
                store.add(example)
                fine = store.load(example.id).fine
                content = [{"type": "image"}, {"type": "text", "text": example.prompt}]
                prompt = processor.apply_chat_template(
                    [{"role": "user", "content": content}], add_generation_prompt=True
                )
                text = prompt + example.target + processor.tokenizer.eos_token
                inputs = processor(images=example.image, text=text, return_tensors="pt", fine_route=fine)
                labels = inputs["input_ids"].clone()
                labels[:, : -store.target_tokens([example.id])] = -100
                with torch.no_grad():
                    plain = model(**inputs, fine_route=fine, labels=labels).loss.item()
                    cached = adaptation.batch_loss(model, store.batch([example.id])).item()
                print(
                    f"\n{example.id}: fine {fine}, loss {plain:.6f} from pixels, {cached:.6f} from the store"
                )
                assert cached == pytest.approx(plain, abs=1e-4)
            adaptation.attach_lora(model, seed=42)
            trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
            assert sum(p.numel() for p in trained.values()) == adaptation.LORA_PARAMETERS
            assert len(trained) == 28 * 7 * 2
            adaptation.accumulate_gradients(model, store, ["line"], 1)
            assert all(p.grad.abs().max() > 0 for name, p in trained.items() if ".lora_B." in name)
    finally:
        pipe.remove_adapter()
