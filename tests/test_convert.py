import hashlib
import io
import json
import shutil
import struct
import weakref

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from granite_docling_v2_document_extraction_pipeline import (
    VARIANTS,
    DocLangParseError,
    GraniteDoclingV2Pipeline,
    default_weights_dir,
    pipeline,
)
from granite_docling_v2_document_extraction_pipeline.pipeline import check_request, encode, prepare_image
from recipe import card_tokens
from tiny import tiny_pipeline

RESULT_KEYS = {
    *("doclang", "text", "truncated", "ended", "route", "new_tokens", "prompt", "image_size"),
    *("model_id", "model_revision", "adapted"),
}


@pytest.fixture(scope="module")
def tiny():
    return tiny_pipeline()


@pytest.fixture(scope="module")
def tiny_2b():
    return tiny_pipeline("2b")


def page(width=400, height=128, text="Le 4 mai R&D"):
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((10, 30), text, fill="black", font=ImageFont.load_default(40))
    return image


def with_exif_rotation(image, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return Image.open(buffer)


def router_score(pipe, image):
    inputs = pipe.processor(images=image, text="<image>", return_tensors="pt")
    with torch.no_grad():
        output = pipe.model.model.get_image_features(inputs["pixel_values"], inputs["pixel_attention_mask"])
    return torch.sigmoid(output.router_logits).item()


# --- requests ---


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"variant": "7b"}, "variant"),
        ({"variant": "2b", "route": "fine"}, "route"),
        ({"variant": "2b", "route": "coarse"}, "route"),
        ({"route": "dense"}, "route"),
        ({"route": True}, "route"),
        ({"route": ["fine"]}, "route"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"max_new_tokens": True}, "max_new_tokens"),
        ({"max_new_tokens": 5.0}, "max_new_tokens"),
        ({"tasks": ["summary"]}, "tasks"),
        ({"tasks": "ocr"}, "tasks"),
    ],
)
def test_refusals_before_model_imports(forbid_model_imports, change, message):
    request = {"variant": "500m", "tasks": None, "route": "auto", "max_new_tokens": 10}
    with pytest.raises(ValueError, match=message):
        check_request(**request | change)


def test_accepted_requests_return_the_prompt():
    assert check_request(variant="2b", tasks=None, route="auto", max_new_tokens=1) == "<doclang>"
    prompt = check_request(variant="500m", tasks=["ocr", "table"], route="fine", max_new_tokens=1)
    assert prompt == "<doclang> [<ocr>, <table>]"


def test_pipeline_refuses_before_model_work(forbid_model_imports):
    """There is no model here, so any model work would fail in another way."""
    pipe = GraniteDoclingV2Pipeline(None, None, "500m")
    with pytest.raises(TypeError, match="PIL"):
        pipe.convert("page.png")
    with pytest.raises(TypeError, match=r"images\[1\]"):
        pipe.transcribe([page(), None])
    with pytest.raises(TypeError, match="list"):
        pipe.convert_batch(page())
    with pytest.raises(ValueError, match="route"):
        pipe.convert(page(), route="dense")
    for wrong in (0, -1, True, 2.0, None):
        with pytest.raises(ValueError, match="batch_size"):
            pipe.convert_batch([page()], batch_size=wrong)
    assert pipe.convert_batch([]) == [] and pipe.transcribe([]) == []


# --- images ---


def test_transparent_images_are_shown_on_white():
    rgba = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    assert prepare_image(rgba).getpixel((0, 0)) == (255, 255, 255)
    half = Image.new("RGBA", (40, 20), (0, 0, 0, 128))
    assert prepare_image(half).getpixel((0, 0)) == (127, 127, 127)
    assert prepare_image(Image.new("LA", (4, 4), (0, 0))).getpixel((0, 0)) == (255, 255, 255)

    palette = Image.new("P", (2, 1))
    palette.putpalette([0, 0, 0, 200, 0, 0])
    palette.putpixel((1, 0), 1)
    palette.info["transparency"] = 0
    shown = prepare_image(palette)
    assert [shown.getpixel((x, 0)) for x in range(2)] == [(255, 255, 255), (200, 0, 0)]

    grey = Image.new("L", (1, 1), 7)
    grey.info["transparency"] = 7
    assert prepare_image(grey).getpixel((0, 0)) == (255, 255, 255)


def test_exif_rotation_is_applied_once():
    rotated = with_exif_rotation(Image.new("RGB", (40, 20)), 6)
    shown = prepare_image(rotated)
    assert shown.size == (20, 40) and shown.mode == "RGB"
    assert prepare_image(shown).size == (20, 40)
    assert rotated.size == (40, 20) and rotated.getexif()[0x0112] == 6


@pytest.mark.parametrize("dtype", ["<u2", ">u2", "int32"])
def test_16_bit_grey_keeps_its_greys(dtype):
    image = Image.fromarray(np.array([[0, 257 * 100, 65535]], dtype=dtype))
    assert image.mode in {"I;16", "I;16B", "I"}
    shown = prepare_image(image)
    assert [shown.getpixel((x, 0)) for x in range(3)] == [(v, v, v) for v in (0, 100, 255)]


def test_32_bit_grey_with_8_bit_values_is_not_darkened():
    shown = prepare_image(Image.fromarray(np.array([[0, 100, 255]], dtype="int32")))
    assert shown.getpixel((1, 0)) == (100, 100, 100)


@pytest.mark.parametrize(
    "values",
    [
        np.array([[-1, 100]], dtype="int32"),
        np.array([[0, 65536]], dtype="int32"),
        np.array([[0.0, 0.5]], dtype="float32"),
        np.array([[0.0, 200.0]], dtype="float32"),
    ],
)
def test_grey_values_outside_16_bits_are_refused(values):
    image = Image.fromarray(values)
    assert image.mode in {"I", "F"}
    with pytest.raises(ValueError, match="convert the image to 8-bit"):
        prepare_image(image)


def test_16_bit_grey_with_transparency():
    image = Image.fromarray(np.array([[0, 257 * 100]], dtype="uint16"))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=0)
    shown = prepare_image(Image.open(buffer))
    assert [shown.getpixel((x, 0))[0] for x in range(2)] == [255, 100]


@pytest.mark.parametrize(
    "block",
    [
        b"corrupt",  # no TIFF header
        b"Exif\0\0II*\0",  # a header that is cut off
        b"Exif\0\0II*\0" + struct.pack("<LH", 8, 5),  # five entries announced, none there
    ],
)
@pytest.mark.filterwarnings("ignore:Corrupt EXIF data")
def test_a_damaged_exif_block_is_ignored(block):
    image = page()
    image.info["exif"] = block
    for _ in range(2):  # Pillow reports the damage only the first time
        shown = prepare_image(image)
        assert shown.tobytes() == page().tobytes() and "exif" not in shown.info
    assert image.info["exif"] == block


@pytest.mark.parametrize(
    "damaged_entry",
    [
        struct.pack("<HHIi", 0x8769, 9, 1, -1),  # a block of further tags at an impossible position
        struct.pack("<HHIf", 0x0100, 11, 1, float("nan")),  # a width that is not a number
    ],
)
def test_the_rotation_is_used_when_another_exif_tag_is_damaged(damaged_entry):
    rotate = struct.pack("<HHII", 0x0112, 3, 1, 6)
    image = page(width=400)
    image.info["exif"] = b"Exif\0\0II*\0" + struct.pack("<LH", 8, 2) + rotate + damaged_entry + bytes(4)
    assert prepare_image(image).tobytes() == page(width=400).transpose(Image.Transpose.ROTATE_270).tobytes()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_rotation_equals_pillows(orientation):
    image = page(width=400)
    image.getexif()[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", exif=image.getexif())
    expected = ImageOps.exif_transpose(Image.open(buffer))
    shown = prepare_image(Image.open(buffer))
    assert (shown.size, shown.tobytes()) == (expected.size, expected.tobytes())


def test_a_damaged_png_exif_profile_is_ignored():
    image = page()
    image.info["Raw profile type exif"] = "\nexif\n  4\nnot hex"
    assert prepare_image(image).tobytes() == page().tobytes()


def cut_off(format):
    """A picture opened from the first half of its file: the header is fine, the pixel data is not."""
    buffer = io.BytesIO()
    Image.effect_noise((200, 200), 50).convert("RGB").save(buffer, format=format)
    data = buffer.getvalue()
    return Image.open(io.BytesIO(data[: len(data) // 2]))


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
@pytest.mark.parametrize("exif", [None, b"corrupt"])
def test_damaged_pixels_are_an_error_that_names_the_image(format, exif):
    image = cut_off(format)
    if exif:
        image.info["exif"] = exif
    with pytest.raises(OSError, match=r"images\[1\]: .*truncated") as caught:
        GraniteDoclingV2Pipeline(None, None, "500m").transcribe([page(), image])
    assert type(caught.value) is type(caught.value.__cause__) is OSError
    with pytest.raises(OSError, match="truncated"):
        prepare_image(cut_off(format))


@pytest.mark.parametrize("mode", ["1", "L", "P", "CMYK", "RGB", "RGBA", "I;16"])
def test_the_callers_image_is_not_changed(mode):
    image = page().convert("L").convert(mode) if mode == "I;16" else page().convert(mode)
    before = (image.mode, image.size, image.tobytes(), dict(image.info))
    shown = prepare_image(image)
    assert shown.mode == "RGB" and shown is not image
    shown.paste((1, 2, 3), (0, 0, 10, 10))
    assert (image.mode, image.size, image.tobytes(), dict(image.info)) == before


@pytest.mark.parametrize("wrong", [None, "page.png", b"", np.zeros((4, 4, 3), dtype="uint8")])
def test_other_objects_are_not_images(wrong):
    with pytest.raises(TypeError, match="PIL"):
        prepare_image(wrong)


def test_an_image_without_pixels_is_refused():
    with pytest.raises(ValueError, match="no pixels"):
        prepare_image(Image.new("RGB", (0, 10)))


# --- conversion ---


def test_result_contract(tiny):
    r = tiny.convert(page(), max_new_tokens=5)
    assert set(r) == RESULT_KEYS
    assert r["new_tokens"] <= 5 and r["route"] in {"coarse", "fine"} and r["adapted"] is False
    assert r["truncated"] is (r["new_tokens"] == 5 and not r["ended"])
    assert r["prompt"] == "<doclang>" and r["image_size"] == (400, 128)
    assert (r["model_id"], r["model_revision"]) == (VARIANTS["500m"].model_id, VARIANTS["500m"].revision)
    assert tiny.adapter is None and tiny.variant == "500m" and tiny.device == torch.device("cpu")
    assert tiny.convert(page(), max_new_tokens=5, use_adapter=False) == r


def test_batch_equals_single(tiny):
    images = [page(width=400), page(width=1600), page(width=900, text="deux")]
    batched = tiny.transcribe(images, max_new_tokens=8, batch_size=2)
    assert batched == tiny.transcribe(images, max_new_tokens=8, batch_size=1)
    assert [r["image_size"][0] for r in batched] == [400, 1600, 900]
    assert {r["prompt"] for r in batched} == {"<doclang> [<ocr>]"}
    assert len({r["doclang"] for r in batched}) == 3  # the output depends on the image


def test_a_batch_may_mix_routes(tiny, monkeypatch):
    images = [page(width=400), page(width=1600)]
    scores = [router_score(tiny, image) for image in images]
    assert scores[0] != scores[1]
    monkeypatch.setattr(tiny.model.config, "density_router_threshold", sum(scores) / 2)
    batched = tiny.convert_batch(images, max_new_tokens=8, batch_size=2)
    assert [r["route"] for r in batched] == ["fine" if s > sum(scores) / 2 else "coarse" for s in scores]
    assert {r["route"] for r in batched} == {"coarse", "fine"}
    assert batched == [tiny.convert(image, max_new_tokens=8) for image in images]


@pytest.mark.parametrize("route", ["coarse", "fine"])
def test_each_route_equals_the_model_cards_recipe(tiny, monkeypatch, route):
    """The random router may always pick one route, so its threshold is set to pick each."""
    monkeypatch.setattr(tiny.model.config, "density_router_threshold", 0.0 if route == "fine" else 1.0)
    image = page(width=1600)
    fine, prompt_ids, tokens = card_tokens(tiny, image, "<doclang>", 12)
    encoded = encode(tiny.model, tiny.processor, image, "<doclang>")
    assert fine is encoded.fine is (route == "fine")
    assert encoded.input_ids.tolist() == prompt_ids
    result = tiny.convert(image, max_new_tokens=12)
    assert result["route"] == route and result["new_tokens"] == len(tokens)
    assert result["doclang"] == tiny.processor.decode(tokens, skip_special_tokens=False).rstrip()
    assert tiny.convert(image, route=route, max_new_tokens=12) == result


def test_forced_routes_differ(tiny):
    coarse, fine = (tiny.convert(page(), route=route, max_new_tokens=8) for route in ("coarse", "fine"))
    assert (coarse["route"], fine["route"]) == ("coarse", "fine")
    assert coarse["doclang"] != fine["doclang"]


@pytest.mark.parametrize("route", [True, False, None, "dense"])
def test_encode_refuses_unknown_routes(tiny, route):
    with pytest.raises(ValueError, match="route"):
        encode(tiny.model, tiny.processor, page(), "<doclang>", route)


@pytest.mark.parametrize("route", ["coarse", "fine"])
def test_encode_refuses_to_force_a_route_without_a_router(tiny_2b, route):
    with pytest.raises(ValueError, match="cannot be forced"):
        encode(tiny_2b.model, tiny_2b.processor, page(), "<doclang>", route)


def test_conversion_runs_in_eval_mode(tiny, monkeypatch):
    modes = []

    def recording_encode(model, *args):
        modes.append(model.training)
        return encode(model, *args)

    monkeypatch.setattr(pipeline, "encode", recording_encode)
    tiny.model.train()
    try:
        tiny.convert(page(), max_new_tokens=1)
        assert modes == [False] and not any(module.training for module in tiny.model.modules())
    finally:
        tiny.model.eval()


def test_2b_always_takes_the_coarse_route(tiny_2b):
    image = page(width=1600)
    result = tiny_2b.convert(image, max_new_tokens=8)
    fine, _, tokens = card_tokens(tiny_2b, image, "<doclang>", 8)
    assert result["route"] == "coarse" and not fine
    assert result["doclang"] == tiny_2b.processor.decode(tokens, skip_special_tokens=False).rstrip()
    assert result["model_id"] == VARIANTS["2b"].model_id
    with pytest.raises(ValueError, match="route"):
        tiny_2b.convert(image, route="fine")


def test_rows_are_cut_at_their_first_end_token(tiny, monkeypatch):
    """Four rows: ended early and padded, ended on the last token of the budget, cut off, and empty."""
    tokenizer = tiny.processor.tokenizer
    eos, pad = tokenizer.eos_token_id, tiny.model.config.pad_token_id
    a, b, c = tokenizer("a b c", add_special_tokens=False)["input_ids"][:3]
    rows = torch.tensor([[a, eos, pad], [a, b, eos], [a, b, c], [eos, pad, pad]])
    monkeypatch.setattr(tiny.model, "generate", lambda input_ids, **_: torch.cat([input_ids, rows], dim=1))
    results = tiny.convert_batch([page()] * 4, max_new_tokens=3, batch_size=4)
    assert [r["doclang"] for r in results] == ["a", "a b", "a b c", ""]
    assert [r["new_tokens"] for r in results] == [1, 2, 3, 0]
    assert [r["ended"] for r in results] == [True, True, False, True]
    assert [r["truncated"] for r in results] == [False, False, True, False]


def test_features_are_held_for_one_batch_only(tiny, monkeypatch):
    items, most = [], 0

    def recording_encode(*args, **kwargs):
        nonlocal most
        encoded = encode(*args, **kwargs)
        items.append(weakref.ref(encoded))
        most = max(most, sum(item() is not None for item in items))
        return encoded

    monkeypatch.setattr(pipeline, "encode", recording_encode)
    assert len(tiny.transcribe([page()] * 5, max_new_tokens=1, batch_size=2)) == 5
    assert len(items) == 5 and most == 2


def test_export(tiny, tmp_path):
    result = {"doclang": "<doclang><text>Le 4 mai</text></doclang>", "truncated": False}
    paths = tiny.export(result, tmp_path / "page")
    assert set(paths) == {"md", "html", "json"} and "Le 4 mai" in paths["md"].read_text("utf-8")
    with pytest.raises(DocLangParseError, match="token budget"):
        tiny.export(result | {"truncated": True}, tmp_path / "cut")
    assert not list(tmp_path.glob("cut*"))


# --- loading ---


@pytest.fixture
def snapshot(tiny, tmp_path):
    """The tiny model as a complete snapshot: bfloat16 weights, as upstream, and the real processor files."""
    root = tmp_path / "snapshot"
    root.mkdir()
    half = {name: value.to(torch.bfloat16) for name, value in tiny.model.state_dict().items()}
    tiny.model.save_pretrained(root, state_dict=half)
    config = (root / "config.json").read_text(encoding="utf-8")
    assert '"dtype": "float32"' in config
    (root / "config.json").write_text(config.replace('"float32"', '"bfloat16"'), encoding="utf-8")
    for name in ("chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(default_weights_dir("500m") / name, root / name)
    files = [
        {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(root.iterdir())
    ]
    variant = VARIANTS["500m"]
    manifest = {"modelId": variant.model_id, "revision": variant.revision, "files": files}
    (root / "dimer-base-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_from_pretrained_loads_a_verified_folder(tiny, snapshot):
    pipe = GraniteDoclingV2Pipeline.from_pretrained(device="cpu", weights_dir=snapshot)
    assert pipe.device == torch.device("cpu") and pipe.variant == "500m" and pipe.adapter is None
    assert not pipe.model.training
    stored = tiny.model.state_dict()
    for name, value in pipe.model.state_dict().items():
        assert value.dtype == torch.float32 and torch.equal(value, stored[name].to(torch.bfloat16).float())
    result = pipe.convert(page(), max_new_tokens=3)
    assert result["new_tokens"] <= 3


def test_default_device(snapshot, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert GraniteDoclingV2Pipeline.from_pretrained(weights_dir=snapshot).device.type == "cpu"


def test_unusable_files_are_refused_before_model_imports(snapshot, forbid_model_imports):
    load = GraniteDoclingV2Pipeline.from_pretrained
    with pytest.raises(ValueError, match="variant"):
        load(weights_dir=snapshot, variant="7b")
    with pytest.raises(ValueError, match="modelId|manifest names"):
        load(weights_dir=snapshot, variant="2b")
    weights = snapshot / "model.safetensors"
    data = weights.read_bytes()
    weights.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="sha256"):
        load(weights_dir=snapshot)
    weights.unlink()
    with pytest.raises(FileNotFoundError, match="allow_download=True"):
        load(weights_dir=snapshot)


def test_missing_files_are_fetched_only_when_allowed(snapshot, monkeypatch):
    weights = snapshot / "model.safetensors"
    kept = weights.rename(snapshot.parent / "kept.safetensors")
    fetched = []

    def fetch(relative, root, variant):
        fetched.append((relative, variant.revision))
        shutil.copyfile(kept, root / relative)

    monkeypatch.setattr(pipeline, "_hub_download", fetch)
    with pytest.raises(FileNotFoundError):
        GraniteDoclingV2Pipeline.from_pretrained(device="cpu", weights_dir=snapshot)
    assert fetched == []
    GraniteDoclingV2Pipeline.from_pretrained(device="cpu", weights_dir=snapshot, allow_download=True)
    assert fetched == [("model.safetensors", VARIANTS["500m"].revision)]
