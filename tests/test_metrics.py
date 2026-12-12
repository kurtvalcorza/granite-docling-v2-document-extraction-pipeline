"""Line metrics, the two baselines, and `evaluate` on the tiny model (its text is meaningless)."""

import pytest
from PIL import Image

from granite_docling_v2_document_extraction_pipeline.metrics import (
    constant_baseline,
    edit_distance,
    empty_baseline,
    medoid_transcript,
    normalise_text,
    ocr_metrics,
    word_error_rate,
)
from tiny import tiny_pipeline


def record(i, text, size=(160, 32)):
    return {"id": f"r{i:03d}", "image": Image.new("RGB", size, (i * 17 % 256, 90, 40)), "text": text}


def records(n=12):
    return [record(i, f"ligne numero {i}") for i in range(n)]


def test_normalise_text_collapses_whitespace_only():
    assert normalise_text("  a \t b\n\nC<d> & ") == "a b C<d> &"
    assert normalise_text(12) == "12"


def test_edit_distance_and_ocr_metrics():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert edit_distance("abc", "abc") == 0
    rows = [record(0, "abcd"), record(1, "hello world"), record(2, "x")]
    result = ocr_metrics(["abcd", "hello there world", "yz"], rows)
    assert result["n"] == 3 and result["char_edits"] == 0 + 6 + 2 and result["ref_chars"] == 16
    assert result["cer"] == pytest.approx(8 / 16)
    assert result["cer_macro"] == pytest.approx((0 + 6 / 11 + 2) / 3)
    assert result["wer"] == pytest.approx(2 / 4) and result["exact_match"] == pytest.approx(1 / 3)
    assert result["rows"][2]["cer"] == 2.0  # over-generation: not capped
    assert set(result["definitions"]) == {"cer", "wer", "cer_macro", "wer_macro", "exact_match"}
    with pytest.raises(ValueError, match="same length"):
        ocr_metrics(["a"], rows)
    with pytest.raises(ValueError, match="empty reference"):
        ocr_metrics(["a"], [record(0, " ")])


def test_word_error_rate():
    assert word_error_rate("Le Conseil municipal", "le conseil  municipal") == 0.0
    assert word_error_rate("a b c d", "a x c") == pytest.approx(2 / 4)
    assert word_error_rate("a, b", "a b") == pytest.approx(1 / 2)  # punctuation is kept
    with pytest.raises(ValueError, match="at least one word"):
        word_error_rate("  ", "a")


def test_baselines():
    rows = records(12)
    empty = empty_baseline(rows)
    assert empty["cer"] == 1.0 and empty["wer"] == 1.0 and empty["exact_match"] == 0.0
    assert empty["baseline"].startswith("empty")
    train = [record(i, t) for i, t in enumerate(["abc", "abd", "xyz", "abc"])]
    assert medoid_transcript(train) == "abc"
    constant = constant_baseline(train, rows)
    assert (
        constant["transcript"] == "abc" and constant["cer"] > 0.0 and constant["baseline"].endswith("'abc'")
    )
    with pytest.raises(ValueError, match="no non-empty"):
        medoid_transcript([])


def test_a_transcript_with_markup_characters_is_scored_as_text():
    text = "a < b & c <text>x</text> <loc_5>"
    assert ocr_metrics([text], [record(0, text)])["exact_match"] == 1.0
    assert ocr_metrics(["a b c"], [record(0, text)])["cer"] > 0.0


# --- evaluate, on the tiny model -----------------------------------------------------------------

EVALUATE_KEYS = {"hypotheses", "truncated", "mean_hypothesis_chars", "adapted"}


@pytest.fixture(scope="module")
def tiny():
    return tiny_pipeline()


def test_evaluate_returns_the_metrics_and_four_more_keys(tiny):
    rows = records(3)
    result = tiny.evaluate(rows, batch_size=2, max_new_tokens=4)
    assert set(result) == set(ocr_metrics(["x"], rows[:1])) | EVALUATE_KEYS
    assert result["n"] == 3 and len(result["hypotheses"]) == 3
    assert result["truncated"] == 3  # four tokens are never enough for a page of tiny-model text
    assert result["adapted"] is False
    assert result["mean_hypothesis_chars"] == pytest.approx(result["hyp_chars"] / 3)
    assert [row["id"] for row in result["rows"]] == ["r000", "r001", "r002"]


def test_evaluate_works_from_one_record(tiny):
    assert tiny.evaluate(records(1), max_new_tokens=4)["n"] == 1


def test_the_hypothesis_is_the_text_of_the_conversion(tiny, monkeypatch):
    seen = {}

    def fake_transcribe(images, *, max_new_tokens, batch_size, use_adapter):
        seen.update(
            count=len(images), max_new_tokens=max_new_tokens, batch_size=batch_size, adapter=use_adapter
        )
        return [
            {"text": text, "truncated": i == 0} for i, text in enumerate(["ligne  numero 0", "a < b & c"])
        ]

    monkeypatch.setattr(tiny, "transcribe", fake_transcribe)
    rows = [record(0, "ligne numero 0"), record(1, "a < b & <text>")]
    result = tiny.evaluate(rows, batch_size=3, max_new_tokens=7, use_adapter=False)
    assert seen == {"count": 2, "max_new_tokens": 7, "batch_size": 3, "adapter": False}
    assert result["hypotheses"] == ["ligne  numero 0", "a < b & c"]
    assert result["exact_match"] == 0.5 and result["truncated"] == 1
    assert result["mean_hypothesis_chars"] == (14 + 9) / 2  # whitespace collapsed, as scored


def test_evaluate_defaults_and_adapter_flag(tiny):
    result = tiny.evaluate(records(2), max_new_tokens=2, use_adapter=False)
    assert result["adapted"] is False
    tiny.adapter = {"epoch": 1}
    try:
        assert tiny.evaluate(records(2), max_new_tokens=2)["adapted"] is True
        assert tiny.evaluate(records(2), max_new_tokens=2, use_adapter=False)["adapted"] is False
    finally:
        tiny.adapter = None


def test_evaluate_refuses_bad_records_before_any_model_work(tiny, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the model was called")

    monkeypatch.setattr(tiny, "transcribe", forbidden)
    with pytest.raises(ValueError, match="1..5000"):
        tiny.evaluate([])
    bad = records(3)
    bad[2]["text"] = "  "
    with pytest.raises(ValueError, match=r"records\[2\]"):
        tiny.evaluate(bad)
