"""Fast perception tests: pure logic only, no model downloads (run on every `pytest -q`)."""
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from formbuddy.perception import image_quality
from formbuddy.perception.asr import pick_language
from formbuddy.perception.audio import load_audio
from formbuddy.perception.vlm import VisualDescription, VisualField, iou, merge_read_and_located, parse_json, plan_tiles, resized_size, scale_box
from formbuddy.trace import TurnTrace


# ---------------------------------------------------------------- ASR language choice
def test_urdu_score_counts_as_hindi():
    """Spoken Hindi scored as Urdu must still come out as Hindi (Devanagari), not 'ur'."""
    lang, probs, mixed = pick_language({"ur": 0.55, "hi": 0.25, "en": 0.05, "pa": 0.15})
    assert lang == "hi" and probs["hi"] > 0.9 and not mixed


def test_code_mixed_flag():
    """When both hi and en score high, the turn is flagged code-mixed."""
    lang, probs, mixed = pick_language({"hi": 0.6, "en": 0.4})
    assert lang == "hi" and mixed


def test_clear_english():
    """A clearly English clip is English and not code-mixed."""
    assert pick_language({"en": 0.97, "hi": 0.02}) [0::2] == ("en", False)


# ---------------------------------------------------------------- audio
def test_int16_stereo_mic_input_is_normalised_and_resampled():
    """Gradio mic gives int16 stereo at 48 kHz -> float32 mono 16 kHz in [-1, 1]."""
    sr = 48_000
    t = np.linspace(0, 1, sr, endpoint=False)
    tone = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
    wav = load_audio(np.stack([tone, tone], axis=1), sr)
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert abs(len(wav) - 16_000) <= 2 and np.abs(wav).max() <= 1.0


# ---------------------------------------------------------------- image quality
def _text_image(w=760, h=1000) -> Image.Image:
    """Synthetic 'form': black text lines on white, sharp edges like a scan."""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    for i, y in enumerate(range(60, h - 60, 28)):
        d.text((50, y), f"FIELD {i}: DATE 12/10/98  FAX (336) 335-7392  NAME ____________", fill="black")
    return im


def test_sharp_form_passes_quality():
    """A crisp synthetic form passes the blur and brightness gates."""
    assert image_quality.assess(_text_image()).ok


def test_blurry_form_triggers_retake_in_both_languages():
    """A blurred photo fails and gives retake advice in English and Hindi."""
    q = image_quality.assess(_text_image().filter(ImageFilter.GaussianBlur(3)))
    assert q.is_blurry and not q.ok and "retake" in q.advice_en and "फ़ोटो" in q.advice_hi


def test_dark_photo_is_flagged():
    """A very dark photo is flagged as dark."""
    dark = Image.eval(_text_image(), lambda v: v // 6)
    assert image_quality.assess(dark).is_dark


# ---------------------------------------------------------------- VLM geometry + parsing
def test_small_scan_is_one_tile_and_big_photo_is_banded():
    """FUNSD-size scans are not tiled; a big photo is split into overlapping horizontal bands."""
    assert plan_tiles(762, 1000, 1_003_520, 2.0, 0.1) == [(0, 0, 762, 1000)]
    tiles = plan_tiles(1536, 2048, 501_760, 2.0, 0.1)
    assert len(tiles) >= 3
    assert all(t[2] == 1536 for t in tiles) and tiles[0][1] == 0 and tiles[-1][3] == 2048
    assert all(a[3] > b[1] for a, b in zip(tiles, tiles[1:]))  # neighbours overlap


def test_resized_size_respects_token_budget():
    """Qwen's resize keeps multiples of 28 and stays under max_pixels (= visual-token budget)."""
    w, h = resized_size(762, 1000, 501_760)
    assert w % 28 == 0 and h % 28 == 0 and w * h <= 501_760


def test_scale_box_maps_back_to_original_pixels():
    """A box from a 2x-downscaled tile at y-offset 500 maps back to full-image pixels and is clipped."""
    assert scale_box([10, 20, 110, 70], 2.0, 2.0, 0, 500, 760, 2000) == (20, 540, 220, 640)
    assert scale_box([700, 0, 900, 10], 1.0, 1.0, 0, 0, 760, 1000) == (700, 0, 760, 10)
    assert scale_box(None, 1, 1) is None and scale_box([1, 2, "x", 4], 1, 1) is None


def test_iou():
    """IoU of identical, disjoint and half-overlapping boxes."""
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_parse_json_tolerates_fences_and_trailing_commas():
    """Model replies wrapped in ```json fences or with trailing commas still parse; junk gives None."""
    raw = 'Sure!\n```json\n{"fields": [{"label": "DATE:", "value": "12/10/98", "bbox_2d": [1,2,3,4]},],}\n```'
    assert parse_json(raw)["fields"][0]["label"] == "DATE:"
    assert parse_json("no json here") is None


def test_parse_json_list_for_grounding_reply():
    """The LOCATE pass replies with a JSON list in Qwen's grounding format."""
    raw = '```json\n[{"bbox_2d": [89, 274, 183, 288], "label": "TO:"}]\n```'
    assert parse_json(raw, "list")[0]["bbox_2d"] == [89, 274, 183, 288]


def test_merge_pairs_read_values_with_located_boxes():
    """READ gives values, LOCATE gives boxes; fuzzy label match joins them, leftovers keep their source."""
    read = [("DATE:", "12/10/98"), ("FAX NUMBER:", "(336) 335-7392"), ("SIGNATURE", "")]
    located = [("Date", (102, 406, 147, 423)), ("FAX NUMBER", (102, 374, 200, 391)), ("TO:", (102, 345, 129, 359))]
    m = {lab: (val, box, src) for lab, val, box, src in merge_read_and_located(read, located)}
    assert m["DATE:"] == ("12/10/98", (102, 406, 147, 423), "read+locate")
    assert m["FAX NUMBER:"][2] == "read+locate"
    assert m["SIGNATURE"] == ("", None, "read")  # read but not located
    assert m["TO:"] == ("", (102, 345, 129, 359), "locate")  # located but not read


def test_compact_description_carries_evidence_ids():
    """The text handed to the LLM keeps the F-ids so every claim can cite its field."""
    d = VisualDescription(fields=[VisualField("F1", "DATE:", "", (1, 2, 3, 4), None, "date")])
    assert d.compact() == "[F1] DATE: = (blank) (date)"


# ---------------------------------------------------------------- trace log
def test_trace_writes_one_json_line(tmp_path):
    """A turn trace is appended as one valid JSON line with stage latencies and events."""
    tr = TurnTrace(session_id="s1", turn=1, run_id="test")
    tr.stage("image_quality", {"ok": True}, 0.0123)
    tr.event("repair:retake_photo")
    path = tmp_path / "t.jsonl"
    tr.write(path)
    rec = json.loads(path.read_text(encoding="utf-8").strip())
    assert rec["latency_s"]["image_quality"] == 0.012 and rec["events"] == ["repair:retake_photo"]


# ---------------------------------------------------------------- OCR snapping
def test_snap_label_splits_ocr_line_into_label_and_value_boxes():
    """'TO: George Baroody' as one OCR line -> label box on the left part, value box on the rest."""
    from formbuddy.perception.ocr import OcrLine, snap_label

    lines = [OcrLine("TO: George Baroody", (100, 340, 280, 360), 0.95), OcrLine("DATE: 12/10/98", (100, 400, 240, 420), 0.95)]
    label_box, value_box = snap_label("TO:", lines)
    assert label_box[0] == 100 and label_box[2] < 160 and label_box[1:4:2] == (340, 360)
    assert value_box is not None and value_box[0] == label_box[2] and value_box[2] == 280
    assert snap_label("SIGNATURE", lines) is None  # not on the page -> no box


def test_snap_label_prefers_the_copy_nearest_the_vlm_box():
    """A label printed twice: the OCR line closest to the VLM's approximate box wins."""
    from formbuddy.perception.ocr import OcrLine, snap_label

    lines = [OcrLine("DATE:", (100, 100, 150, 115), 0.9), OcrLine("DATE:", (100, 800, 150, 815), 0.9)]
    assert snap_label("DATE:", lines, near=(90, 780, 170, 820))[0][1] == 800
