"""Perception tests that load real models (slow). Skipped unless RUN_MODEL_TESTS=1.

    set RUN_MODEL_TESTS=1 && pytest -q tests/test_perception_models.py      (Windows cmd)
    RUN_MODEL_TESTS=1 pytest -q tests/test_perception_models.py             (bash / Colab)
"""
import os

import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to load models")


def _tts(text: str, lang: str) -> np.ndarray:
    """Synthesise a 16 kHz test utterance with MMS-TTS (padded with 0.5 s silence each side)."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    from formbuddy.config import hf_snapshot

    path = hf_snapshot(f"facebook/mms-tts-{lang}")
    model, tok = VitsModel.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)
    with torch.no_grad():
        wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
    pad = np.zeros(8000, dtype=np.float32)
    return np.concatenate([pad, wav, pad]).astype(np.float32)


def test_vad_finds_no_speech_in_silence():
    """Pure silence: no segments, no end-of-turn, so the voice branch asks the user to speak again."""
    from formbuddy.perception import vad

    res, _ = vad.run(np.zeros(16000 * 2, dtype=np.float32))
    assert not res.has_speech and res.end_of_turn_s is None


@pytest.mark.parametrize("text, tts_lang, want", [("What goes in this box?", "eng", "en"), ("इस बॉक्स में क्या लिखना है?", "hin", "hi")])
def test_voice_turn_detects_language_and_transcribes(text, tts_lang, want):
    """VAD finds the speech and ends the turn; Whisper picks the right language and returns confident words."""
    from formbuddy.perception import asr, vad

    wav = _tts(text, tts_lang)
    v, speech = vad.run(wav)
    assert v.has_speech and v.end_of_turn_s is not None and v.end_of_turn_s > v.segments[-1][1]
    r = asr.transcribe(speech)
    assert r.language == want and r.text and r.words and 0 < r.confidence <= 1


def test_clip_keeps_a_funsd_form_and_refuses_a_blank_photo():
    """A real scanned form is in scope; a flat coloured 'photo' is not."""
    from formbuddy.data.funsd import load_form
    from formbuddy.perception import triage

    form = triage.classify(Image.open(load_form("82092117").image_path))
    assert form.in_scope and form.form_id
    blank = triage.classify(Image.new("RGB", (640, 480), (120, 160, 90)))
    assert not blank.in_scope
