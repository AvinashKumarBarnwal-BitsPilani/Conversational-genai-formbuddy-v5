"""Text-to-speech with MMS-TTS (VITS): facebook/mms-tts-hin for Hindi, facebook/mms-tts-eng for English.

The text is normalised first (response/normalize.py), so numbers, dates and money are spoken as words.
A fixed seed makes the voice reproducible (VITS samples noise when generating).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from formbuddy.config import hf_snapshot, profile
from formbuddy.response.normalize import speakable


@dataclass
class Speech:
    """Synthesised audio for one reply."""

    text: str  # the exact (normalised) text that was spoken
    language: str
    sample_rate: int
    audio: np.ndarray  # float32 mono
    latency_s: float

    @property
    def duration_s(self) -> float:
        """Length of the audio in seconds."""
        return len(self.audio) / self.sample_rate


@lru_cache(maxsize=2)
def _voice(lang: str):
    """Load the MMS-TTS model + tokenizer for a language once."""
    from transformers import AutoTokenizer, VitsModel

    path = hf_snapshot(profile()["tts"]["hi" if lang == "hi" else "en"])
    return VitsModel.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)


def synthesize(text: str, lang: str, already_normalised: bool = False) -> Speech:
    """Speak `text` in `lang` ('hi' or 'en'); returns float32 audio at the model's sample rate (16 kHz)."""
    import torch

    t0 = time.perf_counter()
    spoken = text if already_normalised else speakable(text, lang)
    model, tok = _voice("hi" if lang == "hi" else "en")
    inputs = tok(spoken, return_tensors="pt")
    if inputs["input_ids"].shape[1] == 0:  # nothing speakable
        return Speech(spoken, lang, model.config.sampling_rate, np.zeros(1, dtype=np.float32), 0.0)
    torch.manual_seed(613)
    with torch.no_grad():
        wav = model(**inputs).waveform[0].numpy().astype(np.float32)
    return Speech(spoken, lang, model.config.sampling_rate, wav, round(time.perf_counter() - t0, 3))


def save_wav(speech: Speech, path) -> str:
    """Write the speech as a 16-bit WAV file and return the path."""
    import soundfile as sf

    sf.write(str(path), speech.audio, speech.sample_rate, subtype="PCM_16")
    return str(path)
