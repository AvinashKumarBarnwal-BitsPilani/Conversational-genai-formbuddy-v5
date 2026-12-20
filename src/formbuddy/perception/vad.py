"""Voice activity detection with Silero VAD v5: where speech starts and ends, and when the turn is over.

Two ways to use it:
  * detect(wav): offline, whole clip -> speech segments (used before ASR to trim silence).
  * end_of_turn(wav): replays the clip in 32 ms chunks like a live mic and reports the moment
    the VAD would declare "user finished speaking" (endpointing latency, a D7 number).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from formbuddy.config import models_config
from formbuddy.perception.audio import SAMPLE_RATE

CHUNK = 512  # Silero v5 frame at 16 kHz = 32 ms


@dataclass
class VadResult:
    """Speech segments (seconds) in a clip plus summary numbers for the trace log."""

    segments: list[tuple[float, float]] = field(default_factory=list)
    clip_s: float = 0.0
    speech_s: float = 0.0
    has_speech: bool = False
    end_of_turn_s: float | None = None  # when streaming VAD declared end-of-turn (None if never)

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)


@lru_cache(maxsize=1)
def _model():
    """Load Silero VAD once, ONNX build (weights ship inside the silero-vad pip package; no download).

    ONNX instead of TorchScript: torch 2.16 removed torch.jit.load, and ONNX Runtime is also faster on CPU.
    """
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=True)


def _settings() -> dict:
    """VAD settings block from configs/models.yaml."""
    return models_config()["vad"]


def detect(wav: np.ndarray) -> VadResult:
    """Find speech segments in a whole 16 kHz clip."""
    import torch
    from silero_vad import get_speech_timestamps

    cfg = _settings()
    ts = get_speech_timestamps(
        torch.from_numpy(wav),
        _model(),
        sampling_rate=SAMPLE_RATE,
        threshold=cfg["threshold"],
        min_silence_duration_ms=cfg["min_silence_ms"],
        speech_pad_ms=cfg["speech_pad_ms"],
        return_seconds=True,
    )
    segs = [(round(t["start"], 2), round(t["end"], 2)) for t in ts]
    return VadResult(
        segments=segs,
        clip_s=round(len(wav) / SAMPLE_RATE, 2),
        speech_s=round(sum(e - s for s, e in segs), 2),
        has_speech=bool(segs),
    )


def end_of_turn(wav: np.ndarray) -> float | None:
    """Stream the clip through Silero's VADIterator; return the time (s) end-of-turn fires, or None.

    End-of-turn = speech was heard, then min_silence_ms of silence. The gap between the last
    spoken word and this moment is the endpointing delay the user waits through.
    """
    import torch
    from silero_vad import VADIterator

    cfg = _settings()
    model = _model()
    model.reset_states()
    it = VADIterator(model, threshold=cfg["threshold"], sampling_rate=SAMPLE_RATE, min_silence_duration_ms=cfg["min_silence_ms"])
    # A live mic keeps recording silence after the user stops; recorded clips end early, so add that silence.
    wav = np.concatenate([wav, np.zeros(int(SAMPLE_RATE * (cfg["min_silence_ms"] / 1000 + 0.5)), dtype=np.float32)])
    heard = False
    for i in range(0, len(wav) - CHUNK + 1, CHUNK):
        ev = it(torch.from_numpy(wav[i : i + CHUNK]), return_seconds=True)
        if ev and "start" in ev:
            heard = True
        if ev and "end" in ev and heard:
            return round((i + CHUNK) / SAMPLE_RATE, 2)  # wall-clock position when "end" was emitted
    return None


def trim_to_speech(wav: np.ndarray, res: VadResult) -> np.ndarray:
    """Keep only the detected speech span (first start .. last end), so ASR never sees long silences."""
    if not res.segments:
        return wav
    s, e = res.segments[0][0], res.segments[-1][1]
    return wav[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)]


def run(wav: np.ndarray) -> tuple[VadResult, np.ndarray]:
    """Full VAD step for one voice turn: segments + end-of-turn time + the trimmed audio for ASR."""
    res = detect(wav)
    res.end_of_turn_s = end_of_turn(wav) if res.has_speech else None
    return res, trim_to_speech(wav, res)
