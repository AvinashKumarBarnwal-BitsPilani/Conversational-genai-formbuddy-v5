"""One perception turn: the voice path and the visual path run in parallel, then merge.

  voice:  audio -> Silero VAD (segments, end-of-turn) -> Whisper (text, hi/en, confidence)
  visual: image -> quality gate -> CLIP triage -> OCR lines -> Qwen2.5-VL describe (fields, boxes snapped to OCR)

A stage that fails its gate stops its own branch and records a repair signal
(R1 low ASR confidence, R2 blurry/dark photo, off-scope image, no speech). Days 3-4 add
the input rail, LLM/ReAct and reply on top of this result.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from formbuddy.perception import asr, image_quality, ocr, triage, vad, vlm
from formbuddy.perception.audio import load_audio
from formbuddy.trace import TurnTrace


@dataclass
class VoiceResult:
    """Voice branch output."""

    vad: vad.VadResult | None = None
    asr: asr.AsrResult | None = None
    repair: str | None = None  # "no_speech" | "low_asr_confidence" | None


@dataclass
class VisualResult:
    """Visual branch output."""

    quality: image_quality.QualityResult | None = None
    triage: triage.TriageResult | None = None
    ocr_lines: list[ocr.OcrLine] = field(default_factory=list)
    description: vlm.VisualDescription | None = None
    repair: str | None = None  # "retake_photo" | "off_scope_image" | None


@dataclass
class PerceptionResult:
    """Both branches + the trace record of the turn."""

    voice: VoiceResult | None = None
    visual: VisualResult | None = None
    repairs: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    tracer: TurnTrace | None = None  # live trace object, so the dialogue layer can add its stages before writing


def voice_branch(wav: np.ndarray, tr: TurnTrace, language: str | None = None) -> VoiceResult:
    """VAD then ASR; stops early when there is no speech."""
    out = VoiceResult()
    t = time.perf_counter()
    out.vad, speech = vad.run(wav)
    tr.stage("vad", out.vad, time.perf_counter() - t)
    if not out.vad.has_speech:
        out.repair = "no_speech"
        return out
    tr.say("ASR: Whisper transcribing ...")
    t = time.perf_counter()
    out.asr = asr.transcribe(speech, language=language)
    tr.stage("asr", out.asr, time.perf_counter() - t)
    if out.asr.low_confidence:
        out.repair = "low_asr_confidence"
    return out


def visual_branch(img: Image.Image, tr: TurnTrace) -> VisualResult:
    """Quality gate + CLIP triage (both always run), then OCR and the VLM only for a usable form.

    Priority of repairs: "not a form" beats "blurry", so a selfie is never answered with
    "please retake the photo" (found when testing a cat photo on Day 2).
    """
    out = VisualResult()
    t = time.perf_counter()
    out.quality = image_quality.assess(img)
    tr.stage("image_quality", out.quality, time.perf_counter() - t)
    t = time.perf_counter()
    out.triage = triage.classify(img)
    tr.stage("clip_triage", out.triage, time.perf_counter() - t)
    if not out.triage.in_scope:
        out.repair = "off_scope_image"
        return out
    if not out.quality.ok:
        out.repair = "retake_photo"
        return out
    t = time.perf_counter()
    out.ocr_lines = ocr.read_lines(img)
    tr.stage("ocr", {"lines": [l.as_dict() for l in out.ocr_lines]}, time.perf_counter() - t)
    tr.say("VLM: reading the form (READ + LOCATE passes; ~5 min on a laptop CPU, ~20-40 s on a T4) ...")
    t = time.perf_counter()
    out.description = vlm.describe(img, out.ocr_lines)
    tr.stage("vlm_describe", out.description, time.perf_counter() - t)
    return out


def perceive_turn(
    audio: str | Path | np.ndarray | None = None,
    image: str | Path | Image.Image | None = None,
    *,
    sr: int | None = None,
    language: str | None = None,
    session_id: str = "dev",
    turn: int = 1,
    run_id: str = "dev",
    write_trace: bool = True,
    verbose: bool = False,
) -> PerceptionResult:
    """Run the perception layer for one user turn (audio and/or image) and log it."""
    tr = TurnTrace(session_id=session_id, turn=turn, run_id=run_id, verbose=verbose)
    tr.say("start: voice and image branches run in parallel")
    tr.inputs = {
        "audio": Path(audio).name if isinstance(audio, (str, Path)) else ("array" if audio is not None else None),
        "image": Path(image).name if isinstance(image, (str, Path)) else ("array" if image is not None else None),
        "language_forced": language,
    }
    res = PerceptionResult()

    wav = load_audio(audio, sr) if audio is not None else None
    img = Image.open(image) if isinstance(image, (str, Path)) else image

    with ThreadPoolExecutor(max_workers=2) as pool:  # voice and vision in parallel (D7: latency)
        fv = pool.submit(voice_branch, wav, tr, language) if wav is not None else None
        fi = pool.submit(visual_branch, img, tr) if img is not None else None
        res.voice = fv.result() if fv else None
        res.visual = fi.result() if fi else None

    for branch in (res.voice, res.visual):
        if branch and branch.repair:
            res.repairs.append(branch.repair)
            tr.event(f"repair:{branch.repair}")
    res.tracer = tr
    res.trace = tr.write() if write_trace else tr.to_dict()
    return res


def free_models() -> None:
    """Drop every cached model (Whisper, VAD, CLIP, VLM, TTS) and return their GPU memory.

    Why: a free Colab T4 has 15 GB. The notebook's demo keeps the VLM (~7.5 GB in fp16) loaded, and Ollama holds
    the 7B LLM (~4.7 GB). The evaluation scripts run in a new process that loads the VLM again, which would not fit.
    The notebook calls this before section 5. The next perception call simply loads the models again.
    """
    import gc

    from formbuddy.response import tts

    for cached in (asr.load_model, vad._model, triage._model, vlm._model, tts._voice):
        cached.cache_clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
