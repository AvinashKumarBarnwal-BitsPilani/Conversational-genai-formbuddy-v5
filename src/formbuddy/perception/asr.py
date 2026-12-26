"""Speech-to-text with faster-whisper: language (hi / en / code-mixed), transcript, confidence, word spans.

Language handling (design decision D2):
  * Whisper scores ~100 languages. We keep only the two FormBuddy supports (hi, en) and
    renormalise, because spoken Hindi is often scored as Urdu ("ur"), which would give
    Urdu script. Forcing the winner of {hi, en} keeps Hindi in Devanagari.
  * If the runner-up of {hi, en} still has >= code_mixed_min_prob, the turn is marked code-mixed.
  * The caller may also force a language (UI language selector, or a repair re-try).

Confidence (repair path R1): mean word probability from Whisper (0..1). Below
thresholds.asr_confidence_confirm, the bot asks "Did you say ...?".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from formbuddy.config import device, hf_snapshot, languages, profile, thresholds

SUPPORTED = ("hi", "en")


@dataclass
class Word:
    """One recognised word with its time span (seconds) and probability: the 'transcript span' evidence."""

    text: str
    start: float
    end: float
    prob: float


@dataclass
class AsrResult:
    """Everything the rest of the pipeline (and the trace log) needs from one voice turn."""

    text: str
    language: str  # "hi" or "en"
    language_probs: dict[str, float]  # renormalised over SUPPORTED
    code_mixed: bool
    confidence: float  # mean word probability, 0..1
    low_confidence: bool  # below the repair threshold
    words: list[Word] = field(default_factory=list)
    model: str = ""
    forced_language: bool = False

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)


def preload_cuda12_blas() -> list[str]:
    """Load cuBLAS for CUDA 12 into this process, so faster-whisper's engine can find it. Returns the files loaded.

    Why: CTranslate2 (the engine under faster-whisper) is built for CUDA 12 and opens "libcublas.so.12" on its first
    GPU call. Colab now ships torch for CUDA 13, so that file is not on the machine (error: "Library libcublas.so.12
    is not found or cannot be loaded"). The notebook installs the pip wheel nvidia-cublas-cu12. Loading its .so
    files here with RTLD_GLOBAL registers them under their soname, and CTranslate2's later dlopen("libcublas.so.12")
    gets them. Unlike LD_LIBRARY_PATH, this needs no runtime restart. Linux only; a no-op elsewhere.
    """
    import ctypes
    import glob
    import os
    import site
    import sys

    if not sys.platform.startswith("linux"):
        return []
    roots = [*site.getsitepackages(), site.getusersitepackages()]
    loaded = []
    for name in ("libcublasLt.so.12", "libcublas.so.12"):  # Lt first: libcublas depends on it
        hits = [p for r in roots for p in glob.glob(os.path.join(r, "nvidia", "**", name), recursive=True)]
        if hits:
            try:
                ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                loaded.append(hits[0])
            except OSError:
                pass
    return loaded


@lru_cache(maxsize=2)
def load_model(name: str | None = None):
    """Load a Whisper model once: the profile's (default) or a named size, e.g. for the small-vs-turbo comparison.

    GPU uses the profile's compute type (int8_float16); CPU always uses int8.
    On GPU, one second of silence is encoded right away as a check. If the CUDA libraries still can't be used,
    the model is loaded on the CPU instead, with a printed warning, so a notebook run never stops at ASR.
    """
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS

    cfg = profile()["asr"]
    name = name or cfg["model"]
    path = hf_snapshot(_MODELS[name])
    if device() == "cuda":
        preload_cuda12_blas()
        try:
            model = WhisperModel(path, device="cuda", compute_type=cfg["compute_type"])
            model.detect_language(np.zeros(16000, dtype=np.float32))  # first GPU call: fails here if cuBLAS/cuDNN is missing
            return model
        except (RuntimeError, OSError, ValueError) as e:
            print(f"[asr] Whisper on GPU failed ({e}); using the CPU (int8) instead: slower, same results.")
    return WhisperModel(path, device="cpu", compute_type="int8")


def pick_language(all_probs: dict[str, float]) -> tuple[str, dict[str, float], bool]:
    """Choose hi or en from Whisper's language scores; return (lang, renormalised probs, code_mixed).

    Urdu ("ur") is counted as Hindi: same spoken language, different script.
    """
    p_hi = all_probs.get("hi", 0.0) + all_probs.get("ur", 0.0)
    p_en = all_probs.get("en", 0.0)
    total = (p_hi + p_en) or 1.0
    probs = {"hi": round(p_hi / total, 3), "en": round(p_en / total, 3)}
    lang = max(probs, key=probs.get)
    code_mixed = min(probs.values()) >= thresholds()["code_mixed_min_prob"]
    return lang, probs, code_mixed


def _detect(model, wav: np.ndarray) -> dict[str, float]:
    """Whisper language-ID scores {lang: prob} for the clip (one encoder pass on the first 30 s)."""
    _, _, all_probs = model.detect_language(wav)
    return dict(all_probs)


def transcribe(wav: np.ndarray, language: str | None = None, model_name: str | None = None) -> AsrResult:
    """Transcribe one 16 kHz speech clip. language=None -> detect among hi/en; "hi"/"en" -> force it.

    model_name overrides the profile's Whisper size (used by scripts/compare_asr.py).
    """
    model = load_model(model_name)
    if language:
        if language not in SUPPORTED:
            raise ValueError(f"language must be one of {SUPPORTED}")
        lang, probs, mixed = language, {language: 1.0}, False
    else:
        lang, probs, mixed = pick_language(_detect(model, wav))

    segments, _info = model.transcribe(
        wav,
        language=lang,
        task="transcribe",
        beam_size=5,
        word_timestamps=True,
        vad_filter=False,  # Silero already trimmed the clip
        condition_on_previous_text=False,  # turns are short and independent
        initial_prompt="FormBuddy form help: DATE, FAX, PHONE NUMBER, SIGNATURE, box, फ़ॉर्म, तारीख",
    )
    words: list[Word] = []
    texts: list[str] = []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in seg.words or []:
            words.append(Word(w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 3)))

    conf = round(float(np.mean([w.prob for w in words])), 3) if words else 0.0
    return AsrResult(
        text=" ".join(t for t in texts if t),
        language=lang,
        language_probs=probs,
        code_mixed=mixed,
        confidence=conf,
        low_confidence=conf < thresholds()["asr_confidence_confirm"],
        words=words,
        model=model_name or profile()["asr"]["model"],
        forced_language=bool(language),
    )


def span_text(res: AsrResult, start: float, end: float) -> str:
    """Words heard between start and end seconds: used to cite a transcript span as evidence."""
    return " ".join(w.text for w in res.words if w.start >= start - 0.05 and w.end <= end + 0.05)


def supported_languages() -> tuple[str, ...]:
    """Languages the bot speaks (from config): English + the chosen second language."""
    cfg = languages()
    return (cfg["primary"], cfg["second"])
