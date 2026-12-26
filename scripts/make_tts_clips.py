"""Fallback voice clips for a fresh machine (e.g. Colab): synthesise the recording-script sentences with MMS-TTS.

The student's own recordings (data/audio/raw/) are personal data and are not in the public repo. When they are
missing, this writes SYNTHETIC clips with the same ids, so the demo and the evaluation can run end to end.
WER on synthetic speech is NOT the reported WER (that comes from the real recordings, see docs/07-evaluation.md).
Code-mixed lines are spoken by the Hindi voice after a Latin -> Devanagari transliteration (rough, but runnable).

Run:  python scripts/make_tts_clips.py            (only missing clips)
"""
from __future__ import annotations

import re
import sys

from formbuddy.config import DATA_DIR
from formbuddy.response.normalize import speakable
from formbuddy.response.tts import save_wav, synthesize

RAW = DATA_DIR / "audio" / "raw"


def lines() -> dict[str, str]:
    """Clip id -> sentence, from data/audio/recording_script.md."""
    out = {}
    for line in (DATA_DIR / "audio" / "recording_script.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*((?:en|hi|cm)\d\d)\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def to_devanagari(text: str) -> str:
    """Rough Latin -> Devanagari for Hinglish lines (so the Hindi voice can read them)."""
    from indic_transliteration import sanscript

    return " ".join(w if w.isupper() else sanscript.transliterate(w.lower(), sanscript.ITRANS, sanscript.DEVANAGARI) for w in text.split())


def main() -> int:
    """Write a WAV for every clip id that has no recording yet; return how many were made."""
    RAW.mkdir(parents=True, exist_ok=True)
    made = 0
    for cid, text in lines().items():
        if any(RAW.glob(f"{cid}.*")):
            continue
        lang = "en" if cid.startswith("en") else "hi"
        say = to_devanagari(text) if cid.startswith("cm") else text
        save_wav(synthesize(speakable(say, lang), lang, already_normalised=True), RAW / f"{cid}.wav")
        made += 1
        print(f"{cid}: synthetic ({lang}) {say}", flush=True)
    print(f"{made} synthetic clips written to {RAW}")
    return made


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
