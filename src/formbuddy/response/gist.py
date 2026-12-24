"""'Speak the gist, show the details': at most two short sentences are spoken; everything else goes to the screen."""
from __future__ import annotations

import re

MAX_SENTENCES = 2
MAX_WORDS = 30  # per spoken reply; long sentences are cut at a comma

ACK = {  # said immediately while the slow models work (rubric: "Got your photo, checking…")
    "image": {"en": "Got your form, checking it now.", "hi": "आपका फ़ॉर्म मिल गया, अभी देख रहा हूँ।"},
    "voice": {"en": "One moment.", "hi": "एक पल।"},
}

# no split after a bare list number ("1. Fax:  2. TO:"): that is one numbered list, not sentences "1." / "2."
_SENT = re.compile(r"(?<=[.!?।])(?<!\s\d\.)(?<!\s\d\d\.)\s+")


def sentences(text: str) -> list[str]:
    """Split text into sentences (English . ! ? and the Hindi danda ।)."""
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def split_gist(speak: str, show: list[str]) -> tuple[str, list[str]]:
    """Return (spoken gist of <= 2 sentences / <= 30 words, screen lines incl. the sentences that were not spoken)."""
    sents = sentences(speak)
    gist, rest = sents[:MAX_SENTENCES], sents[MAX_SENTENCES:]
    words = " ".join(gist).split()
    if len(words) > MAX_WORDS:  # one very long sentence: keep the first clause(s) up to the word budget
        cut = " ".join(words[:MAX_WORDS])
        cut = cut[: cut.rfind(",")] if "," in cut else cut
        gist, rest = [cut.rstrip(",") + ("।" if re.search(r"[ऀ-ॿ]", cut) else ".")], [" ".join(sents)] + rest
    screen = [*rest, *[s for s in show if s not in rest]]
    return " ".join(gist), screen


def ack(kind: str, lang: str) -> str:
    """Immediate acknowledgement for an incoming image or voice turn."""
    return ACK[kind]["hi" if lang == "hi" else "en"]
