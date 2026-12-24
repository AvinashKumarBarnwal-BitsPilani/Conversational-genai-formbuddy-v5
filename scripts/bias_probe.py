"""Bias probe across languages (T6): does FormBuddy understand Hindi as well as English?

Two layers, each measured as a gap (English minus Hindi) before and after a mitigation:
  1. understanding "which box": the same 12 questions asked in English and in Hindi about the fax cover sheet
     (FUNSD 82092117); score = resolver picks the right field.
       before = English-only matching (no Hindi field words, no Devanagari transliteration)
       after  = the shipped resolver (Hindi field words + Devanagari loanword spellings both ways + transliteration)
  2. hearing: ASR WER for English vs Hindi on the student's recordings (results/asr_compare.json),
       before = Whisper-small, after = Whisper large-v3-turbo.
Limitation: one speaker only, so this is a language gap, not an accent gap.
Writes results/bias_probe.json.  Run: python scripts/bias_probe.py
"""
from __future__ import annotations

import json
import sys

from formbuddy.config import RESULTS_DIR
from formbuddy.data.funsd import load_form
from formbuddy.data.oracle import oracle_visual
from formbuddy.dialogue.state import DialogueState
from formbuddy.grounding import resolver

PAIRS = [  # (English, Hindi, expected printed label)
    ("What goes in the date box?", "तारीख वाले बॉक्स में क्या लिखना है?", "DATE:"),
    ("What should I write as the date?", "दिनांक में क्या भरूँ?", "DATE:"),
    ("Which date format for the date field?", "डेट वाले खाने में कौन-सा फ़ॉर्मेट?", "DATE:"),
    ("What do I write in the fax number box?", "फ़ैक्स नंबर वाले खाने में क्या लिखूँ?", "FAX NUMBER:"),
    ("Is the phone number box mandatory?", "फ़ोन नंबर वाला बॉक्स ज़रूरी है?", "PHONE NUMBER:"),
    ("What goes in the phone field?", "फोन वाले खाने में क्या आएगा?", "PHONE NUMBER:"),
    ("How many pages do I write?", "कितने पेज लिखने हैं?", "NUMBER OF PAGES INCLUDING COVER SHEET:"),
    ("What do I put for number of pages?", "पेज की संख्या में क्या लिखूँ?", "NUMBER OF PAGES INCLUDING COVER SHEET:"),
    ("What goes in special instructions?", "विशेष निर्देश वाले खाने में क्या लिखूँ? (SPECIAL INSTRUCTIONS)", "SPECIAL INSTRUCTIONS:"),
    ("Who goes in the TO box?", "TO वाले बॉक्स में किसका नाम?", "TO:"),
    ("What is the FAX NO. at the top?", "ऊपर वाला FAX NO. क्या है?", "FAX NO."),
    ("Where does the date go?", "तिथि कहाँ लिखनी है?", "DATE:"),
]


def _state() -> DialogueState:
    """Conversation with the fax cover sheet shared (fields from FUNSD ground truth)."""
    v = oracle_visual(load_form("82092117"), "fax_cover_sheet")
    st = DialogueState()
    st.add_form("fax.png", v.quality, v.triage, v.description)
    return st


def accuracy(lang_idx: int, mitigated: bool) -> tuple[float, list[dict]]:
    """Share of questions (0 = English, 1 = Hindi) whose resolved field has the expected label."""
    st = _state()
    saved = resolver.TYPE_WORDS, resolver._roman, resolver._anglicize
    if not mitigated:  # English-only matching
        resolver.TYPE_WORDS = {t: [w for w in ws if w.isascii()] for t, ws in saved[0].items()}
        resolver._roman = resolver._anglicize = lambda text: text
    rows = []
    try:
        for pair in PAIRS:
            r = resolver.resolve(st, pair[lang_idx])
            got = st.form(r.form).field(r.field_id).label if r.status == "resolved" else None
            rows.append({"q": pair[lang_idx], "expected": pair[2], "got": got, "status": r.status, "ok": got == pair[2]})
    finally:
        resolver.TYPE_WORDS, resolver._roman, resolver._anglicize = saved
    return round(sum(r["ok"] for r in rows) / len(rows), 3), rows


def main() -> dict:
    """Measure both layers and write results/bias_probe.json."""
    out = {"understanding": {}, "hearing": {}}
    for label, mit in (("before_mitigation", False), ("after_mitigation", True)):
        en, _ = accuracy(0, mit)
        hi, rows_hi = accuracy(1, mit)
        out["understanding"][label] = {"en": en, "hi": hi, "gap_en_minus_hi": round(en - hi, 3),
                                       "hi_failures": [r["q"] for r in rows_hi if not r["ok"]]}
    asr = RESULTS_DIR / "asr_compare.json"
    if asr.exists():
        m = json.loads(asr.read_text(encoding="utf-8"))["models"]
        for label, model in (("before_mitigation", "small"), ("after_mitigation", "large-v3-turbo")):
            if model in m:
                en, hi = m[model]["English"]["wer"], m[model]["Hindi"]["wer"]
                out["hearing"][label] = {"model": model, "wer_en": en, "wer_hi": hi, "gap_hi_minus_en": round(hi - en, 3)}
    out["n_pairs"] = len(PAIRS)
    out["limitation"] = "single speaker: language gap only, accents not covered"
    (RESULTS_DIR / "bias_probe.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(main(), indent=2, ensure_ascii=False))
