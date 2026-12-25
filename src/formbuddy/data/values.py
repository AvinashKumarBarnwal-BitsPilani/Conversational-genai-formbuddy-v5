"""Dates and numbers written in different ways, compared as the same value (Day 5, T7 failure analysis).

The same date appears as "23/07/1998", "July 23, 1998", "9-Mar-98", "25 दिसंबर 2026" or, from Whisper, "25, 12, 2026".
These helpers turn every shape into one key, d/m/yy, so that:
  * the made-up-value check (dialogue/manager.py) does not flag a real date the LLM only reformatted (failure V06);
  * validate_entry only checks values the user said or the form shows (agent/react.py guard 7, failures T02/T23);
  * a booking date gets this year, not the year printed on the form (agent/tools.py, failure T19);
  * the evaluation scores "23/07/1998" as a correct read-back of "July 23, 1998" (scripts/run_eval.py).
"""
from __future__ import annotations

import re
from datetime import date

from formbuddy.response.normalize import MONTHS

MONTH_NO = {m.lower(): i + 1 for names in MONTHS.values() for i, m in enumerate(names)}
MONTH_NO.update({m[:3].lower(): i + 1 for i, m in enumerate(MONTHS["en"])})
MONTH_NO.update({"sept": 9, "दिसम्बर": 12, "सितम्बर": 9, "नवम्बर": 11, "अक्तूबर": 10, "फरवरी": 2, "जुलाइ": 7})
_MON = "|".join(sorted(map(re.escape, MONTH_NO), key=len, reverse=True))
_B, _E = r"(?<![\w\u0900-\u097F])", r"(?![\w\u0900-\u097F])"  # word edges that also work for Devanagari

NUMERIC = re.compile(r"\b(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{2,4})\b")               # 23/07/1998, 1998-07-23
DAY_MON = re.compile(rf"{_B}(\d{{1,2}})(?:st|nd|rd|th)?[\s\-]*({_MON})\.?{_E}[\s,\-]*(\d{{2,4}})?", re.I)  # 23 July 1998, 9-Mar-98, 28 दिसंबर
MON_DAY = re.compile(rf"{_B}({_MON})\.?{_E}\s*(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?,?\s*(\d{{4}})?", re.I)   # July 23, 1998
PHONE_LIKE = re.compile(r"\+?\(?\d[\d\s()\-]{5,}\d")                             # +1 (212) 555-0100
COMMAS = re.compile(r"\b(\d{1,2})\s*,\s*(\d{1,2})\s*,\s*(\d{4})\b")                 # Whisper: "25, 12, 2026"


def _key(d: int, m: int, y: int | None) -> str | None:
    """d/m/yy (or d/m when there is no year), None if it is not a real date."""
    try:
        date(2000 if y is None else (y if y >= 100 else 1900 + y), m, d)  # 2000 is a leap year: 29/2 without a year is fine
    except ValueError:
        return None
    return f"{d}/{m}" if y is None else f"{d}/{m}/{y % 100:02d}"


def _found(text: str) -> list[tuple[int, int, int | None, str]]:
    """Every date in the text as (day, month, year or None, the text as written)."""
    t = COMMAS.sub(r"\1/\2/\3", text)
    out = []
    for m in NUMERIC.finditer(t):
        a, b, c = m.groups()
        d, mo, y = (int(c), int(b), int(a)) if len(a) == 4 else (int(a), int(b), int(c))
        out.append((d, mo, y, m.group(0)))
    for m in DAY_MON.finditer(t):
        out.append((int(m.group(1)), MONTH_NO[m.group(2).lower()], int(m.group(3)) if m.group(3) else None, m.group(0).strip()))
    for m in MON_DAY.finditer(t):
        out.append((int(m.group(2)), MONTH_NO[m.group(1).lower()], int(m.group(3)) if m.group(3) else None, m.group(0).strip()))
    return out


def date_keys(text: str) -> set[str]:
    """All dates in the text as d/m/yy keys (plus d/m, so a date said without a year still matches)."""
    keys = set()
    for d, m, y, _ in _found(text):
        k = _key(d, m, y)
        if k:
            keys.update({k, f"{d}/{m}"})
    return keys


def dates_written(text: str) -> list[tuple[str, str]]:
    """(key, text as written) for every real date in the text, e.g. [('23/7/98', '23/07/1998')]."""
    return [(k, w) for d, m, y, w in _found(text) if (k := _key(d, m, y))]


def tidy_asr_dates(text: str) -> str:
    """Whisper writes a spoken date as "25, 12, 2026": make it "25/12/2026" so the validators see a date (failure T25)."""
    return COMMAS.sub(r"\1/\2/\3", text)


WEEKDAYS = [  # Monday = 0; English, Hindi, and Hindi-script English as Whisper writes it ("मंडे को")
    ("monday", "mon", "सोमवार", "मंडे"), ("tuesday", "tue", "मंगलवार", "ट्यूज़डे", "ट्यूसडे"), ("wednesday", "wed", "बुधवार", "वेडनेसडे"),
    ("thursday", "thu", "गुरुवार", "बृहस्पतिवार", "थर्सडे"), ("friday", "fri", "शुक्रवार", "फ्राइडे", "फ़्राइडे"),
    ("saturday", "sat", "शनिवार", "सैटरडे"), ("sunday", "sun", "रविवार", "संडे"),
]
TOMORROW = ("tomorrow", "कल", "kal")


def _words(text: str) -> set[str]:
    """Lower-case words (Devanagari kept whole)."""
    return set(re.findall(r"[\w\u0900-\u097F]+", text.lower()))


def value_supported(value: str, sources: str) -> bool:
    """Is this value one the user said or the form shows? Dates compare by key, other digits by their digit string.

    Values without digits (names, placeholders like <PHONE_1>) are not judged here.
    """
    if "<" in value or not re.search(r"\d", value):
        return True
    keys = date_keys(value)
    if keys:
        with_year = {k for k in keys if k.count("/") == 2}
        # a year in the value must be a year the user/form gave: "25 दिसंबर" checked as 25/12/2023 is a made-up year (T13)
        return bool((with_year or keys) & date_keys(sources))
    digits = re.sub(r"\D", "", value)
    if len(digits) < 3 or digits in re.sub(r"[^\d\s]", "", sources).split():
        return True
    runs = [re.sub(r"\D", "", r) for r in PHONE_LIKE.findall(sources)] + re.findall(r"\d{3,}", sources)
    # same number with or without a country code / spaces: one ends with the other (at least 7 digits shared)
    return any(r and (r == digits or (min(len(r), len(digits)) >= 7 and (r.endswith(digits) or digits.endswith(r)))) for r in runs)


def user_date(utterance: str, today: date) -> str | None:
    """The date the user names, as YYYY-MM-DD. Without a year: the next such date from today ("28 December" -> 2026-12-28).

    Also weekdays ("Monday", "मंडे को", "सोमवार": the next one, today included) and "tomorrow" / "कल" (re-run, turn T28:
    "helpdesk slot चाहिए मंडे को" was booked for Thursday 24 December).
    """
    for d, m, y, _ in _found(utterance):
        if y is None:
            try:
                cand = date(today.year, m, d)
            except ValueError:
                continue
            return (cand if cand >= today else date(today.year + 1, m, d)).isoformat()
        try:
            return date(y if y >= 100 else 2000 + y, m, d).isoformat()
        except ValueError:
            continue
    words = _words(utterance)
    for wd, names in enumerate(WEEKDAYS):
        if words & set(names):
            return date.fromordinal(today.toordinal() + (wd - today.weekday()) % 7).isoformat()
    if words & set(TOMORROW):
        return date.fromordinal(today.toordinal() + 1).isoformat()
    return None
