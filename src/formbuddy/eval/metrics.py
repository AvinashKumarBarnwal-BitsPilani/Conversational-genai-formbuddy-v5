"""Evaluation metrics (T7): WER with script + number normalisation, and 95% confidence intervals.

WER normalisation, per language group:
  en  lower-case, punctuation off, numbers -> words ("25th" -> "twenty fifth", "2026" -> "two thousand twenty six")
  hi  the same, plus Devanagari spelling variants unified (nukta, chandrabindu) and digits -> Hindi words
  cm  code-mixed: Whisper writes Hinglish in Devanagari ("डेट वाला बॉक्स") while the reference is Latin
      ("DATE wala box"), so BOTH sides go to a Latin consonant skeleton ("dt vl bks") before comparing.
      Without this, the code-mixed WER (1.79) counts correct words in the other script as errors.
The raw WER (only lower-case + punctuation) is reported next to it, so the effect is visible.

Confidence intervals: percentile bootstrap (2,000 resamples, fixed seed) for WER and means, Wilson for proportions.
"""
from __future__ import annotations

import math
import random
import re

from num2words import num2words
from rapidfuzz.distance import Levenshtein

from formbuddy.response.normalize import hi_number

SEED = 613


def _numbers_en(text: str) -> str:
    """'25th' -> 'twenty fifth', '2026' -> 'two thousand twenty six' (no 'and', no hyphens)."""
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: num2words(int(m.group(1)), to="ordinal"), text)
    text = re.sub(r"\d+", lambda m: num2words(int(m.group(0))), text)
    return re.sub(r"\band\b", " ", text.replace("-", " ").replace(",", " "))


def _numbers_hi(text: str) -> str:
    """Digits -> Hindi words ('25' -> 'पच्चीस')."""
    return re.sub(r"\d+", lambda m: hi_number(int(m.group(0))), text)


def _devanagari_variants(text: str) -> str:
    """One spelling for common variants: nukta dropped (फ़ -> फ), chandrabindu -> anusvara (हाँ -> हां)."""
    return text.replace("़", "").replace("ँ", "ं")


def _skeleton(word: str) -> str:
    """Latin consonant skeleton of one word in either script: 'डेट' / 'DATE' -> 'dt', 'बॉक्स' / 'box' -> 'bks'."""
    if re.search(r"[ऀ-ॿ]", word):
        from indic_transliteration import sanscript

        word = sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS).replace("M", "n")
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    for a, b in (("ph", "f"), ("x", "ks"), ("w", "v"), ("z", "j"), ("q", "k"), ("c", "k")):
        w = w.replace(a, b)
    w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters
    return (w[:1] + re.sub(r"[aeiouhy]", "", w[1:])) if w else w


def words(text: str, group: str | None = None) -> list[str]:
    """Normalised word list for WER. group None = raw (lower-case + punctuation only)."""
    t = text.lower().replace("।", " ")
    if group == "en":
        t = _numbers_en(t)
    elif group == "hi":
        t = _numbers_hi(_devanagari_variants(t))
    elif group == "cm":
        t = _devanagari_variants(t)
    # NOTE: Python's \w does not match Devanagari vowel signs (matras), so "[^\w\s]" would cut "पच्चीस" into
    # "पच", "च", "स". Keep the whole Devanagari block explicitly.
    t = re.sub(r"[^\w\s\u0900-\u0963\u0966-\u097F]", " ", t)
    toks = t.split()
    if group == "cm":
        toks = [s for s in (_skeleton(w) for w in toks) if s]
    return toks


def wer_counts(ref: str, hyp: str, group: str | None = None) -> tuple[int, int]:
    """(word edits, reference words) for one utterance; summed over clips for corpus WER."""
    r, h = words(ref, group), words(hyp, group)
    return Levenshtein.distance(r, h), len(r)


def corpus_wer(pairs: list[tuple[int, int]]) -> float | None:
    """Corpus WER from per-clip (edits, words) pairs."""
    n = sum(w for _, w in pairs)
    return round(sum(e for e, _ in pairs) / n, 3) if n else None


def bootstrap_ci(items: list, stat, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI of stat(sample) over resamples of items (clips or turns)."""
    if not items:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    vals = sorted(stat([items[rng.randrange(len(items))] for _ in items]) for _ in range(n))
    return round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n) - 1], 3)


def paired_bootstrap_diff(a: list, b: list, stat, n: int = 2000, seed: int = SEED) -> dict:
    """Difference stat(b) - stat(a) over the SAME items (paired), its 95% CI and whether the CI excludes 0."""
    assert len(a) == len(b)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(len(a)) for _ in a]
        diffs.append(stat([b[i] for i in idx]) - stat([a[i] for i in idx]))
    diffs.sort()
    lo, hi = diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]
    return {"diff": round(stat(b) - stat(a), 3), "ci95": [round(lo, 3), round(hi, 3)], "significant": not (lo <= 0 <= hi)}


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (better than +-1.96*se for small n)."""
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def rate(flags: list[bool]) -> dict:
    """Proportion with its Wilson 95% CI: {'value', 'k', 'n', 'ci95'}."""
    k, n = sum(bool(f) for f in flags), len(flags)
    return {"value": round(k / n, 3) if n else None, "k": k, "n": n, "ci95": list(wilson(k, n))}
