"""Text -> speakable text for TTS, in Hindi or English ("numbers and currency normalised").

  25/12/2026      en "twenty-fifth December twenty twenty-six"   hi "पच्चीस दिसंबर दो हज़ार छब्बीस"
  25/13/2026      (not a real date) read as three numbers
  11:00, 14:30    en "eleven a m", "two thirty p m"           hi "सुबह ग्यारह बजे", "दोपहर दो बजकर तीस मिनट"
  ₹2,500 / Rs 2500 en "two thousand five hundred rupees"        hi "दो हज़ार पाँच सौ रुपये"
  (336) 335-7392  digit by digit                                  "तीन तीन छह, ..."
  DD/MM/YYYY      en "day, month, year"                          hi "दिन, महीना, साल"
Citations like [1-F4][RULE-date] are removed (they are shown on screen, never spoken).
Hindi speech: common English form words are swapped for their Devanagari spelling ("DATE" -> "डेट"),
because the Hindi TTS voice only reads Devanagari.
num2words has no Hindi, so Hindi numbers use the table below (1-99 are irregular) + सौ/हज़ार/लाख/करोड़.
"""
from __future__ import annotations

import re
from datetime import date

from num2words import num2words

HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
    "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस "
    "इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
    "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी "
    "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(HI_0_99) == 100

MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
    "hi": ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"],
}
LOANWORDS_HI = {  # English words that appear in Hindi replies -> Devanagari spelling the Hindi voice can read
    "date": "डेट", "fax": "फ़ैक्स", "phone": "फ़ोन", "number": "नंबर", "no": "नंबर", "box": "बॉक्स", "form": "फ़ॉर्म",
    "helpdesk": "हेल्पडेस्क", "help": "हेल्प", "desk": "डेस्क", "slot": "स्लॉट", "signature": "सिग्नेचर", "name": "नेम",
    "email": "ईमेल", "pin": "पिन", "code": "कोड", "sheet": "शीट", "cover": "कवर", "pages": "पेज", "page": "पेज",
    "to": "टू", "from": "फ़्रॉम", "address": "एड्रेस", "subject": "सब्जेक्ट", "of": "ऑफ़", "including": "इन्क्लूडिंग",
    "special": "स्पेशल", "instructions": "इंस्ट्रक्शंस", "sender": "सेंडर", "total": "टोटल", "amount": "अमाउंट", "ok": "ओके",
}
DIGIT = {"en": "zero one two three four five six seven eight nine".split(), "hi": HI_0_99[:10]}


def hi_number(n: int) -> str:
    """Integer -> Hindi words in the Indian system (सौ, हज़ार, लाख, करोड़)."""
    if n < 0:
        return "माइनस " + hi_number(-n)
    if n < 100:
        return HI_0_99[n]
    parts = []
    for size, word in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= size:
            parts.append(f"{hi_number(n // size)} {word}")
            n %= size
    if n:
        parts.append(HI_0_99[n])
    return " ".join(parts)


def number(n: int, lang: str) -> str:
    """Integer -> words in the reply language."""
    return hi_number(n) if lang == "hi" else num2words(n, lang="en")


def year(y: int, lang: str) -> str:
    """Year as people say it: 1998 -> 'उन्नीस सौ अट्ठानवे' / 'nineteen ninety-eight'; 2026 -> 'दो हज़ार छब्बीस' / 'twenty twenty-six'."""
    if lang == "hi":
        return f"{HI_0_99[y // 100]} सौ {HI_0_99[y % 100]}".replace(" शून्य", "") if 1100 <= y < 2000 else hi_number(y)
    return num2words(y, lang="en", to="year")


def _date(m: re.Match, lang: str) -> str:
    """DD/MM/YYYY or YYYY-MM-DD -> spoken date; impossible dates are read as separate numbers."""
    g = m.groupdict()
    d, mo, y = int(g.get("d") or g.get("d2")), int(g.get("m") or g.get("m2")), int(g.get("y") or g.get("y2"))
    if y < 100:
        y += 1900 if y >= 50 else 2000
    try:
        date(y, mo, d)
    except ValueError:  # e.g. 25/13/2026: read the three numbers, do not invent a month
        return ", ".join(number(x, lang) for x in (d, mo, y))
    if lang == "hi":
        return f"{hi_number(d)} {MONTHS['hi'][mo - 1]} {year(y, 'hi')}"
    return f"{num2words(d, lang='en', to='ordinal')} {MONTHS['en'][mo - 1]} {year(y, 'en')}"


def _time(m: re.Match, lang: str) -> str:
    """HH:MM -> 'eleven a m' / 'सुबह ग्यारह बजे' (12-hour with the part of the day)."""
    h, mi = int(m.group("h")), int(m.group("mi"))
    h12 = h % 12 or 12
    if lang == "hi":
        part = "सुबह" if 4 <= h < 12 else "दोपहर" if h < 16 else "शाम" if h < 20 else "रात"
        return f"{part} {hi_number(h12)} बजे" if mi == 0 else f"{part} {hi_number(h12)} बजकर {hi_number(mi)} मिनट"
    tail = "a m" if h < 12 else "p m"  # spelled out: the English voice reads letters, and no doubled full stop
    return f"{num2words(h12, lang='en')} {tail}" if mi == 0 else f"{num2words(h12, lang='en')} {num2words(mi, lang='en')} {tail}"


def _money(m: re.Match, lang: str) -> str:
    """₹2,500 / Rs. 2500 / $40 -> words + currency."""
    amount = float(m.group("amt").replace(",", ""))
    rupees = m.group("cur").strip().lower() not in {"$", "usd"}
    whole, paise = int(amount), round((amount - int(amount)) * 100)
    if lang == "hi":
        out = f"{hi_number(whole)} {'रुपये' if rupees else 'डॉलर'}"
        return out + (f" {hi_number(paise)} पैसे" if paise else "")
    out = f"{num2words(whole, lang='en')} {'rupees' if rupees else 'dollars'}"
    return out + (f" and {num2words(paise, lang='en')} {'paise' if rupees else 'cents'}" if paise else "")


def _digits(m: re.Match, lang: str) -> str:
    """Phone/fax/reference numbers digit by digit, groups separated by commas."""
    groups = re.findall(r"\d+", m.group(0))
    return ", ".join(" ".join(DIGIT[lang][int(c)] for c in g) for g in groups)


DATE_RE = re.compile(r"\b(?:(?P<d>\d{1,2})\s*[/.\-]\s*(?P<m>\d{1,2})\s*[/.\-]\s*(?P<y>\d{4}|\d{2})|(?P<y2>\d{4})-(?P<m2>\d{2})-(?P<d2>\d{2}))\b")
TIME_RE = re.compile(r"\b(?P<h>[01]?\d|2[0-3]):(?P<mi>[0-5]\d)\b(?:\s*बजे)?")  # "11:00 बजे" -> one बजे
MONEY_RE = re.compile(r"(?P<cur>₹|rs\.?\s*|inr\s*|\$|usd\s*)(?P<amt>\d[\d,]*(?:\.\d{1,2})?)", re.I)
# Indian mobile (98765 43210, +91 ...), Indian landline with STD code ((022) 2345 6789), US style ((336) 335-7392), long digit runs
PHONE_RE = re.compile(r"(?:\+91[\s\-]?)?\b[6-9]\d{4}[\s\-]?\d{5}\b"
                      r"|\(?\b0\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{4}\b"
                      r"|\+?\(?\d{2,4}\)?[\s\-]?\d{3}[\s\-]\d{3,4}\b|\b\d{7,}\b")
CITE_RE = re.compile(r"\s*\[[^\]]*\]")


def speakable(text: str, lang: str) -> str:
    """Make a reply speakable in `lang`: drop citations, expand dates/times/money/phone numbers/numbers into words."""
    t = CITE_RE.sub("", text)
    t = t.replace("DD/MM/YYYY", "दिन, महीना, साल" if lang == "hi" else "day, month, year")
    t = MONEY_RE.sub(lambda m: _money(m, lang), t)
    t = DATE_RE.sub(lambda m: _date(m, lang), t)
    t = TIME_RE.sub(lambda m: _time(m, lang), t)
    t = PHONE_RE.sub(lambda m: _digits(m, lang), t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: num2words(int(m.group(1)), lang="en", to="ordinal") if lang == "en" else hi_number(int(m.group(1))), t)
    t = re.sub(r"\d+", lambda m: number(int(m.group(0)), lang), t)
    t = re.sub(r"[*_#`|<>{}]", " ", t).replace(":", ",")
    if lang == "hi":
        t = re.sub(r"[A-Za-z]+", lambda m: LOANWORDS_HI.get(m.group(0).lower(), m.group(0)), t)
    return re.sub(r"\s+", " ", t).strip(" ,")


def has_latin_leftovers(text: str) -> list[str]:
    """English words still left in a Hindi utterance (the Hindi voice would skip them): used in tests and logs."""
    return re.findall(r"[A-Za-z]+", text)
