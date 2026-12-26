"""PII redaction with a per-conversation vault (regex + NER + form structure).

What counts as PII here: person names, phone/fax numbers, e-mail addresses, Aadhaar (12 digits),
PAN (ABCDE1234F), card numbers (13-19 digits, Luhn-valid), and street addresses read from address fields.

How it is detected (three layers, because each misses things the others catch):
  1. regex        numbers and IDs (phone, Aadhaar, PAN, card, e-mail)
  2. structure    the VALUE of every form field whose type is person_name / phone / fax / email / address
                  (FUNSD shows real names; the field type tells us without guessing)
  3. NER          spaCy en_core_web_sm PERSON entities + "my name is ..." / "मेरा नाम ... है" patterns
Where it runs (architecture: PII redaction points):
  #1 input  : transcript and VLM/OCR read-out, before the LLM sees them
  #2 output : tool results given back to the LLM, and the final reply (masked, e.g. "***-7392")
  #3 logs   : every trace record before it is written (trace.redact_for_log)
Vault: each value is replaced by a placeholder like <PHONE_1>. Tools get the real value back
(validate_entry must check the user's actual number), the LLM and the logs never see it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

PII_FIELD_TYPES = {"person_name": "NAME", "phone": "PHONE", "fax": "PHONE", "email": "EMAIL", "address": "ADDRESS"}

PATTERNS: list[tuple[str, re.Pattern]] = [  # order matters: longer / more specific IDs first
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\d/])(?:\+?\d{1,3}[\s-]?)?\(?\d{2,5}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}(?![\d/])")),
]
NAME_CONTEXT = [
    re.compile(r"(?i)\bmy name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"),
    re.compile(r"मेरा नाम\s+([ऀ-ॿ]+(?:\s+[ऀ-ॿ]+){0,2}?)\s+है"),
    re.compile(r"(?i)\bmera naam\s+([a-z]+(?:\s+[a-z]+){0,2}?)\s+hai\b"),
]
PLACEHOLDER = re.compile(r"<?\b(NAME|PHONE|EMAIL|AADHAAR|PAN|CARD|ADDRESS)_(\d+)\b>?")  # the LLM sometimes drops the < >
NOT_NAMES = {"aadhaar", "aadhar", "pan", "date", "fax", "phone", "note", "sender", "form", "box", "helpdesk", "pin", "signature",
             "number", "to", "from", "subject", "re", "cc", "dear", "sir", "madam"}  # words NER mislabels as PERSON
# evidence ids (VAL-11d717, RULE-date, 1-F4, Q2 ...): NER sometimes tags one as a PERSON, which would show it as "V."
EVIDENCE_ID = re.compile(r"\b(?:VAL|RULE|SLOTS|HD|CMP)-[\w-]+|\b\d+-F\d+\b|\bQ\d+\b")


def _luhn(digits: str) -> bool:
    """Luhn checksum: separates real card numbers from other long digit strings."""
    total, alt = 0, False
    for c in reversed(digits):
        d = int(c)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


@lru_cache(maxsize=1)
def _nlp():
    """spaCy small English pipeline (NER only); None if the model is not installed (regex + structure still work)."""
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    except Exception:
        return None


def mask(kind: str, value: str) -> str:
    """How a PII value is shown back to the user: enough to recognise it, not enough to copy it."""
    digits = re.sub(r"\D", "", value)
    if kind in {"PHONE", "AADHAAR", "CARD"} and len(digits) >= 4:
        return f"***-{digits[-4:]}"
    if kind == "PAN":
        return value[:2] + "*****" + value[-1:]
    if kind == "EMAIL":
        user, _, dom = value.partition("@")
        return f"{user[:1]}***@{dom}"
    if kind == "NAME":
        return " ".join(w[:1] + "." for w in value.split())
    return "[hidden]"


@dataclass
class Vault:
    """Per-conversation map placeholder <-> real value."""

    values: dict[str, tuple[str, str]] = field(default_factory=dict)  # "<PHONE_1>" -> (kind, value)
    counters: dict[str, int] = field(default_factory=dict)

    def put(self, kind: str, value: str) -> str:
        """Placeholder for a value (the same value always gets the same placeholder)."""
        value = value.strip()
        for ph, (k, v) in self.values.items():
            if v == value:
                return ph
        self.counters[kind] = self.counters.get(kind, 0) + 1
        ph = f"<{kind}_{self.counters[kind]}>"
        self.values[ph] = (kind, value)
        return ph

    @staticmethod
    def _key(m: re.Match) -> str:
        """Canonical placeholder for a match, with or without the angle brackets."""
        return f"<{m.group(1)}_{m.group(2)}>"

    def restore(self, text: str) -> str:
        """Put the real values back (only for tool execution)."""
        return PLACEHOLDER.sub(lambda m: self.values.get(self._key(m), (None, m.group(0)))[1], text)

    def unmask_for_user(self, text: str) -> str:
        """Replace placeholders by masked values for the reply the user sees and hears."""
        return PLACEHOLDER.sub(lambda m: mask(*self.values[self._key(m)]) if self._key(m) in self.values else "[hidden]", text)


def _inside(box, area, pad: float = 4.0) -> bool:
    """Is the centre of `box` (x0, y0, x1, y1) inside `area` (with a few pixels of slack)?"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return area[0] - pad <= cx <= area[2] + pad and area[1] - pad <= cy <= area[3] + pad


@dataclass
class Redactor:
    """Detects and replaces PII; one instance (with its vault) per conversation."""

    vault: Vault = field(default_factory=Vault)
    use_ner: bool = True
    found: list[tuple[str, str]] = field(default_factory=list)  # (kind, placeholder) log of detections

    def register_known(self, kind: str, value: str) -> None:
        """Pre-register a value known to be PII (e.g. a person_name field value), so it is caught everywhere."""
        if value and len(value.strip()) >= 3:
            self.vault.put(kind, value)

    def register_form(self, form, ocr_lines=None) -> None:
        """Structure layer: every value of a name/phone/fax/email/address field becomes known PII.

        The OCR lines are used too (Day 5, PII check of the evaluation log): OCR may read the same name a little
        differently from the VLM, so the OCR text after a PII label ("MESSAGE TO: <name>") and any OCR line lying
        inside a PII field's value box is registered as well.
        """
        for f in form.description.fields if form.description else []:
            kind = PII_FIELD_TYPES.get(f.field_type)
            if not kind:
                continue
            if f.value:
                self.register_known(kind, f.value)
            lab = re.sub(r"[\s:.]+$", "", f.label or "").strip()
            for line in ocr_lines or []:
                text = line.text.strip()
                if lab and text.lower().startswith(lab.lower()):
                    rest = text[len(lab):].lstrip(" :.-")
                    if len(rest) >= 3:
                        self.register_known(kind, rest)
                elif f.value_bbox and _inside(line.box, f.value_bbox):
                    self.register_known(kind, text)

    def redact(self, text: str) -> str:
        """Replace every PII value in `text` by its vault placeholder."""
        if not text:
            return text
        out = text
        for ph, (_, v) in sorted(self.vault.values.items(), key=lambda kv: -len(kv[1][1])):  # known values first
            # case-insensitive: a tool may return the name in capitals ("GEORGE BAROODY"); NER skips all-caps text
            out = re.sub(re.escape(v), ph, out, flags=re.I)
        for kind, pat in PATTERNS:
            def sub(m: re.Match, kind=kind) -> str:
                """Replace one regex hit unless it is a placeholder, a date or a non-Luhn card number."""
                val = m.group(0)
                if kind == "CARD" and not _luhn(re.sub(r"\D", "", val)):
                    return val
                if kind == "PHONE" and len(re.sub(r"\D", "", val)) < 7:
                    return val
                ph = self.vault.put(kind, val)
                self.found.append((kind, ph))
                return ph
            out = pat.sub(sub, out)
        for pat in NAME_CONTEXT:
            for m in pat.finditer(out):
                name = m.group(1)
                if not PLACEHOLDER.search(name):
                    out = out.replace(name, self.vault.put("NAME", name))
        if self.use_ner and _nlp() is not None and re.search(r"[A-Za-z]", out):
            for ent in _nlp()(out).ents:
                if (ent.label_ == "PERSON" and not PLACEHOLDER.search(ent.text) and not EVIDENCE_ID.search(ent.text)
                        and len(ent.text) > 2 and ent.text.upper() != ent.text
                        and not any(w.lower().strip(".:") in NOT_NAMES for w in ent.text.split())):
                    out = out.replace(ent.text, self.vault.put("NAME", ent.text))
        return out

    def new_pii(self, text: str) -> list[str]:
        """PII values in `text` that the vault does NOT already hold: in an LLM answer these can only be invented,
        because the LLM is only ever shown placeholders."""
        before = set(self.vault.values)
        self.redact(text)
        added = [self.vault.values[p][1] for p in self.vault.values if p not in before]
        for p in [p for p in self.vault.values if p not in before]:  # do not keep invented values as real PII
            del self.vault.values[p]
        return added

    def redact_obj(self, obj):
        """Recursively redact every string inside dicts/lists (for tool results and trace records)."""
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            keep = {"record_id", "date", "time", "free", "next_free_date", "booking_ref", "turn_id", "started_at", "field_type"}
            return {k: (v if k in keep else self.redact_obj(v)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.redact_obj(v) for v in obj)
        return obj


# Extra pass for LOGS only (Day 8, PII check of the D4 trace log). The live redactor leaves these alone on purpose
# ("12/10/98" is a date, "PHONE NUMBER" is a label), but a log is read only by people, so it may over-redact:
#  - phones written as 800/424-9876 or as 7 digits (545-2934), e.g. contact lines that OCR read as field labels;
#  - names NER misses: all-caps ("CAROL DOKTORSKI") or in a long OCR line ("Call Connie Drath or ...").
LOG_PHONES = [re.compile(r"(?<!\d)\d{3}/\d{3}-\d{4}(?!\d)"), re.compile(r"(?<![\d/-])\d{3}-\d{4}(?![\d/-])")]
LOG_NOT_NAMES = {"shipped", "via", "handling", "requirements", "article", "receipt", "shown", "below", "above", "store", "superior",
                 "convenience", "quarterly", "address", "court", "company", "office", "street", "service", "worldwide", "notice"}
NAME_SPAN = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z]\.\s*)?(?:[A-Z][a-z]+|[A-Z]{2,})){1,3}\b")


def log_redact_text(text: str) -> str:
    """Stricter redaction of one log string: extra phone shapes -> [PHONE], 2-3 word names NER confirms -> [NAME]."""
    if not text:
        return text
    for pat in LOG_PHONES:
        text = pat.sub("[PHONE]", text)
    nlp = _nlp()
    if nlp is None:
        return text

    def is_name(words: list[str]) -> bool:
        """NER, run on these words alone in title case, calls all of them one PERSON (and none is a label word)."""
        if any(w.lower().strip(".:,") in NOT_NAMES | LOG_NOT_NAMES for w in words):
            return False
        cand = " ".join(words).title()
        ents = nlp(cand).ents
        return len(ents) == 1 and ents[0].label_ == "PERSON" and ents[0].text == cand

    def name(m: re.Match) -> str:
        """In a capitalised run of words, replace the longest 2-3 word piece NER confirms as a name ("Call Connie Drath")."""
        span = m.group(0)
        if PLACEHOLDER.search(span) or m.string[m.end():m.end() + 1] == ":":   # "SHIPPED VIA:" is a field label
            return span
        words = span.split()
        for n in range(len(words), 1, -1):
            for i in range(len(words) - n + 1):
                if is_name(words[i:i + n]):
                    return " ".join(words[:i] + ["[NAME]"] + words[i + n:])
        return span

    return NAME_SPAN.sub(name, text)


def _log_pass(obj):
    """Apply log_redact_text to every string of a (redacted) record, except ids, dates and times."""
    if isinstance(obj, str):
        return log_redact_text(obj)
    if isinstance(obj, dict):
        keep = {"record_id", "date", "time", "free", "next_free_date", "booking_ref", "turn_id", "started_at", "field_type"}
        return {k: (v if k in keep else _log_pass(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_log_pass(v) for v in obj)
    return obj


def scrub(obj, redactor: Redactor | None = None):
    """Redact any object for logging: the conversation's redactor (or a fresh one: regex + NER), then the stricter log pass."""
    return _log_pass((redactor or Redactor()).redact_obj(obj))
