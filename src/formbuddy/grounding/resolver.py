"""Resolve "this box": map what the user said (and/or tapped) to ONE field box on ONE form.

Order of evidence (first conclusive one wins):
  1. answer to a pending clarification   "2" / "दूसरा" / "number two"
  2. tap (x, y) on the image             box under the finger, else nearest box within 80 px
  3. label named in the utterance        "FAX NUMBER", "DATE वाला box", "देट वाला" (Devanagari transliterated)
  4. field KIND named                    "तारीख" / "phone" -> the form's only field of that type
  5. bare deixis "this box / यह बॉक्स"   the field referred to last on this form, else -> ambiguous
Several equally good candidates for ONE reference -> AMBIGUOUS: numbered boxes + "which one?" (repair R3).
Several DIFFERENT labels named ("FAX NUMBER and PHONE NUMBER") -> MULTIPLE: all of them are meant.
Form selection: "previous / first / पहले वाला / earlier" -> an older form; default = the active form.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from formbuddy.dialogue.state import DialogueState, FormRecord

TAP_RADIUS = 80  # px: a tap this close to a box still counts
NAME_MATCH = 85  # partial-ratio for "label mentioned in the utterance"

# Hindi / Hinglish words for field kinds (the utterance may name the KIND, not the printed label),
# incl. Devanagari loanword spellings Whisper uses for English words ("date" -> डेट / देट)
TYPE_WORDS: dict[str, list[str]] = {
    "date": ["date", "तारीख", "तारिख", "दिनांक", "tarikh", "dinank", "तिथि", "डेट", "देट"],
    "person_name": ["name", "naam", "नाम", "नेम"],
    "phone": ["phone", "फ़ोन", "फोन", "mobile", "मोबाइल", "telephone"],
    "fax": ["fax", "फ़ैक्स", "फैक्स", "facts"],  # "facts" = frequent Whisper mishearing of "fax"
    "signature": ["signature", "sign", "हस्ताक्षर", "साइन", "दस्तख़त", "सिग्नेचर"],
    "address": ["address", "पता", "pata", "एड्रेस", "ऐड्रेस"],
    "postal_code": ["pin", "zip", "पिन", "pincode"],
    "amount": ["amount", "राशि", "रकम", "price", "कीमत", "total", "अमाउंट", "टोटल"],
    "quantity": ["pages", "पेज", "number of", "कितने", "count", "संख्या"],
    "email": ["email", "ईमेल", "mail", "मेल"],
    "time": ["time", "समय", "टाइम"],
    "organisation": ["company", "कंपनी", "organisation", "संस्था", "department", "विभाग"],
    "free_text": ["subject", "विषय", "comments", "टिप्पणी", "remarks", "description", "विवरण"],
}
DEICTIC = ["this box", "this one", "this field", "here", "that box", "yeh box", "is box", "ye box", "isme", "ismein",
           "यह बॉक्स", "ये बॉक्स", "इस बॉक्स", "इसमें", "यहाँ", "यहां", "बोक्स", "बॉक्स", "box", "खाने", "खाना",
           # Whisper's mishearings of a spoken "बॉक्स" (seen in the UI test: "इस पोक्स में क्या लिखना है?")
           "पोक्स", "पॉक्स", "बाक्स", "बक्स", "वॉक्स", "बॉक्‍स"]
EARLIER_FORM = ["previous", "earlier", "before", "first form", "first one", "last form", "old form", "पहले", "पिछल", "pehle", "pichhle", "purana", "पुरान"]
# incl. Whisper's usual spellings of a short spoken number ("तिन" for तीन, "थ्री" for three)
ORDINALS = {1: ["1", "one", "first", "पहला", "पहले वाला", "एक", "pehla", "ek", "वन", "पहले"],
            2: ["2", "two", "second", "दूसरा", "दो", "dusra", "do", "टू", "दुसरा", "दूसरे"],
            3: ["3", "three", "third", "तीसरा", "तीन", "teesra", "teen", "तिन", "थ्री", "तीसरे"],
            4: ["4", "four", "fourth", "चौथा", "चार", "chautha", "char", "फोर", "फ़ोर", "चौथे"],
            5: ["5", "five", "fifth", "पाँचवाँ", "पांच", "पाँच", "paanch", "फाइव", "पांचवा", "पाँचवे"]}


@dataclass
class Resolution:
    """Outcome of resolving the user's reference to a field."""

    status: str  # "resolved" | "multiple" | "ambiguous" | "none"
    form: int | None = None
    field_id: str | None = None  # local id, e.g. "F4"
    candidates: list[tuple[int, str]] = field(default_factory=list)  # (form, field id): choices (ambiguous) or all fields meant (multiple)
    method: str = ""  # clarification | tap | label | type | context | -
    note: str = ""

    @property
    def evidence_id(self) -> str | None:
        """Form-qualified evidence id of the resolved field, e.g. '1-F4'."""
        return f"{self.form}-{self.field_id}" if self.status == "resolved" else None


def _roman(text: str) -> str:
    """Devanagari -> rough Latin (ITRANS, inherent trailing 'a' dropped), so "देट" can match "date"."""
    from indic_transliteration import sanscript

    out = []
    for w in text.split():
        if re.search(r"[ऀ-ॿ]", w):
            w = sanscript.transliterate(w, sanscript.DEVANAGARI, sanscript.ITRANS).lower()
            w = re.sub(r"a\b", "", w) or w
        out.append(w.lower())
    return " ".join(out)


LOANWORDS_EN = {  # Devanagari spellings of English form words -> English, so "फ़ैक्स नंबर" matches the label "FAX NUMBER"
    "फ़ैक्स": "fax", "फैक्स": "fax", "नंबर": "number", "नम्बर": "number", "फ़ोन": "phone", "फोन": "phone", "डेट": "date", "देट": "date",
    "पेज": "pages", "पेजेस": "pages", "सिग्नेचर": "signature", "एड्रेस": "address", "ईमेल": "email", "टोटल": "total", "अमाउंट": "amount",
    "नेम": "name", "सब्जेक्ट": "subject", "कवर": "cover", "शीट": "sheet", "बॉक्स": "box", "बोक्स": "box", "फ़ॉर्म": "form", "फॉर्म": "form",
}


def _anglicize(text: str) -> str:
    """Replace Devanagari loanwords by their English word (bias mitigation for Hindi speakers)."""
    return " ".join(LOANWORDS_EN.get(w, w) for w in text.split())


def _key(s: str) -> str:
    """Lower-case letters/digits only (for fuzzy comparison).

    Python's \\w does not cover Devanagari vowel signs (matras), so the whole Devanagari block is kept
    explicitly; otherwise "तारीख" would be cut into "त र ख".
    """
    return re.sub(r"[^\w\u0900-\u097F]+", " ", s.lower()).strip()


def _has_any(text: str, words: list[str]) -> bool:
    """True if any of the words/phrases occurs in the text as a whole word."""
    t = f" {_key(text)} "
    return any(f" {_key(w)} " in t for w in words)


def pick_form(state: DialogueState, utterance: str) -> FormRecord | None:
    """Which form the user means: an earlier one if they say so, otherwise the active form."""
    if len(state.forms) > 1 and _has_any(utterance, EARLIER_FORM):
        return state.form((state.active_form or len(state.forms)) - 1) or state.forms[0]
    return state.form(state.active_form) or (state.forms[-1] if state.forms else None)


def _choice_number(utterance: str) -> int | None:
    """Number the user picked from a numbered list ("2", "दूसरा", "number two"), if any."""
    for n, words in ORDINALS.items():
        if _has_any(utterance, words):
            return n
    return None


def _by_tap(form: FormRecord, x: float, y: float) -> list[str]:
    """Field ids whose label or value box is under the tap, else the nearest within TAP_RADIUS."""
    fields = [f for f in form.description.fields if f.bbox or f.value_bbox]
    inside = [f.id for f in fields for b in (f.bbox, f.value_bbox) if b and b[0] - 8 <= x <= b[2] + 8 and b[1] - 8 <= y <= b[3] + 8]
    if inside:
        return list(dict.fromkeys(inside))

    def dist(f) -> float:
        """Distance from the tap to the closest edge of the field's label/value box."""
        best = 1e9
        for b in (f.bbox, f.value_bbox):
            if b:
                dx = max(b[0] - x, 0, x - b[2])
                dy = max(b[1] - y, 0, y - b[3])
                best = min(best, (dx * dx + dy * dy) ** 0.5)
        return best

    near = sorted(((dist(f), f.id) for f in fields), key=lambda t: t[0])
    return [near[0][1]] if near and near[0][0] <= TAP_RADIUS else []


def _by_label(form: FormRecord, utterance: str) -> list[str]:
    """Fields whose printed label is mentioned (fuzzy, also after transliterating Devanagari).

    A label contained in a longer matched label is dropped ("Fax:" inside "FAX NUMBER").
    """
    said = f"{_key(utterance)} {_anglicize(_key(utterance))} {_roman(_key(utterance))}"
    hits = []
    for f in form.description.fields:
        lab = _key(f.label)
        if len(lab) < 3:  # "To", "Re": only as a whole word right before box/field/वाला ("the To box"; T7 failure V24)
            if lab and re.search(rf"(?<![\w]){re.escape(lab)}\s+(?:box|field|wala|wale|वाला|वाले|बॉक्स|फ़ील्ड)", _key(utterance)):
                hits.append((lab, f.id))
            continue
        s = fuzz.partial_ratio(lab, said) if len(lab) <= len(said) else 0
        if s >= NAME_MATCH:
            hits.append((lab, f.id))
    keys = {lab for lab, _ in hits}
    return [fid for lab, fid in hits if not any(lab != k and lab in k for k in keys)]


def _label_groups(form: FormRecord, ids: list[str]) -> int:
    """How many DIFFERENT labels the matched ids have (2 copies of 'DATE:' = 1 label)."""
    return len({_key(form.field(i).label) for i in ids})


def _named_types(utterance: str) -> list[str]:
    """Field kinds the user named ("तारीख" / "date" / "देट" -> ['date'])."""
    said = f"{_key(utterance)} {_roman(_key(utterance))}"
    return [t for t, words in TYPE_WORDS.items() if _has_any(said, words)]


def _by_type(form: FormRecord, utterance: str) -> list[str]:
    """Fields of the kind the user named ("तारीख" / "date" / "देट" -> date fields)."""
    hit_types = _named_types(utterance)
    return [f.id for f in form.description.fields if f.field_type in hit_types]


def resolve(state: DialogueState, utterance: str = "", tap: tuple[float, float] | None = None) -> Resolution:
    """Resolve the user's reference to a single field; see the module docstring for the order of evidence."""
    # 1. answer to a numbered clarification
    if state.pending_clarification:
        n = _choice_number(utterance)
        if n and 1 <= n <= len(state.pending_clarification):
            form_no, fid = state.pending_clarification[n - 1]
            return Resolution("resolved", form_no, fid, method="clarification", note=f"user picked option {n}")

    form = pick_form(state, utterance)
    if form is None or not form.description or not form.description.fields:
        return Resolution("none", note="no form with readable fields yet")

    # 2. tap
    if tap is not None:
        ids = _by_tap(form, *tap)
        if len(ids) == 1:
            return Resolution("resolved", form.number, ids[0], method="tap", note=f"tap at {tap}")
        if len(ids) > 1:
            return Resolution("ambiguous", form.number, candidates=[(form.number, i) for i in ids], method="tap")

    # 3. label named, 4. kind named
    for method, ids in (("label", _by_label(form, utterance)), ("type", _by_type(form, utterance))):
        if len(ids) == 1:
            return Resolution("resolved", form.number, ids[0], method=method)
        if method == "label" and len(ids) > 1 and _label_groups(form, ids) == 1:
            # the same label printed twice (sender PHONE and recipient PHONE): the filling rule is the same, so answer
            # for both instead of asking "1. PHONE: 2. PHONE:" (T7 failure V08)
            return Resolution("multiple", form.number, candidates=[(form.number, i) for i in ids[:4]], method=method,
                              note=f"the label '{form.field(ids[0]).label}' is printed {len(ids)} times; the rule is the same for each")
        if method == "label" and len(ids) > 1 and _label_groups(form, ids) == len(ids):
            return Resolution("multiple", form.number, candidates=[(form.number, i) for i in ids[:4]], method=method,
                              note="the user named several different fields")
        if len(ids) > 1:
            return Resolution("ambiguous", form.number, candidates=[(form.number, i) for i in ids[:5]], method=method,
                              note=f"{len(ids)} fields match the {method}")

    # 4b. a kind of box was named but this form has none ("Which box is for the signature?" on a fax sheet):
    #     say so; never fall through to "this box" and reuse the previous box (T7 failure T06)
    named = _named_types(utterance)
    if named:
        return Resolution("none", form.number, method="type", note=f"the user asks for a {' / '.join(named)} box; this form has no such box")

    # 5. bare "this box": reuse the last referenced field on this form, else ask
    if _has_any(utterance, DEICTIC) or not utterance.strip():
        if state.last_field and state.last_field[0] == form.number:
            return Resolution("resolved", form.number, state.last_field[1], method="context", note="same box as before")
        boxed = [f.id for f in form.description.fields if f.bbox][:5]
        return Resolution("ambiguous", form.number, candidates=[(form.number, i) for i in boxed], method="deixis",
                          note="'this box' without a tap or a name")
    return Resolution("none", form.number, note="no field mentioned")
