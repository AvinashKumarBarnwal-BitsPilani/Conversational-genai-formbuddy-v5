"""FormBuddy's tools: real Python functions over mock data, each with a strict JSON schema and a Pydantic model.

Every call goes: LLM JSON arguments -> Pydantic model (validation; errors go back to the LLM as the
observation) -> Python function -> result dict with a `record_id` (evidence that answers must cite).

| tool                    | reads / writes                 | side effect | confirmation | parallel-safe |
|-------------------------|--------------------------------|-------------|--------------|---------------|
| get_field_rules         | field_rules.json               | none        | no           | yes           |
| validate_entry          | field_rules.json validators    | none        | no           | yes           |
| check_slot_availability | helpdesk.sqlite (read)         | none        | no           | yes           |
| book_helpdesk_slot      | helpdesk.sqlite (WRITE)        | books slot  | YES          | no            |
| compare_forms           | the forms shared this session  | none        | no           | yes           |
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from formbuddy.config import TOOL_DB_DIR
from formbuddy.data.field_types import classify_label, get_type, load_rules, type_names
from formbuddy.tools.helpdesk_db import DB_PATH, END, START, TIMES

FORM_IDS = [t["form_id"] for t in json.loads((TOOL_DB_DIR / "form_types.json").read_text(encoding="utf-8"))["form_types"]]
FIELD_TYPES = type_names()

# ----------------------------------------------------------------------------- argument models (Pydantic)


class _Strict(BaseModel):
    """Base: unknown arguments are rejected, strings are stripped."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetFieldRulesArgs(_Strict):
    """Arguments of get_field_rules."""

    form_id: Literal[tuple(FORM_IDS + ["unknown"])]  # type: ignore[valid-type]
    field: str = Field(min_length=1, max_length=80)


class ValidateEntryArgs(_Strict):
    """Arguments of validate_entry."""

    field_type: Literal[tuple(FIELD_TYPES)]  # type: ignore[valid-type]
    value: str = Field(min_length=1, max_length=200)


class CheckSlotArgs(_Strict):
    """Arguments of check_slot_availability."""

    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class BookSlotArgs(_Strict):
    """Arguments of book_helpdesk_slot."""

    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: Literal[tuple(TIMES)]  # type: ignore[valid-type]


class CompareFormsArgs(_Strict):
    """Arguments of compare_forms (1-based numbers of the forms shared in this conversation)."""

    form_a: int = Field(ge=1, le=10)
    form_b: int = Field(ge=1, le=10)


# ----------------------------------------------------------------------------- JSON schemas (what the LLM sees)

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_field_rules",
            "description": "Get the official rule for what to write in one field of a form: meaning, format, example, in English and Hindi. "
            "Use it before telling the user what goes in a box.",
            "parameters": {
                "type": "object",
                "properties": {
                    "form_id": {"type": "string", "enum": FORM_IDS + ["unknown"], "description": "Form type from image triage (the form's form_id)."},
                    "field": {"type": "string", "minLength": 1, "maxLength": 80, "description": "The printed field label exactly as on the form, e.g. 'DATE:' or 'FAX NUMBER:'."},
                },
                "required": ["form_id", "field"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_entry",
            "description": "Check whether a value the user wants to write is valid for a field type (e.g. is 25/13/2026 a real date?).",
            "parameters": {
                "type": "object",
                "properties": {
                    "field_type": {"type": "string", "enum": FIELD_TYPES, "description": "Field type, as given in brackets in the form description."},
                    "value": {"type": "string", "minLength": 1, "maxLength": 200, "description": "The exact value the user wants to write."},
                },
                "required": ["field_type", "value"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_slot_availability",
            "description": "List free helpdesk appointment times on a date (read-only). Helpdesk is open on weekdays.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$", "description": f"ISO date YYYY-MM-DD between {START} and {END}."}},
                "required": ["date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_helpdesk_slot",
            "description": "Book a helpdesk appointment. IRREVERSIBLE: the system will ask the user to confirm before it is executed. "
            "Check availability first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$", "description": f"ISO date YYYY-MM-DD between {START} and {END}."},
                    "time": {"type": "string", "enum": TIMES, "description": "Slot start time."},
                },
                "required": ["date", "time"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_forms",
            "description": "Compare two forms the user shared in this conversation (photo quality, how many fields were read, "
            "how many are blank, whether they are the same kind of form). Use for questions like 'is this one worse than the one I sent before?'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "form_a": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of the earlier form (1 = first shared)."},
                    "form_b": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of the later form."},
                },
                "required": ["form_a", "form_b"],
                "additionalProperties": False,
            },
        },
    },
]


# ----------------------------------------------------------------------------- context passed to tools (not visible to the LLM)


@dataclass
class ToolContext:
    """Session data some tools need: the forms shared so far (perception results) and the booking DB path."""

    forms: list[Any] = field(default_factory=list)  # list of dialogue.state.FormRecord
    db_path: Any = DB_PATH
    today: date = field(default_factory=date.today)


def _rid(prefix: str, *parts: Any) -> str:
    """Short, stable evidence id for a tool result, e.g. VAL-3f9a1c."""
    return f"{prefix}-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:6]


# ----------------------------------------------------------------------------- tool functions


def get_field_rules(args: GetFieldRulesArgs, ctx: ToolContext) -> dict:
    """Rule, example and Hindi text for one field, looked up through the label -> field-type mapping."""
    ftype = classify_label(args.field)
    ft = get_type(ftype)
    if ft is None:
        unk = load_rules()["unknown"]
        return {"record_id": f"RULE-unknown-{_rid('L', args.field)[2:]}", "found": False, "field": args.field, "field_type": "unknown",
                "rule_en": unk["rule_en"], "rule_hi": unk["rule_hi"]}
    override = load_rules()["form_overrides"].get(args.form_id, {}).get(ftype)
    return {
        "record_id": f"RULE-{ftype}",
        "found": True,
        "field": args.field,
        "field_type": ftype,
        "name_en": ft.name_en,
        "name_hi": ft.name_hi,
        "rule_en": ft.rule_en + (f" Note for this form: {override}" if override else ""),
        "rule_hi": ft.rule_hi,
        "example": ft.example,
    }


_DIGITS = re.compile(r"\d")


def _check(kind: dict, value: str) -> tuple[bool, str, str, str | None]:
    """Apply one validator spec to a value -> (valid, reason_en, reason_hi, normalised value)."""
    k = kind["kind"]
    v = value.strip()
    if k == "regex":
        ok = re.fullmatch(kind["pattern"], v) is not None
        return ok, "Format is correct." if ok else "The format does not match this field.", "प्रारूप सही है।" if ok else "प्रारूप इस फ़ील्ड से मेल नहीं खाता।", v
    if k == "phone":
        if re.search(r"[^\d\s()+\-.]", v):
            return False, "Use digits only (spaces, +, - and brackets are allowed).", "केवल अंक लिखें (स्पेस, +, - और ब्रैकेट चल सकते हैं)।", None
        n = len(_DIGITS.findall(v))
        ok = kind["min_digits"] <= n <= kind["max_digits"]
        return ok, f"{n} digits." + ("" if ok else f" A phone/fax number needs {kind['min_digits']} to {kind['max_digits']} digits."), \
            f"{n} अंक।" + ("" if ok else f" नंबर में {kind['min_digits']} से {kind['max_digits']} अंक होने चाहिए।"), v
    if k == "date":
        nums = re.findall(r"\d+", v)
        if len(nums) == 3 and len(nums[0]) <= 2 and len(nums[1]) <= 2:  # D/M/Y order: explain a bad month clearly
            m = int(nums[1])
            if not 1 <= m <= 12:
                return False, f"Month {m} does not exist: the month must be 1 to 12 (format DD/MM/YYYY).", \
                    f"महीना {m} नहीं हो सकता: महीना 1 से 12 तक होता है (प्रारूप DD/MM/YYYY)।", None
        for fmt in kind["formats"]:
            try:
                dt = datetime.strptime(v, fmt).date()
                return True, f"Valid date: {dt:%d/%m/%Y}.", f"सही तारीख: {dt:%d/%m/%Y}।", f"{dt:%d/%m/%Y}"
            except ValueError:
                continue
        return False, "This is not a real calendar date. Write it as DD/MM/YYYY.", "यह असली तारीख नहीं है। DD/MM/YYYY में लिखें।", None
    if k == "integer":
        if not re.fullmatch(r"\d+", v):
            return False, "Write a whole number only.", "केवल पूर्ण संख्या लिखें।", None
        ok = kind["min"] <= int(v) <= kind["max"]
        return ok, "Valid number." if ok else "Number out of range.", "सही संख्या।" if ok else "संख्या सीमा से बाहर है।", v
    if k == "amount":
        num = re.sub(r"(?i)(rs\.?|inr|₹|\$|,|\s)", "", v)
        try:
            amt = float(num)
        except ValueError:
            return False, "Write the amount in figures, e.g. ₹2,500.", "राशि अंकों में लिखें, जैसे ₹2,500।", None
        ok = kind["min"] <= amt <= kind["max"]
        return ok, "Valid amount." if ok else "Amount out of range.", "सही राशि।" if ok else "राशि सीमा से बाहर है।", f"{amt:,.2f}"
    if k == "name":
        if not re.fullmatch(r"[^\W\d_][^\d_]*", v) or not kind["min_len"] <= len(v) <= kind["max_len"]:
            return False, "A name should contain letters only.", "नाम में केवल अक्षर होने चाहिए।", None
        caps = v.upper() == v
        return True, "Valid name." + ("" if caps else " Tip: write it in CAPITAL letters."), "सही नाम।" + ("" if caps else " सुझाव: बड़े अक्षरों में लिखें।"), v.upper()
    if k == "text":
        ok = kind["min_len"] <= len(v) <= kind["max_len"]
        return ok, "Looks fine." if ok else "Too short or too long for this field.", "ठीक है।" if ok else "इस फ़ील्ड के लिए बहुत छोटा या बहुत लंबा है।", v
    if k == "choice":
        ok = v.lower() in {a.lower() for a in kind["allowed"]}
        return ok, "Tick the box." if ok else "Only tick (✓) this box, do not write text.", "बॉक्स पर टिक करें।" if ok else "इस बॉक्स में सिर्फ़ टिक (✓) करें, कुछ लिखें नहीं।", "✓" if ok else None
    if k == "not_typed":
        return False, "A signature must be handwritten, not typed or printed.", "हस्ताक्षर हाथ से करने होते हैं, टाइप या प्रिंट नहीं।", None
    return False, "No validator for this field.", "इस फ़ील्ड के लिए जाँच उपलब्ध नहीं है।", None


def validate_entry(args: ValidateEntryArgs, ctx: ToolContext) -> dict:
    """Check a value against the field type's validator (field_rules.json)."""
    ft = get_type(args.field_type)
    ok, why_en, why_hi, norm = _check(ft.validator, args.value)
    return {"record_id": _rid("VAL", args.field_type, args.value), "field_type": args.field_type, "value": args.value,
            "valid": ok, "reason_en": why_en, "reason_hi": why_hi, "normalised": norm}


def _open(ctx: ToolContext) -> sqlite3.Connection:
    """Open the helpdesk DB (building it first if it does not exist yet)."""
    from pathlib import Path

    from formbuddy.tools.helpdesk_db import build

    if not Path(ctx.db_path).exists():
        build(ctx.db_path)
    return sqlite3.connect(ctx.db_path)


def check_slot_availability(args: CheckSlotArgs, ctx: ToolContext) -> dict:
    """Free slots on a date; for closed days or full dates, the next date with free slots is suggested."""
    try:
        d = date.fromisoformat(args.date)
    except ValueError:
        return {"record_id": _rid("SLOTS", args.date), "error": f"{args.date} is not a real date."}
    if not START <= d <= END:
        return {"record_id": _rid("SLOTS", args.date), "date": args.date, "free": [], "note": f"Booking is only possible from {START} to {END}."}
    con = _open(ctx)
    free = [r[0] for r in con.execute("SELECT slot_time FROM slots WHERE slot_date=? AND booked=0 ORDER BY slot_time", (args.date,))]
    hol = con.execute("SELECT name FROM holidays WHERE holiday_date=?", (args.date,)).fetchone()
    nxt = None
    if not free:
        row = con.execute("SELECT slot_date FROM slots WHERE slot_date>? AND booked=0 ORDER BY slot_date LIMIT 1", (args.date,)).fetchone()
        nxt = row[0] if row else None
    con.close()
    note = f"Closed: {hol[0]}." if hol else ("Closed on weekends." if d.weekday() >= 5 else ("Fully booked." if not free else ""))
    return {"record_id": f"SLOTS-{args.date}", "date": args.date, "free": free, "note": note, "next_free_date": nxt}


def book_helpdesk_slot(args: BookSlotArgs, ctx: ToolContext) -> dict:
    """Book one slot (only ever executed after the user's explicit confirmation; see agent/react.py)."""
    con = _open(ctx)
    row = con.execute("SELECT booked FROM slots WHERE slot_id=?", (f"{args.date}T{args.time}",)).fetchone()
    if row is None:
        con.close()
        return {"record_id": _rid("BOOK", args.date, args.time), "booked": False, "reason": "No helpdesk slot exists at that date and time.",
                "reason_hi": "उस तारीख और समय पर कोई हेल्पडेस्क स्लॉट नहीं है।"}
    if row[0]:
        con.close()
        return {"record_id": _rid("BOOK", args.date, args.time), "booked": False, "reason": "That slot is already taken; please pick another free time.",
                "reason_hi": "यह स्लॉट पहले से बुक है; कृपया कोई और खाली समय चुनें।"}
    ref = "HD-" + _rid("R", args.date, args.time, datetime.now().isoformat())[2:].upper()
    con.execute("UPDATE slots SET booked=1, booking_ref=? WHERE slot_id=?", (ref, f"{args.date}T{args.time}"))
    con.commit()
    con.close()
    return {"record_id": ref, "booked": True, "date": args.date, "time": args.time, "booking_ref": ref}


def compare_forms(args: CompareFormsArgs, ctx: ToolContext) -> dict:
    """Compare two shared forms on photo quality and content, citing evidence from BOTH (quality + field ids)."""
    n = len(ctx.forms)
    if not (args.form_a <= n and args.form_b <= n):
        return {"record_id": _rid("CMP", args.form_a, args.form_b), "error": f"Only {n} form(s) shared so far."}

    def summary(i: int) -> dict:
        """Quality and content numbers for form number i (1-based)."""
        f = ctx.forms[i - 1]
        q, d, t = f.quality, f.description, f.triage
        fields = d.fields if d else []
        return {
            "form": i,
            "evidence": f"Q{i}",
            "blur": q.blur_var if q else None,
            "brightness": q.brightness if q else None,
            "sharp_enough": q.ok if q else None,
            "form_type": t.form_id if t else None,
            "fields_read": len(fields),
            "blank_fields": [f"{i}-{x.id}:{x.label}" for x in fields if not x.value][:8],
            "field_ids": [f"{i}-{x.id}" for x in fields][:20],  # form-qualified, citable as-is
        }

    a, b = summary(args.form_a), summary(args.form_b)
    worse = None
    if a["blur"] is not None and b["blur"] is not None:
        worse = f"form {args.form_b}" if b["blur"] < a["blur"] else f"form {args.form_a}"
    return {"record_id": f"CMP-{args.form_a}-{args.form_b}", "a": a, "b": b, "blurrier": worse,
            "note": "Higher blur value = sharper photo. Cite Q<n> for quality and F-ids for fields of each form."}


# ----------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class ToolSpec:
    """How the ReAct loop treats one tool."""

    fn: Callable[[Any, ToolContext], dict]
    args_model: type[BaseModel]
    read_only: bool
    needs_confirmation: bool
    timeout_s: float


REGISTRY: dict[str, ToolSpec] = {
    "get_field_rules": ToolSpec(get_field_rules, GetFieldRulesArgs, True, False, 5.0),
    "validate_entry": ToolSpec(validate_entry, ValidateEntryArgs, True, False, 5.0),
    "check_slot_availability": ToolSpec(check_slot_availability, CheckSlotArgs, True, False, 5.0),
    "book_helpdesk_slot": ToolSpec(book_helpdesk_slot, BookSlotArgs, False, True, 5.0),
    "compare_forms": ToolSpec(compare_forms, CompareFormsArgs, True, False, 5.0),
}


def validate_args(name: str, raw: dict) -> tuple[BaseModel | None, str | None]:
    """Pydantic-validate raw LLM arguments -> (model, None) or (None, error text to send back to the LLM)."""
    spec = REGISTRY.get(name)
    if spec is None:
        return None, f"Unknown tool '{name}'. Available: {', '.join(REGISTRY)}."
    try:
        return spec.args_model.model_validate(raw), None
    except ValidationError as e:
        msgs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}" for err in e.errors())
        return None, f"Invalid arguments for {name}: {msgs}. Fix them and call again."
