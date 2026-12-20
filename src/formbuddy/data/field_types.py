"""Map a raw form label (e.g. "FAX NO.:", "Date Received") to a FormBuddy field type.

Rules come from data/tool_db/field_rules.json. Matching is on whole tokens
(so "to" does not hit "total"), multi-word keywords must appear as a
consecutive phrase, and field types are tried in file order: the first hit wins.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from formbuddy.config import TOOL_DB_DIR

_TOKEN = re.compile(r"[a-z0-9$₹]+")


def tokens(text: str) -> list[str]:
    """Lower-case a label and split it into word tokens (punctuation dropped): "FAX NO.:" -> ["fax", "no"]."""
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class FieldType:
    """One field type from field_rules.json: its names (en/hi), match keywords, rule text, example and validator."""

    type: str
    name_en: str
    name_hi: str
    keywords: tuple[tuple[str, ...], ...]
    rule_en: str
    rule_hi: str
    example: str
    validator: dict


@lru_cache(maxsize=1)
def load_rules() -> dict:
    """Read data/tool_db/field_rules.json once and cache it."""
    with open(TOOL_DB_DIR / "field_rules.json", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def field_types() -> tuple[FieldType, ...]:
    """All field types as FieldType objects, in priority order, with keywords pre-tokenised."""
    out = []
    for t in load_rules()["field_types"]:
        out.append(
            FieldType(
                type=t["type"],
                name_en=t["name_en"],
                name_hi=t["name_hi"],
                keywords=tuple(tuple(tokens(k)) for k in t["keywords"] if tokens(k)),
                rule_en=t["rule_en"],
                rule_hi=t["rule_hi"],
                example=t["example"],
                validator=t["validator"],
            )
        )
    return tuple(out)


def _has_phrase(toks: list[str], phrase: tuple[str, ...]) -> bool:
    """True if the keyword phrase appears as consecutive whole tokens in the label."""
    n = len(phrase)
    return any(tuple(toks[i : i + n]) == phrase for i in range(len(toks) - n + 1))


def classify_label(label: str) -> str:
    """Return the field type for a raw label, or "unknown"."""
    toks = tokens(label)
    if not toks:
        return "unknown"
    for ft in field_types():
        if any(_has_phrase(toks, kw) for kw in ft.keywords):
            return ft.type
    return "unknown"


def get_type(type_name: str) -> FieldType | None:
    """Look up a field type by name ("date", "phone", ...); None if unknown."""
    return next((ft for ft in field_types() if ft.type == type_name), None)


def type_names() -> list[str]:
    """All known field types, used as the enum in the tool JSON schemas."""
    return [ft.type for ft in field_types()]
