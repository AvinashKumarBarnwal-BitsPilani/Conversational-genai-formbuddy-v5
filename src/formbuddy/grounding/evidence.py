"""Evidence store and citation check: every factual claim must point at something the bot actually saw, heard or looked up.

Evidence ids:
  1-F4        field F4 of form 1 (label, value, bounding box)      <- VLM + OCR
  Q2          photo quality of form 2 (blur, brightness)           <- quality gate
  T3          what the user said in turn 3 (text + word spans)     <- Whisper
  RULE-date, VAL-3f9a1c, SLOTS-2026-12-28, HD-..., CMP-1-2         <- tool results
A reply passes the check only if it cites at least one id and every cited id exists.
Otherwise the bot asks instead of answering (rubric: "with no evidence, the bot asks").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CITE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9\-\.:,\s]*?)\]")


@dataclass
class Evidence:
    """One piece of evidence the reply may cite."""

    id: str
    kind: str  # field | quality | transcript | tool
    summary: str
    form: int | None = None
    bbox: tuple | None = None
    data: dict = field(default_factory=dict)


class EvidenceStore:
    """All evidence gathered in a conversation, by id."""

    def __init__(self) -> None:
        """Start empty."""
        self.items: dict[str, Evidence] = {}

    def add(self, ev: Evidence) -> str:
        """Store (or replace) one evidence item and return its id."""
        self.items[ev.id] = ev
        return ev.id

    def add_form(self, form: Any) -> None:
        """Add a form's quality record (Q<n>) and every field (<n>-F<k>) with its box."""
        if form.quality:
            q = form.quality
            self.add(Evidence(f"Q{form.number}", "quality", f"form {form.number}: blur {q.blur_var}, brightness {q.brightness}, ok={q.ok}", form.number))
        for f in form.description.fields if form.description else []:
            self.add(Evidence(form.evidence_id(f), "field", f"{f.label} = {f.value or '(blank)'}", form.number, f.bbox,
                              {"label": f.label, "value": f.value, "value_bbox": f.value_bbox, "field_type": f.field_type}))

    def add_transcript(self, turn: int, text: str, language: str, confidence: float | None, words: list | None = None) -> str:
        """Add what the user said this turn as T<turn> (word time spans kept for span citations)."""
        return self.add(Evidence(f"T{turn}", "transcript", text, data={"language": language, "confidence": confidence,
                                                                          "words": [w if isinstance(w, dict) else w.__dict__ for w in (words or [])]}))

    def add_tool(self, name: str, result: dict) -> str | None:
        """Add a tool result under its record_id."""
        rid = result.get("record_id")
        if rid:
            self.add(Evidence(rid, "tool", f"{name}: " + ", ".join(f"{k}={v}" for k, v in list(result.items())[1:5]), data=result))
        return rid

    def get(self, eid: str) -> Evidence | None:
        """Evidence by id (None if unknown)."""
        return self.items.get(eid)


def citations(text: str) -> list[str]:
    """All ids cited as [..] in a text; '[1-F4, RULE-date]' yields two ids."""
    out = []
    for group in CITE.findall(text or ""):
        out += [p.strip() for p in group.split(",") if p.strip()]
    return out


@dataclass
class GroundingCheck:
    """Result of checking one reply's citations against the evidence store."""

    ok: bool
    cited: list[str]
    unknown: list[str]
    reason: str


def check(reply_text: str, evidence_ids: list[str], store: EvidenceStore, is_question: bool = False) -> GroundingCheck:
    """Pass if the reply cites >= 1 id and all cited ids exist; a pure clarifying question may cite nothing."""
    cited = list(dict.fromkeys(evidence_ids + citations(reply_text)))
    unknown = [c for c in cited if store.get(c) is None]
    if unknown:
        return GroundingCheck(False, cited, unknown, f"cites unknown evidence {unknown}")
    if not cited and not is_question:
        return GroundingCheck(False, cited, [], "factual reply without any evidence")
    return GroundingCheck(True, cited, [], "ok")
