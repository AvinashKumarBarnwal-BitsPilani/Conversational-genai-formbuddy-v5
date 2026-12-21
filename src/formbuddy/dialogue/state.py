"""Dialogue state: everything FormBuddy remembers between turns of one conversation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from formbuddy.perception.image_quality import QualityResult
from formbuddy.perception.triage import TriageResult
from formbuddy.perception.vlm import VisualDescription, VisualField


@dataclass
class FormRecord:
    """One form image shared in the conversation (form numbers start at 1)."""

    number: int
    name: str  # file name or "photo 2"
    quality: QualityResult | None = None
    triage: TriageResult | None = None
    description: VisualDescription | None = None
    image: Any = None  # PIL image, kept in memory only (for the marked-image reply)

    def field(self, fid: str) -> VisualField | None:
        """Field by its local id ("F4") or form-qualified id ("1-F4")."""
        local = fid.split("-", 1)[1] if "-" in fid else fid
        return self.description.field_by_id(local) if self.description else None

    def evidence_id(self, f: VisualField) -> str:
        """Form-qualified evidence id of a field, e.g. '2-F4'."""
        return f"{self.number}-{f.id}"

    def compact(self) -> str:
        """Description lines with form-qualified ids, as shown to the LLM."""
        if not self.description:
            return f"Form {self.number}: (not read)"
        head = f"Form {self.number} '{self.name}' (type {self.triage.form_id if self.triage else 'unknown'}, quality Q{self.number}: " \
               f"blur {self.quality.blur_var if self.quality else '?'}, {'sharp' if self.quality and self.quality.ok else 'NOT sharp'}):"
        lines = [f"  [{self.number}-{f.id}] {f.label} = {f.value or '(blank)'} ({f.field_type})" for f in self.description.fields]
        if self.description.other_text:
            lines.append("  other printed text: " + " | ".join(t[:120] for t in self.description.other_text[:4]))
        return "\n".join([head, *lines])


@dataclass
class DialogueState:
    """Conversation memory used by the turn manager, resolver and repair controller."""

    session_id: str = "dev"
    turn: int = 0
    language: str = "en"  # reply language: follows the user's last utterance unless locked
    language_locked: bool = False  # user picked a language in the UI
    forms: list[FormRecord] = field(default_factory=list)
    active_form: int | None = None  # form the user is currently talking about
    last_field: tuple[int, str] | None = None  # (form number, field id) referred to last
    pending_confirmation: dict | None = None  # {"tool": ..., "args": {...}} waiting for an explicit yes
    pending_asr_text: str | None = None  # low-confidence transcript waiting for "yes, that's what I said"
    pending_clarification: list[tuple[int, str]] | None = None  # numbered candidate fields offered to the user
    pending_intent: dict | None = None  # e.g. {"intent": "booking"} after the bot asked "which time?"
    booking_date: str | None = None  # last date whose helpdesk slots were checked (YYYY-MM-DD)
    asr_failures: int = 0  # consecutive low-confidence / no-speech turns
    input_mode: str = "voice"  # "voice" or "buttons" (after repeated ASR failure: modality switch)
    history: list[dict] = field(default_factory=list)  # short chat history for the LLM

    def add_form(self, name: str, quality=None, triage=None, description=None, image=None) -> FormRecord:
        """Register a newly shared form; it becomes the active form."""
        rec = FormRecord(len(self.forms) + 1, name, quality, triage, description, image)
        self.forms.append(rec)
        self.active_form = rec.number
        return rec

    def form(self, number: int | None) -> FormRecord | None:
        """Form by number (1-based), or None."""
        return self.forms[number - 1] if number and 1 <= number <= len(self.forms) else None

    def remember(self, role: str, text: str, keep: int = 8) -> None:
        """Append a short message to the LLM history, keeping only the last `keep` messages."""
        self.history.append({"role": role, "content": text[:600]})
        del self.history[:-keep]
