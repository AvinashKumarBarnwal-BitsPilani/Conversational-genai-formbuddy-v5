"""Compose the final multimodal reply of a turn: spoken gist (TTS) + screen view chosen from context.

Output mode chosen from context (rubric T5):
  marked_image  a box was resolved / boxes are offered      -> form with numbered boxes + details table
  buttons       the bot is waiting for a choice             -> yes/no, numbered boxes, free times, quick questions
  steps         the answer has several detail lines         -> numbered steps
  table         tool evidence (rules, validations, slots)   -> details table
  text          nothing else to show
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from formbuddy.grounding.evidence import EvidenceStore
from formbuddy.guardrails.pii import PII_FIELD_TYPES
from formbuddy.response import gist, render
from formbuddy.response.normalize import speakable


@dataclass
class Reply:
    """Everything the UI renders and plays for one turn."""

    display_text: str  # the gist as shown in the chat (with citations)
    spoken_text: str  # normalised text actually sent to TTS (no citations, numbers as words)
    language: str
    modes: list[str] = field(default_factory=list)  # chosen screen views, most important first
    steps: list[str] = field(default_factory=list)
    table_md: str = ""
    options: list[str] = field(default_factory=list)
    image: Image.Image | None = None  # marked form image
    audio: object = None  # tts.Speech (filled by speak())
    evidence: list[str] = field(default_factory=list)


def pii_value_boxes(store: EvidenceStore, form_no: int) -> list:
    """Value boxes of the PII fields (name, phone, fax, email, address) of one form, to blur on the shown image."""
    return [e.data["value_bbox"] for e in store.items.values()
            if e.kind == "field" and e.form == form_no and e.data.get("value_bbox") and e.data.get("field_type") in PII_FIELD_TYPES]


def compose(turn, store: EvidenceStore, form_images: dict[int, Image.Image], mask=None) -> Reply:
    """Build the reply for a dialogue.manager.TurnResult: <= 2 spoken sentences, the rest to the screen.

    mask: the session's output rail (Session._out); the evidence table holds raw field values, so it is masked too.
    With mask given (guardrails on), the PII values on the marked image are blurred as well.
    """
    spoken, extra = gist.split_gist(turn.speak, turn.show)
    display = spoken
    if turn.options:  # a choice: speak just the question, show it in full (the list is also the buttons + number badges)
        spoken, display, extra = gist.sentences(turn.speak)[0], turn.speak, list(turn.show)
    modes = []
    img = None
    if turn.highlight:
        form_no = turn.highlight[0]["form"]
        if form_images.get(form_no) is not None:
            img = render.marked_image(form_images[form_no], [h for h in turn.highlight if h["form"] == form_no],
                                      redact=pii_value_boxes(store, form_no) if mask is not None else None)
            modes.append("marked_image")
    if turn.options:
        modes.append("buttons")
    if extra:
        modes.append("steps")
    table = render.details_table(turn.evidence, store, turn.language)
    if mask is not None and table:
        table = mask(table)
    if table:
        modes.append("table")
    return Reply(
        display_text=display,
        spoken_text=speakable(spoken, turn.language),
        language=turn.language,
        modes=modes or ["text"],
        steps=extra,
        table_md=table,
        options=turn.options,
        image=img,
        evidence=turn.evidence,
    )


def speak(reply: Reply) -> Reply:
    """Synthesise the spoken gist (MMS-TTS) and attach the audio."""
    from formbuddy.response.tts import synthesize

    reply.audio = synthesize(reply.spoken_text, reply.language, already_normalised=True)
    return reply
