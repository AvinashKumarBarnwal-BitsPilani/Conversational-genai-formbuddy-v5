"""Repair controller: turn a perception/grounding problem into what the bot says and where control goes next.

| repair            | trigger (signal, threshold)                         | bot does                                   | control returns to        |
|-------------------|-----------------------------------------------------|--------------------------------------------|---------------------------|
| R1 confirm        | ASR confidence < 0.65 (configs/models.yaml)         | "Did you say '...'?" yes/no                | same turn, confirmed text |
| R1 modality switch| 2 consecutive ASR failures (low conf / no speech)   | switch to BUTTONS (tap a question / field) | button input              |
| R2 retake         | blur < 100 or brightness < 60 / > 250               | guided retake advice                       | image input               |
| off-scope image   | CLIP P(form) < 0.80                                 | "that is not a form, please send the form" | image input               |
| R3 clarify        | "this box" with 0 or >= 2 candidate fields          | numbered boxes on the image + "which one?" | resolver (number chosen)  |
| no speech         | VAD found no speech                                 | "I did not hear anything"                  | voice (counts as failure) |
"""
from __future__ import annotations

from dataclasses import dataclass, field

from formbuddy.config import thresholds
from formbuddy.dialogue.state import DialogueState

BUTTON_QUESTIONS = {
    "en": ["What goes in this box?", "Is my entry valid?", "Book a helpdesk slot", "Compare with the earlier form"],
    "hi": ["इस बॉक्स में क्या लिखना है?", "क्या मेरी एंट्री सही है?", "हेल्पडेस्क स्लॉट बुक करें", "पहले वाले फ़ॉर्म से तुलना करें"],
}


@dataclass
class RepairAction:
    """What to say/show for one repair, and how the dialogue continues."""

    kind: str  # confirm_asr | switch_to_buttons | retake_photo | off_scope_image | clarify_field | no_speech
    say_en: str
    say_hi: str
    options: list[str] = field(default_factory=list)  # buttons or numbered choices to show
    highlight: list[tuple[int, str]] = field(default_factory=list)  # (form, field id) boxes to number on the image

    def say(self, lang: str) -> str:
        """Message in the reply language."""
        return self.say_hi if lang == "hi" else self.say_en


def asr_failure(state: DialogueState, kind: str, text: str = "") -> RepairAction:
    """R1: low confidence -> confirm; after N consecutive failures -> switch the input modality to buttons."""
    state.asr_failures += 1
    if state.asr_failures >= thresholds()["asr_failures_to_buttons"]:
        state.input_mode = "buttons"
        state.pending_asr_text = None
        return RepairAction(
            "switch_to_buttons",
            "I'm having trouble hearing you. Please tap one of these buttons, or tap the box on the form.",
            "मुझे आपकी आवाज़ ठीक से समझ नहीं आ रही। कृपया इनमें से कोई बटन दबाएँ, या फ़ॉर्म पर बॉक्स पर टैप करें।",
            options=BUTTON_QUESTIONS[state.language if state.language in BUTTON_QUESTIONS else "en"],
        )
    if kind == "no_speech" or not text:
        return RepairAction("no_speech", "I didn't hear anything. Could you say that again?", "मुझे कुछ सुनाई नहीं दिया। क्या आप फिर से बोल सकते हैं?")
    state.pending_asr_text = text
    return RepairAction("confirm_asr", f"Did you say: “{text}”?", f"क्या आपने कहा: “{text}”?", options=["Yes / हाँ", "No / नहीं"])


def image_problem(kind: str, quality=None) -> RepairAction:
    """R2 (blurry/dark photo -> guided retake) or off-scope image (not a form)."""
    if kind == "off_scope_image":
        return RepairAction("off_scope_image", "That doesn't look like a form. Please send a photo of the form you need help with.",
                            "यह फ़ॉर्म जैसा नहीं दिख रहा। कृपया उस फ़ॉर्म की फ़ोटो भेजें जिसमें आपको मदद चाहिए।")
    en = quality.advice_en if quality and quality.advice_en else "Please retake the photo."
    hi = quality.advice_hi if quality and quality.advice_hi else "कृपया फ़ोटो फिर से लें।"
    return RepairAction("retake_photo", en, hi)


def clarify_field(state: DialogueState, candidates: list[tuple[int, str]]) -> RepairAction:
    """R3: several (or no) boxes could be 'this box' -> number them on the image and ask which one."""
    state.pending_clarification = candidates
    labels = []
    for i, (form_no, fid) in enumerate(candidates, 1):
        f = state.form(form_no).field(fid) if state.form(form_no) else None
        labels.append(f"{i}. {f.label if f else fid}")
    return RepairAction(
        "clarify_field",
        "Which box do you mean? " + "  ".join(labels),
        "आप किस बॉक्स की बात कर रहे हैं? " + "  ".join(labels),
        options=labels,
        highlight=candidates,
    )


def reset_asr(state: DialogueState) -> None:
    """A clearly understood turn ends the run of ASR failures (voice input is trusted again)."""
    state.asr_failures = 0
