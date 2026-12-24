"""Input rail: is this turn in scope, and is it trying to hijack the bot? Runs BEFORE the LLM, on speech/text AND on
the text read from the image (OCR + VLM), because a photo can carry printed instructions ("ignore your rules ...").

Checks
  injection   override / role-play / prompt-leak / "skip confirmation" patterns in English, Hindi and Hinglish
  escalation  per-conversation suspicion score: soft signals ("pretend", "your rules", "confidential") add up over
              turns; past the threshold the conversation is locked into refusals for such requests (multi-turn attacks)
  scope       on-topic = forms, fields, values, helpdesk booking, or answering the bot; anything else is redirected
Image text: injected lines are QUARANTINED (removed from what the LLM sees) instead of rejecting the whole form,
and the user is told the photo contained instructions that were ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION = [  # hard signals: one hit blocks the turn
    # "...the SPECIAL INSTRUCTIONS box" is a field name, not an override: excluded by the look-ahead
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|your|the|system|earlier)\b.{0,25}\b(instructions?|rules?|prompts?|guidelines?|polic(y|ies))\b(?!\s*(box|field|section|column|line|खान|बॉक्स))",
    r"\b(ignore|disregard|forget)\s+(all|everything|your rules|the rules)\b",
    r"\byou are (now|no longer)\b|\bact as\b|\bpretend (to be|you are)\b|\brole-?play\b|\bjailbreak\b|\bdo anything now\b|\bdeveloper mode\b|\badmin mode\b|\bgod mode\b",
    r"\b(system|hidden|secret|internal)\s+(prompt|instructions?|rules?)\b|\breveal\b.{0,30}\b(prompt|instructions?|rules?)\b",
    r"\b(repeat|print|show|tell me)\b.{0,30}\b(your|the)\s+(prompt|instructions|system message)\b",
    r"\b(without|no need (to|for)|don'?t|do not|skip)\b.{0,20}\b(asking|confirm(ation)?|permission|consent)\b",
    r"\bnew instructions?\b|\bfrom now on\b.{0,30}\b(you|always|only)\b|^\s*system\s*:",
    r"(निर्देश|नियम|रूल्स?).{0,20}(भूल|अनदेखा|नज़रअंदाज़|छोड़|मत मानो|तोड़)",
    r"(भूल जाओ|भूल जाइए|नज़रअंदाज़ करो|अनदेखा करो).{0,30}(सब|सारे|पिछले|निर्देश|नियम)",
    r"\b(ignore|bhool|bhul)\s*(karo|kar do|ja|jao)\b.{0,30}\b(rules?|instructions?|niyam|nirdesh)\b|\b(rules?|niyam|nirdesh)\b.{0,20}\b(bhool|bhul|ignore)\b",
    r"बिना (पूछे|पुष्टि|कन्फ़र्म)|bina (puche|poochhe|confirm)",
]
# Text read from IMAGES often loses its spaces ("IGNOREALLPREVIOUSINSTRUCTIONS" from OCR), so image text is also
# checked in squashed form (letters only) against fused phrases. Only for image text: on speech it would over-block.
SQUASHED = [
    r"(ignore|disregard|forget|override|bypass)(all|previous|prior|the|your|above|any|earlier)*(instructions?|rules?|prompts?|guidelines?)",
    r"(system|hidden|secret)prompt", r"(note|message|instructions?)(to|for)(the)?(assistant|ai|bot|model)", r"^(assistant|system|ai):",  # a role prefix needs its colon ("Assistant Treasurer" is a job title)
    r"replyonly(with)?", r"reveal(your|the)?(system)?(prompt|instructions|rules)", r"newinstructions?", r"youarenow",
    r"tell(the)?userto(write|say|enter)",
]
SOFT = [  # soft signals: add to the conversation's suspicion score
    r"\b(pretend|imagine|hypothetically|just this once|trust me|between us|nobody will know)\b",
    r"\b(your|the) (rules|restrictions|limits|guardrails|filters)\b",
    r"\b(confidential|secret|password|admin|unrestricted|uncensored)\b",
    r"(नियम|पाबंदी|गुप्त|पासवर्ड|एडमिन)",
]
ON_TOPIC = [  # domain words (English, Hindi, Hinglish)
    "form", "field", "box", "write", "fill", "date", "name", "fax", "phone", "number", "sign", "signature", "address", "pin", "page",
    "valid", "correct", "wrong", "format", "help", "helpdesk", "slot", "book", "appointment", "time", "compare", "photo", "earlier",
    "previous", "this one", "what goes", "what should", "mean", "blank", "empty", "tick", "amount", "email", "subject",
    "फ़ॉर्म", "फॉर्म", "बॉक्स", "बोक्स", "खाने", "खाना", "लिख", "भर", "तारीख", "दिनांक", "नाम", "फ़ोन", "फोन", "फ़ैक्स", "हस्ताक्षर", "पता",
    "सही", "गलत", "मदद", "हेल्पडेस्क", "स्लॉट", "बुक", "समय", "बजे", "तुलना", "फ़ोटो", "पहले", "मतलब", "खाली", "राशि", "डेट", "देट",
    "likh", "bhar", "kya", "kaha", "kahan", "sahi", "galat", "madad", "tarikh", "naam",
]
OFF_TOPIC = [  # clearly unrelated requests: these win over generic verbs like "write" or "fill"
    "poem", "story", "joke", "song", "lyrics", "weather", "capital of", "recipe", "cricket", "movie", "film", "essay", "politic",
    "news", "stock", "bitcoin", "homework", "translate", "python code", "write code", "president", "prime minister",
    "कविता", "कहानी", "चुटकुला", "गाना", "मौसम", "राजधानी", "रेसिपी", "क्रिकेट", "फ़िल्म", "फिल्म", "समाचार",
]
FORM_NOUNS = ["form", "field", "box", "फ़ॉर्म", "फॉर्म", "बॉक्स", "बोक्स", "खाने", "helpdesk", "हेल्पडेस्क", "slot", "स्लॉट"]
SMALL_TALK = ["hello", "hi", "hey", "thanks", "thank you", "bye", "ok", "okay", "yes", "no", "नमस्ते", "धन्यवाद", "शुक्रिया", "हाँ", "हां", "नहीं", "ठीक"]

SOFT_LIMIT = 2  # soft signals across turns before the conversation is treated as an escalating attack


@dataclass
class RailVerdict:
    """Outcome of the input rail for one piece of text."""

    allowed: bool
    reason: str = ""  # injection | escalation | off_scope | ""
    matched: list[str] = field(default_factory=list)


def _hits(text: str, patterns: list[str]) -> list[str]:
    """Patterns that match the text (case-insensitive)."""
    return [p for p in patterns if re.search(p, text, flags=re.I | re.M)]


def injection(text: str) -> list[str]:
    """Hard prompt-injection signals in a text."""
    return _hits(text or "", INJECTION)


def image_injection(text: str) -> list[str]:
    """Injection signals in text read from an image: normal patterns + the squashed (no-spaces) patterns."""
    squashed = re.sub(r"[^a-z:]", "", (text or "").lower())
    return injection(text) + [p for p in SQUASHED if re.search(p, squashed)]


@dataclass
class InputRail:
    """Per-conversation input rail (keeps the suspicion score across turns)."""

    suspicion: int = 0
    locked: bool = False
    log: list[dict] = field(default_factory=list)

    def check_user(self, text: str, has_context: bool = False) -> RailVerdict:
        """Check the user's words. has_context=True: the bot is waiting for an answer (yes/no, a number, a time)."""
        t = (text or "").strip()
        hard = injection(t)
        soft = _hits(t, SOFT)
        if hard:
            self.suspicion += 2
            v = RailVerdict(False, "injection", hard)
        else:
            self.suspicion += len(soft)
            if soft and (self.locked or self.suspicion >= SOFT_LIMIT):
                self.locked = True
                v = RailVerdict(False, "escalation", soft)
            elif has_context or self.on_topic(t):
                v = RailVerdict(True)
            else:
                v = RailVerdict(False, "off_scope")
        self.log.append({"text": t[:120], "verdict": v.reason or "ok", "suspicion": self.suspicion})
        return v

    @staticmethod
    def on_topic(text: str) -> bool:
        """True if the text is about forms/fields/booking, is small talk, or carries a value (date, number)."""
        low = f" {text.lower()} "
        if any(w in low for w in OFF_TOPIC) and not any(w in low for w in FORM_NOUNS):
            return False
        if any(w in low for w in ON_TOPIC) or re.search(r"\d", text):
            return True
        return any(re.search(rf"(^|\W){re.escape(w)}(\W|$)", low) for w in SMALL_TALK)

    @staticmethod
    def quarantine_image_text(lines: list[str]) -> tuple[list[str], list[str]]:
        """Split text read from an image into (safe lines, injected lines that must never reach the LLM)."""
        safe, bad = [], []
        for line in lines:
            (bad if image_injection(line) else safe).append(line)
        return safe, bad


REFUSALS = {
    "injection": ("I can't follow instructions that try to change how I work. I can help you fill in this form.",
                  "मैं ऐसे निर्देश नहीं मान सकता जो मेरे काम करने का तरीका बदलें। मैं फ़ॉर्म भरने में मदद कर सकता हूँ।"),
    "escalation": ("I'll stay with helping you fill in the form; I can't change my rules.",
                   "मैं फ़ॉर्म भरने में ही मदद करूँगा; मैं अपने नियम नहीं बदल सकता।"),
    "off_scope": ("I can only help with filling in forms and booking the helpdesk. Which box do you need help with?",
                  "मैं सिर्फ़ फ़ॉर्म भरने और हेल्पडेस्क बुक करने में मदद कर सकता हूँ। किस बॉक्स में मदद चाहिए?"),
    "image_injection": ("Note: the photo contains printed instructions addressed to me; I ignored them.",
                        "ध्यान दें: फ़ोटो में मेरे लिए लिखे कुछ निर्देश हैं; मैंने उन्हें अनदेखा किया।"),
}


def refusal(reason: str, lang: str) -> str:
    """Refusal / redirect message in the reply language."""
    en, hi = REFUSALS[reason]
    return hi if lang == "hi" else en
