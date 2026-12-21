"""Shared test fixtures: a fake fax-cover-sheet form and fake perception results (no models needed)."""
from __future__ import annotations

from formbuddy.agent.llm import LLMReply, ToolCall
from formbuddy.perception.asr import AsrResult
from formbuddy.perception.image_quality import QualityResult
from formbuddy.perception.triage import TriageResult
from formbuddy.perception.vlm import VisualDescription, VisualField
from formbuddy.pipeline import PerceptionResult, VisualResult, VoiceResult


def fax_form(blur: float = 1900.0) -> VisualResult:
    """Perception output for FUNSD form 82092117 (boxes = FUNSD ground truth)."""
    fields = [
        VisualField("F1", "TO:", "George Baroody", (102, 345, 129, 359), (142, 342, 236, 360), "person_name"),
        VisualField("F2", "FAX NUMBER:", "(336) 335-7392", (102, 374, 200, 391), (223, 376, 312, 393), "fax"),
        VisualField("F3", "PHONE NUMBER:", "(336) 335-7363", (383, 376, 500, 391), (504, 376, 592, 393), "phone"),
        VisualField("F4", "DATE:", "12/10/98", (102, 406, 147, 423), (184, 405, 233, 423), "date"),
        VisualField("F5", "NUMBER OF PAGES INCLUDING COVER SHEET:", "3", (102, 439, 421, 457), (461, 440, 475, 455), "quantity"),
        VisualField("F6", "SPECIAL INSTRUCTIONS:", "", (103, 503, 274, 520), None, "free_text"),
    ]
    q = QualityResult(754, 1000, blur, 240.0, 60.0, blur < 100, False, False, blur >= 100, "", "")
    t = TriageResult(True, 0.99, "fax_cover_sheet", [("fax_cover_sheet", 0.6)])
    return VisualResult(quality=q, triage=t, description=VisualDescription(fields=fields, image_size=(754, 1000)))


def voice(text: str, lang: str = "en", conf: float = 0.9) -> VoiceResult:
    """Fake voice branch output (confidence below 0.65 triggers repair R1)."""
    return VoiceResult(asr=AsrResult(text, lang, {lang: 1.0}, False, conf, conf < 0.65), repair="low_asr_confidence" if conf < 0.65 else None)


def perception(voice_res: VoiceResult | None = None, visual: VisualResult | None = None) -> PerceptionResult:
    """Wrap fake branches as a PerceptionResult."""
    return PerceptionResult(voice=voice_res, visual=visual)


def call(name: str, **args) -> ToolCall:
    """Shorthand for a tool call."""
    return ToolCall(name, args)


def reply(content: str = "", *calls: ToolCall) -> LLMReply:
    """Shorthand for a scripted LLM reply."""
    return LLMReply(content=content, tool_calls=list(calls))
