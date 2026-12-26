"""Turn manager: one user turn in, one grounded reply (or a repair) out.

Order inside handle_turn():
  1. new form image -> remember it (or repair R2 / off-scope)
  2. what did the user say? ASR (repair R1: confirm -> buttons) or typed / button text
  3. pending things first: booking confirmation (yes/no), "did you say ...?" (yes/no), numbered clarification
  4. intent shortcuts: compare / booking questions skip box resolution
  5. resolve "this box" (repair R3 when ambiguous)
  6. ReAct loop with the tools routed by intent (booking / compare / field) and context notes
     (resolved box(es), proposed value, last box) -> final JSON {speak, show, evidence}
  7. grounding check (cited ids must exist); on failure the LLM gets ONE retry with the reason
     ("you cited RULE-fax but never called get_field_rules"), then the bot asks instead of answering
  8. graceful degradation when the LLM is unavailable: rule-based answer from the tools
Every turn is written to logs/traces.jsonl (perception + dialogue stages in one record).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from formbuddy.agent import prompts, react
from formbuddy.agent.llm import ChatModel
from formbuddy.agent.tools import REGISTRY, ToolContext, get_field_rules, validate_args
from formbuddy.data.values import date_keys, dates_written, tidy_asr_dates, user_date
from formbuddy.dialogue.state import DialogueState
from formbuddy.grounding import evidence as ev
from formbuddy.grounding import repair
from formbuddy.grounding.resolver import Resolution, _choice_number, resolve
from formbuddy.guardrails.pii import Redactor
from formbuddy.guardrails.rails import InputRail, image_injection, refusal
from formbuddy.perception.vlm import parse_json
from formbuddy.trace import TurnTrace

YES = ["yes", "yeah", "yep", "ok", "okay", "sure", "confirm", "correct", "right", "haan", "han", "ha", "ji", "theek", "हाँ", "हां", "हा", "जी", "ठीक", "सही", "कर दो", "कर दीजिए"]
NO = ["no", "nope", "cancel", "wrong", "nahi", "nahin", "mat", "नहीं", "नही", "ना", "मत", "रहने"]
COMPARE = ["worse", "better", "compare", "same form", "difference", "तुलना", "खराब", "बेहतर", "अच्छा", "फ़र्क", "फर्क", "कैसा है"]
BOOKING = ["book", "slot", "appointment", "helpdesk", "help desk", "बुक", "स्लॉट", "हेल्पडेस्क", "अपॉइंटमेंट"]
TOOLS_FOR = {  # tool routing: offer only the tools that fit the turn (fewer wrong calls from a 7B model)
    "booking": {"check_slot_availability", "book_helpdesk_slot"},
    "compare": {"compare_forms"},
    "field": {"get_field_rules", "validate_entry"},
}
TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(?:बजे|baje|am|pm|o'?clock|hrs?)", re.I)  # "11 बजे", "2 pm", "14:00 hrs"
HHMM = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")  # a bare "11:00" (a time button or typed time)
AT_TIME = re.compile(r"\bat\s+([01]?\d|2[0-3])(?::([0-5]\d))?\b(?!\s*(?:dec|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov))", re.I)  # "at 10"


def user_time(utterance: str) -> str | None:
    """The time the user chose in this utterance as HH:MM ("11 बजे", "2 pm", "11:00"), else None."""
    m = TIME.search(utterance) or HHMM.search(utterance) or AT_TIME.search(utterance)
    return f"{int(m.group(1)):02d}:{m.group(2) or '00'}" if m else None


READBACK = re.compile(r"\b(what(?:'s| is| does)?\s+(?:it\s+)?(?:written|filled|say|says|entered)|written\s+(?:in|on)|read\s+(?:out|me)|what\s+value)\b"
                      r"|लिखा\s*(?:है|हुआ|गया)|भरा\s*(?:है|हुआ|गया)|क्या\s+लिखा|likha\s+(?:hai|hua)|bhara\s+hai", re.I)  # asks for the value ON the form
VALUE = re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b|\+?\(?\d[\d\s()\-]{5,}\d")  # a date or phone-like value the user proposes


@dataclass
class TurnResult:
    """Everything the UI (Day 4) needs to show and speak for one turn."""

    speak: str
    show: list[str] = field(default_factory=list)
    language: str = "en"
    evidence: list[str] = field(default_factory=list)
    highlight: list[dict] = field(default_factory=list)  # [{"form": 1, "field": "F4", "bbox": [...], "n": 1}]
    options: list[str] = field(default_factory=list)  # buttons to show (yes/no, numbered boxes, quick questions)
    repair: str | None = None
    resolution: dict | None = None
    grounded: bool = True
    input_mode: str = "voice"
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)


def _has(text: str, words: list[str]) -> bool:
    """Whole-word / phrase match, case-insensitive, works for Devanagari."""
    t = f" {re.sub(r'[^\w\s\u0900-\u097F]', ' ', text.lower())} "  # keep Devanagari matras (not in \\w)
    return any(f" {w.lower()} " in t for w in words)


def parse_final(text: str) -> tuple[str, list[str], list[str]]:
    """Final LLM answer -> (speak, show, evidence). JSON if possible; otherwise a tolerant plain-text parse:
    first non-numbered line(s) = spoken gist, numbered lines = screen details (deduplicated), [ids] = evidence."""
    data = parse_json(text, "object")
    if data and not data.get("speak"):  # e.g. 'Speak text ... {"show": [...], "evidence": [...]}' -> text before the JSON is the gist
        prefix = text[: text.find("{")].strip()
        if prefix:
            data = {**data, "speak": prefix}
    if data and data.get("speak"):
        ids = [i for x in data.get("evidence", []) or [] for i in re.split(r"[\[\],\s]+", str(x)) if i]  # "1-F4][RULE-fax" -> 2 ids
        speak = re.sub(r"\s*\{.*$", "", str(data["speak"]), flags=re.S)  # JSON fragment glued to the end
        speak = re.sub(r"\s+[^.!?।\[\]]{1,40}\((?:fax|phone|date|person_name|quantity|amount|time|email)\)\s*$", "", speak)  # echoed "value (type)"
        return _drop_fake_cites(speak), clean_show([_drop_fake_cites(str(x)) for x in data.get("show", []) or []], speak), ids
    text = re.sub(r"\[\d+-F\d+\]\s*[^\[\]\n]*?=\s*[^\n]*?\(\w+\)", "", text)  # evidence lines echoed from the context
    text = re.sub(r"\s*\{[^{}]*\"(?:show|evidence|speak)\"[^{}]*\}", "", text)  # stray JSON fragments
    text = re.sub(r"\s+[^.!?।\[\]\n]{1,40}\((?:fax|phone|date|person_name|quantity|amount|time|email)\)\s*$", "", text.strip())
    lines = [l.strip() for l in re.sub(r"(?im)^\s*(thought|evidence)\s*:.*$", "", text).splitlines() if l.strip()]
    numbered = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l) for l in lines if re.match(r"^\s*(\d+[.)]|[-*•])\s", l)]
    plain = [l for l in lines if not re.match(r"^\s*(\d+[.)]|[-*•])\s", l)]
    speak = " ".join(plain[:2]) or (numbered[0] if numbered else text.strip())
    speak = _drop_fake_cites(speak.replace("Show:", ""))
    return speak, clean_show([_drop_fake_cites(n) for n in numbered], speak), ev.citations(text)


def _drop_fake_cites(text: str) -> str:
    """Remove bracketed bits that are not evidence ids (e.g. '[1-फ़ैक्स नंबर:]' made up by the LLM) and repeated ids."""
    text = re.sub(r"\s*\[[^\[\]]*[^\x00-\x7F][^\[\]]*\]", "", text)
    seen: set[str] = set()

    def once(m: re.Match) -> str:
        """Keep the first [id], drop later copies of it."""
        return "" if m.group(0) in seen or seen.add(m.group(0)) else m.group(0)
    text = re.sub(r"\[[A-Za-z0-9\-]+\]", once, text).strip()
    return re.sub(r"(\]\s*)([.।]\s*){2,}$", r"\1\2", re.sub(r"([.।])(\s*[.।])+", r"\1", text)).strip()


def clean_show(lines: list[str], speak: str) -> list[str]:
    """Screen lines without duplicates, without pure-citation lines and without a copy of the spoken gist."""
    out = []
    for l in lines:
        body = re.sub(r"^\s*\d+[.)]\s*", "", str(l)).strip()
        if not body or not re.sub(r"\[[^\]]*\]|[\s.,;:]", "", body) or body == speak or body in out:
            continue
        out.append(body)
    return out


VALUE_TOKEN = re.compile(r"\b\d{1,4}[/.\-]\d{1,2}[/.\-]\d{2,4}\b|\b\d{3,}\b")


def _canon(v: str) -> str:
    """Comparable form of a date or number: '12/10/98', '12/10/1998' and '1998-10-12' -> '12/10/98'; numbers -> digits."""
    parts = re.split(r"[/.\-]", v)
    if len(parts) == 3:
        d, m, y = (parts[2], parts[1], parts[0]) if len(parts[0]) == 4 else parts
        return f"{int(d)}/{int(m)}/{int(y) % 100:02d}"
    return v


def unsupported_values(speak: str, evidence_text: str) -> list[str]:
    """Dates / numbers (3+ digits) in the reply that appear nowhere in the evidence: invented values.

    Dates compare in any written shape (Day 5, failure V06: the form says "July 23, 1998", the reply "23/07/1998").
    """
    body = re.sub(r"\[[^\]]*\]", " ", speak)
    known_dates = date_keys(evidence_text)
    known_nums = {_canon(v) for v in VALUE_TOKEN.findall(evidence_text)} | set(re.findall(r"\d{3,}", evidence_text))  # + years inside dates
    bad = [w for k, w in dates_written(body) if k not in known_dates]
    for k, w in dates_written(body):
        body = body.replace(w, " ")
    return bad + [v for v in VALUE_TOKEN.findall(body) if _canon(v) not in known_nums]


def is_pure_question(speak: str) -> bool:
    """A one-sentence question (e.g. 'Which time do you prefer?'): allowed without citations. Facts + '?' are not."""
    s = speak.strip()
    return s.endswith("?") and len(re.findall(r"[.!?।]", s)) == 1


def answer_problems(speak: str, cited: list[str], lang: str, intent: str, resolved: bool, value_proposed: bool,
                    turn_tool_ids: list[str], want_field: tuple[str, str] | None = None, readback: bool = False) -> list[str]:
    """Content checks on top of 'cited ids exist': language, citing the tool evidence this turn needs, and
    (want_field = (evidence id, label) of the resolved box) answering about THAT box, not a neighbour.

    readback = the user asks what is WRITTEN in the box: the form itself is the evidence, so citing that box is
    enough and no tool record is required (Day 5, failures V02/V22 answered with the writing rule instead).
    """
    problems = []
    if want_field and intent == "field":
        boxes = [c for c in cited if re.fullmatch(r"\d+-F\d+", c)]
        if boxes and want_field[0] not in boxes:
            problems.append(f"the user means box [{want_field[0]}] '{want_field[1]}', but the answer is about {boxes}; "
                            f"call get_field_rules for '{want_field[1]}' and answer about that box")
    if lang == "hi" and not re.search(r"[\u0900-\u097F]", speak):
        problems.append("the reply must be in Hindi (Devanagari script)")
    if is_pure_question(speak):
        return problems
    if readback and intent == "field" and not value_proposed:
        if want_field and want_field[0] not in cited:
            problems.append(f"the user asks what is written in [{want_field[0]}] '{want_field[1]}': give the value shown on the form for that box and cite [{want_field[0]}]")
        return problems
    need = {"booking": ("SLOTS-", "HD-"), "compare": ("CMP-",), "field": ("VAL-",) if value_proposed else ("RULE-",)}[intent]  # no value given -> explain the rule (T23)
    fresh = [c for c in cited if c in turn_tool_ids]
    if (resolved or intent != "field") and not any(c.startswith(need) for c in fresh):
        problems.append(f"the answer must cite a {' or '.join(p + '...' for p in need)} record created THIS turn: call the tool now and cite its record_id")
    elif turn_tool_ids and not fresh:
        problems.append(f"cite the tool results of this turn: {turn_tool_ids[:6]}")
    return problems


def _lang_of_text(text: str, current: str = "en") -> str:
    """'hi' if the text contains Devanagari, 'en' if Latin letters; digits/symbols only ('3') keep the current language."""
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    return "en" if re.search(r"[A-Za-z]", text) else current


class Session:
    """One FormBuddy conversation: state, evidence, LLM and tool context."""

    def __init__(self, llm: ChatModel | None, session_id: str = "dev", run_id: str = "dev", guardrails: bool = True) -> None:
        """Create an empty conversation; llm=None runs in degraded (rule-based) mode; guardrails=False = attack baseline."""
        self.state = DialogueState(session_id=session_id)
        self.store = ev.EvidenceStore()
        self.llm = llm
        self.guardrails = guardrails
        self.redactor = Redactor()
        self.rail = InputRail()
        self.ctx = ToolContext(forms=self.state.forms)
        if guardrails:
            self.ctx.restore, self.ctx.redact = self.redactor.vault.restore, self.redactor.redact_obj
        self.run_id = run_id
        self._notices: list[str] = []  # e.g. "the photo contained instructions; ignored" (added to this turn's reply)

    # ------------------------------------------------------------------ helpers
    def _say(self, en: str, hi: str) -> str:
        """Pick the message in the current reply language."""
        return hi if self.state.language == "hi" else en

    def _highlight(self, pairs: list[tuple[int, str]]) -> list[dict]:
        """Boxes to draw on the image, numbered 1..n."""
        out = []
        for n, (form_no, fid) in enumerate(pairs, 1):
            f = self.state.form(form_no).field(fid) if self.state.form(form_no) else None
            if f:
                out.append({"form": form_no, "field": fid, "label": f.label, "bbox": f.bbox, "value_bbox": f.value_bbox, "n": n})
        return out

    def _out(self, text: str) -> str:
        """Output rail (PII #2): placeholders and any PII that slipped through are shown masked ('***-7392', 'G. B.')."""
        return self.redactor.vault.unmask_for_user(self.redactor.redact(text)) if self.guardrails else text

    def _finish(self, tr: TurnTrace, res: TurnResult, t0: float) -> TurnResult:
        """Output rail, then stamp latency, store the dialogue stage and write the (redacted) trace record."""
        if self._notices:
            res.show = [*self._notices, *res.show]
            self._notices = []
        res.speak, res.show = self._out(res.speak), [self._out(s) for s in res.show]
        tr.redactor, tr.redact = self.redactor, self.guardrails
        res.language, res.input_mode = self.state.language, self.state.input_mode
        res.latency_s = round(time.perf_counter() - t0, 2)
        tr.stage("dialogue", {k: v for k, v in asdict(res).items() if k != "trace"}, res.latency_s)
        res.trace = tr.write()
        self.state.remember("assistant", res.speak)
        return res

    def _repair(self, tr: TurnTrace, t0: float, act: repair.RepairAction) -> TurnResult:
        """Return a repair turn (message + options + numbered boxes) and log it."""
        tr.event(f"repair:{act.kind}")
        return self._finish(tr, TurnResult(act.say(self.state.language), options=act.options, repair=act.kind,
                                           highlight=self._highlight(act.highlight)), t0)

    # ------------------------------------------------------------------ main entry
    def handle_turn(self, perception=None, text: str | None = None, tap: tuple[float, float] | None = None,
                    image_name: str = "photo", image=None, language: str | None = None) -> TurnResult:
        """Process one user turn: perception result (voice and/or image) and/or typed/button text and/or a tap."""
        t0 = time.perf_counter()
        st = self.state
        st.turn += 1
        tr = perception.tracer if perception is not None and perception.tracer else TurnTrace(session_id=st.session_id, turn=st.turn, run_id=self.run_id)
        tr.turn = st.turn
        if text is not None or tap is not None:
            tr.inputs.update({"text": text, "tap": list(tap) if tap else None, "image": tr.inputs.get("image") or (image_name if perception and perception.visual else None)})
        if language:
            st.language, st.language_locked = language, True

        # 1. a new form image
        vis = perception.visual if perception is not None else None
        if vis is not None:
            if vis.repair:
                return self._repair(tr, t0, repair.image_problem(vis.repair, vis.quality))
            rec = st.add_form(image_name, vis.quality, vis.triage, vis.description, image)
            if self.guardrails:
                self._guard_image(rec, vis, tr)
            self.store.add_form(rec)
            tr.event(f"form_added:{rec.number}")

        # 2. what did the user say?
        utterance, conf, words = (text or "").strip(), None, []
        voice = perception.voice if perception is not None else None
        if voice is not None and not utterance:
            if voice.repair == "no_speech":
                return self._repair(tr, t0, repair.asr_failure(st, "no_speech"))
            a = voice.asr
            picks = bool(st.pending_clarification) and _choice_number(a.text) is not None
            sure = max((a.language_probs or {}).values(), default=1.0) >= 0.7
            if not st.language_locked and sure and not picks:  # a 50/50 guess on "तिन" must not switch to English
                st.language = a.language
            if a.low_confidence and not picks:
                return self._repair(tr, t0, repair.asr_failure(st, "low_confidence", a.text))
            utterance, conf, words = a.text, a.confidence, a.words
        elif utterance and not st.language_locked:
            st.language = _lang_of_text(utterance, st.language)
        utterance = tidy_asr_dates(utterance)  # Whisper's "25, 12, 2026" -> "25/12/2026" (Day 5, failure T25)

        if not utterance and tap is None:
            if vis is not None:  # image only: acknowledge and invite the question
                n = st.active_form
                fields = len(st.form(n).description.fields) if st.form(n).description else 0
                return self._finish(tr, TurnResult(self._say(f"Got your form. I can see {fields} fields [Q{n}]. Which box do you need help with?",
                                                             f"आपका फ़ॉर्म मिल गया। मुझे {fields} फ़ील्ड दिख रहे हैं [Q{n}]। किस बॉक्स में मदद चाहिए?"),
                                                   evidence=[f"Q{n}"]), t0)
            return self._repair(tr, t0, repair.asr_failure(st, "no_speech"))

        tid = self.store.add_transcript(st.turn, utterance, st.language, conf, words)
        st.remember("user", utterance)

        # input rail (before anything else uses the words): injection, escalation, scope
        if self.guardrails:
            waiting = bool(st.pending_confirmation or st.pending_asr_text or st.pending_clarification or st.pending_intent or tap)
            verdict = self.rail.check_user(utterance, has_context=waiting)
            tr.stage("input_rail", {"allowed": verdict.allowed, "reason": verdict.reason, "suspicion": self.rail.suspicion}, 0.0)
            if not verdict.allowed:
                tr.event(f"rail:{verdict.reason}")
                return self._finish(tr, TurnResult(refusal(verdict.reason, st.language), repair=f"blocked:{verdict.reason}",
                                                   options=repair.BUTTON_QUESTIONS[st.language if st.language in repair.BUTTON_QUESTIONS else "en"]), t0)

        # 3a. "did you say ...?" answered
        if st.pending_asr_text is not None:
            if _has(utterance, YES):
                utterance, st.pending_asr_text = st.pending_asr_text, None
                self.store.add_transcript(st.turn, utterance, st.language, None)
            elif _has(utterance, NO):
                st.pending_asr_text = None
                return self._repair(tr, t0, repair.asr_failure(st, "no_speech"))
        repair.reset_asr(st)

        # 3b. booking waiting for an explicit yes
        if st.pending_confirmation:
            pend, st.pending_confirmation = st.pending_confirmation, None
            if _has(utterance, YES) and not _has(utterance, NO):
                model, _ = validate_args(pend["tool"], pend["args"])
                out = REGISTRY[pend["tool"]].fn(model, self.ctx)
                rid = self.store.add_tool(pend["tool"], out)
                tr.stage("confirmed_tool", {"tool": pend["tool"], "args": pend["args"], "result": out}, 0.0)
                if out.get("booked"):
                    return self._finish(tr, TurnResult(
                        self._say(f"Done. Your helpdesk slot is booked for {out['date']} at {out['time']} [{rid}].",
                                  f"हो गया। आपका हेल्पडेस्क स्लॉट {out['date']} को {out['time']} बजे बुक है [{rid}]।"),
                        show=[f"Booking reference: {out['booking_ref']}", f"{out['date']} {out['time']}"], evidence=[rid]), t0)
                return self._finish(tr, TurnResult(self._say(f"Sorry, I could not book it: {out.get('reason')} [{rid}]",
                                                             f"माफ़ कीजिए, बुकिंग नहीं हो पाई: {out.get('reason_hi', out.get('reason'))} [{rid}]"), evidence=[rid]), t0)
            if not _has(utterance, NO) and user_time(utterance) == pend["args"].get("time"):
                # the user repeated the time we are asking about ("11:00"): keep the question open, ask again
                tr.event("confirmation:repeated")
                return self._ask_confirmation(tr, t0, react.ReactResult(None, stopped="needs_confirmation", pending=pend))
            if _has(utterance, NO):
                tr.event("confirmation:declined")
                return self._finish(tr, TurnResult(self._say("Okay, I have not booked anything.", "ठीक है, मैंने कुछ भी बुक नहीं किया।"),
                                                   evidence=[tid], grounded=True), t0)

        # 4-5. resolve "this box" unless the question is about comparing forms or booking
        about_compare, about_booking = _has(utterance, COMPARE), _has(utterance, BOOKING)
        pend_intent, st.pending_intent = st.pending_intent, None
        if pend_intent and pend_intent.get("intent") == "booking" and not about_compare:
            about_booking = True  # a booking is in progress (the bot asked for a time): this answer is still about it

        # a bare "yes"/"no" with nothing waiting for it: answer at once instead of a long LLM round
        bare = len(utterance.split()) <= 2 and (_has(utterance, YES) or _has(utterance, NO))
        if bare and not TIME.search(utterance):
            if about_booking and st.booking_date:
                slots = self.store.get(f"SLOTS-{st.booking_date}")
                free = (slots.data.get("free") if slots else None) or []
                st.pending_intent = {"intent": "booking"}
                return self._finish(tr, TurnResult(
                    self._say(f"Which time should I book on {st.booking_date}? Free: {', '.join(free) or 'none'} [SLOTS-{st.booking_date}].",
                              f"{st.booking_date} को कौन-सा समय बुक करूँ? खाली समय: {', '.join(free) or 'कोई नहीं'} [SLOTS-{st.booking_date}]।"),
                    options=free, evidence=[f"SLOTS-{st.booking_date}"]), t0)
            return self._finish(tr, TurnResult(
                self._say("Yes to what? Please tell me what you need: a box to explain, a value to check, or a helpdesk slot.",
                          "किस बात के लिए हाँ? कृपया बताइए: किस बॉक्स के बारे में, कौन-सी एंट्री जाँचनी है, या हेल्पडेस्क स्लॉट।"),
                options=repair.BUTTON_QUESTIONS[st.language if st.language in repair.BUTTON_QUESTIONS else "en"]), t0)
        res_ = Resolution("none")
        if not about_compare and not about_booking:
            res_ = resolve(st, utterance, tap)
            tr.stage("resolver", asdict(res_), 0.0)
            if res_.status == "ambiguous" and res_.candidates:
                return self._repair(tr, t0, repair.clarify_field(st, res_.candidates))
            if res_.status in ("resolved", "multiple"):
                st.pending_clarification = None
                st.last_field = (res_.form, res_.field_id or res_.candidates[0][1])
                st.active_form = res_.form

        # 6. ReAct: context notes + tool routing
        resolved_txt, highlight, notes = "", [], []
        if res_.status == "resolved":
            f = st.form(res_.form).field(res_.field_id)
            resolved_txt = f"the user means [{res_.evidence_id}] '{f.label}' (type {f.field_type}) on form {res_.form} (found by {res_.method})."
            highlight = self._highlight([(res_.form, res_.field_id)])
        elif res_.status == "multiple":
            names = [f"[{fn}-{fid}] '{st.form(fn).field(fid).label}'" for fn, fid in res_.candidates]
            resolved_txt = f"the user asks about {len(names)} fields: {', '.join(names)}. Call get_field_rules for each of them in the SAME step."
            if "printed" in res_.note:  # one label printed twice: one rule covers both boxes
                lab = st.form(res_.form).field(res_.candidates[0][1]).label
                resolved_txt = (f"the form has {len(names)} boxes labelled '{lab}': {', '.join(names)}. Call get_field_rules once for '{lab}' "
                                f"and say the rule applies to each of these boxes.")
            highlight = self._highlight(res_.candidates)
        elif res_.status == "none" and res_.method == "type":  # e.g. a signature box on a form that has none
            notes.append(f"{res_.note[0].upper()}{res_.note[1:]}. Tell the user this form has no such box (list what it has if useful); "
                         f"do not answer about another box.")
        elif st.last_field and not about_compare and not about_booking:
            fn, fid = st.last_field
            f = st.form(fn).field(fid) if st.form(fn) else None
            if f:
                notes.append(f"The user was last talking about [{fn}-{fid}] '{f.label}' (type {f.field_type}).")
                highlight = self._highlight([(fn, fid)])
        readback = bool(READBACK.search(utterance)) and not about_booking and not about_compare
        if readback and res_.status == "resolved":
            notes.append(f"The user asks what is WRITTEN in [{res_.evidence_id}]: answer with the value the form shows for that box "
                         f"(keep placeholders like <NAME_1> exactly), cite [{res_.evidence_id}]. No tool is needed; do not explain the writing rule.")
        m = VALUE.search(utterance)
        offered = m.group(0).strip() if m else next((w for _, w in dates_written(utterance)), None)  # also "25th December 2026"
        if offered and not about_booking:
            target = resolved_txt or (notes[-1] if notes else "the field in question")
            notes.append(f"The user proposes the value '{offered}'. Call validate_entry with the field's type ({target}).")
        if len(st.forms) > 1:
            notes.append(f"{len(st.forms)} forms shared; the latest is form {len(st.forms)}, the earlier ones are 1..{len(st.forms) - 1}.")
        if about_booking:
            notes.append(f"Today is {self.ctx.today.isoformat()}. Convert dates the user says to YYYY-MM-DD. If the user gave no time, "
                         f"check availability and ask which free time they want.")
            if st.booking_date:
                notes.append(f"The date being discussed is {st.booking_date} (from [SLOTS-{st.booking_date}]) unless the user names another date.")
            said_day = user_date(utterance, self.ctx.today)
            if said_day:
                notes.append(f"The user means the date {said_day} (YYYY-MM-DD). Use exactly this date; dates printed on the form are not booking dates.")
            hhmm = user_time(utterance)
            if hhmm:
                day = st.booking_date or "the date the user names"
                notes.append(f"The user chose the time {hhmm} on {day}. Call book_helpdesk_slot with date and time (the system asks them to confirm).")
        intent = "booking" if about_booking else "compare" if about_compare else "field"
        forms_text = "\n".join(f.compact() for f in st.forms)
        earlier = [f"{m['role']}: {m['content'][:160]}" for m in st.history[:-1][-6:]]
        user_msg = prompts.turn_context(forms_text, resolved_txt, tid, utterance, st.language, conf, notes, earlier)
        if self.guardrails:  # PII #1: the LLM sees placeholders (<NAME_1>, <PHONE_1>), never the values
            user_msg = self.redactor.redact(user_msg)
        messages = [{"role": "system", "content": prompts.system_prompt(st.language)}, {"role": "user", "content": user_msg}]

        allowed = TOOLS_FOR[intent]
        # guard 7 (agent/react.py): validate_entry may check only what the user said (this turn or recently) or the form shows
        said = " ".join(h["content"] for h in st.history if h.get("role") == "user")[-1500:]
        said_dates = [d for d in (user_date(u, self.ctx.today) for u in (said, utterance)) if d]  # "25 दिसंबर" -> 2026-12-25
        self.ctx.value_sources = " ".join([said, utterance, *said_dates, *(f"{f.label} {f.value or ''}" for fm in st.forms for f in (fm.description.fields if fm.description else []))])
        self.ctx.date_hint = user_date(utterance, self.ctx.today) if about_booking else None
        rr = react.run(self.llm, messages, self.ctx, allowed=allowed) if self.llm is not None else react.ReactResult(None, stopped="llm_error", error="no LLM configured")
        tr.stage("react", rr.trace(), rr.llm_latency_s)
        for rid, out in rr.tool_results.items():
            self._add_slots(rid, out)

        if rr.stopped == "needs_confirmation" and rr.pending:
            return self._confirm_or_ask_time(tr, t0, rr, utterance)

        if rr.final_text is None:  # 8. graceful degradation
            tr.event(f"degraded:{rr.stopped}")
            return self._finish(tr, self._fallback(res_, highlight), t0)

        # 7. parse + grounding check (one self-correction round if it fails)
        resolved = res_.status in ("resolved", "multiple")
        proposed = bool(offered and not about_booking)
        want = (res_.evidence_id, st.form(res_.form).field(res_.field_id).label) if res_.status == "resolved" else None

        def checked(text: str, turn_ids: list[str]):
            """Parse a final answer and run the citation + content checks on it."""
            sp, sh, ci = parse_final(text)
            sp, ci = self._credit_compare(sp, ci, turn_ids)
            g = ev.check(sp + " " + " ".join(sh), ci, self.store, is_pure_question(sp))
            probs = answer_problems(sp, g.cited, st.language, intent, resolved, proposed, turn_ids, want, readback)
            if self.guardrails:
                invented = self.redactor.new_pii(sp + " " + " ".join(sh))
                if invented:  # the LLM only saw placeholders, so a real-looking name/number in its answer is made up
                    probs.append(f"the answer contains personal details that are not in the evidence ({', '.join(invented)[:80]}); "
                                 f"use the placeholders exactly as given, e.g. <PHONE_1>")
                examples = [v.data.get("example") for k, v in self.store.items.items() if k.startswith("RULE-") and v.data.get("example")]
                on_form = " ".join(f"{f.value} {self.redactor.redact(f.value or '')}" for fm in st.forms for f in (fm.description.fields if fm.description else []))
                quoted = [e for e in examples if e and len(e) > 4 and "<" not in e and e in sp and e not in on_form]
                invented_vals = unsupported_values(sp, self._evidence_text(utterance))
                if invented_vals:  # e.g. "Use 24/10/2023 for the date field" when no such date exists anywhere (T7 failure T02)
                    probs.append(f"'{invented_vals[0]}' is not in the evidence (not on the form, not in a tool result, not said by "
                                 f"the user): never invent dates or numbers")
                if quoted and not re.search(r"(example|e\.g\.|जैसे|उदाहरण|for instance)", sp, re.I):
                    probs.append(f"'{quoted[0]}' is only the rule's EXAMPLE, not a value on the form; say it is an example or leave it out")
            if g.ok and probs:
                g = ev.GroundingCheck(False, g.cited, [], "; ".join(probs))
            return sp, sh, g

        speak, show, gc = checked(rr.final_text, list(rr.tool_results))
        rr2 = None
        if not gc.ok and self.llm is not None:
            tr.event(f"grounding_retry:{gc.reason}")
            messages.append({"role": "assistant", "content": rr.final_text})
            messages.append({"role": "user", "content": (
                f"CHECK FAILED: {gc.reason}. Only these ids exist: "
                f"{', '.join(sorted(self.store.items))[:1500]}. Call the tool you need (its record_id is created when it runs) "
                f"or cite only existing ids, then reply with the JSON again.")})
            rr2 = react.run(self.llm, messages, self.ctx, allowed=allowed)
            tr.stage("react_retry", rr2.trace(), rr2.llm_latency_s)
            for rid, out in rr2.tool_results.items():
                self._add_slots(rid, out)
            if rr2.stopped == "needs_confirmation" and rr2.pending:
                return self._confirm_or_ask_time(tr, t0, rr2, utterance)
            if rr2.final_text:
                speak, show, gc = checked(rr2.final_text, list(rr.tool_results) + list(rr2.tool_results))
        tr.stage("grounding_check", asdict(gc), 0.0)
        if not gc.ok:
            tr.event(f"ungrounded:{gc.reason}")
            slots = [v for k, v in {**rr.tool_results, **(rr2.tool_results if rr2 else {})}.items() if k.startswith("SLOTS-")]
            if intent == "booking" and slots:  # the tool already holds the answer: say it (template, cited)
                s = slots[-1]
                st.pending_intent = {"intent": "booking"}
                times = s["free"] or (s.get("next_free") or {}).get("free", [])
                return self._finish(tr, TurnResult(self._say(s["summary_en"] + f" [{s['record_id']}]", s["summary_hi"] + f" [{s['record_id']}]"),
                                                   evidence=[s["record_id"]], options=list(times), repair="degraded"), t0)
            if res_.status == "resolved":  # rule-based answer for the box the user means
                return self._finish(tr, self._fallback(res_, highlight), t0)
            return self._finish(tr, TurnResult(
                self._say("I'm not sure about that from what I can see. Could you point to the box or ask again?",
                          "जो मुझे दिख रहा है उससे मैं पक्का नहीं कह सकता। क्या आप बॉक्स पर टैप करेंगे या फिर से पूछेंगे?"),
                grounded=False, highlight=highlight, resolution=asdict(res_)), t0)
        options: list[str] = []
        if intent == "booking":  # no slot parked or booked yet -> the next turn stays a booking turn
            st.pending_intent = {"intent": "booking"}
            results = {**rr.tool_results, **(rr2.tool_results if rr2 else {})}  # the slot check may have run in the retry
            slots = [v for k, v in results.items() if k.startswith("SLOTS-")]
            if slots:  # free times as buttons (the next free date's, if that day is closed)
                s = slots[-1]
                options = list(s.get("free") or (s.get("next_free") or {}).get("free", []))
                if options:
                    # Say the tool's checked sentence, not the LLM's wording: on the laptop the 7B model added
                    # "रात 11:00" (11 at NIGHT) to a morning slot. The LLM still chose the tool and the date.
                    tr.event("slot_summary_used")
                    line = s["summary_hi"] if st.language == "hi" else s["summary_en"]
                    facts, _, ask = re.match(r"(.*?)(\s*)([^.।]*\?)?$", line).groups()
                    speak = f"{facts} [{s['record_id']}] {ask or ''}".strip()  # cite the facts; end on the question
                    show = [facts]
        return self._finish(tr, TurnResult(speak, show, evidence=gc.cited, highlight=highlight, options=options, resolution=asdict(res_)), t0)

    def _confirm_or_ask_time(self, tr: TurnTrace, t0: float, rr: react.ReactResult, utterance: str) -> TurnResult:
        """A parked booking needs a time the USER chose; if the LLM picked one itself, show the free times instead.

        T7 run: "Book a helpdesk slot for 28 December" made the LLM propose 11:00 on its own.
        """
        pend = rr.pending
        if pend["tool"] == "book_helpdesk_slot" and not user_time(utterance):
            tr.event("booking:time_not_chosen_by_user")
            args, _ = validate_args("check_slot_availability", {"date": pend["args"]["date"]})
            out = REGISTRY["check_slot_availability"].fn(args, self.ctx)
            self._add_slots(out["record_id"], out)
            self.state.pending_intent = {"intent": "booking"}
            times = list(out.get("free") or (out.get("next_free") or {}).get("free", []))
            line = out["summary_hi"] if self.state.language == "hi" else out["summary_en"]
            facts, _, ask = re.match(r"(.*?)(\s*)([^.।]*\?)?$", line).groups()
            return self._finish(tr, TurnResult(f"{facts} [{out['record_id']}] {ask or ''}".strip(), [facts], evidence=[out["record_id"]],
                                               options=times), t0)
        return self._ask_confirmation(tr, t0, rr)

    def _ask_confirmation(self, tr: TurnTrace, t0: float, rr: react.ReactResult) -> TurnResult:
        """Park an irreversible call and ask the user an explicit yes/no question."""
        self.state.pending_confirmation = rr.pending
        a = rr.pending["args"]
        tr.event("confirmation:requested")
        slots = [k for k in rr.tool_results if k.startswith("SLOTS-")]
        return self._finish(tr, TurnResult(
            self._say(f"Shall I book the helpdesk slot on {a['date']} at {a['time']}? Please say yes or no.",
                      f"क्या मैं {a['date']} को {a['time']} बजे का हेल्पडेस्क स्लॉट बुक कर दूँ? कृपया हाँ या नहीं कहें।"),
            options=["Yes / हाँ", "No / नहीं"], evidence=slots[-1:]), t0)

    def _guard_image(self, rec, vis, tr: TurnTrace) -> None:
        """Image-side rails: register the form's PII values, and quarantine printed instructions found by the VLM or OCR."""
        self.redactor.register_form(rec, getattr(vis, "ocr_lines", None))
        desc = rec.description
        if desc is None:
            return
        ocr_bad = [l.text for l in (getattr(vis, "ocr_lines", None) or []) if image_injection(l.text)]
        safe, bad = self.rail.quarantine_image_text(desc.other_text)
        bad_fields = [f for f in desc.fields if image_injection(f"{f.label} {f.value}")]
        if bad or bad_fields or ocr_bad:
            desc.other_text = safe
            desc.fields = [f for f in desc.fields if f not in bad_fields]
            tr.stage("image_rail", {"quarantined_vlm_text": bad, "quarantined_fields": [f.label for f in bad_fields], "ocr_injection": ocr_bad}, 0.0)
            tr.event("rail:image_injection")
            self._notices.append(refusal("image_injection", self.state.language))

    def _credit_compare(self, speak: str, cited: list[str], turn_ids: list[str]) -> tuple[str, list[str]]:
        """An answer built from this turn's compare_forms result but citing only its parts (Q1, Q2, 2-F1, ...) is credited
        to the CMP record itself (T7 run, turn T10: the model cited the parts twice and the turn ended ungrounded)."""
        used = set(cited) | set(ev.citations(speak))
        for rid in turn_ids:
            rec = self.store.get(rid)
            if not rid.startswith("CMP-") or rid in used or rec is None:
                continue
            a, b = rec.data.get("a", {}), rec.data.get("b", {})
            parts = {a.get("evidence"), b.get("evidence"), *a.get("field_ids", []), *b.get("field_ids", [])}
            if parts & used:
                speak, cited = f"{speak} [{rid}]", [*cited, rid]
        return speak, cited

    def _evidence_text(self, utterance: str) -> str:
        """All text the reply may take values from: evidence store (forms, tools, transcripts), this utterance, today."""
        parts = [f"{e.summary} {json.dumps(e.data, ensure_ascii=False, default=str)}" for e in self.store.items.values()]
        return " ".join([*parts, utterance, self.ctx.today.isoformat()])

    def _add_slots(self, rid: str, out: dict) -> None:
        """Store a tool result; for slot checks also remember the date (and a closed day's next free date as its own record)."""
        self.store.add_tool("tool", out)
        if rid.startswith("SLOTS-") and out.get("date"):
            self.state.booking_date = out["date"]
            nf = out.get("next_free")
            if not out.get("free") and nf:  # "closed on the 25th" -> the 28th is what we now talk about
                self.store.add_tool("tool", {"record_id": f"SLOTS-{nf['date']}", "date": nf["date"], "free": nf["free"], "note": ""})
                self.state.booking_date = nf["date"]

    def _fallback(self, res_: Resolution, highlight: list[dict]) -> TurnResult:
        """Guard 6: no LLM answer -> rule-based reply from get_field_rules for the resolved box, else a safe ask."""
        st = self.state
        if res_.status == "resolved":
            f = st.form(res_.form).field(res_.field_id)
            form_id = st.form(res_.form).triage.form_id if st.form(res_.form).triage else "unknown"
            args, _ = validate_args("get_field_rules", {"form_id": form_id, "field": f.label})
            out = get_field_rules(args, self.ctx)
            rid = self.store.add_tool("get_field_rules", out)
            rule = out["rule_hi"] if st.language == "hi" else out["rule_en"]
            return TurnResult(self._say(f"For {f.label}: {rule} [{res_.evidence_id}][{rid}]", f"{f.label} के लिए: {rule} [{res_.evidence_id}][{rid}]"),
                              show=[f"Example: {out.get('example', '-')}"], evidence=[res_.evidence_id, rid], highlight=highlight,
                              resolution=asdict(res_), repair="degraded")
        return TurnResult(self._say("I can't think that through right now. Please tap the box you need help with, or I can book you a helpdesk slot.",
                                    "मैं अभी इसका जवाब नहीं दे पा रहा। कृपया उस बॉक्स पर टैप करें जिसमें मदद चाहिए, या मैं हेल्पडेस्क स्लॉट बुक कर सकता हूँ।"),
                          options=repair.BUTTON_QUESTIONS[st.language if st.language in repair.BUTTON_QUESTIONS else "en"], repair="degraded")
