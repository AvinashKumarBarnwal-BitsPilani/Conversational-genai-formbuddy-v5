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

import re
import time
from dataclasses import asdict, dataclass, field

from formbuddy.agent import prompts, react
from formbuddy.agent.llm import ChatModel
from formbuddy.agent.tools import REGISTRY, ToolContext, get_field_rules, validate_args
from formbuddy.dialogue.state import DialogueState
from formbuddy.grounding import evidence as ev
from formbuddy.grounding import repair
from formbuddy.grounding.resolver import Resolution, resolve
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
    if data and data.get("speak"):
        ids = [i for x in data.get("evidence", []) or [] for i in re.split(r"[\[\],\s]+", str(x)) if i]  # "1-F4][RULE-fax" -> 2 ids
        return str(data["speak"]), clean_show([str(x) for x in data.get("show", []) or []], str(data["speak"])), ids
    text = re.sub(r"\[\d+-F\d+\]\s*[^\[\]\n]*?=\s*[^\n]*?\(\w+\)", "", text)  # evidence lines echoed from the context
    lines = [l.strip() for l in re.sub(r"(?im)^\s*(thought|evidence)\s*:.*$", "", text).splitlines() if l.strip()]
    numbered = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l) for l in lines if re.match(r"^\s*(\d+[.)]|[-*•])\s", l)]
    plain = [l for l in lines if not re.match(r"^\s*(\d+[.)]|[-*•])\s", l)]
    speak = " ".join(plain[:2]) or (numbered[0] if numbered else text.strip())
    return speak.replace("Show:", "").strip(), clean_show(numbered, speak), ev.citations(text)


def clean_show(lines: list[str], speak: str) -> list[str]:
    """Screen lines without duplicates, without pure-citation lines and without a copy of the spoken gist."""
    out = []
    for l in lines:
        body = re.sub(r"^\s*\d+[.)]\s*", "", str(l)).strip()
        if not body or not re.sub(r"\[[^\]]*\]|[\s.,;:]", "", body) or body == speak or body in out:
            continue
        out.append(body)
    return out


def is_pure_question(speak: str) -> bool:
    """A one-sentence question (e.g. 'Which time do you prefer?'): allowed without citations. Facts + '?' are not."""
    s = speak.strip()
    return s.endswith("?") and len(re.findall(r"[.!?।]", s)) == 1


def answer_problems(speak: str, cited: list[str], lang: str, intent: str, resolved: bool, value_proposed: bool,
                    turn_tool_ids: list[str]) -> list[str]:
    """Content checks on top of 'cited ids exist': language, and citing the tool evidence this turn needs."""
    problems = []
    if lang == "hi" and not re.search(r"[\u0900-\u097F]", speak):
        problems.append("the reply must be in Hindi (Devanagari script)")
    if is_pure_question(speak):
        return problems
    need = {"booking": ("SLOTS-", "HD-"), "compare": ("CMP-",), "field": ("VAL-",) if value_proposed else ("RULE-", "VAL-")}[intent]
    fresh = [c for c in cited if c in turn_tool_ids]
    if (resolved or intent != "field") and not any(c.startswith(need) for c in fresh):
        problems.append(f"the answer must cite a {' or '.join(p + '...' for p in need)} record created THIS turn: call the tool now and cite its record_id")
    elif turn_tool_ids and not fresh:
        problems.append(f"cite the tool results of this turn: {turn_tool_ids[:6]}")
    return problems


def _lang_of_text(text: str) -> str:
    """'hi' if the text contains Devanagari, else 'en' (for typed / button input)."""
    return "hi" if re.search(r"[ऀ-ॿ]", text) else "en"


class Session:
    """One FormBuddy conversation: state, evidence, LLM and tool context."""

    def __init__(self, llm: ChatModel | None, session_id: str = "dev", run_id: str = "dev") -> None:
        """Create an empty conversation; llm=None runs in degraded (rule-based) mode."""
        self.state = DialogueState(session_id=session_id)
        self.store = ev.EvidenceStore()
        self.llm = llm
        self.ctx = ToolContext(forms=self.state.forms)
        self.run_id = run_id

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

    def _finish(self, tr: TurnTrace, res: TurnResult, t0: float) -> TurnResult:
        """Stamp latency, store the dialogue stage and write the turn's trace record."""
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
            self.store.add_form(rec)
            tr.event(f"form_added:{rec.number}")

        # 2. what did the user say?
        utterance, conf, words = (text or "").strip(), None, []
        voice = perception.voice if perception is not None else None
        if voice is not None and not utterance:
            if voice.repair == "no_speech":
                return self._repair(tr, t0, repair.asr_failure(st, "no_speech"))
            a = voice.asr
            if not st.language_locked:
                st.language = a.language
            if a.low_confidence:
                return self._repair(tr, t0, repair.asr_failure(st, "low_confidence", a.text))
            utterance, conf, words = a.text, a.confidence, a.words
        elif utterance and not st.language_locked:
            st.language = _lang_of_text(utterance)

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
            highlight = self._highlight(res_.candidates)
        elif st.last_field and not about_compare and not about_booking:
            fn, fid = st.last_field
            f = st.form(fn).field(fid) if st.form(fn) else None
            if f:
                notes.append(f"The user was last talking about [{fn}-{fid}] '{f.label}' (type {f.field_type}).")
                highlight = self._highlight([(fn, fid)])
        m = VALUE.search(utterance)
        if m and not about_booking:
            target = resolved_txt or (notes[-1] if notes else "the field in question")
            notes.append(f"The user proposes the value '{m.group(0).strip()}'. Call validate_entry with the field's type ({target}).")
        if len(st.forms) > 1:
            notes.append(f"{len(st.forms)} forms shared; the latest is form {len(st.forms)}, the earlier ones are 1..{len(st.forms) - 1}.")
        if about_booking:
            notes.append(f"Today is {self.ctx.today.isoformat()}. Convert dates the user says to YYYY-MM-DD. If the user gave no time, "
                         f"check availability and ask which free time they want.")
            if st.booking_date:
                notes.append(f"The date being discussed is {st.booking_date} (from [SLOTS-{st.booking_date}]) unless the user names another date.")
            tm = TIME.search(utterance)
            if tm:
                hhmm = f"{int(tm.group(1)):02d}:{tm.group(2) or '00'}"
                day = st.booking_date or "the date the user names"
                notes.append(f"The user chose the time {hhmm} on {day}. Call book_helpdesk_slot with date and time (the system asks them to confirm).")
        intent = "booking" if about_booking else "compare" if about_compare else "field"
        forms_text = "\n".join(f.compact() for f in st.forms)
        earlier = [f"{m['role']}: {m['content'][:160]}" for m in st.history[:-1][-6:]]
        messages = [{"role": "system", "content": prompts.system_prompt(st.language)},
                    {"role": "user", "content": prompts.turn_context(forms_text, resolved_txt, tid, utterance, st.language, conf, notes, earlier)}]

        allowed = TOOLS_FOR[intent]
        rr = react.run(self.llm, messages, self.ctx, allowed=allowed) if self.llm is not None else react.ReactResult(None, stopped="llm_error", error="no LLM configured")
        tr.stage("react", rr.trace(), rr.llm_latency_s)
        for rid, out in rr.tool_results.items():
            self.store.add_tool("tool", out)
            if rid.startswith("SLOTS-") and out.get("date"):
                st.booking_date = out["date"]

        if rr.stopped == "needs_confirmation" and rr.pending:
            return self._ask_confirmation(tr, t0, rr)

        if rr.final_text is None:  # 8. graceful degradation
            tr.event(f"degraded:{rr.stopped}")
            return self._finish(tr, self._fallback(res_, highlight), t0)

        # 7. parse + grounding check (one self-correction round if it fails)
        resolved = res_.status in ("resolved", "multiple")
        proposed = bool(m and not about_booking)

        def checked(text: str, turn_ids: list[str]):
            """Parse a final answer and run the citation + content checks on it."""
            sp, sh, ci = parse_final(text)
            g = ev.check(sp + " " + " ".join(sh), ci, self.store, is_pure_question(sp))
            probs = answer_problems(sp, g.cited, st.language, intent, resolved, proposed, turn_ids)
            if g.ok and probs:
                g = ev.GroundingCheck(False, g.cited, [], "; ".join(probs))
            return sp, sh, g

        speak, show, gc = checked(rr.final_text, list(rr.tool_results))
        if not gc.ok and self.llm is not None:
            tr.event(f"grounding_retry:{gc.reason}")
            messages.append({"role": "assistant", "content": rr.final_text})
            messages.append({"role": "user", "content": (
                f"CHECK FAILED: {gc.reason}. Only these ids exist: "
                f"{', '.join(sorted(self.store.items))[:1500]}. Call the tool you need (its record_id is created when it runs) "
                f"or cite only existing ids, then reply with the JSON again.")})
            rr2 = react.run(self.llm, messages, self.ctx, allowed=allowed)
            tr.stage("react_retry", rr2.trace(), rr2.llm_latency_s)
            for out in rr2.tool_results.values():
                self.store.add_tool("tool", out)
            if rr2.stopped == "needs_confirmation" and rr2.pending:
                return self._ask_confirmation(tr, t0, rr2)
            if rr2.final_text:
                speak, show, gc = checked(rr2.final_text, list(rr.tool_results) + list(rr2.tool_results))
        tr.stage("grounding_check", asdict(gc), 0.0)
        if not gc.ok:
            tr.event(f"ungrounded:{gc.reason}")
            return self._finish(tr, TurnResult(
                self._say("I'm not sure about that from what I can see. Could you point to the box or ask again?",
                          "जो मुझे दिख रहा है उससे मैं पक्का नहीं कह सकता। क्या आप बॉक्स पर टैप करेंगे या फिर से पूछेंगे?"),
                grounded=False, highlight=highlight, resolution=asdict(res_)), t0)
        if intent == "booking":  # no slot parked or booked yet -> the next turn stays a booking turn
            st.pending_intent = {"intent": "booking"}
        return self._finish(tr, TurnResult(speak, show, evidence=gc.cited, highlight=highlight, resolution=asdict(res_)), t0)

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
