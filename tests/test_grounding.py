"""'This box' resolver, evidence check, repair controller and the turn manager (scripted LLM, no models)."""
import pytest
from helpers import call, fax_form, perception, reply, voice

from formbuddy.agent.llm import ScriptedLLM
from formbuddy.dialogue.manager import Session
from formbuddy.dialogue.state import DialogueState
from formbuddy.grounding import evidence as ev
from formbuddy.grounding.resolver import resolve


def _state(n_forms: int = 1) -> DialogueState:
    """Dialogue state with n copies of the fax cover sheet."""
    st = DialogueState()
    for i in range(n_forms):
        v = fax_form(1900.0 - 900 * i)
        st.add_form(f"photo{i + 1}", v.quality, v.triage, v.description)
    return st


# ---------------------------------------------------------------- resolver
@pytest.mark.parametrize("utterance, tap, want, method", [
    ("what goes here?", (190, 414), "F4", "tap"),  # tap on the DATE value
    ("What do I write in FAX NUMBER?", None, "F2", "label"),
    ("Yeh DATE wala box mein kya likhna hai?", None, "F4", "label"),
    ("ये देट वाला बोक्स में क्या लिखना है?", None, "F4", "label"),  # Whisper-small's "देट" -> "date" (loanword map) -> label DATE:
    ("तारीख वाले खाने में क्या भरना है?", None, "F4", "type"),  # Hindi word for date
    ("FACTS NUMBER में क्या भरना है?", None, "F2", "type"),  # turbo's mishearing of FAX -> fax kind
])
def test_resolver_finds_the_box(utterance, tap, want, method):
    """Tap, printed label (Latin or transliterated Devanagari) and Hindi field words all resolve to one box."""
    r = resolve(_state(), utterance, tap)
    assert (r.status, r.field_id, r.method) == ("resolved", want, method)


def test_bare_this_box_is_ambiguous_then_number_resolves():
    """'What goes in this box?' with no tap/name -> numbered candidates; answering '2' picks the second."""
    st = _state()
    r = resolve(st, "What goes in this box?")
    assert r.status == "ambiguous" and len(r.candidates) >= 2
    st.pending_clarification = r.candidates
    pick = resolve(st, "दूसरा")
    assert pick.status == "resolved" and pick.field_id == r.candidates[1][1] and pick.method == "clarification"


def test_this_box_reuses_last_field():
    """After talking about DATE, 'and this box?' means the same box (context)."""
    st = _state()
    st.last_field = (1, "F4")
    assert resolve(st, "is this box mandatory?").field_id == "F4"


def test_earlier_form_reference_picks_form_one():
    """With two forms, 'DATE in the previous form' resolves on form 1; default is the latest form."""
    st = _state(2)
    assert resolve(st, "DATE in the previous form").form == 1
    assert resolve(st, "DATE").form == 2


# ---------------------------------------------------------------- evidence check
def test_grounding_check():
    """Known citations pass; unknown ids or no citation fail; a pure question may cite nothing."""
    store = ev.EvidenceStore()
    st = _state()
    store.add_form(st.forms[0])
    assert ev.check("Write DD/MM/YYYY [1-F4]", [], store).ok
    assert not ev.check("Write DD/MM/YYYY [9-F9]", [], store).ok
    assert not ev.check("Write DD/MM/YYYY", [], store).ok
    assert ev.check("Which box do you mean?", [], store, is_question=True).ok
    assert ev.citations("x [1-F4, RULE-date] y [Q1]") == ["1-F4", "RULE-date", "Q1"]


# ---------------------------------------------------------------- manager end to end (scripted LLM)
@pytest.fixture
def session(tmp_path):
    """Session with a temporary helpdesk DB and the fax form already shared."""
    def make(script):
        """Build the session with a scripted LLM (None = no LLM) and share the fax form as turn 1."""
        s = Session(ScriptedLLM(script) if script is not None else None, run_id="test")
        s.ctx.db_path = tmp_path / "hd.sqlite"
        s.handle_turn(perception(visual=fax_form()), image_name="fax.png")
        return s
    return make


def test_turn_happy_path_is_grounded_and_highlights_box(session):
    """Tap + question -> tools -> JSON answer citing real evidence -> grounded reply with the DATE box highlighted."""
    final = '{"speak": "Write the date as DD/MM/YYYY [1-F4][RULE-date].", "show": ["1. Day", "2. Month"], "evidence": ["1-F4", "RULE-date"]}'
    s = session([reply("", call("get_field_rules", form_id="fax_cover_sheet", field="DATE:")), reply(final)])
    r = s.handle_turn(perception(voice("What goes in this box?")), tap=(190, 414))
    assert r.grounded and r.evidence == ["1-F4", "RULE-date"] and r.highlight[0]["field"] == "F4"
    assert r.trace["stages"]["react"]["llm_calls"] == 2


def test_turn_with_invented_evidence_asks_instead(session):
    """Invented evidence, box unknown -> a question instead of a confident wrong answer."""
    s = session([reply('{"speak": "Write your PAN number [1-F9].", "show": [], "evidence": ["1-F9"]}')])
    r = s.handle_turn(text="What is this form for?")
    assert not r.grounded and r.speak.endswith("?")


def test_invented_evidence_for_known_box_falls_back_to_its_rule(session):
    """Invented evidence, box known -> the rule-based answer for THAT box (cited from the tool), not the made-up one."""
    s = session([reply('{"speak": "Write your PAN number [1-F9].", "show": [], "evidence": ["1-F9"]}')])
    r = s.handle_turn(text="What goes in FAX NUMBER?")
    assert r.repair == "degraded" and "PAN" not in r.speak and any(e.startswith("RULE-") for e in r.evidence)


def test_answer_about_a_neighbour_box_is_rejected():
    """The user picked box 3 (TO:) but the answer cites the FAX NUMBER box -> check fails (seen in the UI test)."""
    from formbuddy.dialogue.manager import answer_problems

    probs = answer_problems("Write the fax number [1-F4][RULE-fax].", ["1-F4", "RULE-fax"], "en", "field", True, False,
                            ["RULE-fax"], ("1-F3", "TO:"))
    assert any("1-F3" in p for p in probs)


def test_low_asr_confidence_confirm_then_buttons(session):
    """R1: first low-confidence turn -> 'Did you say...?'; second -> switch to buttons (modality switch)."""
    s = session([])
    r1 = s.handle_turn(perception(voice("बूग करती जीए", "hi", 0.5)))
    assert r1.repair == "confirm_asr" and "क्या आपने कहा" in r1.speak
    r2 = s.handle_turn(perception(voice("अथाएज", "hi", 0.4)))
    assert r2.repair == "switch_to_buttons" and r2.input_mode == "buttons" and len(r2.options) == 4


def test_ambiguous_box_asks_with_numbered_boxes(session):
    """R3: 'this box' without a tap -> numbered boxes + which one?"""
    r = session([]).handle_turn(text="What goes in this box?")
    assert r.repair == "clarify_field" and r.highlight and r.highlight[0]["n"] == 1


def test_blurry_photo_and_off_scope_image_repairs(session):
    """R2 and off-scope come from perception repairs."""
    s = session([])
    blurry = fax_form(20.0)
    blurry.repair = "retake_photo"
    assert s.handle_turn(perception(visual=blurry)).repair == "retake_photo"
    cat = fax_form()
    cat.repair = "off_scope_image"
    assert s.handle_turn(perception(visual=cat)).repair == "off_scope_image"


def test_booking_needs_explicit_yes(session):
    """Booking is asked first, executed only after 'हाँ', and the reply cites the booking reference."""
    s = session([reply("", call("check_slot_availability", date="2026-12-28")),
                 reply("", call("book_helpdesk_slot", date="2026-12-28", time="10:00"))])
    import sqlite3
    from formbuddy.tools.helpdesk_db import build
    build(s.ctx.db_path)
    sqlite3.connect(s.ctx.db_path).execute("UPDATE slots SET booked=0 WHERE slot_id='2026-12-28T10:00'").connection.commit()
    ask = s.handle_turn(text="Book a helpdesk slot on 28 December at 10")
    assert "yes or no" in ask.speak and s.state.pending_confirmation
    done = s.handle_turn(text="हाँ")
    assert done.evidence[0].startswith("HD-") and "बुक" in done.speak


def test_no_llm_degrades_to_rule_based_answer(session):
    """Guard 6 at the dialogue level: no LLM -> rule from get_field_rules, still cited."""
    r = session(None).handle_turn(text="What goes in FAX NUMBER?")
    assert r.repair == "degraded" and "RULE-fax" in r.evidence and "1-F2" in r.evidence


def test_second_form_comparison_cites_both(session):
    """Two forms shared; 'is this one worse than the one before?' -> compare_forms; answer cites Q1 and Q2."""
    final = '{"speak": "Yes, this photo is blurrier than the first one [Q1][Q2][CMP-1-2].", "show": [], "evidence": ["Q1", "Q2", "CMP-1-2"]}'
    s = session([reply("", call("compare_forms", form_a=1, form_b=2)), reply(final)])
    s.handle_turn(perception(visual=fax_form(150.0)), image_name="second.png")
    r = s.handle_turn(text="Is this one worse than the photo I sent before?")
    assert r.grounded and {"Q1", "Q2", "CMP-1-2"} <= set(r.evidence)


def test_two_named_fields_resolve_as_multiple_not_ambiguous():
    """'fax number and phone number' = two different fields (both meant), not one ambiguous box."""
    r = resolve(_state(), "What do I write in the fax number and phone number boxes?")
    assert r.status == "multiple" and {fid for _, fid in r.candidates} == {"F2", "F3"}


def test_parse_final_tolerates_plain_text():
    """A non-JSON answer still yields a short gist, deduplicated screen lines and its citations."""
    from formbuddy.dialogue.manager import parse_final

    text = "Write the date as DD/MM/YYYY [1-F4][RULE-date].\n\n1. Day first\n2. Then month\n2. Then month\n\nevidence: [1-F4]"
    speak, show, cited = parse_final(text)
    assert speak.startswith("Write the date") and show == ["Day first", "Then month"] and cited[:2] == ["1-F4", "RULE-date"]


def test_grounding_retry_lets_llm_call_the_missing_tool(session):
    """LLM first cites RULE-fax without calling the tool -> told so -> calls it -> grounded answer."""
    bad = '{"speak": "Write the fax number [1-F2][RULE-fax].", "show": [], "evidence": ["1-F2", "RULE-fax"]}'
    s = session([reply(bad), reply("", call("get_field_rules", form_id="fax_cover_sheet", field="FAX NUMBER:")), reply(bad)])
    r = s.handle_turn(text="What goes in FAX NUMBER?")
    assert r.grounded and "RULE-fax" in r.evidence and any(e.startswith("grounding_retry") for e in r.trace["events"])


def test_value_proposal_note_reaches_the_llm(session):
    """'Can I write 25/13/2026?' after talking about DATE -> the LLM is told to validate that value for [1-F4]."""
    final = '{"speak": "No, month 13 does not exist [1-F4][VAL-x].", "show": [], "evidence": ["1-F4"]}'
    s = session([reply(final)])
    s.state.last_field = (1, "F4")
    s.handle_turn(text="क्या मैं 25/13/2026 लिख सकता हूँ?")
    prompt = next(m["content"] for m in s.llm.calls[0] if m["role"] == "user" and "USER [" in m["content"])
    assert "25/13/2026" in prompt and "validate_entry" in prompt and "[1-F4]" in prompt


def test_answer_checks_question_loophole_language_and_tool_citation():
    """Facts + a trailing '?' still need evidence; Hindi turns need Devanagari; box answers must cite RULE/VAL."""
    from formbuddy.dialogue.manager import answer_problems, is_pure_question

    assert is_pure_question("Which time do you prefer?")
    assert not is_pure_question("Form 2 is clearer. Is this helpful?")
    assert answer_problems("Write DD/MM/YYYY [1-F4].", ["1-F4"], "hi", "field", True, False, [])  # English + no RULE
    assert answer_problems("DD/MM/YYYY में लिखें [1-F4][RULE-date]।", ["1-F4", "RULE-date"], "hi", "field", True, False, ["RULE-date"]) == []
    assert answer_problems("Form 2 is sharper [Q2].", ["Q2"], "en", "compare", False, False, ["CMP-1-2"])  # must cite CMP


def test_parse_final_splits_glued_evidence_ids():
    """'1-F4][1-F5][RULE-fax' inside one evidence entry becomes three ids."""
    from formbuddy.dialogue.manager import parse_final

    _, _, ids = parse_final('{"speak": "x", "show": [], "evidence": ["1-F4][1-F5][RULE-fax"]}')
    assert ids == ["1-F4", "1-F5", "RULE-fax"]


def test_three_turn_booking_flow_keeps_the_topic(session):
    """'book on 28 Dec' -> 'which time?' -> '11 बजे वाला' (no 'book' word) -> confirm -> 'हाँ' -> booked."""
    import sqlite3

    from formbuddy.tools.helpdesk_db import build

    s = session([
        reply("", call("check_slot_availability", date="2026-12-28")),
        reply('{"speak": "Which time works for you?", "show": [], "evidence": ["SLOTS-2026-12-28"]}'),
        reply("", call("book_helpdesk_slot", date="2026-12-28", time="11:00")),
    ])
    build(s.ctx.db_path)
    con = sqlite3.connect(s.ctx.db_path)
    con.execute("UPDATE slots SET booked=0 WHERE slot_date='2026-12-28'")
    con.commit()
    con.close()
    ask = s.handle_turn(text="Book a helpdesk slot on 28 December")
    assert ask.speak.endswith("?") and s.state.pending_intent == {"intent": "booking"} and s.state.booking_date == "2026-12-28"
    conf = s.handle_turn(text="11 बजे वाला")
    prompt = next(m["content"] for m in s.llm.calls[-1] if m["role"] == "user")
    assert "11:00 on 2026-12-28" in prompt and s.state.pending_confirmation["args"]["time"] == "11:00"
    assert "हाँ या नहीं" in conf.speak
    done = s.handle_turn(text="हाँ")
    assert done.evidence[0].startswith("HD-")


def test_bare_yes_with_nothing_pending_is_answered_without_llm(session):
    """'हाँ' with no question pending -> instant 'yes to what?' (no LLM call, no long loop)."""
    s = session([])
    r = s.handle_turn(text="हाँ")
    assert "किस बात" in r.speak and s.llm.calls == []


def test_bare_yes_during_booking_lists_free_times(session):
    """Mid-booking (bot asked for a time), a bare 'yes' gets the free times again, not an LLM round."""
    s = session([reply("", call("check_slot_availability", date="2026-12-28")),
                 reply('{"speak": "Free times are listed [SLOTS-2026-12-28].", "show": [], "evidence": ["SLOTS-2026-12-28"]}')])
    s.handle_turn(text="Book a helpdesk slot on 28 December")
    r = s.handle_turn(text="yes")
    assert "Which time" in r.speak and r.evidence == ["SLOTS-2026-12-28"] and len(s.llm.calls) == 2


@pytest.mark.parametrize("raw, want", [
    ('दिनांक सही है [1-F6]. {"show": ["x"], "evidence": ["1-F6"]}', "दिनांक सही है [1-F6]."),
    ('{"speak": "Write it as shown [1-F4]. 335-7392 (fax)", "show": [], "evidence": ["1-F4"]}', "Write it as shown [1-F4]."),
])
def test_parse_final_strips_json_tails_and_echoes(raw, want):
    """Spoken text loses glued JSON fragments and echoed 'value (type)' tails (Day 3 review)."""
    from formbuddy.dialogue.manager import parse_final

    assert parse_final(raw)[0] == want


def test_booking_question_offers_free_times_as_buttons(session):
    """When the bot asks which time, the free times come back as option buttons and a screen line."""
    s = session([reply("", call("check_slot_availability", date="2026-12-28")),
                 reply('{"speak": "Which time works for you?", "show": [], "evidence": ["SLOTS-2026-12-28"]}')])
    r = s.handle_turn(text="Book a helpdesk slot on 28 December")
    assert r.options and all(":" in o for o in r.options) and r.show[0].startswith("Free times on 28 December 2026")


def test_spoken_number_variants_pick_the_option():
    """Whisper writes a short spoken 'तीन' as 'तिन'; that still picks option 3."""
    from formbuddy.grounding.resolver import _choice_number

    assert _choice_number("तिन") == 3 and _choice_number("थ्री") == 3 and _choice_number("box 3 की बात कर रहा हूँ") == 3


def test_fake_citations_are_dropped():
    """'[1-फ़ैक्स नंबर:]' is not an evidence id; repeated ids are shown once."""
    from formbuddy.dialogue.manager import _drop_fake_cites

    assert _drop_fake_cites("Write it [RULE-fax] [1-फ़ैक्स नंबर:] here [RULE-fax][1-F4]") == "Write it [RULE-fax] here [1-F4]"


def test_misheard_box_still_means_this_box():
    """Whisper wrote 'इस पोक्स में क्या लिखना है?' in the UI test; that is still 'this box' (-> clarification, not a guess)."""
    from formbuddy.grounding.resolver import DEICTIC, _has_any

    assert _has_any("इस पोक्स में क्या लिखना है?", DEICTIC)


def test_invented_values_are_caught():
    """'Use 24/10/2023' when that date is nowhere in the evidence is invented (T7 run, turn T02); the form's own date in
    another format, a slot date and the user's own value are fine."""
    from formbuddy.dialogue.manager import unsupported_values

    assert unsupported_values("Great! Use 24/10/2023 for the date field.", "DATE: = 12/10/98 today 2026-12-24") == ["24/10/2023"]
    assert unsupported_values("The form says 12/10/1998 [1-F6].", "DATE: = 12/10/98") == []
    assert unsupported_values("Book 28 December 2026 at 11:00.", "SLOTS 2026-12-28 free 11:00") == []
    assert unsupported_values("Yes, 25/12/2026 is valid.", "user: can I write 25/12/2026") == []


def test_named_box_the_form_does_not_have_is_not_the_previous_box():
    """'Which box is for the signature?' on a fax sheet: no signature box -> 'none', not the last box (T7 run, turn T06)."""
    st = _state()
    st.last_field = (1, "F4")
    r = resolve(st, "Which box is for the signature?")
    assert r.status == "none" and "signature" in r.note
    assert resolve(st, "is this box mandatory?").field_id == "F4"  # a plain "this box" still means the last box


def test_booking_time_must_come_from_the_user(session):
    """'Book a slot for 28 December' (no time): the LLM's own pick (11:00) is NOT parked; the free times are offered.
    Then '11:00' parks it, repeating '11:00' keeps the question open, and 'yes' books (T7 run, turns T08-T09)."""
    from formbuddy.dialogue.manager import user_time

    assert user_time("11:00") == "11:00" and user_time("11 बजे") == "11:00" and user_time("at 10") == "10:00"
    assert user_time("Book a slot for 28 December") is None and user_time("at 28 December") is None
    s = session([reply("", call("book_helpdesk_slot", date="2026-12-28", time="11:00")),
                 reply("", call("book_helpdesk_slot", date="2026-12-28", time="11:00"))])
    ask_time = s.handle_turn(text="Book a helpdesk slot for 28 December")
    assert not s.state.pending_confirmation and "11:00" in ask_time.options
    ask_yes = s.handle_turn(text="11:00")
    assert s.state.pending_confirmation and "yes or no" in ask_yes.speak
    again = s.handle_turn(text="11:00")
    assert s.state.pending_confirmation and "yes or no" in again.speak
    done = s.handle_turn(text="Yes, please book it.")
    assert done.evidence[0].startswith("HD-")


def test_compare_answer_citing_only_its_parts_is_credited_to_the_record(session):
    """The model cites Q1/Q2 (parts of the comparison) but not CMP-1-2: still grounded, CMP-1-2 added (T7 run, T10)."""
    final = '{"speak": "The second photo is less sharp than the first [Q1][Q2].", "show": [], "evidence": ["Q1", "Q2"]}'
    s = session([reply("", call("compare_forms", form_a=1, form_b=2)), reply(final)])
    s.handle_turn(perception(visual=fax_form(150.0)), image_name="second.png")
    r = s.handle_turn(text="Is this one worse than the photo I sent before?")
    assert r.grounded and "CMP-1-2" in r.evidence
