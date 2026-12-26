"""Fixes from the Day 5 failure analysis of the 63-turn evaluation (docs/07-evaluation.md). One test per failure."""
from dataclasses import replace
from datetime import date

import pytest
from helpers import call, fax_form, perception, reply, voice

from formbuddy.agent.llm import ScriptedLLM
from formbuddy.data.values import date_keys, tidy_asr_dates, user_date, value_supported
from formbuddy.dialogue.manager import Session, answer_problems, unsupported_values
from formbuddy.dialogue.state import DialogueState
from formbuddy.grounding.resolver import resolve


@pytest.fixture
def session(tmp_path):
    """Session with a temporary helpdesk DB, a fixed 'today' and the fax form already shared."""
    def make(script):
        """Build the session with a scripted LLM and share the fax form as turn 1."""
        s = Session(ScriptedLLM(script), run_id="test")
        s.ctx.db_path, s.ctx.today = tmp_path / "hd.sqlite", date(2026, 12, 24)
        s.handle_turn(perception(visual=fax_form()), image_name="fax.png")
        return s
    return make


def _steps(r):
    """All ReAct steps of a turn (first round and the grounding retry)."""
    st = r.trace["stages"]
    return [s for k in ("react", "react_retry") for s in st.get(k, {}).get("steps", [])]


# ---------------------------------------------------------------- dates in any shape
def test_same_date_in_different_shapes_has_one_key():
    """'July 23, 1998', '23/07/1998', '1998-07-23' are one date; '9-Mar-98' and Hindi month names are read too."""
    assert date_keys("July 23, 1998") & date_keys("23/07/1998") & date_keys("1998-07-23")
    assert "9/3/98" in date_keys("9-Mar-98") and "25/12/26" in date_keys("25 दिसंबर 2026")
    assert date_keys("25 दिसंबर 2026") == {"25/12", "25/12/26"}  # no stray date from the digits of "2026"


def test_whisper_comma_date_becomes_a_date():
    """T25: Whisper wrote 'क्या मैं 25, 12, 2026 लिख सकता हूँ?' -> the validators need '25/12/2026'."""
    assert tidy_asr_dates("क्या मैं 25, 12, 2026 लिख सकता हूँ ?") == "क्या मैं 25/12/2026 लिख सकता हूँ ?"


def test_user_date_without_a_year_is_the_next_one():
    """T19: '28 December' means 2026-12-28 (from today), never the year printed on the form."""
    today = date(2026, 12, 24)
    assert user_date("28 December को Help Desk का समय बुक कर दो", today) == "2026-12-28"
    assert user_date("book 2 January", today) == "2027-01-02"
    assert user_date("book a slot", today) is None


def test_reformatted_form_date_is_not_called_invented():
    """V06: the form says 'July 23, 1998', the reply '23/07/1998' -> the same date, not a made-up one."""
    assert unsupported_values("DATE FILED में लिखा है 23/07/1998 [3-F5].", "DATE FILED: July 23, 1998") == []
    assert unsupported_values("Use 24/10/2023.", "DATE FILED: July 23, 1998") == ["24/10/2023"]


def test_value_supported_by_user_or_form():
    """Guard 7's test: a value is fine if the user said it or the form shows it (any date shape, any phone spacing)."""
    assert value_supported("12/10/1998", "DATE: 12/10/98")
    assert not value_supported("24/10/2023", "What should I write in the date field? DATE: 12/10/98")
    assert value_supported("+1 (212) 555-0100", "my number is 212 555 0100")
    assert value_supported("<PHONE_1>", "")  # placeholders are the PII vault's business


# ---------------------------------------------------------------- T02 / T23: invented values
def test_validate_entry_on_an_invented_value_is_rejected(session):
    """T02: 'What should I write in the date field?' -> the LLM 'checks' 24/10/2023 (said by nobody): guard 7 rejects
    the call, the LLM then explains the rule."""
    final = '{"speak": "Write the date as DD/MM/YYYY [1-F4][RULE-date].", "show": [], "evidence": ["1-F4", "RULE-date"]}'
    s = session([reply("", call("validate_entry", field_type="date", value="24/10/2023")),
                 reply("", call("get_field_rules", form_id="fax_cover_sheet", field="DATE:")), reply(final)])
    r = s.handle_turn(perception(voice("What should I write in the date field?")))
    steps = _steps(r)
    assert steps[0]["status"] == "rejected" and "24/10/2023" not in r.speak
    assert r.grounded and "RULE-date" in r.evidence


def test_field_question_without_a_value_needs_the_rule():
    """T23: 'What goes in the DATE box?' answered only with a validity check of some date -> must cite the rule."""
    probs = answer_problems("12/10/1998 is a valid date [VAL-1].", ["VAL-1"], "en", "field", True, False, ["VAL-1"])
    assert any("RULE-" in p for p in probs)
    assert not answer_problems("Yes, valid [VAL-1].", ["VAL-1"], "en", "field", True, True, ["VAL-1"])  # the user proposed a value


# ---------------------------------------------------------------- T19: wrong year
def test_booking_date_gets_the_users_year(session):
    """T19: the LLM asked for 1998-12-28 ('28 December' + the form's year); the tool is run for 2026-12-28."""
    s = session([reply("", call("check_slot_availability", date="1998-12-28")),
                 reply('{"speak": "Free times on 28 December 2026 [SLOTS-2026-12-28].", "show": [], "evidence": ["SLOTS-2026-12-28"]}')])
    r = s.handle_turn(text="Book a helpdesk slot for 28 December")
    obs = _steps(r)[0]["observation"]
    assert obs["date"] == "2026-12-28" and obs["free"]
    assert r.options  # the free times are offered as buttons


# ---------------------------------------------------------------- V02 / V22: read-back
def test_what_is_written_is_answered_from_the_form(session):
    """V02: 'What is written in the DATE box?' -> the value on the form, citing the box; no tool required."""
    s = session([reply('{"speak": "The DATE box says 12/10/98 [1-F4].", "show": [], "evidence": ["1-F4"]}')])
    r = s.handle_turn(text="What is written in the DATE box?")
    assert r.grounded and r.evidence == ["1-F4"] and "12/10/98" in r.speak and r.repair is None


# ---------------------------------------------------------------- V24 / V08: labels
def _state_with(labels: dict[str, str]) -> DialogueState:
    """The fax form with some labels changed, e.g. {'F1': 'To:'}."""
    v = fax_form()
    fields = [replace(f, label=labels.get(f.id, f.label)) for f in v.description.fields]
    st = DialogueState()
    st.add_form("p1", v.quality, v.triage, replace(v.description, fields=fields))
    return st


def test_two_letter_label_is_found_when_named_as_a_box():
    """V24: 'What goes in the To box?' -> the 'To:' box (labels under 3 letters used to be skipped)."""
    st = _state_with({"F1": "To:"})
    r = resolve(st, "What goes in the To box?")
    assert r.status == "resolved" and r.field_id == "F1"
    assert resolve(st, "How to fill the date?").field_id == "F4"  # the word 'to' in a sentence is not the To box


def test_same_label_twice_is_answered_for_both():
    """V08: two 'PHONE:' boxes -> both, with one rule (not 'which box? 1. PHONE: 2. PHONE:')."""
    st = _state_with({"F2": "PHONE:", "F3": "PHONE:"})
    r = resolve(st, "PHONE वाले बॉक्स में क्या लिखना है?")
    assert r.status == "multiple" and {c[1] for c in r.candidates} == {"F2", "F3"} and "printed 2 times" in r.note


def test_month_name_date_counts_as_a_proposed_value(session):
    """T03 (re-run): 'Is 25th December 2026 a valid date for this box?' proposes a value -> citing the check is enough."""
    from formbuddy.agent.tools import _rid

    vid = _rid("VAL", "date", "25/12/2026")
    final = '{"speak": "Yes, 25/12/2026 is a valid date [1-F4][%s].", "show": [], "evidence": ["1-F4", "%s"]}' % (vid, vid)
    s = session([reply("", call("validate_entry", field_type="date", value="25/12/2026")), reply(final)])
    r = s.handle_turn(perception(voice("Is 25th December 2026 a valid date for the DATE box?")))
    assert r.grounded and any(e.startswith("VAL-") for e in r.evidence) and r.repair is None


def test_weekday_and_tomorrow_are_dates():
    """Re-run T28: 'helpdesk slot चाहिए मंडे को' on Thursday 24 Dec 2026 means Monday 28 Dec, not today."""
    today = date(2026, 12, 24)  # a Thursday
    assert user_date("मुझे helpdesk slot चाहिए मंडे को", today) == "2026-12-28"
    assert user_date("book a slot on Thursday", today) == "2026-12-24"
    assert user_date("सोमवार को स्लॉट", today) == "2026-12-28" and user_date("kal ka slot", today) == "2026-12-25"


def test_booking_uses_the_weekday_the_user_said(session):
    """The LLM asked for today's date; the user said Monday -> the tool runs for Monday."""
    s = session([reply("", call("check_slot_availability", date="2026-12-24")),
                 reply('{"speak": "Free times [SLOTS-2026-12-28].", "show": [], "evidence": ["SLOTS-2026-12-28"]}')])
    r = s.handle_turn(text="मुझे helpdesk slot चाहिए मंडे को")
    assert _steps(r)[0]["observation"]["date"] == "2026-12-28"


def test_a_year_the_user_never_said_is_not_their_value():
    """Re-run T13: 'क्या 25 दिसंबर सही तारीख है?' checked as 25/12/2023 -> rejected; 25/12/2026 (this year) is fine."""
    sources = "क्या 25 दिसंबर सही तारीख है? 2026-12-25"
    assert not value_supported("25/12/2023", sources) and value_supported("25/12/2026", sources)


def test_name_read_differently_by_ocr_is_redacted_too():
    """PII check of the evaluation log: OCR read 'MESSAGE TO: <name>' slightly differently from the VLM, so the raw OCR
    line kept the name. The OCR text after a person label is now registered as PII as well."""
    from formbuddy.guardrails.pii import Redactor
    from formbuddy.perception.ocr import OcrLine

    v = fax_form()
    st = DialogueState()
    rec = st.add_form("p1", v.quality, v.triage, v.description)
    red = Redactor()
    red.register_form(rec, [OcrLine("TO: Ravi Kumaar", (102, 345, 236, 360), 0.9)])  # invented name, OCR spelling
    assert "Kumaar" not in red.redact("ocr line: TO: Ravi Kumaar")
