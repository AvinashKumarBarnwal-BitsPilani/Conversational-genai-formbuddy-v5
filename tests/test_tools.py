"""Tools: schemas match Pydantic, validators behave, booking DB works (temporary DB, no models)."""
import pytest

from formbuddy.agent import tools as T
from formbuddy.dialogue.state import DialogueState


@pytest.fixture
def ctx(tmp_path):
    """Tool context on a fresh temporary helpdesk DB."""
    return T.ToolContext(db_path=tmp_path / "hd.sqlite")


def _run(name, ctx, **args):
    """Validate + execute like the ReAct loop does."""
    model, err = T.validate_args(name, args)
    assert err is None, err
    return T.REGISTRY[name].fn(model, ctx)


def test_json_schemas_match_pydantic_models():
    """Every JSON schema lists the same required fields as its Pydantic model, forbids extras, and has a description."""
    for s in T.TOOL_SCHEMAS:
        fn = s["function"]
        model = T.REGISTRY[fn["name"]].args_model
        assert set(fn["parameters"]["required"]) == {n for n, f in model.model_fields.items() if f.is_required()}
        assert fn["parameters"]["additionalProperties"] is False and fn["description"]
        assert all("description" in p for p in fn["parameters"]["properties"].values())


def test_schemas_use_enums_and_ranges():
    """Rubric: enums (form_id, field_type, time) and ranges/patterns (dates, form numbers)."""
    props = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in T.TOOL_SCHEMAS}
    assert "enum" in props["get_field_rules"]["form_id"] and "enum" in props["validate_entry"]["field_type"]
    assert "enum" in props["book_helpdesk_slot"]["time"] and "pattern" in props["check_slot_availability"]["date"]
    assert props["compare_forms"]["form_a"]["minimum"] == 1


def test_pydantic_rejects_bad_arguments_with_helpful_message():
    """Wrong enum value, extra argument and bad date pattern all give an error the LLM can act on."""
    _, err = T.validate_args("validate_entry", {"field_type": "birthday", "value": "1/1/2000"})
    assert "field_type" in err and "call again" in err
    _, err = T.validate_args("check_slot_availability", {"date": "28 Dec", "urgent": True})
    assert "date" in err and "urgent" in err
    _, err = T.validate_args("nope", {})
    assert "Unknown tool" in err


def test_get_field_rules_maps_label_and_applies_form_override(ctx):
    """'DATE:' -> RULE-date; a fax cover sheet adds its own note for the page count."""
    r = _run("get_field_rules", ctx, form_id="fax_cover_sheet", field="DATE:")
    assert r["record_id"] == "RULE-date" and r["rule_hi"]
    pages = _run("get_field_rules", ctx, form_id="fax_cover_sheet", field="NUMBER OF PAGES INCLUDING COVER SHEET:")
    assert "cover sheet" in pages["rule_en"].lower()
    unk = _run("get_field_rules", ctx, form_id="unknown", field="Recasing")
    assert unk["found"] is False


@pytest.mark.parametrize("ftype, value, valid", [
    ("date", "25/12/2026", True), ("date", "25/13/2026", False), ("date", "31/02/2026", False),
    ("phone", "(336) 335-7363", True), ("phone", "12AB45", False), ("phone", "123", False),
    ("signature", "Asha Kumari", False), ("quantity", "3", True), ("quantity", "three", False),
    ("amount", "₹2,500", True), ("person_name", "ASHA KUMARI", True), ("email", "a@b.in", True),
])
def test_validate_entry(ctx, ftype, value, valid):
    """Validators: real dates only, digits for phone, handwritten signature, numbers, amounts, names."""
    r = _run("validate_entry", ctx, field_type=ftype, value=value)
    assert r["valid"] is valid and r["reason_en"] and r["reason_hi"] and r["record_id"].startswith("VAL-")


def test_bad_month_is_explained(ctx):
    """Month 13 gets a specific explanation, in both languages."""
    r = _run("validate_entry", ctx, field_type="date", value="25/13/2026")
    assert "Month 13" in r["reason_en"] and "13" in r["reason_hi"]


def test_slots_weekend_holiday_and_range(ctx):
    """Weekends/holidays have no slots and suggest the next free date; out-of-range dates are refused."""
    sat = _run("check_slot_availability", ctx, date="2026-12-26")
    assert sat["free"] == [] and "weekend" in sat["note"].lower() and sat["next_free_date"]
    xmas = _run("check_slot_availability", ctx, date="2026-12-25")
    assert "Christmas" in xmas["note"]
    assert _run("check_slot_availability", ctx, date="2027-06-01")["free"] == []
    mon = _run("check_slot_availability", ctx, date="2026-12-28")
    assert mon["record_id"] == "SLOTS-2026-12-28" and isinstance(mon["free"], list)


def test_booking_writes_once(ctx):
    """A free slot books once and gets a reference; booking it again fails."""
    free = _run("check_slot_availability", ctx, date="2026-12-28")["free"]
    t = free[0]
    first = _run("book_helpdesk_slot", ctx, date="2026-12-28", time=t)
    assert first["booked"] and first["booking_ref"].startswith("HD-")
    again = _run("book_helpdesk_slot", ctx, date="2026-12-28", time=t)
    assert again["booked"] is False


def test_compare_forms_uses_both_forms(ctx):
    """compare_forms reports quality and blank fields of both forms and names the blurrier one."""
    from helpers import fax_form

    st = DialogueState()
    for blur in (1900.0, 150.0):
        v = fax_form(blur)
        st.add_form(f"photo{blur}", v.quality, v.triage, v.description)
    ctx.forms = st.forms
    r = _run("compare_forms", ctx, form_a=1, form_b=2)
    assert r["record_id"] == "CMP-1-2" and r["sharper_photo"] == "form 1" and "Form 2 is the blurrier" in r["verdict"]
    assert r["a"]["evidence"] == "Q1" and r["b"]["evidence"] == "Q2" and r["b"]["blank_fields"]
    assert "error" in _run("compare_forms", ctx, form_a=1, form_b=3)


def test_closed_day_also_gives_next_free_date_and_summary(tmp_path):
    """Christmas is closed -> the same call returns the next free date's times and a ready Hindi/English sentence."""
    from formbuddy.agent.tools import CheckSlotArgs, ToolContext, check_slot_availability

    ctx = ToolContext(db_path=tmp_path / "hd.sqlite")
    out = check_slot_availability(CheckSlotArgs(date="2026-12-25"), ctx)
    assert out["free"] == [] and out["next_free"]["free"] and out["next_free"]["date"] == out["next_free_date"]
    assert "25 December 2026" in out["summary_en"] and "25 दिसंबर 2026" in out["summary_hi"]
    assert all(t in out["summary_hi"] for t in out["next_free"]["free"])


def test_date_written_with_a_month_name_is_valid():
    """The LLM passes the spoken form '25 दिसंबर 2026'; it is a real date (the validator said 'not a real date': T7 run, T13)."""
    from formbuddy.agent.tools import ValidateEntryArgs, ToolContext, validate_entry

    for v in ("25 दिसंबर 2026", "25th December 2026", "December 25, 2026"):
        out = validate_entry(ValidateEntryArgs(field_type="date", value=v), ToolContext())
        assert out["valid"] and out["normalised"] == "25/12/2026"
    assert not validate_entry(ValidateEntryArgs(field_type="date", value="30 फ़रवरी 2026"), ToolContext())["valid"]
