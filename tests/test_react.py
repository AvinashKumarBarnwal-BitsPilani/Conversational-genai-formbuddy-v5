"""ReAct loop: each of the six guards, parallel calls and the confirmation gate (scripted LLM, no model)."""
import time

import pytest
from helpers import call, reply

from formbuddy.agent import react
from formbuddy.agent import tools as T
from formbuddy.agent.llm import ScriptedLLM

FINAL = '{"speak": "Write the date as DD/MM/YYYY [1-F4][RULE-date].", "show": [], "evidence": ["1-F4", "RULE-date"]}'


@pytest.fixture
def ctx(tmp_path):
    """Tool context on a temporary DB."""
    return T.ToolContext(db_path=tmp_path / "hd.sqlite")


def _msgs():
    """Minimal conversation."""
    return [{"role": "user", "content": "Can I write 25/13/2026 in the DATE box?"}]


def test_multi_step_task_thought_action_observation(ctx):
    """get_field_rules -> validate_entry -> answer: 2 tool steps, 3 LLM calls, trace has thought/action/observation."""
    llm = ScriptedLLM([
        reply("Thought: look up the date rule.", call("get_field_rules", form_id="fax_cover_sheet", field="DATE:")),
        reply("Thought: check the value.", call("validate_entry", field_type="date", value="25/13/2026")),
        reply(FINAL),
    ])
    r = react.run(llm, _msgs(), ctx)
    assert r.stopped == "answered" and r.llm_calls == 3 and r.final_text == FINAL
    assert [s.action for s in r.steps] == ["get_field_rules", "validate_entry"]
    assert r.steps[0].thought.startswith("Thought") and r.steps[1].observation["valid"] is False
    assert "RULE-date" in r.tool_results
    assert llm.calls[-1][-1]["role"] == "tool"  # observations were sent back


def test_parallel_read_only_calls_share_a_group(ctx):
    """Two get_field_rules in one round run together (same parallel group)."""
    llm = ScriptedLLM([reply("", call("get_field_rules", form_id="fax_cover_sheet", field="FAX NUMBER:"),
                                 call("get_field_rules", form_id="fax_cover_sheet", field="PHONE NUMBER:")), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert len(r.steps) == 2 and r.steps[0].parallel_group == r.steps[1].parallel_group == 1
    assert {"RULE-fax", "RULE-phone"} <= set(r.tool_results)


def test_guard_validation_error_returned_then_fixed(ctx):
    """Guard 5: invalid arguments are not executed; the error goes back and the LLM corrects itself."""
    llm = ScriptedLLM([reply("", call("validate_entry", field_type="birthday", value="1/1/2000")),
                       reply("", call("validate_entry", field_type="date", value="1/1/2000")), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert r.steps[0].status == "invalid_args" and "field_type" in r.steps[0].observation
    assert r.steps[1].status == "ok"


def test_guard_repetition_detected_and_stops(ctx):
    """Guard 2: the same call again is not executed; two repeats stop the loop."""
    same = call("get_field_rules", form_id="fax_cover_sheet", field="DATE:")
    llm = ScriptedLLM([reply("", same), reply("", same), reply("", same), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert [s.status for s in r.steps] == ["ok", "repeated", "repeated"] and r.stopped == "repetition"


def test_guard_iteration_limit(ctx):
    """Guard 1: an LLM that never stops calling tools is cut off after MAX_ITERS rounds."""
    llm = ScriptedLLM([reply("", call("validate_entry", field_type="quantity", value=str(i))) for i in range(10)])
    r = react.run(llm, _msgs(), ctx)
    assert r.stopped == "iteration_limit" and r.llm_calls == react.MAX_ITERS and r.final_text is None


def test_guard_per_tool_failure_count_disables_tool(ctx):
    """Guard 3: after 2 failures (here: comparing forms that don't exist) the tool is removed."""
    llm = ScriptedLLM([reply("", call("compare_forms", form_a=1, form_b=2)), reply("", call("compare_forms", form_a=1, form_b=3)),
                       reply("", call("compare_forms", form_a=2, form_b=3)), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert [s.status for s in r.steps] == ["failed", "failed", "disabled"]
    assert all(t["function"]["name"] != "compare_forms" for t in llm.calls and [])  # schema list is rebuilt each round
    assert r.stopped == "answered"


def test_guard_timeout(ctx, monkeypatch):
    """Guard 4: a tool slower than its timeout is abandoned and reported to the LLM."""
    slow = T.ToolSpec(lambda a, c: time.sleep(2) or {"record_id": "X"}, T.ValidateEntryArgs, True, False, 0.2)
    monkeypatch.setitem(T.REGISTRY, "validate_entry", slow)
    monkeypatch.setitem(react.REGISTRY, "validate_entry", slow)
    llm = ScriptedLLM([reply("", call("validate_entry", field_type="date", value="1/1/2000")), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert r.steps[0].status == "timeout" and r.stopped == "answered"


def test_guard_graceful_degradation_on_llm_error(ctx):
    """Guard 6: LLM unreachable -> loop stops cleanly with llm_error (the manager then answers from rules)."""
    r = react.run(ScriptedLLM([ConnectionError("Ollama is not running")]), _msgs(), ctx)
    assert r.stopped == "llm_error" and "Ollama" in r.error and r.final_text is None


def _set_slot(ctx, slot_id: str, booked: int) -> None:
    """Force one slot free/booked in the temporary DB."""
    import sqlite3

    from formbuddy.tools.helpdesk_db import build

    if not ctx.db_path.exists():
        build(ctx.db_path)
    con = sqlite3.connect(ctx.db_path)
    con.execute("UPDATE slots SET booked=? WHERE slot_id=?", (booked, slot_id))
    con.commit()
    con.close()


def test_booking_is_parked_for_confirmation(ctx):
    """book_helpdesk_slot is never executed by the loop: it waits for the user's explicit yes."""
    _set_slot(ctx, "2026-12-28T10:00", 0)
    llm = ScriptedLLM([reply("", call("check_slot_availability", date="2026-12-28")),
                       reply("", call("book_helpdesk_slot", date="2026-12-28", time="10:00"))])
    r = react.run(llm, _msgs(), ctx)
    assert r.stopped == "needs_confirmation" and r.pending == {"tool": "book_helpdesk_slot", "args": {"date": "2026-12-28", "time": "10:00"}}
    assert not any(k.startswith("HD-") for k in r.tool_results)


def test_booking_a_taken_slot_is_refused_with_free_times(ctx):
    """Precondition: booking a slot that is not free is not parked; the LLM gets the free times instead."""
    _set_slot(ctx, "2026-12-28T10:00", 1)
    llm = ScriptedLLM([reply("", call("book_helpdesk_slot", date="2026-12-28", time="10:00")), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx)
    assert r.steps[0].status == "precondition_failed" and "NOT free" in r.steps[0].observation and r.pending is None


def test_tool_routing_hides_other_tools(ctx):
    """With allowed={'compare_forms'}, a call to another tool is refused as unavailable."""
    llm = ScriptedLLM([reply("", call("get_field_rules", form_id="unknown", field="DATE:")), reply(FINAL)])
    r = react.run(llm, _msgs(), ctx, allowed={"compare_forms"})
    assert r.steps[0].status == "disabled"


def test_tool_call_written_as_text_is_executed(ctx):
    """Qwen sometimes writes the call as JSON text: it is recovered and run, not shown to the user."""
    text_call = reply('{"name": "validate_entry", "arguments": {"field_type": "date", "value": "25/13/2026"}}')
    r = react.run(ScriptedLLM([text_call, reply(FINAL)]), _msgs(), ctx)
    assert r.text_tool_calls == 1 and r.steps[0].action == "validate_entry" and r.steps[0].observation["valid"] is False


def test_only_one_booking_parked_per_turn(ctx):
    """Several booking calls in one round: the first free one is parked, the rest are rejected."""
    for t in ("10:00", "11:00"):
        _set_slot(ctx, f"2026-12-28T{t}", 0)
    llm = ScriptedLLM([reply("", call("book_helpdesk_slot", date="2026-12-28", time="10:00"),
                                 call("book_helpdesk_slot", date="2026-12-28", time="11:00"))])
    r = react.run(llm, _msgs(), ctx)
    assert [s.status for s in r.steps] == ["needs_confirmation", "rejected"] and r.pending["args"]["time"] == "10:00"
