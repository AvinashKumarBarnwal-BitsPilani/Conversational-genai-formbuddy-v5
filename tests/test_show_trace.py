"""show_trace --steps prints the ReAct loop as thought -> action -> observation (rubric R3: the trace shows the loop)."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location("show_trace", pathlib.Path(__file__).parents[1] / "scripts" / "show_trace.py")
show_trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(show_trace)

REC = {"turn": 5, "inputs": {"text": None}, "stages": {
    "asr": {"text": "What do I write in the fax number and phone number boxes?"},
    "react": {"llm_calls": 2, "stopped": "answered", "steps": [
        {"iteration": 1, "thought": "Check both fields.", "action": "get_field_rules", "arguments": {"field": "FAX NUMBER:"},
         "observation": {"record_id": "RULE-fax"}, "status": "ok", "parallel_group": 1},
        {"iteration": 1, "thought": "Check both fields.", "action": "get_field_rules", "arguments": {"field": "PHONE NUMBER:"},
         "observation": {"record_id": "RULE-phone"}, "status": "ok", "parallel_group": 1}]},
    "dialogue": {"speak": "Write the fax number with its area code."}}}


def test_steps_show_thought_action_observation(capsys):
    show_trace.print_steps(REC)
    out = capsys.readouterr().out
    assert out.count("thought:") == 2 and out.count("action:") == 2 and out.count("observation:") == 2
    assert "get_field_rules" in out and "parallel group 1" in out and "RULE-phone" in out
    assert "final reply: Write the fax number" in out


def test_turn_without_react_prints_only_the_reply(capsys):
    show_trace.print_steps({"turn": 1, "inputs": {}, "stages": {"dialogue": {"speak": "I didn't hear anything."}}})
    out = capsys.readouterr().out
    assert "thought:" not in out and "final reply: I didn't hear anything." in out
