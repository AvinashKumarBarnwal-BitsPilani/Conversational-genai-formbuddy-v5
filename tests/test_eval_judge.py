"""run_eval.judge: a turn whose only expectation is an allowed repair (T16) gets a real check instead of none."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location("run_eval", pathlib.Path(__file__).parents[1] / "scripts" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)

EXP = {"repair_ok": ["clarify_field"]}


def _out(repair):
    """A minimal turn outcome with the given repair kind."""
    return {"repair": repair, "resolution": None, "resolved": [], "tools": [], "cited": [], "reply": "", "show": []}


def test_only_repair_ok_passes_when_the_bot_asks_which_box():
    """Asking "which box?" is the right answer to "help me with this form"."""
    assert run_eval.judge(EXP, _out("clarify_field"), {}) == {"repair": True}


def test_only_repair_ok_fails_on_any_other_reply():
    """Answering about a box the user never named, or a vague fallback, fails (before the fix there was no check at all)."""
    assert run_eval.judge(EXP, _out(None), {}) == {"repair": False}
    assert run_eval.judge(EXP, _out("degraded"), {}) == {"repair": False}
