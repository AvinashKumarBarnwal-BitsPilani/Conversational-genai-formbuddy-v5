"""Scripted multi-turn conversation with the REAL LLM, showing hear -> see -> act -> ground -> repair -> reply.

Turns (voice turns use the student's recordings in data/audio/raw/):
   1. image: fax cover sheet                          -> "Got your form"
   2. voice hi01 + tap on the DATE box                -> get_field_rules, Hindi answer citing the box
   3. text "क्या मैं 25/13/2026 लिख सकता हूँ?"           -> validate_entry: invalid month (multi-step)
   4. voice en04 (FAX and PHONE boxes)                -> two get_field_rules in parallel
   5. text "What goes in this box?" (no tap)          -> repair R3: numbered boxes
   6. text "2"                                        -> resolved from the clarification
   7. image: a second form                            -> "Got your form"
   8. text "Is this one worse than the one I sent before?" -> compare_forms, evidence from both forms
   9. text "Book a helpdesk slot on 28 December"      -> check availability -> asks which free time
  10. text "11 बजे वाला स्लॉट बुक कर दो"                  -> books 11:00? -> asks to confirm (yes/no)
  11. text "हाँ"                                       -> booking executed, reference cited
--fast       : form descriptions from FUNSD ground truth (oracle) so it runs in minutes on a CPU laptop
--real-vision: the real VLM + OCR (about 5 min per form on CPU)
Run:  python scripts/demo_dialogue.py --fast
"""
from __future__ import annotations

import argparse
import sys
import time

from PIL import Image

from formbuddy.agent.llm import OllamaLLM
from formbuddy.config import DATA_DIR
from formbuddy.data.funsd import load_form
from formbuddy.dialogue.manager import Session, TurnResult
from formbuddy.pipeline import PerceptionResult, perceive_turn

FORM_1, FORM_2 = "82092117", "82250337_0338"
AUDIO = DATA_DIR / "audio" / "raw"


def show(n: int, user: str, r: TurnResult) -> None:
    """Print one turn: what the user did, what the bot says/shows, its evidence and repair."""
    print(f"\n── Turn {n} ── USER: {user}")
    print(f"   BOT [{r.language}] says : {r.speak}")
    for line in r.show:
        print(f"                  shows: {line}")
    if r.options:
        print(f"                options: {r.options}")
    if r.highlight:
        print(f"              highlight: {[(h['n'], h['label'], h['bbox']) for h in r.highlight]}")
    stages = r.trace.get("stages", {})
    calls = [f"{s['action']}{'∥' if s.get('parallel_group') else ''}:{s['status']}" for s in stages.get("react", {}).get("steps", [])]
    calls += [f"retry→{s['action']}:{s['status']}" for s in stages.get("react_retry", {}).get("steps", [])]
    print(f"   evidence={r.evidence} grounded={r.grounded} repair={r.repair} tools={calls} ({r.latency_s}s)")


def image_turn(sess: Session, doc_id: str, fast: bool) -> PerceptionResult:
    """Perception for a form image: oracle (FUNSD ground truth) or the real pipeline."""
    form = load_form(doc_id)
    if fast:
        from formbuddy.data.oracle import oracle_visual

        p = perceive_turn(image=None, write_trace=False)
        p.visual = oracle_visual(form, "fax_cover_sheet" if doc_id == FORM_1 else "marketing_report_form")
        return p
    return perceive_turn(image=form.image_path, write_trace=False, run_id="demo")


def main(argv: list[str] | None = None) -> None:
    """Run the 11-turn demo conversation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="oracle form descriptions (no VLM)")
    ap.add_argument("--real-vision", action="store_true", help="run the real VLM + OCR")
    args = ap.parse_args(argv)
    fast = not args.real_vision

    sess = Session(OllamaLLM(), session_id="demo", run_id="demo-fast" if fast else "demo")
    from formbuddy.config import LOGS_DIR
    from formbuddy.tools.helpdesk_db import build

    sess.ctx.db_path = LOGS_DIR / "demo_helpdesk.sqlite"  # fresh copy each run: repeatable, real DB untouched
    build(sess.ctx.db_path)
    t0 = time.perf_counter()
    f1 = load_form(FORM_1)

    show(1, f"[photo {FORM_1}.png]", sess.handle_turn(image_turn(sess, FORM_1, fast), image_name=f"{FORM_1}.png", image=Image.open(f1.image_path)))
    date_q = next(e for e in f1.entities if e.text.strip() == "DATE:")
    tap = (date_q.box[2] + 40, (date_q.box[1] + date_q.box[3]) / 2)
    p = perceive_turn(audio=AUDIO / "hi01.m4a", write_trace=False, run_id="demo")
    show(2, f"[voice hi01: '{p.voice.asr.text}'] + tap {tap}", sess.handle_turn(p, tap=tap))
    show(3, "क्या मैं 25/13/2026 लिख सकता हूँ?", sess.handle_turn(text="क्या मैं 25/13/2026 लिख सकता हूँ?"))
    p = perceive_turn(audio=AUDIO / "en04.m4a", write_trace=False, run_id="demo")
    show(4, f"[voice en04: '{p.voice.asr.text}']", sess.handle_turn(p))
    sess.state.last_field = None  # demo the clarification path on a fresh reference
    show(5, "What goes in this box?", sess.handle_turn(text="What goes in this box?"))
    show(6, "2", sess.handle_turn(text="2"))
    show(7, f"[photo {FORM_2}.png]", sess.handle_turn(image_turn(sess, FORM_2, fast), image_name=f"{FORM_2}.png"))
    show(8, "Is this one worse than the one I sent before?", sess.handle_turn(text="Is this one worse than the one I sent before?"))
    show(9, "Book a helpdesk slot on 28 December", sess.handle_turn(text="Book a helpdesk slot on 28 December"))
    show(10, "11 बजे वाला", sess.handle_turn(text="11 बजे वाला स्लॉट बुक कर दो"))
    show(11, "हाँ", sess.handle_turn(text="हाँ"))
    print(f"\nTotal {time.perf_counter() - t0:.0f}s. Trace: logs/traces.jsonl (python scripts/show_trace.py --n 10 --brief)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
