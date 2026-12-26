"""Pretty-print the last N turns of logs/traces.jsonl with Hindi shown correctly (UTF-8).

Run:  python scripts/show_trace.py            (last turn)
      python scripts/show_trace.py --n 3      (last 3 turns)
      python scripts/show_trace.py --brief    (one summary line per turn)
      python scripts/show_trace.py --steps    (the ReAct loop of each turn: thought -> action -> observation)
"""
from __future__ import annotations

import argparse
import json
import sys

from formbuddy.trace import TRACE_FILE


def _short(x, n: int = 160) -> str:
    """One-line JSON (or text) cut to n characters."""
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 1] + "…"


def print_steps(rec: dict) -> None:
    """The ReAct loop of one turn as thought -> action -> observation, then how the loop ended."""
    said = rec["stages"].get("asr", {}).get("text") or rec.get("inputs", {}).get("text")
    print(f"turn {rec.get('turn')}  user: {said!r}")
    for stage in ("react", "react_retry"):
        r = rec["stages"].get(stage)
        if not r:
            continue
        print(f"  [{stage}] LLM calls: {r.get('llm_calls')}, stopped: {r.get('stopped')}")
        for s in r.get("steps", []):
            par = f"  (parallel group {s['parallel_group']})" if s.get("parallel_group") else ""
            print(f"    {s['iteration']}. thought:     {_short(s.get('thought') or '(none: the model went straight to the call)')}")
            print(f"       action:      {s['action']}({_short(s.get('arguments'), 120)}){par}")
            print(f"       observation: [{s['status']}] {_short(s.get('observation'))}")
    print(f"  final reply: {_short(rec['stages'].get('dialogue', {}).get('speak', ''), 200)}")


def main(argv: list[str] | None = None) -> None:
    """Read the trace file as UTF-8 and print the last turns, in full or as one-line summaries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--steps", action="store_true", help="print the ReAct steps: thought -> action -> observation")
    args = ap.parse_args(argv)
    if not TRACE_FILE.exists():
        sys.exit(f"No trace yet: {TRACE_FILE}")
    lines = TRACE_FILE.read_text(encoding="utf-8").splitlines()[-args.n :]
    for line in lines:
        rec = json.loads(line)
        if args.steps:
            print_steps(rec)
        elif args.brief:
            asr = rec["stages"].get("asr", {})
            inp = rec.get("inputs", {})
            said = asr.get("text") or inp.get("text")
            reply = rec["stages"].get("dialogue", {}).get("speak", "")
            print(f"{rec['started_at']} turn={rec.get('turn')} {rec['run_id']} audio={inp.get('audio')} image={inp.get('image')} "
                  f"user={said!r} → bot={reply[:80]!r} events={rec.get('events')} total={rec.get('latency_s', {}).get('total')}s")
        else:
            print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
