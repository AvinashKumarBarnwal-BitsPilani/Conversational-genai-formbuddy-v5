"""Pretty-print the last N turns of logs/traces.jsonl with Hindi shown correctly (UTF-8).

Run:  python scripts/show_trace.py            (last turn)
      python scripts/show_trace.py --n 3      (last 3 turns)
      python scripts/show_trace.py --brief    (one summary line per turn)
"""
from __future__ import annotations

import argparse
import json
import sys

from formbuddy.trace import TRACE_FILE


def main(argv: list[str] | None = None) -> None:
    """Read the trace file as UTF-8 and print the last turns, in full or as one-line summaries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--brief", action="store_true")
    args = ap.parse_args(argv)
    if not TRACE_FILE.exists():
        sys.exit(f"No trace yet: {TRACE_FILE}")
    lines = TRACE_FILE.read_text(encoding="utf-8").splitlines()[-args.n :]
    for line in lines:
        rec = json.loads(line)
        if args.brief:
            asr = rec["stages"].get("asr", {})
            print(f"{rec['started_at']} {rec['run_id']} audio={rec['inputs']['audio']} image={rec['inputs']['image']} "
                  f"lang={asr.get('language')} text={asr.get('text')!r} events={rec['events']} total={rec['latency_s'].get('total')}s")
        else:
            print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
