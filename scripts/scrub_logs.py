"""Re-scrub existing JSONL trace logs with the current log redaction (D4: logs must be PII-redacted).

The trace writer already redacts every record (formbuddy.trace -> guardrails.pii.scrub). This script applies the same
log pass to logs written before a redaction rule was added (Day 8: phones like 800/424-9876 or 545-2934, all-caps names).
Placeholders already in the log stay as they are; new hits become [PHONE] / [NAME].

Run:  python scripts/scrub_logs.py eval/trace_log_main.jsonl eval/trace_log_asr_small.jsonl   (files are rewritten in place)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from formbuddy.guardrails.pii import _log_pass  # noqa: E402


def scrub_file(path: Path) -> int:
    """Rewrite one JSONL log in place; return how many lines changed."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out, changed = [], 0
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        new = _log_pass(rec)
        changed += new != rec
        out.append(json.dumps(new, ensure_ascii=False))
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return changed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for arg in sys.argv[1:]:
        print(f"{arg}: {scrub_file(Path(arg))} records changed")
