"""JSON trace log: one line per turn in logs/traces.jsonl (deliverable D4).

Each record holds the transcript, VLM output, tool calls, evidence and per-stage latency.
Everything passes through redact_for_log() before it is written: PII redaction point #3.
Since Day 4 this is the guardrails' Redactor (regex + spaCy NER + the conversation's PII vault).
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from formbuddy.config import LOGS_DIR

TRACE_FILE = LOGS_DIR / "traces.jsonl"


def redact_for_log(record: dict, redactor=None) -> dict:
    """PII redaction #3: every string in the record is scrubbed (regex + NER + the conversation's known PII)."""
    from formbuddy.guardrails.pii import scrub

    return scrub(record, redactor)


@dataclass
class TurnTrace:
    """Collects everything that happens in one turn, then writes it as one JSON line."""

    session_id: str
    turn: int
    run_id: str = "dev"
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    inputs: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, Any] = field(default_factory=dict)
    latency_s: dict[str, float] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    verbose: bool = field(default=False, repr=False)  # print progress lines (CLI smoke test)
    redactor: Any = field(default=None, repr=False)  # session Redactor (None = fresh regex+NER redactor)
    redact: bool = field(default=True, repr=False)  # False only for the "guardrails off" attack baseline
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def say(self, msg: str) -> None:
        """Print a progress line with elapsed seconds when verbose (never written to the log)."""
        if self.verbose:
            print(f"  [{time.perf_counter() - self._t0:6.1f}s] {msg}", flush=True)

    def stage(self, name: str, result: Any, seconds: float) -> None:
        """Record one stage's output (anything with as_dict(), or a plain dict) and its latency."""
        self.stages[name] = result.as_dict() if hasattr(result, "as_dict") else result
        self.latency_s[name] = round(seconds, 3)
        self.say(f"done: {name} ({seconds:.1f}s)")

    def event(self, msg: str) -> None:
        """Add a notable event, e.g. 'repair:R2 blurry' or 'triage:off-scope'."""
        self.events.append(msg)

    def to_dict(self) -> dict:
        """Full record (without private timing fields)."""
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_") and k not in ("verbose", "redactor", "redact")}
        d["latency_s"]["total"] = round(time.perf_counter() - self._t0, 3)
        return d

    def write(self, path=None) -> dict:
        """Redact, then append the record to the JSONL trace file (default: the module's TRACE_FILE); return it."""
        import formbuddy.trace as _mod  # looked up at call time so tests can redirect TRACE_FILE

        path = path or _mod.TRACE_FILE
        rec = redact_for_log(self.to_dict(), self.redactor) if self.redact else self.to_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec
