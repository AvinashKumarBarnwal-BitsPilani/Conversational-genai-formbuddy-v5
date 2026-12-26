"""Second PII pass over the evaluation trace logs before they are published (D4: test set + PII-redacted logs).

The traces are already redacted when written (PII #3: vault + regex + NER). The Day 5 check of eval/trace_log_main.jsonl
still found one person's name in a raw OCR line ("MESSAGE TO: ..."), spelled differently from the VLM's reading, so the
vault did not know it. The redactor now registers such OCR text too (guardrails/pii.py, register_form); this script
cleans the logs that were written before that fix.

It replaces, in every string of every record:
  * each FUNSD ground-truth value of a name / phone / fax / email / address field on the forms in eval/test_set.json;
  * the text after such a label in any line ("MESSAGE TO: xyz" -> "MESSAGE TO: <REDACTED>").
Then it reports how many known values are still found (must be 0).

Run:  python scripts/scrub_eval_logs.py eval/trace_log_main.jsonl eval/trace_log_asr_small.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from formbuddy.data.field_types import classify_label  # noqa: E402
from formbuddy.data.funsd import load_form  # noqa: E402

PII_TYPES = ("person_name", "phone", "fax", "email", "address")


def known_pii() -> tuple[list[str], list[str]]:
    """(values, labels) of PII fields on the test-set forms, from the FUNSD ground truth."""
    ids = set(re.findall(r"funsd(?:_blur|_dark)?:([\d_]+)", (ROOT / "eval" / "test_set.json").read_text(encoding="utf-8")))
    values, labels = set(), set()
    for doc_id in ids:
        for qa in load_form(doc_id).qa_pairs():
            if classify_label(qa.question.text) in PII_TYPES:
                labels.add(re.sub(r"[\s:.]+$", "", qa.question.text.strip()))
                if len(qa.answer.text.strip()) >= 3:
                    values.add(qa.answer.text.strip())
    return sorted(values, key=len, reverse=True), sorted(labels, key=len, reverse=True)


def scrub_text(s: str, values: list[str], label_re: re.Pattern) -> str:
    """Replace known values and the text after PII labels."""
    for v in values:
        s = re.sub(re.escape(v), "<REDACTED>", s, flags=re.I)
        digits = re.sub(r"\D", "", v)
        if len(digits) >= 7:  # the same number with other spacing / brackets
            s = re.sub(r"[\s()\-+]*".join(map(re.escape, digits)), "<REDACTED>", s)
    return label_re.sub(lambda m: m.group(1) + "<REDACTED>", s)


def scrub(o, values, label_re):
    """Apply scrub_text to every string inside a JSON value."""
    if isinstance(o, dict):
        return {k: scrub(v, values, label_re) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v, values, label_re) for v in o]
    return scrub_text(o, values, label_re) if isinstance(o, str) else o


def main(paths: list[str]) -> None:
    """Scrub each JSONL file in place and report what is left."""
    values, labels = known_pii()
    # "MESSAGE TO: Jane Doe" -> keep the label, redact up to the end of the line / string / next quote
    label_re = re.compile(r"(\b(?:%s)\s*:\s*)(?!<)[^\n\"\\]{3,}" % "|".join(map(re.escape, labels)), re.I)
    for p in map(Path, paths):
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [scrub(r, values, label_re) for r in rows]
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        low = p.read_text(encoding="utf-8").lower()
        left = [v for v in values if v.lower() in low]
        print(f"{p}: {len(rows)} records, {len(values)} known PII values, still present: {len(left)}")


if __name__ == "__main__":
    main(sys.argv[1:])
