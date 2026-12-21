"""Pick the ASR-confidence threshold for repair R1 ("Did you say ...?") from the recorded clips.

Reads logs/asr_compare_details.json (written by compare_asr.py). A transcript counts as "usable"
if its WER <= 0.5 (English and Hindi clips only: code-mixed WER is inflated by the script mismatch).
For each candidate threshold: how many unusable transcripts would slip through without a
confirmation, and how many usable ones would be needlessly confirmed. Writes results/asr_threshold.json.
Run:  python scripts/tune_asr_threshold.py
"""
from __future__ import annotations

import json
import sys

from formbuddy.config import LOGS_DIR, RESULTS_DIR

CANDIDATES = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
USABLE_WER = 0.5


def main() -> dict:
    """Tabulate both error types for each candidate threshold."""
    rows = [r for r in json.loads((LOGS_DIR / "asr_compare_details.json").read_text(encoding="utf-8")) if not r["clip"].startswith("cm")]
    table = {
        str(t): {
            "unusable_let_through": sum(r["conf"] >= t and r["wer"] > USABLE_WER for r in rows),
            "usable_needlessly_confirmed": sum(r["conf"] < t and r["wer"] <= USABLE_WER for r in rows),
        }
        for t in CANDIDATES
    }
    out = {"n_transcripts": len(rows), "usable_if_wer_at_most": USABLE_WER, "per_threshold": table}
    (RESULTS_DIR / "asr_threshold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = main()
    for t, v in res["per_threshold"].items():
        print(f"threshold {t}: unusable let through {v['unusable_let_through']}, usable needlessly confirmed {v['usable_needlessly_confirmed']} (n={res['n_transcripts']})")
