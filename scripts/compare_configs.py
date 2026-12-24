"""Compare two evaluation runs of the SAME test turns (T7: two versions of one pipeline stage, 95% CIs).

Reads results/eval_<a>.json and results/eval_<b>.json (written by scripts/run_eval.py), pairs the turns they share
(here: the 30 spoken turns run with Whisper-small vs large-v3-turbo) and reports, per configuration and as a paired
difference b - a:
  * WER per language group (normalised; bootstrap 95% CI over clips, paired bootstrap for the difference)
  * task success on those turns (Wilson 95% CI; paired bootstrap for the difference)
  * ASR latency and time to first audio (median)
Writes results/compare_<a>_vs_<b>.json.

Run:  python scripts/compare_configs.py --a asr_small --b main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from formbuddy.config import RESULTS_DIR  # noqa: E402
from formbuddy.eval.metrics import bootstrap_ci, corpus_wer, paired_bootstrap_diff, rate  # noqa: E402

GROUPS = {"hi": "Hindi", "en": "English", "cm": "Code-mixed"}


def load(tag: str) -> dict[str, dict]:
    """Scored turns of one run, by turn id."""
    rows = json.loads((RESULTS_DIR / f"eval_{tag}.json").read_text(encoding="utf-8"))["turns"]
    return {r["id"]: r for r in rows if not r["setup"] and r["counts"]}


def side(rows: list[dict]) -> dict:
    """Metrics of one configuration on the given turns."""
    out = {"turns": len(rows), "task_success": rate([r["success"] for r in rows])}
    for g, name in GROUPS.items():
        pairs = [(r["wer"]["edits"], r["wer"]["words"]) for r in rows if r.get("wer") and r["wer"]["group"] == g]
        if pairs:
            out[f"wer_{name}"] = {"wer": corpus_wer(pairs), "ci95": list(bootstrap_ci(pairs, corpus_wer)), "clips": len(pairs)}
    asr = [r["latency"]["stages"].get("asr") for r in rows if r["latency"]["stages"].get("asr")]
    out["median_asr_s"] = round(median(asr), 2) if asr else None
    out["median_first_audio_s"] = round(median(r["latency"]["first_audio_s"] for r in rows), 2)
    return out


def main(argv: list[str] | None = None) -> dict:
    """Pair the shared turns of two runs and compare them with confidence intervals."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run tag (e.g. asr_small)")
    ap.add_argument("--b", required=True, help="other run tag (e.g. main)")
    args = ap.parse_args(argv)
    ra, rb = load(args.a), load(args.b)
    ids = sorted(set(ra) & set(rb) & {i for i, r in ra.items() if r.get("wer")})
    a, b = [ra[i] for i in ids], [rb[i] for i in ids]
    diff = {"task_success": paired_bootstrap_diff([float(bool(r["success"])) for r in a], [float(bool(r["success"])) for r in b], mean)}
    for g, name in GROUPS.items():
        ia = [i for i, r in enumerate(a) if r["wer"]["group"] == g]
        if ia:
            diff[f"wer_{name}"] = paired_bootstrap_diff([(a[i]["wer"]["edits"], a[i]["wer"]["words"]) for i in ia],
                                                        [(b[i]["wer"]["edits"], b[i]["wer"]["words"]) for i in ia], corpus_wer)
    out = {"a": args.a, "b": args.b, "paired_turns": len(ids), args.a: side(a), args.b: side(b), f"diff ({args.b} - {args.a})": diff}
    (RESULTS_DIR / f"compare_{args.a}_vs_{args.b}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(main(), indent=1, ensure_ascii=False))
