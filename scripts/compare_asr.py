"""Compare Whisper sizes on the recorded clips: WER per group (English / Hindi / code-mixed) + latency.

References come straight from data/audio/recording_script.md (the sentences that were read aloud).
The full pipeline is used per clip (load -> Silero VAD trim -> Whisper with hi/en auto-detect).

WER = word-level edit distance / reference words, after light normalisation (lower-case,
punctuation and the danda removed). Numbers are NOT yet normalised ("25th" vs "twenty fifth"
counts as an error); Day 5 adds number normalisation and 95% confidence intervals.

Writes results/asr_compare.json (WER/latency per model and group) and
logs/asr_compare_details.json (every hypothesis; local only).
Run:  python scripts/compare_asr.py --models small large-v3-turbo
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import median

from rapidfuzz.distance import Levenshtein

from formbuddy.config import DATA_DIR, LOGS_DIR, RESULTS_DIR
from formbuddy.perception import asr, vad
from formbuddy.perception.audio import load_audio

AUDIO_DIR = DATA_DIR / "audio" / "raw"
SCRIPT = DATA_DIR / "audio" / "recording_script.md"
GROUPS = {"en": "English", "hi": "Hindi", "cm": "Code-mixed"}


def load_references() -> dict[str, str]:
    """{clip_id: sentence} parsed from the markdown tables in recording_script.md."""
    refs = {}
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*((?:en|hi|cm)\d\d)\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            refs[m.group(1)] = m.group(2)
    return refs


def normalise(text: str) -> list[str]:
    """Lower-case, drop punctuation (incl. Hindi danda) and split into words for WER."""
    text = re.sub(r"[^\w\s/]", " ", text.lower().replace("।", " "))
    return text.split()


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """(word edits, reference words) for one clip; summed over a group for corpus WER."""
    r, h = normalise(ref), normalise(hyp)
    return Levenshtein.distance(r, h), len(r)


def find_clip(cid: str) -> Path | None:
    """The recorded file for a clip id, whatever its extension (.m4a / .wav / .mp3)."""
    return next(iter(sorted(AUDIO_DIR.glob(f"{cid}.*"))), None)


def main(argv: list[str] | None = None) -> dict:
    """Transcribe every recorded clip with each model and aggregate WER and latency per group."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["small", "large-v3-turbo"])
    args = ap.parse_args(argv)

    refs = load_references()
    clips = {cid: find_clip(cid) for cid in refs}
    clips = {c: p for c, p in clips.items() if p}
    audio = {}
    for cid, path in clips.items():
        _, speech = vad.run(load_audio(path))
        audio[cid] = speech

    summary, details = {}, []
    for model in args.models:
        asr.transcribe(next(iter(audio.values())), model_name=model)  # warm-up: load time not counted
        per_group = {g: {"edits": 0, "words": 0, "lang_ok": 0, "n": 0, "lat": []} for g in GROUPS}
        for cid, speech in audio.items():
            t = time.perf_counter()
            r = asr.transcribe(speech, model_name=model)
            dt = time.perf_counter() - t
            g = cid[:2]
            e, n = wer(refs[cid], r.text)
            pg = per_group[g]
            pg["edits"] += e
            pg["words"] += n
            pg["n"] += 1
            pg["lat"].append(dt)
            pg["lang_ok"] += r.language == ("en" if g == "en" else "hi")
            details.append({"model": model, "clip": cid, "ref": refs[cid], "hyp": r.text, "wer": round(e / n, 3),
                            "lang": r.language, "conf": r.confidence, "code_mixed_flag": r.code_mixed, "latency_s": round(dt, 2)})
            print(f"[{model}] {cid}: WER={e / n:.2f} lang={r.language} conf={r.confidence} {r.text!r}", flush=True)
        summary[model] = {
            GROUPS[g]: {
                "clips": v["n"],
                "wer": round(v["edits"] / v["words"], 3) if v["words"] else None,
                "language_id_accuracy": round(v["lang_ok"] / v["n"], 3) if v["n"] else None,
                "median_latency_s": round(median(v["lat"]), 2) if v["lat"] else None,
            }
            for g, v in per_group.items()
        }

    out = {"note": "corpus WER per group, numbers not yet normalised; laptop CPU int8", "clips": len(audio), "models": summary}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "asr_compare.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGS_DIR.mkdir(exist_ok=True)
    (LOGS_DIR / "asr_compare_details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = main()
    print()
    for model, groups in res["models"].items():
        for g, v in groups.items():
            print(f"{model:15s} {g:11s} WER={v['wer']}  lang-ID={v['language_id_accuracy']}  median latency={v['median_latency_s']}s  (n={v['clips']})")
