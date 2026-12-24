"""Compare Whisper sizes on the recorded clips: WER per group (English / Hindi / code-mixed) + latency.

References come straight from data/audio/recording_script.md (the sentences that were read aloud).
The full pipeline is used per clip (load -> Silero VAD trim -> Whisper with hi/en auto-detect).

WER = word-level edit distance / reference words. Two versions (formbuddy.eval.metrics):
  raw         lower-case, punctuation and the danda removed
  normalised  + numbers as words, Devanagari spelling variants, and for code-mixed speech a
              script-independent skeleton (Whisper writes Hinglish in Devanagari, the reference is Latin)
Day 5 fix: the Day 2 version split Hindi words at vowel signs (Python's regex word class does not match matras),
so its Hindi WER was computed on word fragments. 95% CIs: bootstrap over clips.

Writes results/asr_compare.json (WER/latency per model and group) and
logs/asr_compare_details.json (every hypothesis; local only).
Run:  python scripts/compare_asr.py --models small large-v3-turbo
      python scripts/compare_asr.py --from-details     (re-score the saved transcripts, no models)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import median

from formbuddy.eval.metrics import bootstrap_ci, corpus_wer, paired_bootstrap_diff, wer_counts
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


def wer(ref: str, hyp: str, group: str | None = None) -> tuple[int, int]:
    """(word edits, reference words) for one clip; group None = raw, 'en'/'hi'/'cm' = normalised."""
    return wer_counts(ref, hyp, group)


def score(details: list[dict]) -> dict:
    """Per model and group: raw + normalised corpus WER with bootstrap CI, language-ID accuracy, latency; paired diff."""
    models = sorted({d["model"] for d in details})
    out = {}
    for model in models:
        out[model] = {}
        for g, name in GROUPS.items():
            rows = [d for d in details if d["model"] == model and d["clip"].startswith(g)]
            if not rows:
                continue
            pairs = [wer(d["ref"], d["hyp"], g) for d in rows]
            out[model][name] = {
                "clips": len(rows),
                "wer_raw": corpus_wer([wer(d["ref"], d["hyp"]) for d in rows]),
                "wer": corpus_wer(pairs),
                "wer_ci95": list(bootstrap_ci(pairs, corpus_wer)),
                "language_id_accuracy": round(sum(d["lang"] == ("en" if g == "en" else "hi") for d in rows) / len(rows), 3),
                "median_latency_s": round(median(d["latency_s"] for d in rows), 2),
            }
    if len(models) == 2:  # paired: same clips, B - A
        a, b = models
        out["paired_diff"] = {}
        for g, name in GROUPS.items():
            ra = sorted((d for d in details if d["model"] == a and d["clip"].startswith(g)), key=lambda d: d["clip"])
            rb = sorted((d for d in details if d["model"] == b and d["clip"].startswith(g)), key=lambda d: d["clip"])
            if ra and len(ra) == len(rb):
                out["paired_diff"][f"{name}: {b} - {a}"] = paired_bootstrap_diff(
                    [wer(d["ref"], d["hyp"], g) for d in ra], [wer(d["ref"], d["hyp"], g) for d in rb], corpus_wer)
    return out


def find_clip(cid: str) -> Path | None:
    """The recorded file for a clip id, whatever its extension (.m4a / .wav / .mp3)."""
    return next(iter(sorted(AUDIO_DIR.glob(f"{cid}.*"))), None)


def main(argv: list[str] | None = None) -> dict:
    """Transcribe every recorded clip with each model (or re-score saved transcripts) and aggregate per group."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["small", "large-v3-turbo"])
    ap.add_argument("--from-details", action="store_true", help="re-score logs/asr_compare_details.json, no models")
    args = ap.parse_args(argv)
    details_file = LOGS_DIR / "asr_compare_details.json"

    if args.from_details:
        details = json.loads(details_file.read_text(encoding="utf-8"))
    else:
        refs = load_references()
        clips = {cid: find_clip(cid) for cid in refs}
        audio = {}
        for cid, path in clips.items():
            if path:
                _, speech = vad.run(load_audio(path))
                audio[cid] = speech
        details = []
        for model in args.models:
            asr.transcribe(next(iter(audio.values())), model_name=model)  # warm-up: load time not counted
            for cid, speech in audio.items():
                t = time.perf_counter()
                r = asr.transcribe(speech, model_name=model)
                dt = time.perf_counter() - t
                e, n = wer(refs[cid], r.text, cid[:2])
                details.append({"model": model, "clip": cid, "ref": refs[cid], "hyp": r.text, "wer": round(e / n, 3),
                                "lang": r.language, "conf": r.confidence, "code_mixed_flag": r.code_mixed, "latency_s": round(dt, 2)})
                print(f"[{model}] {cid}: WER={e / n:.2f} lang={r.language} conf={r.confidence} {r.text!r}", flush=True)
        LOGS_DIR.mkdir(exist_ok=True)
        details_file.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    out = {"note": "corpus WER per group; 'wer' = normalised (numbers, Devanagari variants, code-mixed script skeleton), "
                   "'wer_raw' = lower-case + punctuation only; 95% CI = bootstrap over clips; laptop CPU int8 latency",
           "clips": len({d["clip"] for d in details}), "models": score(details)}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "asr_compare.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = main()
    print()
    for model, groups in res["models"].items():
        for g, v in groups.items():
            if model == "paired_diff":
                print(f"paired {g}: {v}")
            else:
                print(f"{model:15s} {g:11s} WER={v['wer']} {v['wer_ci95']} (raw {v['wer_raw']})  lang-ID={v['language_id_accuracy']}  "
                      f"median latency={v['median_latency_s']}s  (n={v['clips']})")
