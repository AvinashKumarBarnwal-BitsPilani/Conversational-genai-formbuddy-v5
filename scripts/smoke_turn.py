"""Run ONE perception turn end to end (voice + form image in parallel) and print what each stage produced.

Run:  python scripts/smoke_turn.py --audio data/audio/raw/hi01.wav --image <form.png>
      python scripts/smoke_turn.py --image <form.png>                (vision only)
      python scripts/smoke_turn.py --audio <clip> --language hi      (force Hindi)
The trace is appended to logs/traces.jsonl (local only).
"""
from __future__ import annotations

import argparse
import sys

from formbuddy.pipeline import perceive_turn


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run perceive_turn and print a readable summary of both branches."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio")
    ap.add_argument("--image")
    ap.add_argument("--language", choices=["hi", "en"])
    args = ap.parse_args(argv)
    if not (args.audio or args.image):
        ap.error("give --audio and/or --image")

    res = perceive_turn(audio=args.audio, image=args.image, language=args.language, run_id="smoke", verbose=True)
    print()
    lat = res.trace["latency_s"]
    if res.voice:
        v = res.voice
        print(f"VAD   : segments={v.vad.segments} end_of_turn={v.vad.end_of_turn_s}s  ({lat.get('vad')}s)")
        if v.asr:
            a = v.asr
            print(f"ASR   : [{a.language} {a.language_probs} code_mixed={a.code_mixed}] conf={a.confidence} → {a.text!r}  ({lat.get('asr')}s)")
    if res.visual:
        q = res.visual.quality
        print(f"IMAGE : {q.width}x{q.height} blur={q.blur_var} brightness={q.brightness} ok={q.ok} {q.advice_en}  ({lat.get('image_quality')}s)")
        if res.visual.triage:
            t = res.visual.triage
            print(f"CLIP  : in_scope={t.in_scope} P(form)={t.p_form} form_id={t.form_id} top={t.top_types}  ({lat.get('clip_triage')}s)")
        if res.visual.description:
            d = res.visual.description
            print(f"VLM   : {len(d.fields)} fields, {d.visual_tokens} visual tokens, {d.tiles} tile(s)  ({lat.get('vlm_describe')}s)")
            for f in d.fields:
                print(f"        [{f.id}] {f.label!r} = {f.value!r}  type={f.field_type} box={f.bbox} ({f.source})")
    print(f"REPAIR: {res.repairs or 'none'}   TOTAL {lat.get('total')}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
