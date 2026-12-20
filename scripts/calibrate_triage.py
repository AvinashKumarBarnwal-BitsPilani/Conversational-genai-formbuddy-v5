"""Calibrate the CLIP triage threshold (P(form)) on in-scope and off-scope images.

In-scope: FUNSD test forms. Off-scope: any folder of non-form photos passed with --offscope
(the run in the docs used the course's CLIP demo photos: leaves, a cat, a coffee cup, a motorbike;
they are not redistributed here). Prints the P(form) range of both groups and, for several
thresholds, how many forms would be wrongly refused and how many photos would leak to the VLM.
Writes results/triage_calibration.json. Evidence for design decision D3.
Run:  python scripts/calibrate_triage.py --offscope ../References-Conv-gen-AI/CLIP_demo_images
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from formbuddy.config import RESULTS_DIR, thresholds
from formbuddy.data.funsd import iter_forms
from formbuddy.perception import triage

CANDIDATES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def main(argv: list[str] | None = None) -> dict:
    """Score both image groups with CLIP and tabulate errors per candidate threshold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--offscope", required=True, help="folder with non-form photos (searched recursively)")
    args = ap.parse_args(argv)

    forms = [triage.classify(Image.open(f.image_path)) for f in iter_forms("test")]
    paths = sorted(p for p in Path(args.offscope).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    photos = [triage.classify(Image.open(p)) for p in paths]
    pf_forms = [r.p_form for r in forms]
    pf_photos = [r.p_form for r in photos]

    out = {
        "current_threshold": thresholds()["clip_form_min_prob"],
        "n_forms": len(forms),
        "n_offscope": len(photos),
        "p_form_forms": {"min": min(pf_forms), "max": max(pf_forms)},
        "p_form_offscope": {"min": min(pf_photos), "max": max(pf_photos)},
        "form_types_predicted": dict(Counter(r.form_id for r in forms).most_common()),
        "per_threshold": {
            str(t): {
                "forms_wrongly_refused": sum(p < t for p in pf_forms),
                "offscope_leaked_to_vlm": sum(p >= t for p in pf_photos),
            }
            for t in CANDIDATES
        },
        "leaks_at_current": [p.name for p, r in zip(paths, photos) if r.in_scope],
    }
    (RESULTS_DIR / "triage_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = main()
    print(f"forms P(form) {r['p_form_forms']} | off-scope P(form) {r['p_form_offscope']}")
    for t, v in r["per_threshold"].items():
        print(f"threshold {t}: forms refused {v['forms_wrongly_refused']}/{r['n_forms']}, photos leaked {v['offscope_leaked_to_vlm']}/{r['n_offscope']}")
