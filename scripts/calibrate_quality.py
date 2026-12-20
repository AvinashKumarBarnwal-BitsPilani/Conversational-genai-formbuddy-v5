"""Calibrate the image-quality thresholds (repair path R2) on FUNSD test forms.

Each sharp scan is degraded on purpose (Gaussian blur of several radii, darkening), and we
count how many images the current thresholds flag. Evidence for design decision D6
("what signal triggers each repair, at what threshold"). Writes results/quality_calibration.json.
Run:  python scripts/calibrate_quality.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from formbuddy.config import RESULTS_DIR, thresholds
from formbuddy.data.funsd import iter_forms
from formbuddy.perception.image_quality import assess

DEGRADATIONS = {
    "sharp (original)": lambda im: im,
    "blur r=0.8": lambda im: im.filter(ImageFilter.GaussianBlur(0.8)),
    "blur r=1.0": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
    "blur r=1.5": lambda im: im.filter(ImageFilter.GaussianBlur(1.5)),
    "blur r=3": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
    "dark x0.35": lambda im: ImageEnhance.Brightness(im).enhance(0.35),
    "dark x0.20": lambda im: ImageEnhance.Brightness(im).enhance(0.20),
}


def main() -> dict:
    """Score every FUNSD test form under each degradation and summarise flag rates."""
    forms = [Image.open(f.image_path).convert("RGB") for f in iter_forms("test")]
    out = {"thresholds": thresholds(), "n_forms": len(forms), "results": {}}
    for name, fn in DEGRADATIONS.items():
        qs = [assess(fn(im)) for im in forms]
        blur = np.array([q.blur_var for q in qs])
        bright = np.array([q.brightness for q in qs])
        out["results"][name] = {
            "blur_p5": round(float(np.percentile(blur, 5)), 1),
            "blur_median": round(float(np.median(blur)), 1),
            "brightness_median": round(float(np.median(bright)), 1),
            "flagged": int(sum(not q.ok for q in qs)),
            "flag_rate": round(sum(not q.ok for q in qs) / len(qs), 2),
        }
    (RESULTS_DIR / "quality_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = main()
    for k, v in res["results"].items():
        print(f"{k:18s} blur p5={v['blur_p5']:8.1f} median={v['blur_median']:8.1f} bright={v['brightness_median']:6.1f} flagged={v['flagged']}/{res['n_forms']}")
