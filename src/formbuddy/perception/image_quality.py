"""Image-quality gate before any model sees the photo (repair path R2: blurry or dark -> guided retake).

Measures (on a grey copy resized to 1000 px wide, so numbers are comparable across phone photos and scans):
  * blur       = variance of the Laplacian (low = few sharp edges = blurry text)
  * brightness = mean grey level 0..255
  * contrast   = standard deviation of grey levels
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from formbuddy.config import thresholds

NORM_WIDTH = 1000


@dataclass
class QualityResult:
    """Quality numbers + verdict + the retake advice to show/speak (English and Hindi)."""

    width: int
    height: int
    blur_var: float
    brightness: float
    contrast: float
    is_blurry: bool
    is_dark: bool
    is_washed_out: bool
    ok: bool
    advice_en: str
    advice_hi: str

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)


def _grey_normalised(img: Image.Image) -> np.ndarray:
    """Grey copy scaled to NORM_WIDTH px wide (keeps aspect ratio) as a uint8 array."""
    g = img.convert("L")
    if g.width != NORM_WIDTH:
        g = g.resize((NORM_WIDTH, max(1, round(g.height * NORM_WIDTH / g.width))), Image.Resampling.LANCZOS)
    return np.asarray(g)


def assess(img: Image.Image) -> QualityResult:
    """Score one image and decide whether it is good enough to read, with retake advice if not."""
    import cv2

    t = thresholds()
    g = _grey_normalised(img)
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    contrast = float(g.std())

    blurry = blur < t["blur_laplacian_min"]
    dark = bright < t["brightness_min"]
    washed = bright > t["brightness_max"] and contrast < 20

    tips_en, tips_hi = [], []
    if blurry:
        tips_en.append("hold the phone steady and tap to focus on the text")
        tips_hi.append("फ़ोन स्थिर रखें और टेक्स्ट पर टैप करके फ़ोकस करें")
    if dark:
        tips_en.append("move to more light")
        tips_hi.append("ज़्यादा रोशनी में फ़ोटो लें")
    if washed:
        tips_en.append("avoid glare, tilt the page away from the lamp")
        tips_hi.append("चमक से बचें, पेज को लाइट से थोड़ा हटाएँ")
    ok = not (blurry or dark or washed)

    return QualityResult(
        width=img.width,
        height=img.height,
        blur_var=round(blur, 1),
        brightness=round(bright, 1),
        contrast=round(contrast, 1),
        is_blurry=blurry,
        is_dark=dark,
        is_washed_out=washed,
        ok=ok,
        advice_en="" if ok else "Please retake the photo: " + "; ".join(tips_en) + ".",
        advice_hi="" if ok else "कृपया फ़ोटो फिर से लें: " + "; ".join(tips_hi) + "।",
    )
