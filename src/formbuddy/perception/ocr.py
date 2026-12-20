"""OCR text lines with exact boxes (RapidOCR = PaddleOCR models on ONNX Runtime, CPU-friendly).

Two jobs in FormBuddy:
  1. Precise grounding: the VLM reads labels and values well, but its own boxes are approximate
     (see docs/02-perception.md). Each VLM label is snapped to the OCR line that contains it;
     the rest of that line becomes the value box ("where to write").
  2. Day 4 guardrail: the full OCR read-out is scanned for instructions hidden inside the image
     (prompt injection), independently of what the VLM chose to report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

Box = tuple[int, int, int, int]
SNAP_MIN_SCORE = 80  # partial-ratio needed to say "this OCR line contains that label"


@dataclass
class OcrLine:
    """One detected text line: its text, axis-aligned box (original pixels) and recognition confidence."""

    text: str
    box: Box
    conf: float

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)


@lru_cache(maxsize=1)
def _engine():
    """Load RapidOCR once (detection + recognition ONNX models ship inside the pip package)."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def read_lines(img: Image.Image) -> list[OcrLine]:
    """Run OCR on an image and return its text lines, top to bottom."""
    res, _ = _engine()(np.asarray(img.convert("RGB")))
    lines = []
    for quad, text, conf in res or []:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        lines.append(OcrLine(str(text), (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), round(float(conf), 3)))
    return sorted(lines, key=lambda l: (l.box[1], l.box[0]))


def full_text(lines: list[OcrLine]) -> str:
    """All OCR text joined in reading order (input for the Day 4 injection check)."""
    return "\n".join(l.text for l in lines)


def _key(s: str) -> str:
    """Comparison key: lower-case without spaces (OCR often drops or adds spaces)."""
    return "".join(s.lower().split())


def snap_label(label: str, lines: list[OcrLine], near: Box | None = None) -> tuple[Box, Box | None] | None:
    """Find the OCR line holding `label`; return (label box, value box or None).

    If several lines match (e.g. "DATE:" printed twice), the one nearest to the VLM's own box `near` wins.
    The label is assumed to start the line: its width is the label's share of the line's characters,
    and the rest of the line is the value box (None if the line is only the label).
    """
    k = _key(label).rstrip(":.")
    if not k:
        return None
    scored = [(fuzz.partial_ratio(k, _key(l.text)), l) for l in lines]
    good = [(s, l) for s, l in scored if s >= SNAP_MIN_SCORE]
    if not good:
        return None
    if near is not None:
        cx, cy = (near[0] + near[2]) / 2, (near[1] + near[3]) / 2
        line = min(good, key=lambda sl: (-(sl[0] >= 95), ((sl[1].box[0] + sl[1].box[2]) / 2 - cx) ** 2 + ((sl[1].box[1] + sl[1].box[3]) / 2 - cy) ** 2))[1]
    else:
        line = max(good, key=lambda sl: sl[0])[1]

    x0, y0, x1, y1 = line.box
    lk = _key(line.text)
    pos = lk.find(k[:4]) if len(k) >= 4 else lk.find(k)
    start = max(0, pos) / max(1, len(lk))
    end = min(1.0, (max(0, pos) + len(k) + 1) / max(1, len(lk)))  # +1 keeps a trailing colon inside
    lx0, lx1 = x0 + start * (x1 - x0), x0 + end * (x1 - x0)
    label_box = (round(lx0), y0, round(lx1), y1)
    value_box = (round(lx1), y0, x1, y1) if end < 0.95 else None
    return label_box, value_box
