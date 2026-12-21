"""'Oracle' perception: build the Step-1 form description straight from FUNSD ground truth.

Used to test and evaluate the dialogue layer (resolver, tools, ReAct, repairs) independently of
VLM errors, and to run demo conversations fast on a CPU laptop (the real VLM takes ~5 min per form
there). Clearly labelled as oracle in traces; the graded pipeline uses the real VLM + OCR.
"""
from __future__ import annotations

from PIL import Image

from formbuddy.data.field_types import classify_label
from formbuddy.data.funsd import FormDoc
from formbuddy.perception import image_quality
from formbuddy.perception.triage import TriageResult
from formbuddy.perception.vlm import VisualDescription, VisualField
from formbuddy.pipeline import VisualResult


def oracle_visual(form: FormDoc, form_id: str = "unknown", img: Image.Image | None = None) -> VisualResult:
    """VisualResult whose fields are FUNSD's question entities (label box) with their linked answers (value + box)."""
    img = img or Image.open(form.image_path)
    fields = []
    for q in sorted(form.by_label("question"), key=lambda e: (e.box[1], e.box[0])):
        if not q.text.strip():
            continue
        answers = form.answers_for(q.id)
        value = " ".join(a.text for a in answers).strip()
        vbox = None
        if answers:
            xs0, ys0, xs1, ys1 = zip(*(a.box for a in answers))
            vbox = (min(xs0), min(ys0), max(xs1), max(ys1))
        fields.append(VisualField(f"F{len(fields) + 1}", q.text.strip(), value, q.box, vbox, classify_label(q.text), "oracle", "funsd"))
    q = image_quality.assess(img)
    triage = TriageResult(True, 1.0, form_id, [(form_id, 1.0)])
    desc = VisualDescription(form_title="", fields=fields, image_size=img.size, raw="oracle (FUNSD ground truth)")
    return VisualResult(quality=q, triage=triage, description=desc, repair=None if q.ok else "retake_photo")
