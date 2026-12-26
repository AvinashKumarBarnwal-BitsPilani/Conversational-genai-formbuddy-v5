"""Names and phone numbers are blurred on the form image FormBuddy shows (submission rule 4: redact them in screenshots)."""

import numpy as np
from PIL import Image, ImageDraw

from formbuddy.grounding.evidence import Evidence, EvidenceStore
from formbuddy.response.render import marked_image, redact_boxes
from formbuddy.response.reply import pii_value_boxes

NAME_BOX = (120, 20, 300, 44)
DATE_BOX = (120, 70, 260, 94)


def _form() -> Image.Image:
    img = Image.new("RGB", (400, 120), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 25), "TO:", fill="black"); d.text((125, 25), "Ravi Kumaar  98765 43210", fill="black")
    d.text((20, 75), "DATE:", fill="black"); d.text((125, 75), "24/12/2026", fill="black")
    return img


def _store() -> EvidenceStore:
    s = EvidenceStore()
    s.add(Evidence("1-F1", "field", "TO: = Ravi Kumaar", 1, (20, 20, 60, 44), {"value_bbox": NAME_BOX, "field_type": "person_name"}))
    s.add(Evidence("1-F2", "field", "DATE: = 24/12/2026", 1, (20, 70, 70, 94), {"value_bbox": DATE_BOX, "field_type": "date"}))
    s.add(Evidence("2-F1", "field", "PHONE: = x", 2, None, {"value_bbox": (0, 0, 10, 10), "field_type": "phone"}))
    return s


def _changed(a: Image.Image, b: Image.Image, box) -> float:
    return float(np.abs(np.asarray(a.crop(box), float) - np.asarray(b.crop(box), float)).mean())


def test_only_pii_boxes_of_that_form_are_selected():
    assert pii_value_boxes(_store(), 1) == [NAME_BOX]


def test_blur_changes_the_name_and_keeps_the_date():
    img = _form()
    out = redact_boxes(img, [NAME_BOX])
    assert _changed(img, out, NAME_BOX) > 5          # the name is no longer the same pixels
    assert _changed(img, out, DATE_BOX) == 0         # the date is untouched


def test_marked_image_blurs_before_drawing():
    img = _form()
    hl = [{"form": 1, "bbox": (20, 70, 70, 94), "value_bbox": DATE_BOX, "n": 1}]
    plain, redacted = marked_image(img, hl), marked_image(img, hl, redact=[NAME_BOX])
    assert _changed(plain, redacted, NAME_BOX) > 5 and _changed(plain, redacted, DATE_BOX) == 0
