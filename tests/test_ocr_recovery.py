"""Labels the VLM misses are recovered from OCR (Colab T4, 26 Dec 2026: DATE missing, tap went to the box below)."""
from formbuddy.perception.ocr import OcrLine
from formbuddy.perception.vlm import recover_from_ocr

LINES = [
    OcrLine("ATT. GEN. ADMIN.OFFICE Fax:614-466-5087", (60, 60, 330, 76), 0.9),   # header: 4-word label, not a field
    OcrLine("TO: Ravi Kumaar", (102, 342, 470, 360), 0.9),
    OcrLine("FAX NUMBER: (111) 222-3333", (101, 375, 300, 392), 0.9),
    OcrLine("DATE: 12/10/98", (102, 406, 230, 424), 0.9),
    OcrLine("CONFIDENTIAL FACSIMILE", (200, 180, 400, 196), 0.9),                # no colon
]
# what the VLM found: TO and FAX NUMBER (label box, value box), but not DATE
VLM = [("TO:", "Ravi Kumaar", (102, 342, 125, 360), (125, 342, 470, 360), "read+locate", "ocr"),
       ("FAX NUMBER:", "(111) 222-3333", (101, 375, 193, 392), (193, 375, 300, 392), "read+locate", "ocr")]


def test_missed_date_is_recovered_with_boxes():
    got = recover_from_ocr(LINES, VLM)
    assert [g[0] for g in got] == ["DATE:"]
    lab, val, box, vbox, src, bsrc = got[0]
    assert val == "12/10/98" and src == "ocr" and bsrc == "ocr"
    assert box[0] == 102 and box[2] < 160 and vbox is not None and vbox[2] == 230


def test_header_and_covered_lines_are_not_added():
    labels = [g[0] for g in recover_from_ocr(LINES, VLM)]
    assert "TO:" not in labels and "FAX NUMBER:" not in labels
    assert not any("ADMIN" in l for l in labels)


def test_nothing_recovered_when_vlm_found_everything():
    full = VLM + [("DATE:", "12/10/98", (102, 406, 151, 424), (151, 406, 230, 424), "read+locate", "ocr")]
    assert recover_from_ocr(LINES, full) == []
