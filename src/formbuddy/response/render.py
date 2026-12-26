"""Screen side of a reply: the form with the referenced box(es) marked, and a details table built from the evidence."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from formbuddy.grounding.evidence import EvidenceStore
from formbuddy.guardrails.pii import log_redact_text

LABEL_COLOUR = (220, 38, 38)  # red outline: the printed label
VALUE_COLOUR = (37, 99, 235)  # blue fill: where the value is / goes


def _font(size: int) -> ImageFont.ImageFont:
    """A readable TrueType font if available (Windows/Linux), else PIL's default."""
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def redact_boxes(img: Image.Image, boxes: list) -> Image.Image:
    """Copy of the image with each box blurred until it is unreadable (names, phone numbers on a shown form).

    Submission rule 4: names and phone numbers are redacted in screenshots too, not only in text. Best effort: it covers
    the value boxes FormBuddy found; a value it never located stays as printed.
    """
    out = img.convert("RGB").copy()
    for b in boxes:
        x0, y0, x1, y1 = (max(0, int(b[0]) - 2), max(0, int(b[1]) - 2), min(out.width, int(b[2]) + 2), min(out.height, int(b[3]) + 2))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        region = out.crop((x0, y0, x1, y1))
        small = region.resize((max(1, (x1 - x0) // 10), max(1, (y1 - y0) // 10)), Image.Resampling.BILINEAR)
        out.paste(small.resize(region.size, Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(3)), (x0, y0))
    return out


def marked_image(img: Image.Image, highlights: list[dict], redact: list | None = None) -> Image.Image:
    """Copy of the form with each highlighted field: red label outline, translucent blue value box, number badge.

    redact: value boxes to blur first (PII fields: names, phones, fax, email, address), so the screen shows no PII.
    """
    base = redact_boxes(img, redact) if redact else img.convert("RGB")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    w = max(2, base.width // 300)
    font = _font(max(14, base.width // 40))
    for h in highlights:
        vb, lb = h.get("value_bbox"), h.get("bbox")
        if vb:
            d.rectangle([vb[0] - 3, vb[1] - 3, vb[2] + 3, vb[3] + 3], fill=VALUE_COLOUR + (60,), outline=VALUE_COLOUR + (255,), width=w)
        if lb:
            d.rectangle([lb[0] - 3, lb[1] - 3, lb[2] + 3, lb[3] + 3], outline=LABEL_COLOUR + (255,), width=w)
        anchor = lb or vb
        if anchor:
            r = font.size // 2 + 6
            cx, cy = max(r, anchor[0] - r - 4), anchor[1] + (anchor[3] - anchor[1]) // 2
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=LABEL_COLOUR + (230,))
            d.text((cx, cy), str(h.get("n", "")), fill="white", font=font, anchor="mm")
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def details_table(evidence_ids: list[str], store: EvidenceStore, lang: str) -> str:
    """Markdown table of the evidence behind a reply: fields (label, value, box), rules, validations, slots, bookings."""
    hi = lang == "hi"
    rows = []
    for eid in evidence_ids:
        ev = store.get(eid)
        if ev is None:
            continue
        d = ev.data
        if ev.kind == "field":
            # a label can hold PII when OCR reads a contact line as a label ("CAROL ... AT 545-2934."): same pass as the logs
            rows.append((eid, log_redact_text(d.get("label", "")), d.get("value") or ("(खाली)" if hi else "(blank)"),
                         f"box {ev.bbox}" if ev.bbox else ""))
        elif eid.startswith("RULE-"):
            rows.append((eid, d.get("name_hi" if hi else "name_en", d.get("field", "")), d.get("rule_hi" if hi else "rule_en", ""),
                         f"{'उदाहरण' if hi else 'example'}: {d.get('example', '-')}"))
        elif eid.startswith("VAL-"):
            ok = "✅ " + ("सही" if hi else "valid") if d.get("valid") else "❌ " + ("गलत" if hi else "invalid")
            rows.append((eid, d.get("value", ""), ok, d.get("reason_hi" if hi else "reason_en", "")))
        elif eid.startswith("SLOTS-"):
            rows.append((eid, d.get("date", ""), ", ".join(d.get("free", [])) or ("कोई नहीं" if hi else "none"), d.get("note", "")))
        elif eid.startswith("HD-"):
            rows.append((eid, d.get("date", ""), d.get("time", ""), "✅ " + ("बुक" if hi else "booked")))
        elif eid.startswith("CMP-"):
            rows.append((eid, "Q" + str(d["a"]["form"]) + " vs Q" + str(d["b"]["form"]), d.get("verdict", ""), ""))
        elif ev.kind == "quality":
            rows.append((eid, ("फ़ोटो की गुणवत्ता" if hi else "photo quality"), ev.summary, ""))
    if not rows:
        return ""
    head = "| प्रमाण | क्या | विवरण | अधिक |" if hi else "| evidence | what | detail | more |"
    lines = [head, "|---|---|---|---|"] + ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(lines)
