"""Qwen2.5-VL-3B-Instruct: STEP 1 of describe-then-answer: list only what is clearly visible on the form.

Two passes per image (or per tile), because one big JSON request for text AND boxes made the
3B model invent evenly spaced, equal-width boxes (found on Day 2, see docs/02-perception.md):
  pass 1 READ   : labels, written values, other printed text, illegible items (no coordinates)
  pass 2 LOCATE : Qwen's native grounding format [{"bbox_2d": [...], "label": ...}] for field labels
The two lists are merged by fuzzy label match; each field gets an evidence id (F1, F2, ...).
If OCR lines are given (perception/ocr.py), each label is then SNAPPED to the OCR line that
contains it: OCR boxes are pixel-exact, the VLM's are only approximate. The rest of that OCR
line becomes the value box. The VLM box is kept as a fallback when OCR has no matching line.
OCR also RECOVERS labels the VLM missed (recover_from_ocr): an OCR line "LABEL: value" whose short label is a
known field type (date, fax, phone ...) and that no VLM field covers becomes a field with source "ocr".
Found on Colab (26 Dec 2026): the T4 runs the VLM in fp16 (no bf16 on a T4) and it listed 6 of the fax cover
sheet's fields without DATE, so a tap on the date resolved to the box below it.

Token budget: Qwen2.5-VL makes one visual token per 28x28 px, and the processor caps an image at
max_pixels (configs/models.yaml: Colab 1280 tokens, laptop 640). Large photos are scaled to a
2048 px long side and split into overlapping horizontal bands, so small print is not blurred away.

Coordinates: Qwen reports boxes in the pixels of the image IT received. That size is read back
from the processor (image_grid_thw x 14 px), never assumed, and every box is mapped to
original-image pixels (scale + tile offset).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from PIL import Image
from rapidfuzz import fuzz

from formbuddy.config import device, hf_snapshot, models_config, profile
from formbuddy.data.field_types import classify_label
from formbuddy.perception.ocr import OcrLine, snap_label

Box = tuple[int, int, int, int]
PATCH = 28  # pixels per visual token side (14 px ViT patch x 2x2 merge)
VIT_PATCH = 14  # pixels per grid cell in image_grid_thw
MAX_SIDE = 2048  # phone photos are first scaled so the longest side is <= this, then tiled
LABEL_MATCH = 70  # fuzzy score to pair a READ label with a LOCATE label

READ_PROMPT = """You are reading a scanned paper form for a citizen who needs help filling it in.
STEP 1: DESCRIBE ONLY WHAT IS CLEARLY VISIBLE. Do not guess, do not invent fields.
Return JSON only:
{"form_title": "<main title printed on the form, or empty>",
 "fields": [{"label": "<printed field label, exactly as written>", "value": "<text written or typed for that field; empty string if blank>"}],
 "other_text": ["<other printed sentences such as notes or instructions>"],
 "illegible": ["<labels you can see but cannot read>"]}
List every field label on the form, top to bottom, including empty ones."""

LOCATE_PROMPT = (
    'Locate every printed field label on this form (for example "TO:", "DATE:", "FAX NUMBER:"). '
    'Output the bbox coordinates in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "<label text>"}]'
)

ANSWER_PROMPT = """STEP 2: Answer the question using ONLY the Step-1 description below and what is clearly visible.
If the answer is not visible, reply exactly: NOT_VISIBLE.
Cite the field ids you used, like [F3].
Step-1 description:
{description}
Question: {question}"""


@dataclass
class VisualField:
    """One form field read by the VLM: the unit of visual evidence."""

    id: str  # evidence id, e.g. "F3"
    label: str
    value: str
    bbox: Box | None  # label box, original pixels (from the LOCATE pass)
    value_bbox: Box | None  # where the value is / should be written (located on demand, Day 3)
    field_type: str  # from data/field_types.py (date, phone, ...)
    source: str = "read+locate"  # "read+locate" | "read" (no box found) | "locate" (label seen only by LOCATE) | "ocr" (missed by the VLM)
    box_source: str | None = None  # "ocr" (snapped, exact) | "vlm" (model's own box) | None


@dataclass
class VisualDescription:
    """Step-1 output for one image plus cost numbers for the trace log."""

    form_title: str = ""
    fields: list[VisualField] = field(default_factory=list)
    other_text: list[str] = field(default_factory=list)
    illegible: list[str] = field(default_factory=list)
    image_size: tuple[int, int] = (0, 0)
    tiles: int = 1
    visual_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    parse_ok: bool = True
    raw: str = ""

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)

    def field_by_id(self, fid: str) -> VisualField | None:
        """Look up a field by its evidence id."""
        return next((f for f in self.fields if f.id == fid), None)

    def compact(self) -> str:
        """Short text form of the description, given to the LLM / Step 2 (ids, labels, values only)."""
        lines = [f"[{f.id}] {f.label} = {f.value or '(blank)'} ({f.field_type})" for f in self.fields]
        if self.other_text:
            lines.append("Other text: " + " | ".join(self.other_text))
        return "\n".join(lines)


# ----------------------------------------------------------------------------- geometry helpers


def resized_size(w: int, h: int, max_pixels: int, min_pixels: int = 4 * PATCH * PATCH) -> tuple[int, int]:
    """(width, height) Qwen's smart_resize would give: multiples of 28, area within [min_pixels, max_pixels]."""
    from qwen_vl_utils import smart_resize

    rh, rw = smart_resize(h, w, factor=PATCH, min_pixels=min_pixels, max_pixels=max_pixels)
    return rw, rh


def plan_tiles(w: int, h: int, max_pixels: int, tile_when_over: float, overlap: float) -> list[Box]:
    """Crop boxes covering the image: one box if it is small enough, else N horizontal bands with overlap.

    Forms are read top to bottom, so bands keep whole lines of text together.
    """
    if w * h <= tile_when_over * max_pixels:
        return [(0, 0, w, h)]
    n = -(-w * h // max_pixels)  # ceil(pixels / budget) bands
    band = h / n
    pad = int(band * overlap)
    return [(0, max(0, int(i * band) - pad), w, min(h, int((i + 1) * band) + pad)) for i in range(n)]


def scale_box(box, sx: float, sy: float, dx: float = 0, dy: float = 0, w: int | None = None, h: int | None = None) -> Box | None:
    """Map a model box (resized-tile pixels) to original-image pixels: scale, shift by tile offset, clip."""
    if not box or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1 * sx + dx, x2 * sx + dx))
    y1, y2 = sorted((y1 * sy + dy, y2 * sy + dy))
    if w is not None:
        x1, x2 = max(0, x1), min(w, x2)
    if h is not None:
        y1, y2 = max(0, y1), min(h, y2)
    return (round(x1), round(y1), round(x2), round(y2))


def iou(a: Box | None, b: Box | None) -> float:
    """Intersection-over-union of two boxes (0 when either is missing)."""
    if not a or not b:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def parse_json(raw: str, kind: str = "object") -> dict | list | None:
    """Pull the JSON object (or list, kind="list") out of a model reply; tolerates ```json fences and trailing commas."""
    pattern = r"\{.*\}" if kind == "object" else r"\[.*\]"
    m = re.search(pattern, raw, flags=re.S)
    if not m:
        return None
    txt = re.sub(r",\s*([\]}])", r"\1", m.group(0))
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return None


def _label_key(s: str) -> str:
    """Comparison key for labels: lower-case, no spaces, no trailing colon/dot."""
    return "".join(s.lower().split()).rstrip(":.")


def merge_read_and_located(read: list[tuple[str, str]], located: list[tuple[str, Box | None]]) -> list[tuple[str, str, Box | None, str]]:
    """Pair READ fields (label, value) with LOCATE boxes (label, box) by fuzzy label match.

    Returns (label, value, box, source). LOCATE-only labels are kept (value unknown) so a field the
    READ pass skipped can still be pointed at; each LOCATE box is used at most once.
    """
    used: set[int] = set()
    out = []
    for lab, val in read:
        best, best_score = None, 0
        for i, (llab, _) in enumerate(located):
            if i in used:
                continue
            sc = fuzz.ratio(_label_key(lab), _label_key(llab))
            if sc > best_score:
                best, best_score = i, sc
        if best is not None and best_score >= LABEL_MATCH:
            used.add(best)
            out.append((lab, val, located[best][1], "read+locate"))
        else:
            out.append((lab, val, None, "read"))
    out += [(llab, "", box, "locate") for i, (llab, box) in enumerate(located) if i not in used]
    return out


# ----------------------------------------------------------------------------- model


@lru_cache(maxsize=1)
def _model():
    """Load Qwen2.5-VL and its own processor once (fp16 on GPU, bf16 on CPU), capped at the profile's max_pixels."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    cfg = profile()["vlm"]
    path = hf_snapshot(cfg["model"])
    on_gpu = device() == "cuda"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=torch.float16 if on_gpu else torch.bfloat16,
        device_map="auto" if on_gpu else None,
    ).eval()
    # Transformers 5 format: for Qwen2-VL, longest_edge / shortest_edge are the max / min PIXEL COUNT
    proc = AutoProcessor.from_pretrained(path, size={"longest_edge": cfg["max_pixels"], "shortest_edge": 4 * PATCH * PATCH})
    return model, proc


def _generate(img: Image.Image, prompt: str, max_new_tokens: int) -> tuple[str, int, int, tuple[int, int]]:
    """Run the VLM on one image + prompt.

    Returns (reply text, visual tokens, output tokens, (w, h) the model actually saw). The size comes
    from image_grid_thw, i.e. after the processor's own resize, so box scaling is always right.
    """
    import torch

    model, proc = _model()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1] :]
    _, gh, gw = (int(v) for v in inputs["image_grid_thw"][0])
    vis_tokens = gh * gw // 4  # 2x2 patch merge
    return proc.decode(new, skip_special_tokens=True), vis_tokens, int(new.shape[0]), (gw * VIT_PATCH, gh * VIT_PATCH)


def _read(tile: Image.Image, max_new_tokens: int) -> tuple[dict | None, str, int, int]:
    """Pass 1 on one tile: labels, values and other text (no coordinates)."""
    raw, vis, n_out, _ = _generate(tile, READ_PROMPT, max_new_tokens)
    return parse_json(raw, "object"), raw, vis, n_out


def _locate(tile: Image.Image, max_new_tokens: int) -> tuple[list[tuple[str, tuple]], str, int, int, tuple[int, int]]:
    """Pass 2 on one tile: field-label boxes in the model's own pixel space, plus that space's size."""
    raw, vis, n_out, seen = _generate(tile, LOCATE_PROMPT, max_new_tokens)
    items = parse_json(raw, "list") or []
    boxes = [(str(i.get("label", "")).strip(), i.get("bbox_2d")) for i in items if isinstance(i, dict) and str(i.get("label", "")).strip()]
    return boxes, raw, vis, n_out, seen


OCR_LABEL = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 ./#&()'-]{0,40}?)\s*:\s*(.*)$")
NOT_RECOVERED = {"unknown", "free_text", "choice"}  # only labels we have a rule for; avoids turning stray text into fields


def _overlaps(a: Box | None, b: Box | None) -> bool:
    """True if two boxes share any area."""
    return bool(a and b and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


VALUE_GAP_PX = 150  # a value printed this far right of its label (same row) still belongs to it


def value_to_right(box: Box | None, lines: list[OcrLine], taken: list[tuple]) -> OcrLine | None:
    """The OCR line holding a label's value when OCR read the value as a separate line ("DATE:" | "12/10/98").

    The line must sit on the label's row (vertical overlap at least half the shorter height), start right of the
    label within VALUE_GAP_PX, not read like a label itself, and not be a box some field already uses. Nearest wins.
    Without this the field has no value box, and a tap on the value snaps to whichever box is nearest instead.
    """
    if not box:
        return None
    best, gap_best = None, VALUE_GAP_PX + 1
    for line in lines:
        b = line.box
        overlap = min(box[3], b[3]) - max(box[1], b[1])
        gap = b[0] - box[2]
        if overlap < 0.5 * min(box[3] - box[1], b[3] - b[1]) or not -4 <= gap <= VALUE_GAP_PX:
            continue
        if OCR_LABEL.match(line.text) or any(_overlaps(b, f[2]) or _overlaps(b, f[3]) for f in taken):
            continue
        if gap < gap_best:
            best, gap_best = line, gap
    return best


def recover_from_ocr(lines: list[OcrLine], fields: list[tuple]) -> list[tuple]:
    """Fields the VLM missed but OCR read, as (label, value, box, value_box, source, box_source) tuples.

    A line qualifies when it reads "LABEL: value", the label has at most 3 words and is a known field type,
    and the line is not already covered by a field's label or value box (or by a field with the same label).
    The value is the rest of the line, as OCR read it; the boxes come from snap_label on that line.
    """
    out: list[tuple] = []
    for line in lines:
        m = OCR_LABEL.match(line.text)
        if not m:
            continue
        lab, val = m.group(1).strip(), m.group(2).strip()
        if len(lab.split()) > 3 or classify_label(lab) in NOT_RECOVERED:
            continue
        taken = fields + out
        if any(_overlaps(line.box, f[2]) or _overlaps(line.box, f[3]) for f in taken):
            continue
        if any(_label_key(lab) == _label_key(f[0]) for f in taken):
            continue
        snapped = snap_label(lab + ":", [line])
        box, vbox = snapped if snapped else (line.box, None)
        if vbox is None:  # "DATE:" alone on its line: the value is the next line on the same row
            right = value_to_right(box, lines, taken)
            if right:
                val, vbox = val or right.text.strip(), right.box
        out.append((lab + ":", val, box, vbox, "ocr", "ocr"))
    return out


def describe(img: Image.Image, ocr_lines: list[OcrLine] | None = None) -> VisualDescription:
    """STEP 1 for one form image: READ + LOCATE per tile, merged into fields; boxes snapped to OCR lines if given."""
    cfg, vcfg = profile()["vlm"], models_config()["vlm"]
    img = img.convert("RGB")
    W, H = img.size
    t0 = time.perf_counter()
    desc = VisualDescription(image_size=(W, H))
    pre = min(1.0, MAX_SIDE / max(W, H))  # pre-scale huge photos; boxes are divided by `pre`
    work = img if pre == 1.0 else img.resize((round(W * pre), round(H * pre)), Image.Resampling.LANCZOS)
    tiles = plan_tiles(*work.size, cfg["max_pixels"], vcfg["tile_when_pixels_over"], vcfg["tile_overlap"])
    desc.tiles = len(tiles)
    raws: list[str] = []
    merged: list[tuple[str, str, Box | None, str]] = []

    for x0, y0, x1, y1 in tiles:
        tile = work.crop((x0, y0, x1, y1))
        data, raw_r, vis_r, out_r = _read(tile, vcfg["max_new_tokens"])
        boxes, raw_l, vis_l, out_l, (sw, sh) = _locate(tile, vcfg["max_new_tokens"])
        desc.visual_tokens += vis_r + vis_l
        desc.output_tokens += out_r + out_l
        raws += [raw_r, raw_l]
        if data is None:
            desc.parse_ok = False
            data = {}
        sx, sy = tile.width / sw / pre, tile.height / sh / pre  # model pixels -> tile pixels -> original pixels
        ox, oy = x0 / pre, y0 / pre
        located = [(lab, scale_box(b, sx, sy, ox, oy, W, H)) for lab, b in boxes]
        read = [
            (str(f.get("label", "")).strip(), str(f.get("value", "") or "").strip())
            for f in data.get("fields", []) or []
            if isinstance(f, dict) and str(f.get("label", "")).strip()
        ]
        merged += merge_read_and_located(read, located)
        desc.form_title = desc.form_title or str(data.get("form_title", "") or "")
        desc.other_text += [str(t) for t in data.get("other_text", []) or [] if str(t).strip()]
        desc.illegible += [str(t) for t in data.get("illegible", []) or [] if str(t).strip()]

    # merge duplicates from overlapping tiles (same label and overlapping box, or same label and no box)
    kept: list[tuple] = []
    for f in merged:
        if not any(_label_key(f[0]) == _label_key(k[0]) and (iou(f[2], k[2]) > 0.3 or f[2] is None or k[2] is None) for k in kept):
            kept.append(f)
    kept.sort(key=lambda f: (f[2][1], f[2][0]) if f[2] else (10**9, 0))
    fields = []
    for lab, val, box, src in kept:
        vbox, box_src = None, ("vlm" if box else None)
        snapped = snap_label(lab, ocr_lines, near=box) if ocr_lines else None
        if snapped:
            box, vbox = snapped
            box_src = "ocr"
            if vbox is None:  # OCR read the value as its own line on the same row
                right = value_to_right(box, ocr_lines, fields)
                if right:
                    val, vbox = val or right.text.strip(), right.box
        fields.append((lab, val, box, vbox, src, box_src))
    if ocr_lines:
        fields += recover_from_ocr(ocr_lines, fields)
    fields.sort(key=lambda f: (f[2][1], f[2][0]) if f[2] else (10**9, 0))
    desc.fields = [
        VisualField(f"F{i + 1}", lab, val, box, vbox, classify_label(lab), src, bsrc)
        for i, (lab, val, box, vbox, src, bsrc) in enumerate(fields)
    ]
    desc.raw = "\n---\n".join(raws)
    desc.latency_s = round(time.perf_counter() - t0, 2)
    return desc


def answer(img: Image.Image, desc: VisualDescription, question: str, max_new_tokens: int = 128) -> str:
    """STEP 2: answer a visual question from the Step-1 description only (NOT_VISIBLE if unsupported)."""
    prompt = ANSWER_PROMPT.format(description=desc.compact(), question=question)
    reply, _, _, _ = _generate(img.convert("RGB"), prompt, max_new_tokens)
    return reply.strip()
