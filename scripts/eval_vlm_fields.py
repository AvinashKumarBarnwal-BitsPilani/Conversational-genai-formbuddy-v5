"""Score the VLM's Step-1 form reading against FUNSD ground truth.

For each form: run vlm.describe(), then match every FUNSD field label (question entity) to the
VLM field with the most similar label text.
  * label recall      = FUNSD labels the VLM found (fuzzy label match >= 70)
  * bbox IoU          = overlap of matched label boxes (grounding quality for "this box")
  * bbox hit@0.5      = share of matched labels whose box IoU >= 0.5
  * pointing accuracy = share of matched labels whose TRUE centre lies inside the predicted box (+-5 px):
                        what a tap on "this box" needs
  * --no-ocr          = VLM boxes only (for the VLM-only vs VLM+OCR comparison)
  * value accuracy    = matched fields whose value matches FUNSD's linked answer (fuzzy >= 80),
                        also split into short values (<= 40 chars: names, dates, numbers) and long free text
  * hallucination     = VLM fields whose label matches NO text on the form (invented fields)
Writes results/vlm_fields_<profile>.json (metrics only, safe to commit) and
logs/vlm_fields_<profile>_details.json (fields, values and raw replies: FUNSD text with real names and
phone numbers, so local only; logs/ is git-ignored).
Run:  python scripts/eval_vlm_fields.py --n 3            (laptop smoke test)
      python scripts/eval_vlm_fields.py --n 50           (Colab, full test split)
"""
from __future__ import annotations

import argparse
import json
import sys
from statistics import mean

from PIL import Image
from rapidfuzz import fuzz

from formbuddy.config import LOGS_DIR, RESULTS_DIR, profile_name
from formbuddy.data.funsd import FormDoc, iter_forms, norm_text
from formbuddy.perception import ocr, vlm

LABEL_MATCH = 70
SHORT_VALUE = 40  # characters
VALUE_MATCH = 80


def _key(s: str) -> str:
    """Comparison key for a label: lower-case, no spaces, no trailing colon."""
    return norm_text(s).rstrip(":.")


def score_form(form: FormDoc, desc: vlm.VisualDescription) -> dict:
    """Match one form's FUNSD labels to the VLM's fields and compute the per-form metrics."""
    gt = [q for q in form.by_label("question") if _key(q.text)]
    all_text = [_key(e.text) for e in form.entities if _key(e.text)]
    matched, ious, points, value_hits, value_total = 0, [], [], 0, 0
    short = [0, 0]  # hits, total for short values
    for q in gt:
        best = max(desc.fields, key=lambda f: fuzz.ratio(_key(f.label), _key(q.text)), default=None)
        if best is None or fuzz.ratio(_key(best.label), _key(q.text)) < LABEL_MATCH:
            continue
        matched += 1
        ious.append(vlm.iou(best.bbox, q.box))
        cx, cy = (q.box[0] + q.box[2]) / 2, (q.box[1] + q.box[3]) / 2
        b = best.bbox
        points.append(bool(b) and b[0] - 5 <= cx <= b[2] + 5 and b[1] - 5 <= cy <= b[3] + 5)
        answers = " ".join(a.text for a in form.answers_for(q.id))
        if norm_text(answers):
            ok = fuzz.ratio(norm_text(best.value), norm_text(answers)) >= VALUE_MATCH
            value_total += 1
            value_hits += ok
            if len(norm_text(answers)) <= SHORT_VALUE:
                short[0] += ok
                short[1] += 1
    halluc = [f.label for f in desc.fields if max((fuzz.partial_ratio(_key(f.label), t) for t in all_text), default=0) < LABEL_MATCH]
    return {
        "doc_id": form.doc_id,
        "gt_labels": len(gt),
        "vlm_fields": len(desc.fields),
        "label_recall": round(matched / len(gt), 3) if gt else None,
        "mean_iou": round(mean(ious), 3) if ious else None,
        "bbox_hit_at_0_5": round(sum(i >= 0.5 for i in ious) / len(ious), 3) if ious else None,
        "pointing_accuracy": round(sum(points) / len(points), 3) if points else None,
        "box_from_ocr": sum(f.box_source == "ocr" for f in desc.fields),
        "box_from_vlm": sum(f.box_source == "vlm" for f in desc.fields),
        "value_accuracy": round(value_hits / value_total, 3) if value_total else None,
        "value_accuracy_short": round(short[0] / short[1], 3) if short[1] else None,
        "value_accuracy_long": round((value_hits - short[0]) / (value_total - short[1]), 3) if value_total > short[1] else None,
        "hallucinated_fields": halluc,
        "hallucination_rate": round(len(halluc) / len(desc.fields), 3) if desc.fields else None,
        "parse_ok": desc.parse_ok,
        "fields": [{"id": f.id, "label": f.label, "value": f.value, "bbox": f.bbox, "value_bbox": f.value_bbox, "box_source": f.box_source} for f in desc.fields],
        "raw": desc.raw,
        "visual_tokens": desc.visual_tokens,
        "latency_s": desc.latency_s,
    }


def main(argv: list[str] | None = None) -> dict:
    """Run describe() on the first N forms of a split and aggregate the metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-ocr", action="store_true", help="VLM boxes only (A/B comparison)")
    args = ap.parse_args(argv)

    rows = []
    for form in list(iter_forms(args.split))[: args.n]:
        img = Image.open(form.image_path)
        desc = vlm.describe(img, None if args.no_ocr else ocr.read_lines(img))
        row = score_form(form, desc)
        rows.append(row)
        print(
            f"{row['doc_id']}: recall={row['label_recall']} IoU={row['mean_iou']} point={row['pointing_accuracy']} hit@.5={row['bbox_hit_at_0_5']} "
            f"value_acc={row['value_accuracy']} halluc={row['hallucination_rate']} ({row['latency_s']}s, {row['visual_tokens']} vis tok)",
            flush=True,
        )

    def agg(k):
        """Mean of one metric over the forms where it is defined."""
        vals = [r[k] for r in rows if r[k] is not None]
        return round(mean(vals), 3) if vals else None

    out = {
        "profile": profile_name(),
        "split": args.split,
        "n_forms": len(rows),
        "grounding": "vlm-only" if args.no_ocr else "vlm+ocr",
        "totals": {k: agg(k) for k in ("label_recall", "mean_iou", "pointing_accuracy", "bbox_hit_at_0_5", "value_accuracy", "value_accuracy_short", "value_accuracy_long", "hallucination_rate", "latency_s")},
        "rows": rows,
    }
    LOGS_DIR.mkdir(exist_ok=True)
    tag = f"{profile_name()}_{'vlm' if args.no_ocr else 'vlm_ocr'}"
    (LOGS_DIR / f"vlm_fields_{tag}_details.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    private = ("fields", "raw", "hallucinated_fields")  # form text: names, phone numbers
    public = {**out, "rows": [{k: v for k, v in r.items() if k not in private} | {"n_hallucinated": len(r["hallucinated_fields"])} for r in rows]}
    (RESULTS_DIR / f"vlm_fields_{tag}.json").write_text(json.dumps(public, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TOTAL", out["totals"])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
