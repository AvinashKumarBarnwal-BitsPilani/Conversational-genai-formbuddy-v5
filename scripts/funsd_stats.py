"""FUNSD dataset statistics + field-type coverage of the FormBuddy taxonomy.

Writes results/funsd_stats.json. Every number quoted in docs/00-dataset.md comes from here.
Run:  python scripts/funsd_stats.py
"""
from __future__ import annotations

import json
from collections import Counter
from statistics import median

from PIL import Image

from formbuddy.config import RESULTS_DIR, funsd_dir
from formbuddy.data.field_types import classify_label
from formbuddy.data.funsd import iter_forms


def main() -> dict:
    """Count forms, entities and QA pairs per split, measure field-type coverage, and save results/funsd_stats.json."""
    stats: dict = {"source": "FUNSD (local copy at FUNSD_DIR; not redistributed)", "splits": {}}
    type_counter: Counter = Counter()
    unknown_labels: Counter = Counter()
    sizes: Counter = Counter()
    total_q = 0

    for split in ("train", "test"):
        forms = list(iter_forms(split))
        labels: Counter = Counter()
        qa_per_form = []
        for f in forms:
            labels.update(e.label for e in f.entities)
            qa_per_form.append(len(f.qa_pairs()))
            with Image.open(f.image_path) as im:
                sizes[f"{im.width}x{im.height}"] += 1
            for q in f.by_label("question"):
                if not q.text.strip():
                    continue
                total_q += 1
                t = classify_label(q.text)
                type_counter[t] += 1
                if t == "unknown":
                    unknown_labels[q.text.strip().lower()] += 1
        stats["splits"][split] = {
            "forms": len(forms),
            "entities_by_label": dict(labels),
            "qa_pairs_total": sum(qa_per_form),
            "qa_pairs_median_per_form": median(qa_per_form),
        }

    known = total_q - type_counter["unknown"]
    stats["image_sizes_top5"] = dict(sizes.most_common(5))
    stats["field_type_coverage"] = {
        "question_entities": total_q,
        "mapped_to_a_type": known,
        "coverage_pct": round(100 * known / total_q, 1) if total_q else 0.0,
        "by_type": dict(type_counter.most_common()),
        "top_unknown_labels": dict(unknown_labels.most_common(25)),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "funsd_stats.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    s = main()
    for sp, v in s["splits"].items():
        print(f"{sp}: {v['forms']} forms, {v['qa_pairs_total']} QA pairs, labels {v['entities_by_label']}")
    c = s["field_type_coverage"]
    print(f"Field-type coverage: {c['mapped_to_a_type']}/{c['question_entities']} = {c['coverage_pct']}%")
    print("By type:", c["by_type"])
    print("Top unknown:", list(c["top_unknown_labels"])[:15])
