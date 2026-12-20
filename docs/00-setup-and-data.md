# 00 · Setup, dataset and tool data

## Local setup (Windows / macOS / Linux, CPU)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env          # then set FUNSD_DIR
python scripts/build_tool_data.py
python scripts/funsd_stats.py
pytest -q
```
No system ffmpeg is needed. Audio decoding uses PyAV, which ships ffmpeg inside the pip wheel (added on Day 2).

## Dataset: FUNSD
- **Source:** https://guillaumejaume.github.io/FUNSD/, the dataset named in the assignment for Variant 5.
- **Licence:** "solely for non-commercial, research and educational purposes", and the images are under copyright. They come from RVL-CDIP. **For this reason the dataset is not in this repo.** Download it yourself and point `FUNSD_DIR` at the folder that holds `training_data/` and `testing_data/`.
- **Citation:** G. Jaume, H. K. Ekenel, J.-P. Thiran, *FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents*, ICDAR-OST 2019. arXiv:1905.13538.

### What it contains
These figures are from [`results/funsd_stats.json`](../results/funsd_stats.json).

| Split | Forms | QA pairs | question | answer | header | other |
|---|---|---|---|---|---|---|
| train | 149 | 3,129 | 3,266 | 2,802 | 441 | 902 |
| test | 50 | 837 | 1,077 | 821 | 122 | 312 |

- **Images:** grayscale scans, about 760 × 1000 px.
- **Each entity has:**
  - `text`
  - `label`: question, answer, header or other
  - `box`: [x0, y0, x1, y1] in pixels
  - `linking`: question → answer
- **Spacing quirk:** text keeps scan-style spacing, for example `"12 /10 /98"`. Answers are compared with `norm_text()`, which lowercases and removes whitespace.

### How FormBuddy uses FUNSD
1. **Ground truth for "this box":** question boxes are field labels, and the linked answer boxes are the values filled in. This lets us score
   - field localisation: IoU between the VLM's bbox and the true bbox
   - tap-to-field resolution: `FormDoc.entity_at(x, y)`
   - VLM read-out accuracy: VLM text vs the true answer text
2. **Test images:** the visual turns in the test set are drawn from `testing_data`.
3. **Tool data design:** the field taxonomy below was built from the most frequent question labels.

## Tool data (bundled, mock)
| File | Used by | Contents |
|---|---|---|
| [`data/tool_db/field_rules.json`](../data/tool_db/field_rules.json) | `get_field_rules`, `validate_entry` | 15 field types: keywords (label → type), rule in English **and Hindi**, example, validator spec; per-form-type overrides |
| [`data/tool_db/form_types.json`](../data/tool_db/form_types.json) | CLIP triage | 8 form types (the CLIP winner becomes `form_id`) + 4 off-scope classes |
| `data/tool_db/helpdesk.sqlite` (built by script, not committed) | `check_slot_availability`, `book_helpdesk_slot` | 162 weekday slots, 21 Dec 2026 to 29 Jan 2027, holidays closed, about 35% pre-booked, seed 613 |

### Field-type coverage on FUNSD
Of 4,323 non-empty question labels, **2,483 (57.4%) map to one of the 15 types**.
- **Top types:** person name 458, free text 364, date 361, organisation 289, choice 222, amount 221, quantity 219.
- **What's left:** a flat long tail of domain words from tobacco-industry forms, such as "blend", "recasing" or "closures". The most frequent one appears only 7 times.
- **Behaviour:** for an unmapped field the bot does **not** guess. It reads the label back, asks the user, and offers a helpdesk slot. This is one of the "ask instead of guess" paths.

Matching is on whole tokens, with types tried in a fixed priority order:

> signature → email → fax → phone → date → time → postal code → address → amount → quantity → reference no. → organisation → person name → choice → free text

So "FAX NO." maps to fax rather than reference number, "Date Received" maps to date, and "Name of Account" maps to organisation.
