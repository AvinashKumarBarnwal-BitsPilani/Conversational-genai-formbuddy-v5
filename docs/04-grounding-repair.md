# 04 · Grounding, hallucination control and repair (T4 / R4)

> Status: **Day 3**.

## Describe-then-answer
- **Step 1, describe:** the VLM lists **only what is clearly visible**: fields, values and other printed text, each with an evidence ID and a box (see [02-perception.md](02-perception.md)).
- **Step 2, answer:** the LLM answers **only** from the Step 1 lines and tool results. The system prompt says so explicitly, and the turn manager *enforces* it, as described next.

## Evidence on every claim
[`grounding/evidence.py`](../src/formbuddy/grounding/evidence.py) keeps every piece of evidence in the conversation by ID:

| ID | What | From |
|---|---|---|
| `1-F4` | field F4 of form 1: label, value, **label box and value box** | VLM + OCR |
| `Q2` | photo quality of form 2: blur, brightness | quality gate |
| `T3` | what the user said in turn 3, with word time spans | Whisper |
| `RULE-date`, `VAL-…`, `SLOTS-…`, `HD-…`, `CMP-1-2` | tool results | tools |

**Citation check (output side):** the final reply is JSON with an `evidence` list, and citations also appear inline as `[1-F4]`. A reply passes only if it cites at least one ID **and every cited ID exists**. Otherwise the bot does **not** answer. It says *"I'm not sure about that from what I can see. Could you point to the box or ask again?"* (`test_turn_with_invented_evidence_asks_instead`). A pure clarifying question may cite nothing.

**Shown in the UI (Day 4):** each reply carries `highlight` boxes, the resolved field drawn on the image, so the evidence is visible as well as cited.

## Referential grounding of "this box" (the extra component of Variant 5)
[`grounding/resolver.py`](../src/formbuddy/grounding/resolver.py) tries these in order; the first conclusive one wins:

| Step | Evidence | Example | Method |
|---|---|---|---|
| 1 | answer to a numbered clarification | "2", "दूसरा", "number two" | clarification |
| 2 | **tap** on the image | box under the finger, else the nearest within 80 px | tap |
| 3 | printed **label named**, fuzzy, also on transliterated Devanagari | "FAX NUMBER", "Yeh DATE wala box" | label |
| 4 | field **kind** named, incl. Hindi words and Devanagari loanwords | "तारीख", "देट वाला बोक्स", "FACTS NUMBER" (Whisper's mishearing of fax) | type |
| 5 | bare "this box" | the box referred to last on this form, else **ambiguous** | context |

**Choosing the form:**
- "previous", "earlier", "पहले वाला" or "पिछला" → an earlier form
- otherwise → the active (latest) form

**Case found on the student's recordings:** Whisper-small wrote "date" as **देट** in cm01. Two fixes handle it:
- **Devanagari loanword spellings** (डेट / देट, सिग्नेचर, एड्रेस…) are listed with the field kinds.
- **Text keys keep the whole Devanagari block.** Python's `\w` doesn't include matras, so "तारीख" had been cut into "त र ख". This bug was found by the unit tests.

## Repair paths
[`grounding/repair.py`](../src/formbuddy/grounding/repair.py). Thresholds live in `configs/models.yaml`.

| Repair | Signal and threshold | Bot does | Control returns to |
|---|---|---|---|
| **R1 confirm** | ASR confidence **< 0.65** | "Did you say '…'?" with yes/no | the same turn, using the confirmed text |
| **R1 → modality switch** | **2** consecutive ASR failures (low confidence or no speech) | switches to **buttons** (4 quick questions, or tap the box) | button input |
| **R2 retake** | blur < 100, brightness < 60 or > 250 | guided retake advice (en/hi) | image input |
| off-scope image | CLIP P(form) < 0.80 | "That doesn't look like a form…" | image input |
| **R3 clarify** | "this box" with 0 or ≥ 2 candidate boxes | **numbered boxes** on the image + "Which one?" | the resolver, with the chosen number |

**Choosing the ASR threshold** ([`results/asr_threshold.json`](../results/asr_threshold.json), 44 real English and Hindi transcripts from Whisper small and turbo):

| Threshold | Unusable transcripts let through | Usable ones needlessly confirmed |
|---|---|---|
| 0.60 (Day 2 guess) | 6 | 0 |
| **0.65 (chosen)** | **3** | **1** |
| 0.70 | 3 | 2 |
| 0.80 | 3 | 8 |

## References across two visual inputs
`compare_forms(form_a, form_b)` returns quality and content numbers for **both** forms, with evidence IDs `Q1`/`Q2`, the F-IDs of each form and `CMP-1-2`.
- A question like *"Is this one worse than the photo I sent before?"* skips box resolution and goes to that tool.
- The answer must cite evidence from both forms (`test_second_form_comparison_cites_both`).
- Box questions about an earlier form ("DATE in the previous form") resolve on that form.

## Live run with the real LLM
See [03-agent-tools.md → Live run](03-agent-tools.md#live-run-with-the-real-llm) for the 11-turn conversation and the failures found. The grounding-related ones are #2 (made-up and glued citations → feedback loop and per-turn tool evidence) and #3 (several named fields vs one ambiguous box).
