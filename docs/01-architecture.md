# 01 · Architecture design (T1 / R1)

> Status: **final (Day 6)**. The design was written on Day 1, and the measurements were filled in from the evaluation (T4 = the executed Colab notebook, CPU = the laptop run; see [07-evaluation.md](07-evaluation.md)).

## Architecture diagram (D6)
My own draw.io diagrams, in the [`Architecture/`](../Architecture) folder:

| Diagram | What it shows | Files |
|---|---|---|
| **FormBuddy architecture (D6)**, also Figure 1 of the report | every stage with its model and size, the data on each arrow, the 5 tools, guardrail points G1–G6, language steps L1–L5, the repair loops with thresholds | [editable `.drawio`](../Architecture/FormBuddy_architecture.drawio) · [PNG](../Architecture/FormBuddy_architecture.png) · [PDF](../Architecture/FormBuddy_architecture.pdf) |
| FormBuddy modules (code map) | the same system as packages and files (`src/formbuddy/...`): which module calls which | [editable `.drawio`](../Architecture/FormBuddy_modules.drawio) · [PNG](../Architecture/FormBuddy_modules.png) |

![FormBuddy architecture (D6)](../Architecture/FormBuddy_architecture.png)

To edit a diagram, open the `.drawio` file at [app.diagrams.net](https://app.diagrams.net) (*File → Open from → Device*) or in the draw.io desktop app.

## 1. Scenario

**User:** a citizen filling in a paper form (a fax cover sheet, memo, approval form, purchase order…).
**Inputs:**
- a photo or scan of the form
- a spoken question in Hindi, English or Hinglish: *"Yeh box mein kya likhna hai?"*, "What goes in this box?"
- optionally, a tap on the box

**Output:**
- a short spoken answer in the user's language
- on screen, the form with the referred box highlighted, plus a table of the rule, an example and the validation result

**Variant-specific component:** *referential grounding of "this box" to a bbox.*

## 2. Components and models

| Stage | Model (exact) | Size | Runs where | Why this one |
|---|---|---|---|---|
| VAD | Silero VAD v5 | ~2 MB | CPU | Mandatory; fast enough for live end-of-turn detection |
| ASR | faster-whisper `large-v3-turbo` (Colab) / `small` (laptop) | 809M / 244M | T4 fp16 / CPU int8 | Multilingual (hi + en + code-mixed), language ID + per-segment log-prob → confidence |
| Image–text embedding | CLIP `openai/clip-vit-base-patch32` | 151M | T4 / CPU | Zero-shot triage: form vs off-scope, and form type → `form_id` |
| VLM | `Qwen/Qwen2.5-VL-3B-Instruct` | 3.8B | T4 fp16 (~7.5 GB) | Strong OCR on documents, **returns `bbox_2d` in absolute pixels** → directly supports "this box"; the processor exposes `min/max_pixels` = token budget |
| OCR (grounding aid) | RapidOCR 1.4.4 (PaddleOCR det+rec, ONNX) | ~15 MB | CPU | Pixel-exact text-line boxes. The VLM's labels are snapped to them, and they're the independent read-out for the image-injection check (Day 4). Added on Day 2, see §5 |
| LLM | `qwen2.5:7b-instruct-q4_K_M` (Ollama) | 7.6B, 4-bit (4.7 GB) | T4 / CPU | Native JSON tool calling; good Hindi; Ollama gives one code path on laptop and Colab |
| TTS | `facebook/mms-tts-hin`, `facebook/mms-tts-eng` | ~36M each | CPU | Light, open, Hindi + English voices |
| Translation | **none** | | | All models above cover Hindi directly (see decision 2) |

**T4 memory budget, estimated:** VLM 7.5 GB, LLM 4.7 GB, Whisper turbo 1.6 GB, CLIP 0.6 GB, TTS 0.3 GB, about **14.7 GB** in total. The T4 has about 15 GB, so this is tight. It's measured on Day 2. If it doesn't fit, the VLM loads in 8-bit or is offloaded between turns.

## 3. Tools and their caller

The **LLM** is the only component that calls tools. Each call goes through the ReAct guard layer, which validates the arguments with Pydantic before running the tool.

| Tool | Purpose | Side effect | Confirmation? | Parallel-safe? |
|---|---|---|---|---|
| `get_field_rules(form_id, field)` | Rule, example and Hindi/English text for a field type | none (read) | no | yes |
| `validate_entry(field, value)` | Check a user's value against the field's validator | none (read) | no | yes |
| `check_slot_availability(date)` | Free helpdesk slots on a date | none (read) | no | yes |
| `book_helpdesk_slot(date, time)` | Book a helpdesk slot | **irreversible** (writes DB) | **yes, explicit "yes/haan"**; slot must be free; one per turn | **no** |
| `compare_forms(form_a, form_b)` | Compare two shared forms (quality, fields read, blanks): "is this one worse than before?" | none (read) | no | yes |

## 4. Design decisions (the 7 questions)

### D1. Cascaded, bridge or native, per modality
- **Speech: cascaded** (VAD → ASR → text → LLM). Reasons:
  - Every stage can be inspected. The transcript and confidence must be logged, and they drive repair path R1.
  - Free Colab has no open native speech LLM that handles Hindi well.
- **Vision: bridge.** The VLM turns the image into a structured description (fields, text, bboxes), and the LLM reasons over that text. Reasons:
  - Grounding needs explicit bboxes the LLM can cite.
  - Keeping the VLM separate from the tool-calling LLM lets each be the best at its job within the T4 budget.
- **Output: cascaded** (LLM text → normaliser → TTS).
- *Measured:* median stage times on the T4 are VAD 0.11 s, ASR 0.75 s, OCR 3.3 s, VLM 37 s (once per form, then cached) and ReAct 6.6 s. On the CPU they are ASR 10.3 s, VLM 182 s and ReAct 33 s. The LLM and the VLM take most of the time.

### D2. Language handling
- **Approach:** multilingual models end to end, with no translation step.
  - Whisper detects `hi` or `en` per turn and transcribes code-mixed speech as spoken.
  - The LLM gets the transcript as is and is told to reply in the detected language, keeping field labels in English (they're printed that way on the form).
  - MMS-TTS has separate Hindi and English voices, picked by the reply language.
- **Where language appears:** it's detected at ASR, stored in the dialogue state, applied to the LLM reply and the screen text, and spoken through TTS.
- **Cost:** a translation step (IndicTrans2) would add a model and its latency, and could mangle field names. *Measured:* language ID was right on 30/30 clips. WER (normalised) was Hindi 0.30, English 0.02, code-mixed 0.08 on the T4 (CPU: 0.29 / 0.03 / 0.08). There is no translation latency.

### D3. Does the VLM see every image?
- **No. Only images that pass CLIP triage and the quality check.**
  - Blurry images trigger a retake.
  - Off-scope images (selfies, scenes, app screenshots) are refused without running the VLM.
- **Saves:** one VLM call of about 3–8 s on T4, and it closes a path for off-scope abuse.
- **Risk:** CLIP rejects a real form. To limit this, the bot asks ("this doesn't look like a form, send it anyway?") instead of refusing silently.
- *Measured:* P(form) is 0.994–1.000 on forms and 0.05–0.68 on photos. At the 0.80 threshold, 0/50 forms were refused and 0/25 photos let through. An off-scope photo costs 0.02 s of CLIP (T4) instead of a VLM read (38 s T4, 182 s CPU).

### D4. Guardrails: before, after, in parallel
*Implemented on Day 4, see [06-guardrails.md](06-guardrails.md).*
- **Before the LLM:**
  - PII redaction #1 on the transcript and on the VLM read-out
  - Scope check and prompt-injection check on the transcript **and** on the text read from the image
- **After the LLM:**
  - Grounding check: no evidence ID means the bot asks instead of answering
  - PII redaction #2 on the reply and tool outputs
- **In parallel:**
  - The quality check and CLIP triage run alongside ASR.
  - The injection check on the image read-out runs alongside the speech path.
- **Logs:** PII redaction #3 runs before anything is written to the trace.

### D5. Confirmation and parallel tools
- **Needs confirmation:** `book_helpdesk_slot` only. It is irreversible and uses a scarce resource. It is parked only if the slot is free (precondition), and only one per turn.
- **Tool routing:** each turn offers only the tools its intent needs (booking / compare / box question). Measured on Day 3: with all 5 tools on offer, the 7B model made off-topic calls, such as `compare_forms` during a booking.
- **Can run in parallel:** the read-only tools. Example: "What goes in the FAX and PHONE boxes?" runs two `get_field_rules` calls at once.
- **Never in parallel:** a booking with any other call.

### D6. Repair triggers and thresholds
| Repair | Signal | Threshold, first guess (tuned on Day 3) | Control returns to |
|---|---|---|---|
| R1 Low ASR confidence | mean segment `exp(avg_logprob)` | < 0.60 → "Did you say …?"; 2 failures in a row → **switch to buttons** (modality switch) | the same turn, with the confirmed text |
| R2 Blurry or dark photo | variance of the Laplacian; mean brightness | blur < 100 or brightness < 60 → guided retake ("hold steady, more light") | image input |
| R3 Ambiguous "this box" | resolver returns 0 or ≥ 2 candidates, or no tap or label given | > 1 candidate within 40 px, or none → numbered boxes + "Which one, 1, 2 or 3?" | the resolver, with the chosen number |

### D7. Where a turn spends its time
- **Stages measured per turn:** endpointing, ASR, quality check + CLIP, VLM, LLM time to first token, tools, and TTS.
- **Planned reductions:**
  - an acknowledgement *"Got your form, checking…"* played before the VLM runs
  - the VLM runs once per image and its result is cached for later turns
  - perception stages run in parallel
  - Whisper turbo instead of large-v3
  - the spoken reply is capped at 2 sentences
- *Measured:* median time to first audio is **9.1 s on the T4** (12.9 s on spoken turns, 1.2 s on image turns, the acknowledgement). On the CPU it is 31 s (51 s on spoken turns).

## 5. Changes log (diagram vs built system)
| Date | Change | Reason |
|---|---|---|
| 20 Dec | v1 drafted | — |
| 21 Dec | Day 4: PII redaction uses a per-conversation **vault** (LLM and logs see `<PHONE_1>`; tools get the real value; the user sees `***-7392`). Image-text injection is checked on **squashed** text too. Bias mitigation: Devanagari loanwords mapped to English for label matching | OCR drops spaces in printed lines ("IGNOREALLPREVIOUSINSTRUCTIONS"); validate_entry must check the real number; the Hindi "which box" accuracy was 0.17 vs 0.83 for English |
| 20 Dec | Day 3: 5th tool `compare_forms`; tool routing by intent; booking precondition + one booking per turn; **grounding feedback loop** (one retry naming missing or invalid evidence); dialogue state keeps the booking date and pending intent | Live-run failures with Qwen2.5-7B, see [03-agent-tools.md](03-agent-tools.md#live-failures-found-and-what-fixed-them) |
| 20 Dec | **Hybrid grounding: VLM reads, OCR locates** (VLM box kept as fallback); laptop VLM budget raised from 640 to 1280 tokens | Measured on Day 2: at 640 tokens the 3B model's boxes drift 30–90 px (IoU ≈ 0) while its reading stays perfect. At 1280 tokens its boxes land within ~3 px, but it lists only some labels. OCR found 47/47 labels in 2–3 s. Details: [02-perception.md](02-perception.md) |
