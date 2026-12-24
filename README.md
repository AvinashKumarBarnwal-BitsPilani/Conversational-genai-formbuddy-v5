# FormBuddy: Multimodal Form Helper (Hindi + English)

Individual implementation of **BITS Pilani S2-25_PCAMZG517 Conversational Generative AI, Mini Project 2: Multimodal Conversational Chatbot, Variant 5 (FormBuddy Form Helper)**.

| | |
|---|---|
| Student | Avinash Kumar Barnwal |
| Student ID | 2025paml613 |
| Variant | 5: FormBuddy Form Helper |
| Languages | **English + Hindi** (code-mixed Hinglish supported) |
| Dataset | FUNSD (not redistributed, see [licence note](#dataset-and-licence)) |
| Runtime | Free Google Colab T4 (graded run) · CPU laptop (development) |

## What it does
A citizen shows FormBuddy a photo of a scanned form and asks by voice, *"Yeh box mein kya likhna hai?"* (What goes in this box?). FormBuddy then:

1. **Hears:** Silero VAD finds the end of the question, and Whisper transcribes it and detects Hindi or English.
2. **Sees:** CLIP checks that it's a form and which kind. Qwen2.5-VL describes the fields with their bounding boxes.
3. **Grounds "this box":** it matches the tap, the label name or "this one" to a field bbox, and asks when that's ambiguous.
4. **Acts:** a Qwen2.5-7B ReAct agent calls `get_field_rules`, `validate_entry`, `check_slot_availability`, `compare_forms` and `book_helpdesk_slot` (with confirmation).
5. **Repairs:** low ASR confidence → confirm, then switch to buttons; blurry photo → retake; ambiguous box → numbered choices.
6. **Replies:** at most two spoken sentences in the user's language (MMS-TTS), plus the form with the box marked and a details table.

## Documentation
| # | Doc | Covers | Status |
|---|---|---|---|
| 00 | [Setup, dataset and tool data](docs/00-setup-and-data.md) | install, FUNSD, field taxonomy, mock tool DB | ✅ Day 1 |
| 01 | [Architecture design](docs/01-architecture.md) | T1 / R1: models, data flow, tools, guardrails, language, repairs, 7 design decisions | 🟡 v1 Day 1 |
| 02 | [Perception pipeline](docs/02-perception.md) | T2 / R2: VAD, ASR, image quality, CLIP triage, OCR + VLM, trace log | ✅ Day 2 |
| 03 | [LLM core, tools and ReAct](docs/03-agent-tools.md) | T3 / R3: 5 tools, JSON schemas + Pydantic, ReAct with 6 guards, parallel calls, confirmation gate, live-run failures | ✅ Day 3 |
| 04 | [Grounding and repair](docs/04-grounding-repair.md) | T4 / R4: evidence IDs + citation check, "this box" resolver, repair paths R1–R3, two-form references | ✅ Day 3 |
| 05 | [Multimodal response](docs/05-response.md) | T5 / R5: spoken gist (≤ 2 sentences, numbers/dates/₹ as words in hi/en), MMS-TTS, marked image, buttons, steps, table; basic Gradio UI | ✅ Day 4 |
| 06 | [Responsible-AI guardrails](docs/06-guardrails.md) | T6 / R6: input rail (scope, injection incl. text in images, escalation), PII vault at 3 points, confirmation, attack suite before/after, false blocks, bias probe | ✅ Day 4 |
| 07 | Evaluation | T7 / R7 | ⬜ Day 5 |
| 08 | Submission (report, demo, notebook) | T8 / R8 | ⬜ Day 5 |

## Model stack (all open-weight)
| Role | Model |
|---|---|
| LLM | Qwen2.5-7B-Instruct, Q4_K_M via Ollama |
| VLM | Qwen/Qwen2.5-VL-3B-Instruct |
| Image–text embedding | openai/clip-vit-base-patch32 |
| OCR (grounding aid) | RapidOCR (PaddleOCR models on ONNX Runtime) |
| ASR | faster-whisper large-v3-turbo (Colab) / small (laptop) |
| VAD | Silero VAD v5 |
| TTS | facebook/mms-tts-hin, facebook/mms-tts-eng |

Exact versions and revisions are pinned in [`requirements.txt`](requirements.txt), [`configs/models.yaml`](configs/models.yaml) and [`configs/model_revisions.json`](configs/model_revisions.json) (commit hash of every Hugging Face model).

## Quick start (laptop)
```bash
python -m venv .venv && .venv\Scripts\activate     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt && pip install -e .
copy .env.example .env                              # set FUNSD_DIR to your FUNSD download
python scripts/build_tool_data.py
python scripts/download_models.py   # ~9.5 GB, set HF_HOME in .env to choose the drive
python -m spacy download en_core_web_sm
ollama pull qwen2.5:7b-instruct-q4_K_M
pytest -q
python app/ui.py                     # basic UI on http://127.0.0.1:7860
```
The Colab notebook (`notebooks/`) is added on Day 5.

## Repository layout
```
configs/        model stack per profile (laptop / colab) + repair thresholds
data/tool_db/   mock tool data: field rules (en+hi), form types, helpdesk slots (built)
data/audio/     recording script (raw recordings are not committed)
docs/           one doc per task (architecture diagram D6 added on Day 5)
scripts/        data / tool-DB builders, evaluation runners
app/            Gradio UI
eval/           attack suite + harmless inputs (test set added on Day 5)
src/formbuddy/  package: data/, tools/, perception/, agent/, grounding/, dialogue/, guardrails/, response/, pipeline.py, trace.py
tests/          pytest unit tests
results/        measured outputs (JSON/CSV) quoted in the docs and report
```

## Dataset and licence
FUNSD: G. Jaume, H. K. Ekenel, J.-P. Thiran, *FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents*, ICDAR-OST 2019 ([site](https://guillaumejaume.github.io/FUNSD/)).
- **Terms:** FUNSD may be used *solely for non-commercial, research and educational purposes*, and its images are under copyright.
- **What this means here:** the repo does not include FUNSD. Only derived statistics and hand-written tool data are committed.

The mock tool data (field rules, helpdesk slots) was written for this project. No real personal data is used. Voice recordings are the author's own, made with consent, and are kept out of the public repo.

## Credits
Course material of PCAMZG517 (Sessions 7, 8, 10). Every model, library and code source used is cited in the report and in the relevant doc.
