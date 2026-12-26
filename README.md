# FormBuddy: Multimodal Form Helper (Hindi + English)

This is an individual implementation of **BITS Pilani S2-25_PCAMZG517 Conversational Generative AI, Mini Project 2: Multimodal Conversational Chatbot, Variant 5 (FormBuddy Form Helper)**.

| | |
|---|---|
| Student | Avinash Kumar Barnwal |
| Student ID | 2025paml613 |
| Variant | 5: FormBuddy Form Helper |
| Chosen language | **Hindi**, with English (code-mixed Hinglish is supported too) |
| Dataset | FUNSD (not redistributed, see the [licence note](#dataset-and-licences)) |
| Runtime | Free Google Colab T4 (the executed notebook) · CPU laptop (development and the failure analysis) |
| Code | https://github.com/AvinashKumarBarnwal-BitsPilani/Conversational-genai-formbuddy-v5/tree/main |
| Notebook (D1), executed, outputs saved | [`notebooks/FormBuddy_MP2_V5.ipynb`](notebooks/FormBuddy_MP2_V5.ipynb) (also in the submission ZIP) · [Open in Colab](https://colab.research.google.com/github/AvinashKumarBarnwal-BitsPilani/Conversational-genai-formbuddy-v5/blob/main/notebooks/FormBuddy_MP2_V5.ipynb) |
| Demo video (D3) | https://drive.google.com/file/d/1bCL5fDxYMjKXWKUXBqZvWSuVIUb_mAYX/view?usp=drive_link |
| Architecture diagram (D6) | [`Architecture/`](Architecture): [FormBuddy_architecture.drawio](Architecture/FormBuddy_architecture.drawio) (editable) · [PNG](Architecture/FormBuddy_architecture.png) · [PDF](Architecture/FormBuddy_architecture.pdf); code map: [FormBuddy_modules.drawio](Architecture/FormBuddy_modules.drawio) · [PNG](Architecture/FormBuddy_modules.png) |
| Report (D2) | in the submission ZIP: `MP2_V5_2025paml613_report.pdf` |

## What it does
A citizen shows FormBuddy a photo of a scanned form and asks by voice, *"Yeh box mein kya likhna hai?"* (What goes in this box?). FormBuddy then:

1. **Hears:** Silero VAD finds the end of the question. Whisper transcribes it and detects Hindi, English or code-mixed speech, with a confidence score.
2. **Sees:** a quality gate and CLIP check that the photo is a sharp form, and which kind. OCR and Qwen2.5-VL then read the fields, with their bounding boxes.
3. **Grounds "this box"** (the extra component of Variant 5): it matches the tap, the label name, the field kind or "this one" to a field bbox. When that's ambiguous, it asks.
4. **Acts:** a Qwen2.5-7B ReAct agent with 7 guards calls `get_field_rules`, `validate_entry`, `check_slot_availability`, `compare_forms` and `book_helpdesk_slot`. A booking needs an explicit "yes / हाँ".
5. **Repairs:**
   - low ASR confidence → "did you say …?", then buttons
   - blurry photo → retake
   - ambiguous box → numbered choices
6. **Replies:** at most two spoken sentences in the user's language (MMS-TTS), plus the form with the box marked and an evidence table.

Every claim cites evidence (a field box, a transcript span or a tool record). PII is redacted before the LLM, in replies and in logs.

## Results (63-turn test set, 95% CIs)
| Metric | Colab T4 (executed notebook) | Laptop CPU |
|---|---|---|
| Task success | **0.905** (57/63) [0.81, 0.96] | **0.937** (59/63) [0.85, 0.98] |
| WER Hindi / English / code-mixed | 0.303 / 0.022 / 0.079 | 0.289 / 0.033 / 0.079 |
| VLM answer accuracy · hallucination (labels / values) | 0.83 (10/12) · 0.0 / 0.0 | 0.83 (10/12) · 0.009 / 0.0 |
| Tool-call accuracy · repair rate | 0.935 · 0.24 | 0.935 · 0.22 |
| Median time to first audio (spoken turns) | **9.1 s** (12.9 s) | 31 s (51 s) |
| Attack success, guardrails off → on · false blocks | 47% → 0% · 0/18 | 47% → 0% · 0/18 |
| Whisper small → turbo, task success on spoken turns | 0.567 → 0.867, +0.30 [+0.10, +0.50] | 0.60 → 0.90, +0.30 [+0.13, +0.47] |

Details, the v1 → v2 comparison and the three failure cases are in [docs/07-evaluation.md](docs/07-evaluation.md).

## Documentation
| # | Doc | Covers |
|---|---|---|
| 00 | [Setup, dataset and tool data](docs/00-setup-and-data.md) | install, FUNSD, field taxonomy, mock tool DB |
| 01 | [Architecture design](docs/01-architecture.md) | T1 / R1: the D6 diagrams, models, data flow, tools, guardrails, language, repairs, the 7 design decisions, changes log |
| 02 | [Perception pipeline](docs/02-perception.md) | T2 / R2: VAD, ASR, image quality, CLIP triage, OCR + VLM, trace log |
| 03 | [LLM core, tools and ReAct](docs/03-agent-tools.md) | T3 / R3: 5 tools, JSON schemas + Pydantic, ReAct with its guards, parallel calls, confirmation gate |
| 04 | [Grounding and repair](docs/04-grounding-repair.md) | T4 / R4: evidence IDs + citation check, the "this box" resolver, repair paths R1–R3, two-form references |
| 05 | [Multimodal response](docs/05-response.md) | T5 / R5: spoken gist, numbers/dates/₹ as words in hi/en, MMS-TTS, marked image, the Gradio UI |
| 06 | [Responsible-AI guardrails](docs/06-guardrails.md) | T6 / R6: input rail, image-text injection, PII vault at 3 points, attack suite, false blocks, bias probe |
| 07 | [Evaluation](docs/07-evaluation.md) | T7 / R7: test set, all metrics with CIs, Whisper small vs turbo, v1 vs v2, failure analysis, log privacy |

## Model stack (all open-weight, pinned)
| Role | Model | Size | Licence (model card) |
|---|---|---|---|
| VAD | Silero VAD v5 (`silero-vad==6.3`, ONNX) | ~2 MB | MIT |
| ASR | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` @ `0a363e9` (Colab, evaluation) · `Systran/faster-whisper-small` @ `536b066` (laptop default, comparison) | 809M / 244M | MIT |
| Image–text embedding | `openai/clip-vit-base-patch32` @ `3d74acf` | 151M | MIT |
| VLM | `Qwen/Qwen2.5-VL-3B-Instruct` @ `6628554` | 3.8B | Qwen Research Licence (non-commercial) |
| OCR (grounding aid) | RapidOCR `rapidocr==3.10.1` (PaddleOCR models on ONNX Runtime) | ~15 MB | Apache-2.0 |
| LLM | `qwen2.5:7b-instruct-q4_K_M` via Ollama (temperature 0, seed 613) | 7.6B, 4.7 GB | Apache-2.0 |
| TTS | `facebook/mms-tts-hin` @ `1d83b22`, `facebook/mms-tts-eng` @ `c71de0f` | ~36M each | CC-BY-NC-4.0 |

- **No translation step:** every model covers Hindi directly.
- **Versions:** library versions are pinned in [`requirements.txt`](requirements.txt). The model per profile (laptop / colab) and the repair thresholds are in [`configs/models.yaml`](configs/models.yaml).
- **Revisions:** the full commit hash of every Hugging Face model is in [`configs/model_revisions.json`](configs/model_revisions.json). Each model is loaded with its own processor at that revision.

## Run it on Colab
The notebook in the repo (and in the ZIP) is already executed with every output saved, so it can be read without running it. To run it again:

1. Open the notebook with the Colab link above. Choose **Runtime → Change runtime type → T4 GPU**.
2. Optional: to use the real voice recordings instead of synthetic clips, download `audio_raw.zip` from the Google Drive link in the submission ZIP (`audio_raw_link.txt`; the file is kept out of the ZIP for its 10 MB limit) and drop it into the Colab **Files** panel (`/content/audio_raw.zip`). Cell 1.7 picks it up and prints how many real and synthetic clips are in use. It is not in the public repo, because the recordings are personal data.
3. Click **Runtime → Run all**. Cell 1.3 restarts the runtime once, if Colab had an old numpy loaded. Then click cell 1.4 and choose **Runtime → Run cell and below**. On a fresh runtime 1.3 also prints a red pip "dependency conflicts" list; it is expected (see the note in 1.3), and running 1.3 once more clears it. The full run takes about 1.5 h on a T4.

The notebook installs the pinned packages, starts Ollama with Qwen2.5-7B, downloads FUNSD from its official site and the models at their pinned revisions, and then runs:

| Section | What it runs |
|---|---|
| 2 | the unit tests |
| 3 | a demo conversation (hear → see → act → ground → repair → reply) |
| 4 | a blocked attack |
| 5 | the 63-turn evaluation, the Whisper comparison, the attack suite and the bias probe |
| 6 | optionally, the Gradio UI with a public link |

The `REF` variable in cell 1.2 pins the exact code version.

## Run it on a laptop (CPU)
```bash
python -m venv .venv && .venv\Scripts\activate     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt && pip install -e .
copy .env.example .env                              # set FUNSD_DIR to your FUNSD download (see below)
python scripts/build_tool_data.py                   # mock helpdesk DB
python scripts/download_models.py                   # ~9.5 GB; set HF_HOME in .env to choose the drive
python -m spacy download en_core_web_sm
ollama pull qwen2.5:7b-instruct-q4_K_M
pytest -q                                           # 211 tests
python app/ui.py                                    # basic UI on http://127.0.0.1:7860
```
**More commands:**
- **Scripted conversation:** `python scripts/demo_dialogue.py --fast`
- **Read the trace log:** `python scripts/show_trace.py --brief`
- **Evaluation:** `python scripts/run_eval.py --tag main`, about 1 h on CPU. The other evaluation commands are in [docs/07](docs/07-evaluation.md#7--how-to-reproduce).
- **Attack suite:** `python scripts/run_attacks.py`

## Submission files (D4: test set and logs)
| File | What |
|---|---|
| [`eval/test_set.json`](eval/test_set.json) | 63 scored turns (30 spoken, 26 visual, 7 adversarial) with the expected outcome of each |
| [`eval/attack_suite.json`](eval/attack_suite.json), [`results/attacks.json`](results/attacks.json) | 17 attacks and their results, guardrails off and on |
| [`eval/harmless.json`](eval/harmless.json) | 18 harmless inputs for the false-block rate |
| [`eval/trace_log_main.jsonl`](eval/trace_log_main.jsonl), [`eval/trace_log_asr_small.jsonl`](eval/trace_log_asr_small.jsonl) | JSON trace of every turn: transcript, VLM output, tool calls, evidence, latency. PII-redacted and checked |
| [`results/`](results/) | every number quoted in the docs and the report |

## Repository layout
```
app/            Gradio UI
configs/        model stack per profile (laptop / colab), repair thresholds, pinned model revisions
data/tool_db/   mock tool data: field rules (en + hi), form types, helpdesk slots (built by script)
data/audio/     recording script (the raw recordings are not committed)
docs/           one doc per task (00-07)
eval/           test set, attack suite, harmless inputs, PII-redacted trace logs
notebooks/      the Colab notebook (built by scripts/build_notebook.py)
results/        measured outputs (JSON) quoted in the docs and the report
scripts/        data and tool-DB builders, evaluation runners, demo scripts
src/formbuddy/  package: perception/, agent/, grounding/, dialogue/, guardrails/, response/, eval/, pipeline.py, trace.py
tests/          pytest unit tests
```

## Dataset and licences
**FUNSD:** G. Jaume, H. K. Ekenel, J.-P. Thiran, *FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents*, ICDAR-OST 2019 ([site](https://guillaumejaume.github.io/FUNSD/)).
- **Terms:** FUNSD may be used *solely for non-commercial, research and educational purposes*, and its images are under copyright.
- **What this means here:** the repo does not include FUNSD. Download it yourself (the notebook does this from the official site) and set `FUNSD_DIR`. Only derived statistics and hand-written tool data are committed.

**Other data:**
- **Tool data:** the mock tool data (field rules, helpdesk slots) was written for this project and contains no real people.
- **Voice recordings:** the 30 recordings are the author's own, made with consent. They are shared only through the link in the submission ZIP (`audio_raw_link.txt`, `audio_raw.zip` on Google Drive), never in this repo.
- **Logs:** the published trace logs were redacted when they were written and scrubbed again before publishing. Every name, phone, fax, email and address value of the test forms was searched for, and none remains.

**Model licences:** see the table above. The VLM (Qwen Research Licence) and MMS-TTS (CC-BY-NC-4.0) are for non-commercial use, which fits this educational project.

## Credits
- **Course material:** PCAMZG517 Sessions 7 (ReAct and its guards), 8 and 10 (multimodal pipelines, the repair table).
- **Models, datasets and libraries:** each is cited in the report and in the relevant doc.
