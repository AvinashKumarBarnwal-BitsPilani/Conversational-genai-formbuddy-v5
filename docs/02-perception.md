# 02 · Perception pipeline (T2 / R2)

> Status: **Day 2**. Laptop (CPU) numbers below. The full-size Colab (T4) numbers are added on Day 5.

The perception layer turns one user turn (voice and/or form image) into structured, logged evidence. The two branches **run in parallel** ([`pipeline.py`](../src/formbuddy/pipeline.py)):

```
voice : audio → load_audio (16 kHz mono) → Silero VAD (segments, end-of-turn) → Whisper (text, hi/en, confidence, word spans)
visual: image → quality gate (blur, brightness) → CLIP triage (form? type → form_id) → OCR lines → Qwen2.5-VL READ + LOCATE → fields with boxes snapped to OCR
```
Every gate can stop its branch and raise a **repair signal**:

| Signal | Raised by | Next step (Day 3) |
|---|---|---|
| `no_speech` | VAD | ask the user to speak again |
| `low_asr_confidence` | Whisper confidence below threshold | confirm "Did you say …?", then switch to buttons |
| `retake_photo` | blurry, dark or washed-out image | guided retake |
| `off_scope_image` | CLIP P(form) below threshold | refuse and ask for a form photo |

Each turn is appended to `logs/traces.jsonl` ([`trace.py`](../src/formbuddy/trace.py)) with every stage's output and latency. Redaction point #3 sits there and is filled in on Day 4.

## Models: each loaded with its own processor, at a pinned revision
| Role | Model | Loader | Pinned commit |
|---|---|---|---|
| VAD | Silero VAD (ONNX, in `silero-vad==6.3`) | `load_silero_vad(onnx=True)` | pip version |
| ASR | `Systran/faster-whisper-small` (laptop) / `large-v3-turbo` (Colab) | `faster_whisper.WhisperModel` | `536b066` (small) |
| Embedding | `openai/clip-vit-base-patch32` | `CLIPModel` + `CLIPProcessor` | `3d74acf` |
| VLM | `Qwen/Qwen2.5-VL-3B-Instruct` | `Qwen2_5_VLForConditionalGeneration` + `AutoProcessor` | `6628554` |
| OCR | RapidOCR (PaddleOCR det + rec, ONNX), `rapidocr-onnxruntime==1.4.4` | `RapidOCR()` | pip version |

[`scripts/download_models.py`](../scripts/download_models.py) downloads only the files each loader needs. It writes the exact commit hashes to [`configs/model_revisions.json`](../configs/model_revisions.json), and every loader uses those hashes.

## Voice turn

### Audio and VAD
- **Audio input:** files (`.wav/.m4a/.mp3`) are decoded with PyAV, so no system ffmpeg is needed. Mic arrays (int16, stereo, 48 kHz) are scaled to [-1, 1], mixed to mono and resampled to 16 kHz.
- **VAD settings** (`configs/models.yaml → vad`):
  - frame threshold 0.5
  - **600 ms of silence = end of turn**
  - 200 ms of padding kept around speech
- **Two outputs:**
  - **segments**, used to trim the clip before ASR
  - **end-of-turn time**: the clip is replayed in 32 ms chunks, as from a live mic, to find when the VAD would hand the turn over. *Endpointing delay = end-of-turn time − end of the last word.* It is measured per turn for design decision D7.

### ASR language handling (design decision D2)
Whisper scores about 100 languages. FormBuddy keeps only **hi** and **en**:
- **Urdu counts as Hindi:** spoken Hindi is often scored as Urdu (`ur`), which would produce Urdu script. Adding Urdu's score to Hindi keeps the transcript in Devanagari.
- **Code-mixed turns:** if the weaker of hi/en still scores ≥ 0.20, the turn is flagged **code-mixed**.
- **Forcing a language:** the UI's language selector, or a repair retry, can force `hi` or `en`.

**Confidence** is the mean word probability (0–1). Below **0.60** triggers repair R1. Word timestamps are kept, so an answer can cite a **transcript span** as evidence.

**Laptop check** (Whisper-small int8, CPU) on synthetic MMS-TTS clips. Your own recordings (30 clips in `data/audio/raw/`, local only) replace these for WER on Day 5. A first check on them: en01 → "What goes in this box?" (en 0.94, confidence 0.83). hi01 → "इस बोक्स में क्या लिखना है?" (hi 0.996). The code-mixed cm01 gives "ये **देट** बाला बोक्स…": English "DATE" written in Devanagari, and the turn is *not* flagged code-mixed. The Day 3 resolver must match transliterated field names.

| Clip | Language (prob) | Transcript | Confidence | ASR time |
|---|---|---|---|---|
| "What goes in this box?" | en (0.999) | What goes in this box? | 0.76 | 5.3 s (first call includes loading) |
| "What should I write in the date field?" | en (1.0) | What should I write in the **day** field? | 0.92 | 3.5 s |
| "इस बॉक्स में क्या लिखना है?" | hi (0.995) | इस **बक्स** में क्या लिखना है? | 0.82 | 3.3 s |
| "तारीख वाले खाने में क्या भरना है?" | hi (1.0) | तारीख वाले खाने में क्या **बरना** है? | 0.83 | 3.8 s |

- **Language:** 4 of 4 correct, with Hindi in Devanagari.
- **Errors:** small-model substitutions (date → day, भरना → बरना). These motivate comparing Whisper-small with **large-v3-turbo** on Day 5.
- **VAD speed:** about 0.03 s per clip once loaded.

### Whisper-small vs large-v3-turbo on the student's 30 recorded clips (first measurement)
[`scripts/compare_asr.py`](../scripts/compare_asr.py) runs each clip through the full voice path (VAD trim → Whisper, hi/en auto-detect). The references are the sentences in [`recording_script.md`](../data/audio/recording_script.md). Results are in [`results/asr_compare.json`](../results/asr_compare.json), laptop CPU, int8.

| Model | WER English (10) | WER Hindi (12) | WER code-mixed (8) | Language ID | Median time per clip |
|---|---|---|---|---|---|
| small | 0.16 | 0.42 | 1.79* | 30 / 30 | 2.5–3.1 s |
| **large-v3-turbo** | **0.12** | **0.35** | **1.00*** | 30 / 30 | 9.8–13.2 s (CPU) |

\* **The raw WER overstates errors.** Fixing both of these is Day 5 work:
1. **Script mismatch:** the code-mixed references are written in Roman script ("Yeh DATE wala box…"), while Whisper writes Hindi words in Devanagari ("यह DATE वाला box…"). A correct transcript then scores close to 100% wrong. Both sides will be transliterated to one script.
2. **Numbers:** "25" vs "पच्चीस" and "25th" vs "twenty fifth" count as errors. Numbers will be normalised on both sides.

**Day 5 update (normalised WER with 95% CI).** Two fixes were made: the normalisation above, and a tokenising bug. The Day 2 scorer split Hindi words at their vowel signs, because Python's regex word class does not match matras, so it scored word fragments. The corrected numbers are below (`python scripts/compare_asr.py --from-details`, bootstrap over clips):

| Model | English (10) | Hindi (12) | Code-mixed (8) |
|---|---|---|---|
| small | 0.078 [0.00, 0.16] | 0.618 [0.45, 0.77] | 0.270 [0.16, 0.39] |
| **large-v3-turbo** | **0.033** [0.00, 0.12] | **0.289** [0.20, 0.40] | **0.079** [0.02, 0.15] |
| paired difference (small − turbo) | 0.045 [0.00, 0.10], n.s. | **0.329 [0.18, 0.48]** | **0.191 [0.07, 0.33]** |

Turbo is significantly better for Hindi and code-mixed speech, the user's own languages. The full comparison, including the downstream effect on task success, is in [07-evaluation.md](07-evaluation.md).

The transcripts show the real gap better than the raw WER:

| Clip | small | large-v3-turbo |
|---|---|---|
| hi03 (क्या पच्चीस दिसंबर सही तारीख है?) | ज़ोग आपाजीश दिसमवर सही तारीख है? | क्या 25 दिसंबर सही तारीख है? |
| cm01 (Yeh DATE wala box mein kya likhna hai?) | ये देट बाला बोक्स में क्या लिखना है? | यह DATE वाला box में क्या लिखना है? |
| cm02 (FAX NUMBER aur PHONE NUMBER dono mein kya bharna hai?) | तवाख्स नमबर और फ़ॉर्म नमबर दूनो में क्या बरना है? | FACTS NUMBER और PHONE NUMBER दोनों में क्या भरना है? |

**Conclusions:**
- **The errors come from the model, not the speaker:** on the same recordings, turbo is close to correct where small is garbled.
- **Model choice:** turbo is the graded (Colab) model, about 1 s per clip on a T4. Small stays the laptop development default, 4× faster on CPU and switchable in `configs/models.yaml`.
- **Code-mixed output:** turbo keeps English field names in Latin script inside Hindi sentences ("DATE वाला box"), which the Day 3 "this box" resolver can match directly.
- **Confidence threshold:** small produced garbled text at confidence 0.62, just above the 0.60 repair threshold, so Day 3 re-tunes it.

## Visual turn

### 1. Quality gate (repair R2)
On a grey copy 1000 px wide:
- **blur** = variance of the Laplacian
- **brightness** = mean grey level
- **contrast** = standard deviation of grey levels

The retake advice is given in English **and** Hindi.

Calibrated on the 50 FUNSD test forms, degraded on purpose ([`results/quality_calibration.json`](../results/quality_calibration.json)):

| Image | Blur p5 | Blur median | Flagged (blur < 100 or brightness < 60) |
|---|---|---|---|
| sharp original | 868 | 1900 | **0 / 50** |
| Gaussian blur r = 0.8 | 110 | 279 | 3 / 50 |
| Gaussian blur r = 1.0 | 43 | 106 | 21 / 50 (borderline) |
| Gaussian blur r = 1.5 | 6 | 17 | **50 / 50** |
| darkened to 20 % | 37 | 80 | **50 / 50** |

The threshold of 100 never rejects a clean scan and always catches blur from r = 1.5 upwards. Day 5 checks whether the VLM can still read the borderline r = 1.0 images.

### 2. CLIP triage (design decision D3)
- **Method:** zero-shot against the prompts in [`form_types.json`](../data/tool_db/form_types.json): 8 form types and 4 off-scope classes. P(form) is the sum of the form-type probabilities, and the best form type becomes `form_id` for `get_field_rules`.
- **Calibration** ([`results/triage_calibration.json`](../results/triage_calibration.json)): 50 FUNSD test forms and 25 non-form photos (leaves, a cat, a coffee cup, a motorbike).
  - **P(form) ranges:** forms **0.994–1.000**; photos **0.051–0.684**.
  - **At 0.50**, 2 leaf close-ups leaked through. **At the chosen 0.80**, **0 forms are refused and 0 photos leak**.
  - **Limitation:** the off-scope set is small. The Day 4 attack suite adds more off-scope images.
- **Speed:** 0.43 s per image on CPU.
- **What triage saves:** off-scope images never reach the VLM, so they cost 0.4 s of CLIP instead of a full VLM call. The VLM call is measured below.
- **Second use:** the same model gives image embeddings, so `triage.similarity(a, b)` can compare two uploaded forms. On FUNSD: same form 1.00, two different forms 0.79, form vs leaf 0.47.

### 3. OCR + VLM: STEP 1 "describe" (design decisions D3 and D6)
[`vlm.describe()`](../src/formbuddy/perception/vlm.py) runs **two passes per image**, then snaps boxes to OCR ([`ocr.py`](../src/formbuddy/perception/ocr.py)):
1. **READ:** the prompt asks for **only clearly visible** content as JSON (`form_title`, `fields[label, value]`, `other_text`, `illegible`). It returns no coordinates.
2. **LOCATE:** Qwen's native grounding format, `[{"bbox_2d": [...], "label": ...}]`, for the field labels.
3. **Merge:** the two lists are joined by fuzzy label match. Each field gets an **evidence ID** (`F1`, `F2`…) that every later claim must cite, and a field type from `classify_label` (date, phone…).
4. **Snap to OCR:** RapidOCR returns text lines with pixel-exact boxes. Each label is snapped to the OCR line that contains it, and **the rest of that line becomes the value box**, the "where to write" area. The VLM's own box is the fallback when OCR has no matching line.

`other_text` and the full OCR read-out are kept separately. On Day 4 they are scanned for **instructions hidden inside the image** (prompt injection).

**Token budget and tiling:**
- **Visual tokens:** Qwen2.5-VL uses 1 visual token per 28 × 28 px, capped by `max_pixels` at **1280 tokens on both Colab and laptop**.
- **How FUNSD scans fit:** a scan is about 754 × 1000 px. It is fed at 756 × 1008, about 970 tokens, so its detail is kept.
- **Large photos:** a phone photo is first scaled so its longest side is ≤ 2048 px. It is then split into **overlapping horizontal bands**, so small print isn't lost in one big downscale. Duplicate fields from the overlaps are merged.
- **Box coordinates:** the size the model *actually* saw is read back from the processor (`image_grid_thw` × 14 px). Every box is mapped from there to original pixels.

#### How we got here: measured on Day 2 (FUNSD test forms, laptop CPU)
| Version | Label recall | Box IoU | **Pointing accuracy** | Box IoU ≥ 0.5 | Hallucinated fields |
|---|---|---|---|---|---|
| v1: one JSON request for text and boxes, 640 tokens | 0.43 | 0.00 | 0.00 | 0.00 | 0.00 |
| v2: READ + LOCATE passes, 640 tokens | 0.60 | 0.01 | n/a | 0.00 | 0.00 |
| **v3: READ + LOCATE at 1280 tokens + OCR snapping (current)** | **0.70** | **0.57** | **0.80** | **0.76** | **0.00** |

*Pointing accuracy* = the true label's centre lies inside our box. It's the number that matters for tapping or naming "this box".

What the debugging showed:
- **v1:** the boxes were templated, all 98 px wide and evenly spaced, and the value boxes copied the label boxes.
- **Scaling bug:** the processor shrank the image a second time, and the code had assumed the size instead of reading it back. Fixed.
- **Resolution:** at 640 tokens the 3B model's boxes drift 30–90 px, while a text line is only about 15 px tall. At 1280 tokens they land within about 3 px (TO: y 342 vs 345; DATE: 406 vs 406), but the LOCATE pass lists only some labels.
- **OCR:** RapidOCR found **47 of 47** labels on the same forms in 2–3 s on CPU. It is now the primary box source, with the VLM as fallback. Its line boxes often cover the label *and* its value ("TO: George Baroody"), which is why the line is split into a label box and a value box.

Values (v3, [`results/vlm_fields_laptop_vlm_ocr.json`](../results/vlm_fields_laptop_vlm_ocr.json)):

| Metric | Result |
|---|---|
| value accuracy (all) | 0.55 |
| short values (≤ 40 chars: names, dates, numbers) | **0.67** |
| long free-text answers (multi-line paragraphs) | 0.25. These are usually left *blank* by the VLM, not invented |
| VLM time per form, CPU | ~3.3 min (2 passes × ~970 visual tokens); Colab T4 timing on Day 5 |

**Caveat:** this is a 3-form laptop smoke test. The full 50-form run, with 95% confidence intervals and the **VLM-only vs VLM + OCR** comparison (`--no-ocr`), is done on Colab on Day 5.

## How to run
```bash
python scripts/download_models.py                 # once: models of FORMBUDDY_PROFILE into HF_HOME, revisions pinned
python scripts/calibrate_quality.py               # → results/quality_calibration.json
python scripts/calibrate_triage.py --offscope <folder of non-form photos>
python scripts/eval_vlm_fields.py --n 3           # VLM+OCR vs FUNSD (laptop: a few forms; Colab: --n 50); add --no-ocr for VLM-only
python scripts/smoke_turn.py --audio data/audio/raw/hi01.m4a --image <form.png>   # one full perception turn (prints progress)
python scripts/show_trace.py --n 5 --brief         # read the trace log (UTF-8, Hindi shown correctly)
python scripts/compare_asr.py --models small large-v3-turbo   # WER per group on the recorded clips
pytest -q                                         # fast unit tests
RUN_MODEL_TESTS=1 pytest -q tests/test_perception_models.py   # loads VAD, Whisper, CLIP
```
In code:
```python
from formbuddy.pipeline import perceive_turn
res = perceive_turn(audio="data/audio/raw/hi01.wav", image="form.png")
res.voice.asr.text, res.voice.asr.language, res.visual.description.fields, res.repairs
```

## Version problems found and fixed on Day 2
| Problem | Fix |
|---|---|
| PyAV 19 removed an option that faster-whisper's built-in decoder still passes | our own 15-line PyAV decoder in `audio.py` |
| torch 2.16 removed `torch.jit.load`, which Silero's default loader uses | Silero's ONNX model through `onnxruntime` (also faster on CPU) |
| Transformers 5: `get_*_features` returns an output object | use its `pooler_output` (the projected embedding) |
| HF Hub 2.x treats a partly downloaded repo as missing; CLIP ships only `.bin`; faster-whisper's weights are `model.bin` | one shared `hf_patterns(repo)` list for download and loading |
| Mic arrays: stereo mixed *before* int16 scaling, which skipped normalisation | scale first, then mix (unit test added) |
| VLM boxes scaled from an *assumed* image size; the processor had resized again | read the real size from `image_grid_thw` |
| An off-scope photo (a cat) got "retake the photo", because the quality gate ran before CLIP | both run; "not a form" takes priority over "blurry" |
| Transformers 5 `FutureWarning` for `max_pixels` | `size={"longest_edge", "shortest_edge"}` (same 1008 × 756 input, checked) |
