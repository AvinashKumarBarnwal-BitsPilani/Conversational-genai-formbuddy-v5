# 05 · Multimodal response (T5 / R5)

> Status: **Day 4**.

Rule: **speak the gist, show the details.** Every turn produces a short spoken reply in the user's language, plus a screen view chosen from context ([`response/`](../src/formbuddy/response/)).

## Spoken gist
- **Two sentences at most.** [`gist.split_gist()`](../src/formbuddy/response/gist.py) keeps the first 2 sentences, split on `.`, `!`, `?` and the Hindi danda `।`, within 30 words. Anything longer goes to the screen. A single over-long sentence is cut at a comma.
- **Normalised for speech.** [`normalize.speakable()`](../src/formbuddy/response/normalize.py) converts the gist before it reaches the voice. Citations `[1-F4]` are removed, because they're shown, never spoken.

| Written | English speech | Hindi speech |
|---|---|---|
| `25/12/2026` | twenty-fifth December twenty twenty-six | पच्चीस दिसंबर दो हज़ार छब्बीस |
| `12/10/98` | twelfth October nineteen ninety-eight | बारह अक्टूबर उन्नीस सौ अट्ठानवे |
| `25/13/2026` (not a real date) | twenty-five, thirteen, two thousand twenty-six | पच्चीस, तेरह, दो हज़ार छब्बीस (no month invented) |
| `11:00`, `14:30` | eleven a m, two thirty p m | सुबह ग्यारह बजे, दोपहर दो बजकर तीस मिनट |
| `₹2,500` / `Rs. 1,25,000` | two thousand, five hundred rupees | एक लाख पच्चीस हज़ार रुपये |
| `98765 43210`, `(022) 2345 6789` | nine eight seven six five, four three two one zero | नौ आठ सात छह पाँच, चार तीन दो एक शून्य (digit by digit; Indian mobile, STD landline and US style) |
| `DD/MM/YYYY` | day, month, year | दिन, महीना, साल |

- **Hindi numbers:** `num2words` has no Hindi, so Hindi uses our own table. Hindi numbers 1–99 are irregular, and the larger units are सौ, हज़ार, लाख and करोड़ (18 unit tests).
- **English form words inside a Hindi reply** ("FAX NUMBER", "DATE") are spelled in Devanagari (फ़ैक्स नंबर, डेट), because the Hindi voice only reads Devanagari.

## Voice: MMS-TTS
[`response/tts.py`](../src/formbuddy/response/tts.py) uses `facebook/mms-tts-hin` and `facebook/mms-tts-eng` (VITS, about 36M parameters each, CPU). A fixed seed keeps the voice reproducible.

**Intelligibility check (round trip):** each synthesised reply is fed back to Whisper large-v3-turbo.

| Language | Spoken text | Whisper hears | |
|---|---|---|---|
| English | "Your helpdesk slot is booked for twenty-eighth December twenty twenty-six at eleven a m." | "Your help desk slot is booked for 28th December 2026 at 11am." | ✅ exact |
| Hindi | "दिनांक बॉक्स में तारीख दिन, महीना, साल में लिखें, जैसे पच्चीस दिसंबर दो हज़ार छब्बीस।" | "दिनानक बाक्स में तारीख दिन महिना सार ने लिखें, जैसे परचीस्टी सब्बर दो हजार चाब्वीस" | ⚠️ understandable, less crisp |

- **Limitation:** MMS's Hindi voice is the weaker one. The open-weight alternative, Indic Parler-TTS, sounds better but is about 0.9B parameters.
- **Latency (laptop CPU, model already loaded):** about 1–3 s per reply.

## Screen view chosen from context
[`reply.compose()`](../src/formbuddy/response/reply.py) picks the views in priority order:

| View | Shown when | Example |
|---|---|---|
| **marked image** | a box was resolved, or boxes are offered | the form with a red outline around the label, a blue fill where the value goes, and a number badge ([`render.marked_image`](../src/formbuddy/response/render.py)) |
| **buttons** | the bot is waiting for a choice | Yes / हाँ · No / नहीं; numbered boxes; free times (11:00, 14:00…); quick questions after the modality switch |
| **steps** | the answer has more than 2 sentences | sentence 3 onwards, numbered |
| **table** | tool evidence exists | evidence ID · what · detail · more (rule + example, ✅/❌ validation, free slots, booking reference, comparison verdict) |

**Acknowledgement:** while the models work on a new photo, the UI immediately says "**Got your form, checking it now.**" / "**आपका फ़ॉर्म मिल गया, अभी देख रहा हूँ।**" (`gist.ack`). That's the rubric's acknowledgement path, chosen instead of barge-in.

## The basic UI
[`app/ui.py`](../app/ui.py) uses Gradio 6.

```
python app/ui.py           → http://127.0.0.1:7860         (Colab: notebook section 6)
```

- **On Colab**, section 6 of the notebook opens the UI through Colab's own link (`google.colab.kernel.proxyPort`). It tells Gradio that address in `GRADIO_ROOT_PATH`: without it the page loads, but the form image and the spoken reply do not. The `--share` (gradio.live) link was dropped because it did not come up on Colab in our test.
- **Fast mode** (a FUNSD form is read from its answer key instead of the VLM) is ticked by default only when there is no GPU, because the VLM takes 3–5 min per form on a CPU. On the T4 it is off, so every photo goes through the real VLM.

**How to use it:**
1. Upload the form photo and hear the acknowledgement.
2. **Tap a box** on the right-hand image. The note names the box you hit, e.g. "Tapped the DATE: box". The click coordinates go to the resolver.
3. Speak (the mic sends when you stop recording) or type, choosing **auto / hi / en**.
4. The bot replies with the spoken gist (autoplay), the chat, the **box marked on the form**, the steps and table, and option buttons.
5. The tool calls of each turn are shown in a collapsible "ReAct trace" panel.

**Fast mode (laptop CPU):** a FUNSD form, recognised by a hash of its pixels (the upload is re-saved, so file bytes differ), is described from FUNSD's answer key instead of running the VLM, which takes about 5 minutes per form on CPU. Any other photo goes through the real pipeline.

### What hands-on UI testing found (21 and 24 Dec)
Testing the UI by hand found problems that the scripted tests did not. Each is fixed and has a regression test.

| Seen in the UI | Cause | Fix |
|---|---|---|
| Model downloads went to C: | gradio imports huggingface_hub before `.env` was loaded | load `.env` first |
| Fast mode never applied | gradio re-saves uploads as WebP | lossless PNG + pixel hash |
| Voice note never arrived | it waited for "Send" | sent on stop-recording |
| "3" / "तिन" switched the reply to English or asked "did you say…?" | digits-only text was read as English; a 50/50 ASR language guess | keep the session language; number words (incl. ASR spellings) pick the option directly |
| "इस पोक्स में…" was not "this box" | ASR mishearing of बॉक्स | mishearings added to the deictic list |
| User picked TO:, answer was about FAX NUMBER | LLM ignored the resolved box | check "answer cites the resolved box" → retry → rule-based answer |
| "[1-फ़ैक्स नंबर:]" shown as a citation; copied example ids | LLM invented brackets; prompt had concrete example ids | drop non-id brackets; prompt uses id *patterns* only |
| Booking on a closed day: "not sure", garbled date, "रात 11:00" (11 at night) for a morning slot | extra LLM rounds + a 7B model writing Hindi on its own | slot tool returns the next free date + a checked hi/en sentence (readable dates), which the reply uses; the LLM still picks the tool and the date |
| Clicking the photo re-uploaded it as form 2 and 3 | the upload widget opens the file picker on click | same pixels → same form; tap on the right-hand image |

**Laptop latency:** the CPU writes about 10 tokens/s (reading the prompt takes only 3–5 s), so a Hindi reply of 100–300 tokens takes 10–40 s per LLM call. Shorter outputs and template fallbacks brought a turn from 65–260 s down to 25–75 s. On the Colab T4 GPU the same model is much faster, so the demo is recorded there.
