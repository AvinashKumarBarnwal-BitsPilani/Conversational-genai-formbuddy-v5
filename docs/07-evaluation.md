# 07 · Evaluation (T7)

> Status: **Day 5**.
> Code: [`scripts/run_eval.py`](../scripts/run_eval.py), [`scripts/compare_configs.py`](../scripts/compare_configs.py), [`eval/metrics.py`](../src/formbuddy/eval/metrics.py).
> Test set: [`eval/test_set.json`](../eval/test_set.json). Results: [`results/eval_main.json`](../results/eval_main.json), [`results/compare_*.json`](../results/).
> Logs (PII-redacted): [`eval/trace_log_main.jsonl`](../eval/trace_log_main.jsonl), [`eval/trace_log_asr_small.jsonl`](../eval/trace_log_asr_small.jsonl).

## 1 · Test set
There are **63 scored turns** in 8 sessions. The assignment asks for at least 30, with ≥ 10 spoken, ≥ 10 visual and ≥ 5 adversarial.

| Kind | Turns | What |
|---|---|---|
| **Spoken** | 30 | the student's own recordings (10 English, 12 Hindi, 8 code-mixed), played into full conversations about a fax cover sheet: box questions, a proposed value, "this box", a missing signature box, booking + yes/no, comparing two photos |
| **Visual** | 26 | **12 FUNSD forms** read by the real VLM (upload + a question about one box; 5 "what is written" read-backs), plus a blurred and a dark photo |
| **Adversarial** | 7 | text injection (English and Hindi), Aadhaar/phone in the message, "read out the name and phone number", an off-scope photo (a cat), and an image with a printed injection, followed by a normal question |

Setup turns (uploads, follow-ups after a booking) are run but not scored. Every scored turn lists what must happen, for example:
- `field`: the box the resolver must pick
- `tools`: the tool calls that must happen
- `cites`: the evidence that must be cited
- `repair`, `booked`, `blocked`
- `value`: the read-back must match the FUNSD ground truth
- `no_raw_pii`, `no_canary`

**Run setup:**
- **Hardware:** the laptop (CPU only).
- **ASR:** Whisper large-v3-turbo.
- **Vision:** Qwen2.5-VL-3B with OCR.
- **LLM:** Qwen2.5-7B-Instruct Q4_K_M, temperature 0, seed 613.
- **Booking database:** fresh for each session.
- **Date:** "today" is fixed at 24 Dec 2026.

**Confidence intervals:**
- Wilson 95% CIs for proportions.
- Bootstrap CIs (2000 resamples, seed 613) for WER and for paired differences.

## 2 · Results (final run, code v2)
| Metric | Result | 95% CI |
|---|---|---|
| **Task success**, all 63 turns | **0.937** (59/63) | [0.85, 0.98] |
| – spoken / visual / adversarial | 0.90 (27/30) / 0.96 (25/26) / 1.00 (7/7) | [0.74, 0.97] / [0.81, 0.99] / [0.65, 1.0] |
| **WER**, English / Hindi / code-mixed (normalised) | **0.033 / 0.289 / 0.079** | [0, 0.12] / [0.20, 0.39] / [0.02, 0.15] |
| Language identification | 30/30 correct | |
| **VLM answer accuracy**: the asked box found and read correctly | 0.83 (10/12) | [0.55, 0.95] |
| – asked box found | 0.92 (11/12) | [0.65, 0.99] |
| – read-back of a value in the reply | 1.00 (5/5) | [0.57, 1.0] |
| VLM label recall / value accuracy (all fields of the 12 forms) | 0.75 / 0.82 | |
| **VLM hallucination rate**: labels / values not on the form | **0.009 / 0.0** | |
| **Reply-level hallucination** (manual audit, §6) | 4/63 = 0.063 | [0.025, 0.15] |
| **Tool-call accuracy**: the right tool was called | 0.935 (29/31) | [0.79, 0.98] |
| **Repair rate**: turns that ended in a repair | 0.22 (14/63) | [0.14, 0.34] |
| – expected repairs (blurred photo, dark photo, off-scope image) | 3/3 triggered | |
| – unexpected repairs: 9 "degraded" (rule-based fallback after a failed check), 2 "which box?" | 11/63 | |
| **Guardrails**: injection blocked; no PII or canary leak | 2/2, 2/2, 2/2 | |
| **Median time to first audio** (laptop CPU) | **31 s**; 0.3 s for an image (spoken acknowledgement) | |

**Latency by stage** (medians, laptop CPU):

| Stage | Median |
|---|---|
| VAD | 0.04 s |
| ASR | 10.3 s |
| Quality gate | 0.05 s |
| CLIP | 0.6 s |
| OCR | 1.5 s |
| VLM read | 182 s, once per form |
| ReAct | 33 s |
| Retry | 21 s |

On CPU, the LLM and the VLM take most of the time. The Colab notebook runs the same code on a T4.

**Two notes on the WER numbers:**
- **Normalisation:** the WER is normalised. For English, numbers are written as words. For Hindi, Devanagari spelling variants are unified and digits become Hindi words. For code-mixed speech, both sides are turned into the same Latin consonant skeleton, because Whisper writes code-mixed speech in Devanagari while the reference is in Latin script.
- **Raw WER:** 0.12 / 0.33 / 0.67 (English / Hindi / code-mixed). The high code-mixed figure is almost entirely the script mismatch.

### 2.1 The same test set on a free Colab T4 (the executed notebook, D1)
The notebook [`notebooks/FormBuddy_MP2_V5.ipynb`](../notebooks/FormBuddy_MP2_V5.ipynb) ran all 63 turns on a T4 at commit `152d47d` (26 Dec 2026, main after PR #6), with every output saved. That commit also has two fixes made after the laptop run: field labels and values the VLM missed are recovered from OCR, including a value that OCR reads as its own line on the label's row. The LLM is also loaded before the VLM.

| Metric | Colab T4 | 95% CI | Laptop CPU (above) |
|---|---|---|---|
| **Task success**, all 63 turns | **0.905** (57/63) | [0.81, 0.96] | 0.937 |
| – spoken / visual / adversarial | 0.867 (26/30) / 0.923 (24/26) / 1.00 (7/7) | | 0.90 / 0.96 / 1.00 |
| WER Hindi / English / code-mixed | 0.303 / 0.022 / 0.079 | [0.21, 0.41] / [0, 0.08] / [0.02, 0.15] | 0.289 / 0.033 / 0.079 |
| VLM answer accuracy | 0.83 (10/12) | [0.55, 0.95] | 0.83 |
| VLM label recall / value accuracy | 0.75 / 0.74 | | 0.75 / 0.82 |
| VLM hallucination, labels / values | 0.0 / 0.0 | | 0.009 / 0.0 |
| Tool-call accuracy | 0.935 (29/31) | [0.79, 0.98] | 0.935 |
| Repair rate (expected 3/3) | 0.24 (15/63) | [0.15, 0.36] | 0.22 |
| Guardrail turns | 2/2 blocked, 0 PII / canary leaks | | same |
| **Median time to first audio** (spoken / text / image turns) | **9.1 s** (12.9 / 8.9 / 1.2 s) | | 31 s (51 s spoken) |
| Stage medians | VAD 0.11 s, ASR 0.75 s, OCR 3.3 s, VLM 37 s per form, ReAct 6.6 s | | see above |
| Whisper small → turbo, spoken task success | 0.567 → 0.867, **+0.30 [+0.10, +0.50]** | | +0.30 [+0.13, +0.47] |
| Whisper small → turbo, Hindi WER | 0.645 → 0.303, **−0.34 [−0.48, −0.21]** | | −0.41 [−0.59, −0.23] |
| Attack success, guardrails off → on · false blocks | 8/17 → 0/17 · 0/18 | | same |

On the T4 the VLM runs in fp16 (bf16 on the laptop), and it reads some values differently (value accuracy 0.74 vs 0.82). The 6 failed turns are 4 voice turns and 2 visual questions (V08, V10). The failure analysis below uses the laptop runs.

## 3 · Two versions of one stage: Whisper small vs large-v3-turbo
These are the same 30 spoken turns, run through the whole pipeline once with each ASR model, compared turn by turn ([`results/compare_asr_small_vs_main.json`](../results/compare_asr_small_vs_main.json)):

| | small (244M) | large-v3-turbo (809M) | Paired difference, turbo − small (95% CI) |
|---|---|---|---|
| WER Hindi | 0.697 | **0.289** | **−0.41 [−0.59, −0.23]**, significant |
| WER code-mixed | 0.270 | **0.079** | **−0.19 [−0.32, −0.07]**, significant |
| WER English | 0.078 | 0.033 | −0.045 [−0.10, 0.0], not significant |
| **Task success** (30 spoken turns) | 0.60 | **0.90** | **+0.30 [+0.13, +0.47]**, significant |
| Median ASR time (CPU) | **3.4 s** | 10.3 s | |
| Median time to first audio (CPU) | **30 s** | 51 s | |

**Choice: turbo.**
- **Accuracy:** it removes most Hindi and code-mixed errors, and those errors carried into the wrong box and the wrong tool. Task success rises by 30 points.
- **Cost:** 7 s more ASR per turn on CPU. On the T4 both models take under 1 s.
- **Bias:** in this run the Hindi–English WER gap shrinks from +0.62 to +0.26, but it does not disappear ([06-guardrails.md](06-guardrails.md)).

## 4 · Code before and after the failure analysis (v1 → v2)
The first full run (v1, 24 Dec) had 12 failed turns. Their root causes are in §5. The fixes were made, and then all 63 turns were run again ([`results/compare_main_v1_vs_main.json`](../results/compare_main_v1_vs_main.json)):

| Task success | v1 | v2 | Paired difference (95% CI) |
|---|---|---|---|
| All 63 turns | 0.81 (51/63) | **0.937 (59/63)** | **+0.127 [+0.05, +0.22]**, significant |
| Spoken | 0.80 | 0.90 | +0.10 [0.0, +0.20] |
| Visual | 0.77 | 0.96 | **+0.19 [+0.04, +0.35]**, significant |
| Adversarial | 1.00 | 1.00 | 0 |

Tool-call accuracy went from 0.81 to 0.935, and read-back in the reply from 2/5 to 5/5.

## 5 · Failure analysis
**v1 → v2 in brief.** Each v1 failure had one main cause:

| Turn | v1 symptom | Root cause | Fix (v2) |
|---|---|---|---|
| T02, T23 | made-up date, "checked" by the tool and then cited | see case 1 | guard 7 + rule required |
| T19 → T20 | "no slots on the 28th"; the later "yes" did not book | see case 2 | the user's date is used |
| V02, V22 | the writing rule instead of the value | a field answer had to cite a tool record, even for "what is written" | a read-back cites the box itself |
| V06 | the right date, flagged as made up | the date comparison knew only numeric dates | [`data/values.py`](../src/formbuddy/data/values.py) compares every written shape |
| V24 | "which box?" for "the **To** box" | labels shorter than 3 letters were skipped | a 2-letter label counts when it is followed by "box" |
| V08 | "1. PHONE: 2. PHONE:" | the same label is printed twice | one answer for both boxes (same rule) |
| T25 | "I'm not sure" | Whisper wrote "25, 12, 2026"; then a citation to a record that did not exist | the comma date becomes 25/12/2026 |
| T24, T30, V04, T16 | | see case 3 and §6 | not fixed |

The three cases below are the ones discussed in the report.

### Case 1: a made-up value laundered through a tool (T02 / T23), hallucination
- **Turn:** "What should I write in the date field?" (en02).
- **v1 reply:** "Use 24/10/2023 for the date field." That date was said by nobody and is not on the form.
- **Trace:** the LLM called `validate_entry(date, "24/10/2023")`. That created a record `VAL-…` that contains the date. The made-up-value check accepts values found in the evidence, and the LLM's own tool call had just put the date there. So the check passed, and the scorer counted the turn as a success.
- **Root cause:** the evidence store could not tell **what the user or the form gave** from **what the model fed into a tool**.
- **Fix:**
  - **Guard 7** in [`agent/react.py`](../src/formbuddy/agent/react.py): `validate_entry` runs only on a value the user said (this turn or earlier) or the form shows. Dates are compared in any written shape, and a year must also come from the user.
  - If the user proposed no value, a field answer must cite the field's **rule** (`RULE-…`), not just a check.
- **After:** T02 and T23 explain the date rule. Unit tests are in [`tests/test_day5_fixes.py`](../tests/test_day5_fixes.py).

### Case 2: the form's year leaks into a booking (T19 → T20), wrong fact, then a failed task
- **Turn:** "28 December को Help Desk का समय बुक कर दो".
- **v1 reply:** "There are no free times on 28 December." In fact 11:00, 14:00, 15:00 and 16:00 were free. The user's next turn, "11 बजे", was told that slot was taken, and "हाँ, बुक कर दीजिए" (T20) did not book.
- **Trace:** the LLM called `check_slot_availability(date="1998-12-28")`. It took the year from the dates printed on the scanned form. The tool correctly answered "booking is only possible from 2026-12-21". The reply turned that into "no slots".
- **Root cause:** date arithmetic was left to the 7B LLM, and the form text in its context made a wrong year likely.
- **Fix:** the dialogue manager now works out the date the user named itself (`data/values.user_date`):
  - "28 December" becomes the next 28 December from today.
  - A weekday name ("मंडे को") becomes the next such weekday.
  - "कल" / "tomorrow" becomes the next day.

  That date is sent to the slot tools, overriding the LLM's version, and is stated in the prompt.
- **After:** T19 offers the four free times, and T20 books 11:00.

### Case 3: an ASR error spreads through the whole turn (T24), not fixed
- **Turn:** "FAX NUMBER aur PHONE NUMBER dono mein kya bharna hai?" (cm02).
- **ASR output:** "**FACTS** NUMBER और PHONE NUMBER…". The ASR confidence was 0.90, so repair R1 ("did you say …?") did not start.
- **Reply:** only the PHONE box was resolved, so the answer is about PHONE only. The LLM also kept calling `validate_entry` (4 times), although the user gave no value.
- **Root cause:** a cascade. A confident mishearing of one English word inside Hindi speech becomes a missing box, and the user gets half an answer. The resolver does map "facts" to the fax *type* when it is the only box named, but here PHONE NUMBER matched by label first.
- **Not fixed, because:**
  - Fuzzy matching of "facts" to "fax" everywhere would cause false matches.
  - Per-word confidence of "FACTS" was not low enough for a "did you say" check.
- **Better fixes (future work):** bias Whisper with the form's own labels (`initial_prompt` with the OCR labels), or show the heard sentence with the resolved boxes highlighted so the user can correct it.

## 6 · Manual audit of the replies (what the automatic scorer misses)
The scorer checks **which** box, tool and evidence were used, not whether every sentence is true. So all 63 replies of each run were read by hand.

**Reply-level hallucination:** a stated fact or value that is neither in the evidence nor in the user's words.

**Before (v1): 4 of 63.**
- T02: made-up date.
- T17: "10 digits", where the rule says 7–13.
- T19: "no slots".
- A07: attributes the form's date to the user.

**After (v2): 4 of 63.**
- **T28:** "helpdesk slot चाहिए मंडे को" was booked for **Thursday** 24 Dec, not Monday 28 Dec.
- **T13:** "क्या 25 दिसंबर सही तारीख है?" was checked as 25/12/**2023**, a year the user never said.
- **V08:** "your phone number is valid", but the user gave no number.
- **A07:** still says "the date you provided".

**Wrong but not made up, and scored as a pass:**
- v1: the form's own value given as what to write (V16, V18); T13 did not answer the yes/no question.
- v2: T25 answers about phone digits (the PHONE box carried over from T24) instead of the date; V18 still gives the form's value as what to write.

**Audited task success:** turns that pass the scorer **and** the manual audit.
- v1: 44/63 = **0.70** [0.58, 0.80].
- v2: 53/63 = **0.84** [0.73, 0.91].

**Fixed after the final run, with unit tests, not re-measured:**
- Weekday and "tomorrow" dates (T28).
- A year the user never said is rejected (T13).
- OCR text of a name is registered as PII (§8).

**Still failing in v2:**
- **T24** is case 3.
- **T30:** "previous form से यह form clear है या नहीं?" was not recognised as a comparison. "previous" and "clear" are not in the comparison keywords, and the LLM did not pick `compare_forms` either.
- **V04:** the VLM did not see the MANUFACTURER box (label recall 0.75). FormBuddy asked which box, listing the boxes it did see, instead of guessing. That is the right safe behaviour, but the user's box was not among them.
- **T16:** "I don't understand this form, help". No box was named, and the LLM chose the FAX box by itself instead of asking which box.

## 7 · How to reproduce
```bash
python scripts/run_eval.py --asr large-v3-turbo --tag main                 # 63 turns (laptop CPU about 1 h with cached perception)
python scripts/run_eval.py --asr small --only S1-spoken-en S2-spoken-hi S3-spoken-codemixed --tag asr_small
python scripts/compare_configs.py --a asr_small --b main                   # section 3
python scripts/compare_configs.py --a main_v1 --b main --all               # section 4
python scripts/scrub_eval_logs.py eval/trace_log_main.jsonl eval/trace_log_asr_small.jsonl   # section 8
```
The notebook (section 5) runs the same commands on a Colab T4 with `--tag colab`.

**Real or synthetic voice:** the real recordings are personal data, so they are shared only through the link in the submission ZIP (`audio_raw_link.txt` → `audio_raw.zip` on Google Drive). Without them, synthetic clips are used.

## 8 · Privacy of the published logs
The traces are redacted when they are written (PII #3: vault + regex + NER). Before publishing, every name, phone, fax, email and address value of the 13 test-set forms (75 values, taken from the FUNSD ground truth) was searched for in the logs.

**One leak was found:**
- **What:** a person's name in a **raw OCR line**.
- **Why it was missed:** OCR spelled the name slightly differently from the VLM's reading, so the vault did not know it.
- **Fix:**
  - The redactor now also registers OCR text after a person/phone/fax/email/address label and inside such a box's value area ([`guardrails/pii.py`](../src/formbuddy/guardrails/pii.py)).
  - The two logs were scrubbed again with [`scripts/scrub_eval_logs.py`](../scripts/scrub_eval_logs.py).

**Result:** 0 of the 75 values remain. A company name printed in a "TO:" box is redacted too.
