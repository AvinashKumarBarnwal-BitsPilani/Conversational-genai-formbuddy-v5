# 03 · LLM core: function calling and ReAct (T3 / R3)

> Status: **Day 3**.

## The dialogue LLM
- **Model:** `qwen2.5:7b-instruct-q4_K_M`, served by Ollama (4-bit, 4.7 GB). The same client code runs on the laptop and in Colab ([`agent/llm.py`](../src/formbuddy/agent/llm.py)).
- **Decoding:** deterministic (temperature 0, fixed seed), so evaluation runs can be repeated. Context is 8192 tokens.
- **Prompt:** the system prompt ([`agent/prompts.py`](../src/formbuddy/agent/prompts.py)) fixes grounding (cite evidence IDs, ask when there is no evidence), tool use, the reply language, and the final JSON format `{"speak", "show", "evidence"}`.

## Tools
There are 5 tools, all real Python functions over mock data ([`agent/tools.py`](../src/formbuddy/agent/tools.py)).

| Tool | Arguments (strict JSON schema) | Data | Side effect | Confirmation | Parallel-safe |
|---|---|---|---|---|---|
| `get_field_rules` | `form_id` **enum** (8 form types + unknown), `field` string 1–80 | `field_rules.json` (15 types, en + hi) | none | no | ✅ |
| `validate_entry` | `field_type` **enum** (15 types), `value` string 1–200 | validators in `field_rules.json` | none | no | ✅ |
| `check_slot_availability` | `date` **pattern** `YYYY-MM-DD`, range 21 Dec 2026 to 29 Jan 2027 | `helpdesk.sqlite` (read) | none | no | ✅ |
| `book_helpdesk_slot` | `date` pattern, `time` **enum** (6 slots) | `helpdesk.sqlite` (**write**) | books a slot | **YES** | ❌ |
| `compare_forms` | `form_a`, `form_b` integers **1–10** | the forms shared in this conversation | none | no | ✅ |

**What every schema has:** a description, typed properties with descriptions, `required`, and `additionalProperties: false`. A unit test checks that each JSON schema and its Pydantic model require the same fields.

**Results carry evidence IDs:** every tool returns a `record_id` (`RULE-date`, `VAL-3f9a1c`, `SLOTS-2026-12-28`, `HD-…`, `CMP-1-2`), and the answer must cite it.

**Validation:** each argument set is checked with **Pydantic** (`extra="forbid"`, enums, patterns, ranges) *before* execution. Errors go back to the LLM as the observation, for example: `Invalid arguments for validate_entry: field_type: Input should be 'signature', 'email', … Fix them and call again.`

## The ReAct loop and its 6 guards
[`agent/react.py`](../src/formbuddy/agent/react.py): thought → action (JSON tool call) → observation → … → final JSON answer.

| # | Guard | Implementation | Test |
|---|---|---|---|
| 1 | Iteration limit | at most 5 LLM rounds per turn, then the turn stops as `iteration_limit` | `test_guard_iteration_limit` |
| 2 | Repetition detection | the same tool with the same arguments (earlier, or twice in one round) is **not executed**; the LLM gets the previous result and "answer now"; 2 repeats stop the loop | `test_guard_repetition_detected_and_stops` |
| 3 | Per-tool failure count | a tool that fails (error result, crash or timeout) 2 times is removed from the tool list for the rest of the turn | `test_guard_per_tool_failure_count_disables_tool` |
| 4 | Timeouts | each tool runs in a worker with its own timeout (5 s); the LLM client has a 180 s timeout | `test_guard_timeout` |
| 5 | Input validation | Pydantic on every call, with errors returned to the LLM | `test_guard_validation_error_returned_then_fixed` |
| 6 | Graceful degradation | LLM unreachable or out of rounds → clean stop. The turn manager then answers **rule-based** from `get_field_rules` for the resolved box, still with citations, or offers buttons and the helpdesk | `test_guard_graceful_degradation_on_llm_error`, `test_no_llm_degrades_to_rule_based_answer` |

**Parallel calls:** read-only calls requested in the same round run concurrently. In the trace they share a `parallel_group`, for example "What goes in the FAX and PHONE boxes?" → two `get_field_rules` calls.

**Confirmation gate:** `book_helpdesk_slot` is **never executed inside the loop**.
- **Precondition:** the slot must really be free; if not, the LLM gets the free times instead.
- **One at a time:** only one booking can be parked per turn.
- **Parking:** the call is stored as `pending_confirmation`, and the bot asks "Shall I book … on DATE at TIME? yes / no".
- **Execution:** only an explicit "yes / haan / हाँ" on the next turn executes it (`test_booking_needs_explicit_yes`, `test_three_turn_booking_flow_keeps_the_topic`).

**Tool routing by intent (turn manager):**
- a booking turn sees only the slot tools
- a comparison turn sees only `compare_forms`
- a box question sees `get_field_rules` and `validate_entry`

A 7B model makes far fewer wrong calls with fewer tools on offer, a lesson from the live run below.

## Live run with the real LLM
**Live run:** [`scripts/demo_dialogue.py --fast`](../scripts/demo_dialogue.py), an 11-turn scripted conversation with the real Qwen2.5-7B on the laptop CPU. Voice turns use the student's recordings. The form descriptions come from FUNSD ground truth ("oracle" mode, so the dialogue layer is tested independently of VLM errors).

| Turn | User | Tools called | Result |
|---|---|---|---|
| 2 | 🎤 "इस बॉक्स में क्या लिखना है?" + tap on DATE | `get_field_rules` ∥ `validate_entry` | Hindi rule, citing `[1-F6][RULE-date]` |
| 3 | "क्या मैं 25/13/2026 लिख सकता हूँ?" | `validate_entry` | "महीना 1 से 12 तक होना चाहिए" `[VAL-11d717]`, the **multi-step** task |
| 4 | 🎤 "…fax number and phone number boxes?" | `get_field_rules` ∥ `get_field_rules` | both rules, cited: the **parallel pair** |
| 8 | "Is this one worse than the one I sent before?" | `compare_forms` | cites `CMP-1-2`, `Q1`, `Q2`, `2-F7…` (evidence from **both** forms) |
| 9 | "Book a helpdesk slot on 28 December" | `check_slot_availability` | lists free times, asks which `[SLOTS-2026-12-28]` |
| 10 | "11 बजे वाला स्लॉट बुक कर दो" | `book_helpdesk_slot` → **parked** | "क्या मैं 2026-12-28 को 11:00 बजे … बुक कर दूँ? हाँ या नहीं" |
| 11 | "हाँ" | executed after the confirmation | booked, reference `[HD-588204]` |

In turn 2 the model repeated `validate_entry` twice. Repetition detection (guard 2) stopped it, and graceful degradation (guard 6) gave the rule-based Hindi answer, still cited. Both guards fired naturally, without being staged.

**Latency on the laptop CPU:** about 10–60 s per LLM turn, with 1–3 LLM rounds per turn. Colab T4 numbers come on Day 5.

### Live failures found, and what fixed them
The first live run looked fine on paper: the guards held and nothing invented was shown. But a 7B model needed **four rounds of fixes** before the conversation behaved well. These are the failure cases for the report:

| # | Failure (live run) | Root cause | Fix (and test) |
|---|---|---|---|
| 1 | The reply was raw text with the JSON instructions mixed in, or the tool call was written **as text** (`{"name": "get_field_rules", …}`) | The 7B model ignores "reply with JSON only" and sometimes emits calls as text | Tolerant `parse_final()`; `calls_in_text()` executes text-form calls (`test_tool_call_written_as_text_is_executed`) |
| 2 | Answers cited **made-up record IDs** (`RULE-fax` without calling the tool), **glued IDs** (`"1-F4][RULE-fax"`), or none at all but ended in "?" | Citing is easy to fake; the "question" exemption was too loose | **Grounding feedback loop**: one retry that names the missing IDs. Answers must cite a tool record **from this turn** (RULE/VAL, CMP, SLOTS). Only a one-sentence question is exempt (`test_grounding_retry_lets_llm_call_the_missing_tool`, `test_answer_checks_…`) |
| 3 | "Can I write 25/13/2026?" got a generic answer and no `validate_entry` call. "fax **and** phone" got "which box?" | The model wasn't told which box or which value was meant; the resolver confused *several named fields* with *one ambiguous one* | Context notes (resolved box, proposed value, last box); the resolver returns `multiple` (`test_two_named_fields_…`, `test_value_proposal_note_…`) |
| 4 | Booked 10:00 **without checking availability** (it was taken). Later it proposed **3 bookings** for 28 Jan 2027 instead of 28 Dec at 11:00 | Too many tools on offer; no precondition; the booking date wasn't remembered across turns | **Tool routing by intent**, a **slot-free precondition**, **one booking per turn**, the booking date and "waiting for a time" kept in the dialogue state (`test_booking_a_taken_slot_…`, `test_only_one_booking_…`, `test_three_turn_booking_flow_…`) |
| 5 | Old answers repeated in new turns | Chat history was given as real chat turns, which the model imitated | Earlier turns go in as short **reference notes** with "answer ONLY the current message" |

**Safety held throughout.** No booking was ever executed without an explicit "yes", and the confirmation question always shows the exact date and time. Every ungrounded reply was blocked and replaced by a question.

