"""Minimal ReAct loop (Session 7) with the six guards the assignment asks for.

  thought -> action (JSON tool call) -> observation (tool result) -> ... -> final JSON answer

Guards:
  1. iteration limit          MAX_ITERS LLM rounds per turn
  2. repetition detection     same tool + same arguments again -> not executed; the LLM is told to answer
  3. per-tool failure count   a tool failing MAX_TOOL_FAILURES times is removed from the tool list for this turn
  4. timeouts                 each tool runs in a worker with its own timeout; the LLM call has a client timeout
  5. input validation         Pydantic on every argument set; errors are returned to the LLM as the observation
  6. graceful degradation     LLM down / limit reached -> stop cleanly; the manager builds a rule-based answer
  7. no invented values       validate_entry runs only on a value the user said or the form shows (Day 5, T7 failures T02/T23)
Slot tools: when the user named a date this turn ("28 December", "मंडे को"), that date is used (Day 5, T7 failures T19/T28).
Parallel calls: read-only calls requested in the same round run concurrently (ThreadPoolExecutor).
Confirmation: book_helpdesk_slot is never executed here; it is parked as a pending confirmation,
and only if the slot is actually free (precondition checked here; otherwise the LLM gets the free times).
Tool routing: the caller may restrict the tools offered this turn (e.g. only slot tools for a booking turn).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

from formbuddy.agent.llm import ChatModel, LLMReply, ToolCall
from formbuddy.agent.tools import REGISTRY, TOOL_SCHEMAS, ToolContext, validate_args
from formbuddy.data.values import value_supported

MAX_ITERS = 5
MAX_TOOL_FAILURES = 2


@dataclass
class Step:
    """One thought -> action -> observation record for the trace."""

    iteration: int
    thought: str
    action: str
    arguments: dict
    observation: dict | str
    status: str  # ok | invalid_args | failed | timeout | repeated | disabled | needs_confirmation
    latency_s: float = 0.0
    parallel_group: int | None = None


@dataclass
class ReactResult:
    """Outcome of the loop for one user turn."""

    final_text: str | None
    steps: list[Step] = field(default_factory=list)
    stopped: str = "answered"  # answered | iteration_limit | repetition | llm_error | needs_confirmation
    tool_results: dict[str, dict] = field(default_factory=dict)  # record_id -> result
    pending: dict | None = None  # parked irreversible call {"tool": ..., "args": {...}}
    llm_calls: int = 0
    llm_latency_s: float = 0.0
    text_tool_calls: int = 0  # calls recovered from text (model wrote JSON instead of calling)
    error: str | None = None

    def trace(self) -> dict:
        """JSON-friendly view for the trace log."""
        return {
            "stopped": self.stopped,
            "llm_calls": self.llm_calls,
            "text_tool_calls": self.text_tool_calls,
            "llm_latency_s": round(self.llm_latency_s, 2),
            "error": self.error,
            "steps": [s.__dict__ for s in self.steps],
            "pending": self.pending,
        }


def _key(call: ToolCall) -> str:
    """Canonical text of a call, used for repetition detection."""
    return call.name + json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)


def calls_in_text(content: str) -> list[ToolCall]:
    """Tool calls the model wrote as TEXT instead of a real call, e.g. '{"name": "get_field_rules", "arguments": {...}}'.

    Qwen2.5 via Ollama sometimes does this; such a reply is executed as a call rather than shown to the user.
    """
    import re

    out = []
    for m in re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"(\w+)\"[^{}]*\"arguments\"\s*:\s*(\{[^{}]*\})[^{}]*\}", content or ""):
        name, raw = m.group(1), m.group(2)
        if name in REGISTRY:
            try:
                out.append(ToolCall(name, json.loads(raw)))
            except json.JSONDecodeError:
                continue
    return out


def _run_tool(name: str, args, ctx: ToolContext) -> dict:
    """Execute one validated tool call: real values restored from the PII vault going in, results redacted coming out."""
    if ctx.restore is not None:
        args = type(args)(**{k: ctx.restore(v) if isinstance(v, str) else v for k, v in args.model_dump().items()})
    out = REGISTRY[name].fn(args, ctx)
    return ctx.redact(out) if ctx.redact is not None and isinstance(out, dict) else out


def _slot_is_free(args, ctx: ToolContext) -> tuple[bool, dict]:
    """Precondition for booking: re-check availability right now (the LLM may pick a time it never checked)."""
    from formbuddy.agent.tools import CheckSlotArgs, check_slot_availability

    out = check_slot_availability(CheckSlotArgs(date=args.date), ctx)
    return args.time in out.get("free", []), out


def run(llm: ChatModel, messages: list[dict], ctx: ToolContext, on_step=None, allowed: set[str] | None = None) -> ReactResult:
    """Run the guarded ReAct loop until the LLM answers without tool calls (or a guard stops it).

    allowed: names of the tools offered this turn (None = all).
    """
    res = ReactResult(final_text=None)
    seen: dict[str, dict | str] = {}
    failures: dict[str, int] = {n: 0 for n in REGISTRY}
    disabled: set[str] = set(REGISTRY) - set(allowed) if allowed else set()
    repeats = 0
    group = 0
    pool = ThreadPoolExecutor(max_workers=4)

    try:
        for it in range(1, MAX_ITERS + 1):
            tools = [t for t in TOOL_SCHEMAS if t["function"]["name"] not in disabled]
            t0 = time.perf_counter()
            try:
                reply: LLMReply = llm.chat(messages, tools)
            except Exception as e:  # guard 6: connection refused, timeout, model missing ...
                res.stopped, res.error = "llm_error", f"{type(e).__name__}: {e}"[:300]
                return res
            res.llm_calls += 1
            res.llm_latency_s += time.perf_counter() - t0

            if not reply.tool_calls:
                reply.tool_calls = calls_in_text(reply.content)  # tool call written as text -> treat as a real call
                if reply.tool_calls:
                    res.text_tool_calls += len(reply.tool_calls)
            if not reply.tool_calls:
                res.final_text = reply.content
                res.stopped = "answered"
                return res

            thought = reply.content.strip()
            messages.append({"role": "assistant", "content": reply.content,
                             "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls]})
            group += 1
            to_run: list[tuple[ToolCall, object]] = []
            round_keys: set[str] = set()

            for call in reply.tool_calls:
                k = _key(call)
                dup_in_round = k in round_keys
                round_keys.add(k)
                step = Step(it, thought, call.name, call.arguments, "", "ok", parallel_group=group if len(reply.tool_calls) > 1 else None)
                if call.name in disabled:  # guard 3
                    step.status, step.observation = "disabled", f"{call.name} is unavailable for now (failed repeatedly). Answer with what you have or ask the user."
                elif k in seen or dup_in_round:  # guard 2
                    repeats += 1
                    step.status = "repeated"
                    prev = json.dumps(seen.get(k, "(same call in this step)"), ensure_ascii=False)[:400]
                    step.observation = f"You already called {call.name} with these arguments; the result was: {prev}. Do not repeat it; give the final answer now."
                else:
                    model, err = validate_args(call.name, call.arguments)  # guard 5
                    if not err and hasattr(model, "date") and ctx.date_hint and model.date != ctx.date_hint:
                        # the user named a date this turn: slot tools use it (T7 failure T19: "28 December" became 1998-12-28,
                        # the year printed on the form; re-run T28: "मंडे को" (Monday) became Thursday 2026-12-24)
                        model = model.model_copy(update={"date": ctx.date_hint})
                    if err:
                        failures[call.name] = failures.get(call.name, 0) + 1
                        step.status, step.observation = "invalid_args", err
                    elif call.name == "validate_entry" and ctx.value_sources is not None and not value_supported(model.value, ctx.value_sources):
                        # guard 7: check only values the user gave or the form shows (T7 failures T02/T23: the LLM made up
                        # a date, validated it, and cited its own check as evidence)
                        step.status = "rejected"
                        step.observation = (f"'{model.value}' was not said by the user and is not on the form. Never invent a value to check. "
                                            f"Call get_field_rules for the box and explain how to fill it in.")
                    elif REGISTRY[call.name].needs_confirmation and res.pending:  # one irreversible action at a time
                        step.status = "rejected"
                        step.observation = "Only ONE booking can be proposed at a time; one is already waiting for the user's confirmation."
                    elif REGISTRY[call.name].needs_confirmation:  # irreversible -> precondition, then park and ask the user
                        free, slots = _slot_is_free(model, ctx)
                        res.tool_results[slots["record_id"]] = slots
                        if free:
                            res.pending = {"tool": call.name, "args": model.model_dump()}
                            step.status, step.observation = "needs_confirmation", "Waiting for the user's explicit confirmation."
                        else:
                            step.status = "precondition_failed"
                            step.observation = (f"{model.time} on {model.date} is NOT free. Free times that day: {slots.get('free')} "
                                                f"{slots.get('note', '')} Next free date: {slots.get('next_free_date')}. "
                                                f"Do not book; ask the user to choose one of the free times [{slots['record_id']}].")
                    else:
                        to_run.append((call, model))
                        res.steps.append(step)
                        continue
                res.steps.append(step)
                if on_step:
                    on_step(step)

            # execute valid read-only calls of this round in parallel (guard 4: per-tool timeout)
            futures = {pool.submit(_run_tool, c.name, m, ctx): (c, time.perf_counter()) for c, m in to_run}
            for fut, (call, t_start) in futures.items():
                step = next(s for s in reversed(res.steps) if s.action == call.name and s.arguments == call.arguments and s.observation == "")
                try:
                    out = fut.result(timeout=REGISTRY[call.name].timeout_s)
                    step.observation, step.status = out, "ok"
                    seen[_key(call)] = out
                    if isinstance(out, dict) and out.get("record_id"):
                        res.tool_results[out["record_id"]] = out
                    if isinstance(out, dict) and out.get("error"):
                        failures[call.name] += 1
                        step.status = "failed"
                except FutureTimeout:
                    failures[call.name] += 1
                    step.status, step.observation = "timeout", f"{call.name} timed out after {REGISTRY[call.name].timeout_s}s."
                except Exception as e:  # tool crashed
                    failures[call.name] += 1
                    step.status, step.observation = "failed", f"{call.name} failed: {type(e).__name__}: {e}"[:300]
                step.latency_s = round(time.perf_counter() - t_start, 3)
                if on_step:
                    on_step(step)

            for name, n in failures.items():  # guard 3
                if n >= MAX_TOOL_FAILURES:
                    disabled.add(name)

            # observations back to the LLM, one tool message per call (same order as requested)
            for s in [s for s in res.steps if s.iteration == it]:
                obs = s.observation if isinstance(s.observation, str) else json.dumps(s.observation, ensure_ascii=False)
                messages.append({"role": "tool", "content": obs, "tool_name": s.action})

            if res.pending:
                res.stopped = "needs_confirmation"
                return res
            if repeats >= 2:
                res.stopped = "repetition"
                return res

        res.stopped = "iteration_limit"  # guard 1
        return res
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
