"""Thin client for the dialogue LLM (Qwen2.5-7B-Instruct via Ollama): chat with tools, a timeout, and timing numbers."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from formbuddy.config import profile


@dataclass
class ToolCall:
    """One function call requested by the LLM."""

    name: str
    arguments: dict


@dataclass
class LLMReply:
    """The LLM's answer: text (thought or final answer), tool calls, and cost numbers for the trace."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class ChatModel(Protocol):
    """Anything with .chat(messages, tools) -> LLMReply (the real Ollama client or a scripted fake in tests)."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        """Send messages (+ tool schemas) and return the reply."""
        ...


class OllamaLLM:
    """Qwen2.5-7B-Instruct served by Ollama (same code on the laptop and in Colab)."""

    def __init__(self, model: str | None = None, timeout_s: float = 180.0, num_ctx: int = 8192) -> None:
        """Connect to OLLAMA_HOST; deterministic decoding (temperature 0) for reproducible evaluation."""
        import ollama

        self.model = model or profile()["llm"]["model"]
        self.client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"), timeout=timeout_s)
        # num_predict: a cap on runaway answers (a full reply is ~100-250 tokens; on the laptop CPU each token is ~0.1 s)
        self.options = {"temperature": 0, "num_ctx": num_ctx, "seed": 613, "num_predict": 400}

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        """One chat call; raises on connection errors or timeout (the ReAct loop degrades gracefully)."""
        t = time.perf_counter()
        r = self.client.chat(model=self.model, messages=messages, tools=tools or None, options=self.options, keep_alive="30m")
        msg = r.message
        calls = []
        for tc in msg.tool_calls or []:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(tc.function.name, dict(args or {})))
        return LLMReply(
            content=msg.content or "",
            tool_calls=calls,
            prompt_tokens=getattr(r, "prompt_eval_count", 0) or 0,
            output_tokens=getattr(r, "eval_count", 0) or 0,
            latency_s=round(time.perf_counter() - t, 2),
        )


class ScriptedLLM:
    """Test double: returns pre-written replies in order (lets the ReAct guards be tested without a model)."""

    def __init__(self, replies: list[LLMReply]) -> None:
        """Queue of replies to hand out, one per chat() call."""
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        """Record the request and return the next scripted reply (raises when the script runs out)."""
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError("ScriptedLLM: no more replies")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
