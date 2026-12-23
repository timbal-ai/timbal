from __future__ import annotations

import time
from typing import Any

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from pydantic import TypeAdapter
from uuid_extensions import uuid7

from ...core.llm.auto import record_served_model
from ...state import get_billing_id, get_run_context
from ...types.events.delta import (
    Text as TimbalText,
)
from ...types.events.delta import (
    TextDelta as TimbalTextDelta,
)
from ...types.events.delta import (
    Thinking as TimbalThinking,
)
from ...types.events.delta import (
    ThinkingDelta as TimbalThinkingDelta,
)
from ...types.events.delta import (
    ToolUse as TimbalToolUse,
)
from ...types.events.delta import (
    ToolUseDelta as TimbalToolUseDelta,
)
from ...types.message import Message
from .. import register_collector
from . import ProviderEvent, WireFields
from ._completion import CompletionCollector, _bounded_usage_detail, _cache_write_tokens, _usage_tier_suffix


def _delta_reasoning_content(delta: Any) -> str | None:
    """Extract chat-completions reasoning text (Fireworks / DeepSeek / etc.).

    OpenAI's typed ``ChoiceDelta`` does not declare ``reasoning_content``; providers
    put it on the delta as an extra field (kept in ``model_extra``).
    """
    rc = getattr(delta, "reasoning_content", None)
    if isinstance(rc, str) and rc:
        return rc
    extra = delta if isinstance(delta, dict) else getattr(delta, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val:
                return val
    return None


@register_collector
class ChatCompletionCollector(CompletionCollector):
    """Collector for OpenAI chat completions streaming events."""

    # Content block ID for text content (chat completions only have one text block)
    TEXT_BLOCK_ID = "text_0"
    THINKING_BLOCK_ID = "thinking_0"

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(start, **kwargs)
        self._content: str = ""
        self._thinking: str = ""
        # Keep calls in arrival order for replay. Providers may reuse index 0
        # for sequential calls, so the active indices alone are insufficient.
        self._tool_calls: list[dict[str, Any]] = []
        self._active_tools: dict[int, dict[str, Any]] | None = None
        self._first_token: float | None = None
        self._output_tokens: int = 0
        self._text_block_started: bool = False
        self._thinking_block_started: bool = False
        self._content_blocks: set[str] = set()
        self._stop_reason: str | None = None
        self._refused = False
        self._pending_usage: Any | None = None  # Last usage event, written once in result()

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        return isinstance(event, ChatCompletionEvent) or (
            type(event).__module__.startswith("openai.types.")
            and getattr(event, "object", None) == "chat.completion.chunk"
        )

    @override
    def process(self, event: ChatCompletionEvent) -> Any:
        """Processes OpenAI streaming events."""
        # ``timbal/auto``: the platform routed this call; the chunk's `model`
        # is the one that served it. Relabel usage + span once (no-op otherwise).
        record_served_model(getattr(event, "model", None))
        # Stash usage for deferred processing in result().
        # Some providers (e.g. Gemini) send cumulative usage on every chunk,
        # not just the final one. By always overwriting _pending_usage and
        # writing once in result(), we avoid double-counting.
        if getattr(event, "usage", None):
            self._pending_usage = event
        # Usage may trail the final choice. Further output cannot start a new tool call.
        if self._stop_reason is not None or not event.choices:
            return None
        # Capture finish_reason from the choice
        # Possible values: 'stop', 'length', 'tool_calls', 'content_filter', 'function_call'
        # 'length' indicates max_tokens was reached
        if getattr(event.choices[0], "finish_reason", None):
            self._stop_reason = event.choices[0].finish_reason
        delta = getattr(event.choices[0], "delta", None)
        if delta is None:  # Some gateways send just a finish reason.
            return None
        tool_calls = getattr(delta, "tool_calls", None)
        reasoning = _delta_reasoning_content(delta)
        refusal = getattr(delta, "refusal", None)
        self._refused |= bool(refusal)
        text = refusal or getattr(delta, "content", None)
        # Calculate TTFT on first visible / reasoning / tool token
        if self._first_token is None and (tool_calls or reasoning or text):
            self._first_token = time.perf_counter()

        # Fireworks / Moonshot / DeepSeek-style: reasoning may co-arrive with
        # visible content or tool_calls on the same chunk. Emit all of them.
        items: list[Any] = []
        if reasoning:
            items.append(self._handle_reasoning_content(reasoning))
        if text:
            items.append(self._handle_text_content(event, text))
        if tool_calls:
            seen_indices = set() if len(tool_calls) > 1 else None
            for tool_call in tool_calls:
                items.append(self._handle_tool_call(tool_call, seen_indices))
        return self._emit_stream_items(items)

    def _handle_usage(self, event: ChatCompletionEvent) -> None:
        """Handle usage statistics from OpenAI events.

        Output rule of thumb: every "billed-as-output" token (visible
        completion + OpenAI o-series reasoning + Gemini hidden thinking) is
        collapsed into a single `output_text_tokens` bucket — they are all
        billed at the output rate and Gemini's hidden thinking is **not**
        in `completion_tokens` (only visible via `total_tokens`). We
        compute `output = total_tokens - prompt_tokens` after the input
        side has been split out, falling back to `completion_tokens` when
        `total_tokens` is missing/inconsistent.
        """
        run_context = get_run_context()
        # A usage-only tail may omit the model. The router already knows it,
        # including the resolved provider for timbal/auto.
        billing_id = get_billing_id() or event.model
        openai_usage = event.usage
        raw_input = int(openai_usage.prompt_tokens)
        raw_output = int(openai_usage.completion_tokens)
        total_tokens = int(getattr(openai_usage, "total_tokens", 0) or 0)
        # Long-context tier is decided on the raw prompt size (cache hits included)
        # and applies to every token bucket of this request.
        tier = _usage_tier_suffix(billing_id, raw_input, getattr(event, "service_tier", None))

        input_tokens = raw_input
        input_tokens_details = getattr(openai_usage, "prompt_tokens_details", None)
        input_cached_tokens = _bounded_usage_detail(input_tokens_details, "cached_tokens", input_tokens)
        if input_cached_tokens:
            input_tokens -= input_cached_tokens
            run_context.update_usage(f"{billing_id}:input_cached_tokens{tier}", input_cached_tokens)
        input_cache_write_tokens = min(_cache_write_tokens(billing_id, input_tokens_details), max(input_tokens, 0))
        if input_cache_write_tokens:
            input_tokens -= input_cache_write_tokens
            run_context.update_usage(f"{billing_id}:input_cache_write_tokens{tier}", input_cache_write_tokens)
        input_audio_tokens = _bounded_usage_detail(input_tokens_details, "audio_tokens", input_tokens)
        if input_audio_tokens:
            input_tokens -= input_audio_tokens
            run_context.update_usage(f"{billing_id}:input_audio_tokens", input_audio_tokens)
        run_context.update_usage(f"{billing_id}:input_text_tokens{tier}", input_tokens)

        # Total-derived output: visible completion + OpenAI o-series
        # reasoning (already inside completion_tokens) + Gemini hidden
        # thinking (only visible via total_tokens). max() with raw_output
        # is a safety net for providers that report total_tokens
        # inconsistently.
        output_tokens = max(total_tokens - raw_input, raw_output) if total_tokens > 0 else raw_output
        self._output_tokens += output_tokens
        output_audio_tokens = _bounded_usage_detail(
            getattr(openai_usage, "completion_tokens_details", None), "audio_tokens", output_tokens
        )
        if output_audio_tokens:
            output_tokens -= output_audio_tokens
            run_context.update_usage(f"{billing_id}:output_audio_tokens", output_audio_tokens)
        run_context.update_usage(f"{billing_id}:output_text_tokens{tier}", output_tokens)

    def _handle_tool_call(
        self, tool_call: Any, seen_indices: set[int] | None
    ) -> TimbalToolUse | TimbalToolUseDelta | None:
        """Route each fragment by index, even when a chunk updates several calls."""
        if self._active_tools is None:
            self._active_tools = {}
        index = getattr(tool_call, "index", None)
        call_id = getattr(tool_call, "id", None)
        if index is None:
            # Compatible providers sometimes omit the index on single calls.
            # Never guess where anonymous arguments belong in a parallel batch.
            if seen_indices is not None or len(self._active_tools) > 1:
                matches = [i for i, t in self._active_tools.items() if call_id and t["id"] == call_id]
                if len(matches) != 1:
                    raise ValueError("Ambiguous tool call fragment without an index")
                index = matches[0]
            else:
                index = next(iter(self._active_tools), 0)

        if seen_indices is not None:
            if index in seen_indices:
                raise ValueError("Duplicate tool call index in one Chat Completions chunk")
            seen_indices.add(index)

        call = self._active_tools.get(index)
        if call is None or (call_id and call["id"] and call_id != call["id"]):
            # A displaced header with no arguments would execute using tool defaults.
            if call is not None and not call["input"].strip():
                raise ValueError("Tool call index reused before arguments arrived")
            call = {"type": "tool_use", "id": "", "name": "", "input": ""}
            self._active_tools[index] = call
            self._tool_calls.append(call)

        # Fireworks/Kimi can send the id and name separately or repeat the id.
        started = bool(call["id"] and call["name"])
        fn = getattr(tool_call, "function", None)
        if call_id:
            call["id"] = call_id
        if name := getattr(fn, "name", None):
            if call["name"] and call["name"] != name:
                raise ValueError("Conflicting names for the same Chat Completions tool call")
            call["name"] = name
        args = getattr(fn, "arguments", None)
        if args is not None:
            call["input"] += args
        extra = getattr(tool_call, "extra_content", None)
        if extra and extra.get("google"):
            call["thought_signature"] = extra["google"].get("thought_signature")

        if not started and call["id"] and call["name"]:
            self._content_blocks.add(call["id"])
            return TimbalToolUse(id=call["id"], name=call["name"], input=call["input"], is_server_tool_use=False)
        if started and args is not None:
            return TimbalToolUseDelta(id=call["id"], input_delta=args)
        return None

    def _handle_reasoning_content(self, reasoning_chunk: str) -> TimbalThinking | TimbalThinkingDelta:
        """Handle ``delta.reasoning_content`` from OpenAI-compatible reasoning models."""
        self._thinking += reasoning_chunk
        if not self._thinking_block_started:
            self._thinking_block_started = True
            self._content_blocks.add(self.THINKING_BLOCK_ID)
            return TimbalThinking(
                id=self.THINKING_BLOCK_ID,
                thinking=reasoning_chunk,
            )
        return TimbalThinkingDelta(
            id=self.THINKING_BLOCK_ID,
            thinking_delta=reasoning_chunk,
        )

    def _handle_text_content(self, event: ChatCompletionEvent, text_chunk: str) -> TimbalText | TimbalTextDelta:
        """Handle text content from OpenAI events."""
        # Handle citations if present
        if hasattr(event, "citations"):
            self.citations = event.citations
        self._content += text_chunk

        if not self._text_block_started:
            self._text_block_started = True
            self._content_blocks.add(self.TEXT_BLOCK_ID)
            return TimbalText(
                id=self.TEXT_BLOCK_ID,
                text=text_chunk,
            )
        else:
            return TimbalTextDelta(
                id=self.TEXT_BLOCK_ID,
                text_delta=text_chunk,
            )

    @override
    def result(self) -> Message:
        """Returns structured OpenAI response."""
        # Write usage once from the last chunk that carried it.
        if self._pending_usage is not None:
            self._handle_usage(self._pending_usage)

        span = get_run_context().current_span()
        # finish_reason-only chunks never set _first_token — keep metrics defined.
        first = self._first_token if self._first_token is not None else time.perf_counter()
        ttft = first - self._start
        span.metadata["ttft"] = ttft
        elapsed = time.perf_counter() - first
        tps = self._output_tokens / elapsed if elapsed > 0 else 0.0
        span.metadata["tps"] = tps

        content: list[Any] = []
        if self._thinking:
            content.append({"type": "thinking", "thinking": self._thinking})
        if self._content:
            content.append(self._content)

        if self._refused:
            return Message.validate({"role": "assistant", "content": content, "stop_reason": "refusal"})

        for call in self._tool_calls:
            # Empty input normally means a no-argument call. At a token limit
            # it may just be the header of a call whose arguments never arrived.
            if self._stop_reason in ("length", "content_filter") and not call["input"].strip():
                raise ValueError("Chat Completions stopped before the tool arguments arrived")
            if not call["id"] or not call["name"]:
                if self._stop_reason == "tool_calls":
                    raise ValueError("Incomplete tool call in Chat Completions stream")
                continue
            # Keep Timbal's unique replay ids even if a provider reused one.
            content.append({**call, "id": uuid7(as_type="hex")})

        return Message.validate({"role": "assistant", "content": content, "stop_reason": self._stop_reason})


class _Function(WireFields, total=False):
    name: str | None
    arguments: str | None


class _ToolCall(WireFields, total=False):
    index: int | None
    id: str | None
    function: _Function | None


class _Delta(WireFields, total=False):
    content: str | None
    refusal: str | None
    tool_calls: list[_ToolCall] | None


class _Choice(WireFields, total=False):
    finish_reason: str | None
    delta: _Delta | None


class _ChatChunk(WireFields, total=False):
    choices: list[_Choice]


class ChatCompletionEvent(ProviderEvent):
    __slots__ = ()
    collector = ChatCompletionCollector
    decoder = TypeAdapter(_ChatChunk)
    # A usage-only chunk may follow finish_reason.
    read_after_finish = True

    @classmethod
    def decode(cls, event, _kind):
        choices = event.get("choices")
        if choices is None:
            return None, False
        finished = False
        for choice in choices:
            if choice.get("finish_reason") is not None:
                finished = True
            elif choice.get("delta") is None:
                raise ValueError("Chat choice missing delta and finish_reason")
        return cls(event), finished
