import json
import time
from collections import deque
from typing import Any

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

import structlog
from uuid_extensions import uuid7

from ...core.llm.auto import record_served_model
from ...core.models import (
    LONG_CONTEXT_USAGE_SUFFIX,
    has_cache_write_pricing,
    service_tier_usage_suffix,
    uses_long_context_pricing,
)
from ...state import get_billing_id, get_run_context
from ...types.content.custom import CustomContent
from ...types.content.hosted_image import responses_content
from ...types.content.text import TextContent
from ...types.content.thinking import ThinkingContent
from ...types.content.tool_use import ToolUseContent
from ...types.events.delta import (
    ContentBlockStop as TimbalContentBlockStop,
)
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
from ..base import BaseCollector
from ..harmony_leak import LEAKED_TOOL_CALL_UNRECOVERED, contains_leak, leak_state, parse_leaked_tool_calls
from . import ProviderEvent


def _usage_tier_suffix(billing_id: str, input_tokens: int, service_tier: str | None = None) -> str:
    """Return the usage-key suffix for this request's pricing tier.

    OpenAI (>272K on 1.05M-context models), xAI (>=200K) and BytePlus (>128K) reprice
    the *entire* request — input, cache reads/writes and output — once the prompt
    exceeds the model's threshold. Emitting distinct units (``input_text_tokens_long_context``
    etc.) lets cost tables bill each tier at its own rate instead of silently applying
    the short-context rate.

    ``input_tokens`` must be the raw prompt size as reported by the provider (cached and
    cache-write tokens included) — that is the number the threshold is defined against.
    """
    suffix = LONG_CONTEXT_USAGE_SUFFIX if uses_long_context_pricing(billing_id, input_tokens) else ""
    return f"{suffix}{service_tier_usage_suffix(billing_id, service_tier)}"


def _optional_int(obj: Any, attr: str) -> int:
    """Read a non-negative optional integer, tolerating malformed provider extras."""
    value = getattr(obj, attr, None) if obj is not None else None
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return parsed if parsed > 0 else 0


def _bounded_usage_detail(obj: Any, attr: str, remaining: int) -> int:
    """Read a usage detail without allowing malformed telemetry to make a bucket negative."""
    return min(_optional_int(obj, attr), max(remaining, 0))


def _cache_write_tokens(billing_id: str, input_tokens_details: Any) -> int:
    """Cache-write tokens to split out of plain input, or 0 when the catalog cannot price them.

    OpenAI bills prompt-cache writes at a premium (1.25x input). The SDK does not declare
    ``cache_write_tokens`` yet, so it arrives as a pydantic extra. Only models with a
    ``cache_write_price`` get a dedicated unit — for anything else the tokens must stay in
    ``input_text_tokens`` so they are still billed (at the input rate) instead of vanishing
    into a unit with no cost row.
    """
    if not has_cache_write_pricing(billing_id):
        return 0
    return _optional_int(input_tokens_details, "cache_write_tokens")


class OpenAIEvent(ProviderEvent):
    __slots__ = ()


def _openai_event(event: Any) -> bool:
    # Preserve support for callers yielding SDK objects without importing the SDK.
    return isinstance(event, OpenAIEvent) or type(event).__module__.startswith("openai.types.")


logger = structlog.get_logger("timbal.collectors.impl.openai")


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


def _is_first_output_event(event: Any) -> bool:
    """A Responses event that carries model output: text, reasoning, or a tool call."""
    if event.type in {
        "response.output_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.function_call_arguments.delta",
        "response.custom_tool_call_input.delta",
    }:
        return bool(event.delta)
    if event.type == "response.output_item.added":
        return event.item.type in {"function_call", "web_search_call", "custom_tool_call"}
    if event.type == "response.content_part.added":
        return event.part.type == "output_text" and bool(event.part.text)
    return False


@register_collector
class ChatCompletionCollector(BaseCollector):
    """Collector for OpenAI chat completions streaming events."""

    # Content block ID for text content (chat completions only have one text block)
    TEXT_BLOCK_ID = "text_0"
    THINKING_BLOCK_ID = "thinking_0"

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(**kwargs)
        self._start = start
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
        self._pending_usage: Any | None = None  # Last usage event, written once in result()
        # One source chunk can produce multiple stream items (e.g. reasoning + text).
        # process() returns the first; the rest drain via __anext__ / pop_pending_stream_item().
        self._pending_stream_items: deque[Any] = deque()

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        # Compatible endpoints may omit the object tag. SDK completions and
        # chunks both have choices, but only chunks carry streaming deltas.
        if isinstance(event, OpenAIEvent):
            return "choices" in event
        return _openai_event(event) and getattr(event, "object", None) == "chat.completion.chunk"

    def pop_pending_stream_item(self) -> Any | None:
        """Return the next queued stream item, if any (used after process() on the peek chunk)."""
        if self._pending_stream_items:
            return self._pending_stream_items.popleft()
        return None

    async def __anext__(self):
        pending = self.pop_pending_stream_item()
        if pending is not None:
            return pending
        return await super().__anext__()

    def _emit_stream_items(self, items: list[Any]) -> Any:
        """Return the first stream item and queue any remaining for later yields."""
        filtered = [item for item in items if item is not None]
        if not filtered:
            return None
        first, *rest = filtered
        self._pending_stream_items.extend(rest)
        return first

    @override
    def process(self, event: OpenAIEvent) -> Any:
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
        if not len(event.choices):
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
        has_text = bool(getattr(delta, "content", None))
        # Calculate TTFT on first visible / reasoning / tool token
        if self._first_token is None and (tool_calls or reasoning or has_text):
            self._first_token = time.perf_counter()

        # Fireworks / Moonshot / DeepSeek-style: reasoning may co-arrive with
        # visible content or tool_calls on the same chunk. Emit all of them.
        items: list[Any] = []
        if reasoning:
            items.append(self._handle_reasoning_content(reasoning))
        if has_text:
            items.append(self._handle_text_content(event))
        if tool_calls:
            seen_indices = set() if len(tool_calls) > 1 else None
            for tool_call in tool_calls:
                items.append(self._handle_tool_call(tool_call, seen_indices))
        return self._emit_stream_items(items)

    def _handle_usage(self, event: OpenAIEvent) -> None:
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
        output_audio_tokens = _bounded_usage_detail(getattr(openai_usage, "completion_tokens_details", None), "audio_tokens", output_tokens)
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

    def _handle_text_content(self, event: OpenAIEvent) -> TimbalText | TimbalTextDelta:
        """Handle text content from OpenAI events."""
        text_chunk = event.choices[0].delta.content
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


@register_collector
class ResponseCollector(BaseCollector):
    """Collector for OpenAI responses streaming events."""

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(**kwargs)
        self._start = start
        self._first_token: float | None = None
        self._output_tokens: int = 0
        self._stop_reason: str | None = None
        self.content_blocks: set[str] = set()
        self.content: dict[str, dict[str, Any]] = {}
        # `phase` per message item id (`commentary` / `final_answer`), from the
        # item's `.added` / `.done`; the text block is keyed by the same id.
        self._message_phase: dict[str, str | None] = {}
        # Once a text block is a leaked tool call, every later text block of this
        # response is the model narrating work that never ran ("Invoice Triage is
        # built…"). It is neither streamed nor kept; the real answer comes after
        # the recovered call has actually run.
        self._leak_seen: bool = False
        # A `.done` that has to flush held text emits two items; see `_emit_stream_items`.
        self._pending_stream_items: deque[Any] = deque()

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        return _openai_event(event) and str(getattr(event, "type", "")).startswith("response.")

    def pop_pending_stream_item(self) -> Any | None:
        if self._pending_stream_items:
            return self._pending_stream_items.popleft()
        return None

    async def __anext__(self):
        pending = self.pop_pending_stream_item()
        if pending is not None:
            return pending
        return await super().__anext__()

    def _emit_stream_items(self, items: list[Any]) -> Any:
        filtered = [item for item in items if item is not None]
        if not filtered:
            return None
        first, *rest = filtered
        self._pending_stream_items.extend(rest)
        return first

    @override
    def process(self, event: OpenAIEvent) -> Any:
        """Processes OpenAI responses streaming events."""
        # ``response.created`` arrives with the HTTP headers, before the model has
        # produced anything. TTFT is the first visible / reasoning / tool token, as
        # in ChatCompletionCollector.
        if self._first_token is None and _is_first_output_event(event):
            self._first_token = time.perf_counter()
        match event.type:
            case "response.created":
                return self._handle_created(event)
            case "response.output_item.added":
                return self._handle_output_item_added(event)
            case "response.content_part.added":
                return self._handle_content_part_added(event)
            case "response.output_text.delta":
                return self._handle_text_delta(event)
            case "response.function_call_arguments.delta":
                return self._handle_function_call_arguments_delta(event)
            case "response.function_call_arguments.done":
                # Some gateways send the full arguments only in the done event.
                entry = self.content.get(event.item_id)
                if entry is not None and not entry.get("input") and getattr(event, "arguments", None):
                    entry["input"] = event.arguments
            case "response.output_item.done":
                return self._handle_output_item_done(event)
            case "response.completed" | "response.incomplete":
                return self._handle_completed(event)
            case "response.output_text.annotation.added":
                return self._handle_output_text_annotation_added(event)
            case "response.reasoning_summary_part.added":
                return self._handle_reasoning_summary_part_added(event)
            case "response.reasoning_summary_text.delta":
                return self._handle_reasoning_summary_text_delta(event)
            case "response.reasoning_text.delta":
                return self._handle_reasoning_text_delta(event)
        # Progress and redundant done notifications carry no additional output.
        return None

    def _handle_created(self, event: OpenAIEvent) -> None:
        """Handle created events from OpenAI."""
        self.model = event.response.model

    def _usage_billing_id(self, *, response_fallback: str | None = None) -> str:
        bid = get_billing_id()
        if bid:
            return bid
        m = getattr(self, "model", None)
        if m:
            return m
        if response_fallback:
            return response_fallback
        return ""

    def _handle_output_item_added(self, event: OpenAIEvent) -> None:
        """Handle output item added events from OpenAI."""
        if getattr(event.item, "type", None) in CustomContent.OPENAI_ITEMS:
            # Hosted tool search and image generation.
            self.content[event.item.id] = {"type": "openai_item", "value": None}
            self.content_blocks.add(event.item.id)
            if event.item.type == "tool_search_call":
                return TimbalToolUse(id=event.item.id, name="tool_search", input="", is_server_tool_use=True)
            if event.item.type == "image_generation_call":
                # The provider's own image tool (GenerateImage's native mode).
                return TimbalToolUse(id=event.item.id, name="generate_image", input="", is_server_tool_use=True)
            return None
        if event.item.type == "function_call":
            self.content[event.item.id] = {
                "type": "tool_use",
                "id": event.item.call_id,
                "name": event.item.name,
                "input": getattr(event.item, "arguments", None) or "",
                # Not on older SDK models, so read loosely; set for functions tool search loaded.
                "namespace": getattr(event.item, "namespace", None),
            }
            content_block_id = event.item.id
            self.content_blocks.add(content_block_id)
            return TimbalToolUse(
                id=content_block_id,
                name=event.item.name,
                input=self.content[content_block_id]["input"],
                is_server_tool_use=False,
            )
        elif event.item.type == "message":
            self._message_phase[event.item.id] = getattr(event.item, "phase", None)
            return None
        elif event.item.type == "web_search_call":
            # TODO We should add this to the messages history
            content_block_id = event.item.id
            self.content_blocks.add(content_block_id)
            return TimbalToolUse(
                id=content_block_id,
                name="web_search",
                input="",  # openai gives the query param at the response
                is_server_tool_use=True,
            )
        elif event.item.type == "reasoning":
            content_block_id = event.item.id
            # Register the block now so it keeps its position ahead of the function_call
            # it produced; the encrypted payload (and any summary) land on `.done`.
            self._reasoning_entry(event.item)
            self.content_blocks.add(content_block_id)
            return TimbalThinking(
                id=content_block_id,
                thinking="",
            )
        elif event.item.type == "custom_tool_call":
            # Server-side custom tools (e.g. xAI's x_keyword_search, web_fetch).
            # Track as server tool use but don't emit to the stream.
            content_block_id = event.item.id
            self.content_blocks.add(content_block_id)
            return TimbalToolUse(
                id=content_block_id,
                name=event.item.name,
                input=event.item.input,
                is_server_tool_use=True,
            )
        else:
            logger.warning("Unhandled output item added event", response_output_item_added_event=event)

    def _handle_content_part_added(self, event: OpenAIEvent) -> None:
        """Handle content part added events from OpenAI.

        The text block is *held* until its first characters show whether it is prose
        or a leaked tool call (`` to=functions.…``, see ``harmony_leak``). Prose is
        released as one ``Text`` carrying what accumulated meanwhile; a leak is never
        streamed — it is recovered as a tool call in ``result()``.
        """
        if event.part.type == "output_text":
            self.content[event.item_id] = {
                "type": "text",
                "citations": [],
                "text": event.part.text,
                "phase": self._message_phase.get(event.item_id),
                "held": True,
                "leak": False,
            }
            return self._release_text_if_decided(event.item_id)
        else:
            logger.warning("Unhandled content part added event", response_content_part_added_event=event)

    def _release_text_if_decided(self, item_id: str, *, force: bool = False) -> TimbalText | None:
        """Start the stream block for a held text once it is known not to be a leak.

        ``force`` settles an undecided block (the item ended while still a prefix of
        the marker, e.g. a message that is just ``"to"``) as prose.
        """
        entry = self.content[item_id]
        if not entry.get("held"):
            return None
        if self._leak_seen:
            entry["after_leak"] = True
            entry["held"] = False
            return None
        state = leak_state(entry["text"])
        if state == "leak":
            entry["leak"] = True
            entry["held"] = False
            self._leak_seen = True
            return None
        if state == "undecided" and not force:
            return None
        entry["held"] = False
        self.content_blocks.add(item_id)
        return TimbalText(id=item_id, text=entry["text"])

    def _handle_text_delta(self, event: OpenAIEvent) -> None:
        """Handle text delta events from OpenAI."""
        entry = self.content[event.item_id]
        entry["text"] += event.delta
        content_block_id = event.item_id
        if entry.get("held"):
            return self._release_text_if_decided(content_block_id)
        if entry.get("leak") or entry.get("after_leak"):
            return None
        assert content_block_id in self.content_blocks, "Text delta event without content block start event"
        return TimbalTextDelta(
            id=content_block_id,
            text_delta=event.delta,
        )

    def _handle_output_text_annotation_added(self, event: OpenAIEvent) -> None:
        """Handle output text annotation added events from OpenAI."""
        self.content[event.item_id]["citations"].append(event.annotation)

    def _handle_function_call_arguments_delta(self, event: OpenAIEvent) -> None:
        """Handle function call arguments delta events from OpenAI."""
        self.content[event.item_id]["input"] += event.delta
        content_block_id = event.item_id
        assert content_block_id in self.content_blocks, (
            "Function call arguments delta event without content block start event"
        )
        return TimbalToolUseDelta(
            id=content_block_id,
            input_delta=event.delta,
        )

    def _reasoning_entry(self, item: OpenAIEvent | None = None, item_id: str | None = None) -> dict[str, Any]:
        """The content block for a reasoning item, created on first sight.

        Carries the item id and, once `.done` delivers it, the `encrypted_content` the
        request asked for via `include: ["reasoning.encrypted_content"]`. Both are what
        `ThinkingContent` needs to replay this step's chain of thought on the next call.
        """
        key = item.id if item is not None else item_id
        entry = self.content.get(key)
        if entry is None:
            entry = {"type": "thinking", "thinking": "", "id": key, "encrypted_content": None}
            self.content[key] = entry
        if item is not None:
            entry["id"] = item.id
            if getattr(item, "encrypted_content", None):
                entry["encrypted_content"] = item.encrypted_content
            # The final item carries the complete summary; prefer it over what streamed
            # in (identical when parts streamed, filled in when they did not).
            summary = "\n\n".join(part.text for part in (getattr(item, "summary", None) or []) if getattr(part, "text", ""))
            if summary:
                entry["thinking"] = summary
        return entry

    def _handle_reasoning_summary_part_added(self, event: OpenAIEvent) -> None:
        """Handle reasoning summary part added events from OpenAI."""
        entry = self._reasoning_entry(item_id=event.item_id)
        # Several summary parts make one thinking block; separate them like paragraphs.
        if entry["thinking"]:
            entry["thinking"] += "\n\n"
        entry["thinking"] += event.part.text  # Usually empty string from the beginning
        content_block_id = event.item_id
        self.content_blocks.add(content_block_id)
        return TimbalThinking(
            id=content_block_id,
            thinking=event.part.text,
        )

    def _handle_reasoning_summary_text_delta(self, event: OpenAIEvent) -> None:
        """Handle reasoning summary text delta events from OpenAI."""
        self._reasoning_entry(item_id=event.item_id)["thinking"] += event.delta
        content_block_id = event.item_id
        assert content_block_id in self.content_blocks, (
            "Reasoning summary text delta event without content block start event"
        )
        return TimbalThinkingDelta(
            id=content_block_id,
            thinking_delta=event.delta,
        )

    def _handle_reasoning_text_delta(self, event: OpenAIEvent) -> None:
        """Handle raw reasoning text delta events (e.g. from xAI)."""
        self._reasoning_entry(item_id=event.item_id)["thinking"] += event.delta
        content_block_id = event.item_id
        if content_block_id not in self.content_blocks:
            self.content_blocks.add(content_block_id)
            return TimbalThinking(
                id=content_block_id,
                thinking=event.delta,
            )
        return TimbalThinkingDelta(
            id=content_block_id,
            thinking_delta=event.delta,
        )

    def _handle_output_item_done(self, event: OpenAIEvent) -> None:
        """Handle output item done events from OpenAI."""
        if getattr(event.item, "type", None) in CustomContent.OPENAI_ITEMS:
            # Keep hosted search items for replay and convert a completed picture to a persistable File.
            item = event.item
            value = item.model_dump(mode="json", exclude_none=True) if hasattr(item, "model_dump") else dict(item)
            if value.get("type") == "tool_search_output":
                bid = self._usage_billing_id()
                if bid:
                    get_run_context().update_usage(f"{bid}:tool_search_requests", 1)
            self.content[item.id] = {"type": "openai_item", "value": responses_content(value)}
            return TimbalContentBlockStop(id=item.id) if item.id in self.content_blocks else None
        if event.item.type == "web_search_call":
            bid = self._usage_billing_id()
            if bid:
                get_run_context().update_usage(
                    f"{bid}:web_search_requests", 1
                )  # TODO Review. Do they only perform one query?
            # TODO Grab the query and return the result
            content_block_id = event.item.id
            if content_block_id in self.content_blocks:
                return TimbalContentBlockStop(id=content_block_id)
            else:
                return None
        elif event.item.type == "reasoning":
            # `.done` is where `encrypted_content` (and the full summary) arrive.
            self._reasoning_entry(event.item)
            content_block_id = event.item.id
            if content_block_id in self.content_blocks:
                return TimbalContentBlockStop(id=content_block_id)
            else:
                return None
        elif event.item.type == "message":
            content_block_id = event.item.id
            phase = getattr(event.item, "phase", None)
            if phase:
                self._message_phase[content_block_id] = phase
                if content_block_id in self.content:
                    self.content[content_block_id]["phase"] = phase
            released = None
            if content_block_id in self.content:
                # A block still held at the end (too short to decide) is prose.
                released = self._release_text_if_decided(content_block_id, force=True)
            if content_block_id in self.content_blocks:
                return self._emit_stream_items([released, TimbalContentBlockStop(id=content_block_id)])
            return None
        elif event.item.type == "function_call":
            content_block_id = event.item.id
            call = self.content.get(content_block_id)
            if call is not None:
                if namespace := getattr(event.item, "namespace", None):
                    call["namespace"] = namespace
                if not call["input"] and getattr(event.item, "arguments", None):
                    call["input"] = event.item.arguments
                if getattr(event.item, "status", None) == "incomplete":
                    call["incomplete"] = True
            if content_block_id in self.content_blocks:
                return TimbalContentBlockStop(id=content_block_id)
            else:
                return None
        elif event.item.type == "custom_tool_call":
            # Track server-side custom tool requests for cost tracking.
            tool_name = event.item.name
            bid = self._usage_billing_id()
            if bid:
                get_run_context().update_usage(f"{bid}:{tool_name}_requests", 1)
            content_block_id = event.item.id
            if content_block_id in self.content_blocks:
                return TimbalContentBlockStop(id=content_block_id)
            else:
                return None
        else:
            logger.warning("Unhandled output item done event", response_output_item_done_event=event)

    def _handle_completed(self, event: OpenAIEvent) -> None:
        """Handle completed events from OpenAI."""
        # Capture stop reason from the response
        # status can be: 'completed', 'failed', 'in_progress', 'cancelled', 'queued', 'incomplete'
        # incomplete_details.reason can be: 'max_output_tokens', 'content_filter'
        if event.response.status == "incomplete" and getattr(event.response, "incomplete_details", None):
            self._stop_reason = event.response.incomplete_details.reason  # 'max_output_tokens' or 'content_filter'
        else:
            self._stop_reason = event.response.status  # 'completed', 'failed', etc.

        run_context = get_run_context()
        usage = event.response.usage
        billing_id = self._usage_billing_id(response_fallback=getattr(event.response, "model", None))
        raw_input = int(usage.input_tokens)
        raw_output = int(usage.output_tokens)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        # Long-context tier is decided on the raw prompt size (cache hits included)
        # and applies to every token bucket of this request.
        tier = _usage_tier_suffix(billing_id, raw_input, getattr(event.response, "service_tier", None))

        input_tokens = raw_input
        input_tokens_details = getattr(usage, "input_tokens_details", None)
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

        # See `_handle_usage` in ChatCompletionCollector: collapse all
        # billed-as-output tokens (visible + reasoning + hidden thinking)
        # into a single bucket via `total - raw_input`.
        output_tokens = max(total_tokens - raw_input, raw_output) if total_tokens > 0 else raw_output
        self._output_tokens += output_tokens
        output_audio_tokens = _bounded_usage_detail(getattr(usage, "output_tokens_details", None), "audio_tokens", output_tokens)
        if output_audio_tokens:
            output_tokens -= output_audio_tokens
            run_context.update_usage(f"{billing_id}:output_audio_tokens", output_audio_tokens)
        run_context.update_usage(f"{billing_id}:output_text_tokens{tier}", output_tokens)

    @override
    def result(self) -> Message:
        """Returns structured OpenAI response."""
        span = get_run_context().current_span()
        # A response with no output delta never set _first_token — keep metrics defined.
        first = self._first_token if self._first_token is not None else time.perf_counter()
        span.metadata["ttft"] = first - self._start
        elapsed = time.perf_counter() - first
        span.metadata["tps"] = self._output_tokens / elapsed if elapsed > 0 else 0.0

        content = []
        # Leaked tool calls are recovered only when the response produced no structured
        # one: next to real function_calls the leaked text is a duplicate or a
        # hallucination, and running it would double the action.
        has_structured_tool_use = any(b["type"] == "tool_use" for b in self.content.values())
        recovered = 0
        recovered_keys: set[tuple[str, str]] = set()
        leak_recovered_here = False  # a leaked block has been seen in this response (content order)
        for content_block in self.content.values():  # Python dicts are ordered
            if content_block["type"] == "tool_use":
                if content_block.get("incomplete") or (
                    self._stop_reason in ("max_output_tokens", "content_filter", "incomplete")
                    and not content_block["input"].strip()
                ):
                    raise ValueError("Responses stream stopped before the tool call completed")
                content.append(
                    ToolUseContent(
                        id=content_block["id"],
                        name=content_block["name"],
                        input=content_block["input"],
                        namespace=content_block.get("namespace"),
                    )
                )
            elif content_block["type"] == "server_tool_use":
                continue
            elif content_block["type"] == "server_tool_result":
                continue
            elif content_block["type"] == "openai_item":
                if content_block["value"] is not None:
                    content.append(content_block["value"])
            elif content_block["type"] == "thinking":
                thinking = content_block.get("thinking") or ""
                encrypted = content_block.get("encrypted_content")
                if not thinking and not encrypted:
                    # A reasoning item with neither a summary nor an encrypted payload
                    # (`include` not requested) carries nothing to replay; an empty
                    # thinking block would only serialize as an empty text part.
                    continue
                content.append(
                    ThinkingContent(
                        thinking=thinking,
                        id=content_block.get("id") if encrypted else None,
                        encrypted_content=encrypted,
                    )
                )
            elif content_block["type"] == "text":
                text = content_block["text"]
                phase = content_block.get("phase")
                # e.g. {'type': 'url_citation', 'end_index': 2538, 'start_index': 2403, 'title': 'Weather Forecast and Conditions for Barcelona, Barcelona, Spain - The Weather Channel | Weather.com', 'url': 'https://weather.com/weather/today/l/b3b13a74649dd0a2a0aada41e1bf764de39e5dacf21d062ef18ecdeb09796ba0?utm_source=openai'}
                # Openai annotations are already formatted into the text
                if (content_block.get("after_leak") or leak_recovered_here) and not contains_leak(text):
                    # Prose after a leaked call in the same response: the model's
                    # account of work that never ran. Replaying it puts a "final
                    # answer" between the recovered function_call and its output,
                    # and the next turn answers as if it were already done.
                    logger.warning("Dropped assistant text following a leaked tool call", text=text[:200])
                    continue
                if content_block.get("leak") or contains_leak(text):
                    leak_recovered_here = True
                    # A tool call written as text (see harmony_leak). Keep the prose
                    # before it; turn what parses into real tool calls; drop the rest
                    # — surfacing it would hand the user a summary of work nobody did.
                    prefix, calls = parse_leaked_tool_calls(text)
                    if prefix:
                        content.append(TextContent(text=prefix, phase=phase))
                    if has_structured_tool_use:
                        logger.warning("Leaked tool-call text alongside structured tool calls; dropped",
                                       names=[n for n, _ in calls], text=text[:300])
                        continue
                    for name, args in calls:
                        # The model repeats the same call across message items; one run each.
                        key = (name, json.dumps(args, sort_keys=True))
                        if key in recovered_keys:
                            continue
                        recovered_keys.add(key)
                        recovered += 1
                        content.append(ToolUseContent(id=f"call_leak_{uuid7(as_type='hex')}", name=name, input=args))
                    if not calls:
                        logger.warning("Leaked tool-call text with no parseable call; dropped", text=text[:300])
                    continue
                content.append(TextContent(text=text, phase=phase))
            else:
                # Unreachable
                raise AssertionError(f"Unknown content block type: {content_block['type']}")
        if recovered:
            logger.warning("Recovered tool calls from leaked assistant text", count=recovered, model=getattr(self, "model", None))
            get_run_context().update_usage("recovered_tool_calls", recovered)
        metadata: dict[str, Any] | None = None
        if leak_recovered_here and not has_structured_tool_use:
            # Debris-adjacent empty text parts carry nothing; they would only replay as
            # empty `output_text` items around the recovered calls.
            content = [c for c in content if not (isinstance(c, TextContent) and not c.text)]
            if not recovered and not any(isinstance(c, TextContent) for c in content):
                # A leak whose call never got its arguments (`to=functions.builder (json…`
                # and then nothing): nothing to run, nothing to say. The agent loop
                # re-requests on this flag instead of ending the turn empty.
                metadata = {"source": "runtime", "kind": LEAKED_TOOL_CALL_UNRECOVERED}
                logger.warning("Leaked tool call with no recoverable arguments; turn needs a retry",
                               model=getattr(self, "model", None))
                get_run_context().update_usage("unrecovered_tool_call_leaks", 1)

        if any(isinstance(c, ThinkingContent) and c.encrypted_content for c in content):
            metadata = {**(metadata or {}), "reasoning_model": getattr(self, "model", "")}
        return Message(role="assistant", content=content, stop_reason=self._stop_reason, metadata=metadata)
