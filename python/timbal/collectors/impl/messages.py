from __future__ import annotations

import json
import time
from typing import Any

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from urllib.parse import urlparse

import structlog
from pydantic import TypeAdapter

from ...core.models import LONG_CONTEXT_USAGE_SUFFIX, service_tier_usage_suffix, uses_long_context_pricing
from ...state import get_billing_id, get_run_context
from ...types.content.custom import CustomContent
from ...types.content.text import TextContent
from ...types.content.thinking import ThinkingContent
from ...types.content.tool_use import ToolUseContent
from ...types.events.delta import (
    ContentBlockStop as TimbalContentBlockStop,
)
from ...types.events.delta import DeltaItem as TimbalDeltaItem
from ...types.events.delta import Text as TimbalText
from ...types.events.delta import TextDelta as TimbalTextDelta
from ...types.events.delta import Thinking as TimbalThinking
from ...types.events.delta import ThinkingDelta as TimbalThinkingDelta
from ...types.events.delta import ToolUse as TimbalToolUse
from ...types.events.delta import ToolUseDelta as TimbalToolUseDelta
from ...types.message import Message
from .. import register_collector
from ..base import BaseCollector
from . import ProviderEvent, WireFields

MESSAGE_EVENTS = {
    "message_start",
    "message_delta",
    "message_stop",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
}


logger = structlog.get_logger(__name__)


def _usage_int(usage: Any, attr: str) -> int | None:
    """Read a non-negative integer usage field; ``None`` when absent, null, or malformed.

    Usage objects allow pydantic extras, so fields the SDK does not declare yet
    (``speed``, ``output_tokens_details``) are still reachable via ``getattr``.
    """
    value = getattr(usage, attr, None) if usage is not None else None
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def _first_usage_int(attr: str, *sources: Any) -> int:
    """First source that reports ``attr``; 0 when none does."""
    for source in sources:
        value = _usage_int(source, attr)
        if value is not None:
            return value
    return 0


@register_collector
class MessagesCollector(BaseCollector):
    """Collector for Anthropic streaming events."""

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(**kwargs)
        self._start = start
        self._first_token: float | None = None
        self._output_tokens: int = 0
        self._stop_reason: str | None = None
        self.content_blocks: dict[int, dict[str, Any]] = {}
        self.content: list[dict[str, Any]] = []
        # ``message_start`` carries the request-side usage (prompt, cache breakdown,
        # ``speed``); ``message_delta`` carries the final cumulative totals. Billing
        # happens once, from whichever of the two we have by the end of the stream.
        self._start_usage: Any = None
        self._usage_recorded: bool = False

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        return isinstance(event, MessageEvent) or (
            type(event).__module__.startswith("anthropic.types.") and getattr(event, "type", None) in MESSAGE_EVENTS
        )

    @override
    def process(self, event: MessageEvent) -> Any:
        """Processes Anthropic streaming events."""
        if self._first_token is None:
            self._first_token = time.perf_counter()
        if event.type == "message_start":
            return self._handle_message_start(event)
        elif event.type == "content_block_start":
            return self._handle_content_block_start(event)
        elif event.type == "content_block_delta":
            return self._handle_content_block_delta(event)
        elif event.type == "content_block_stop":
            return self._handle_content_block_stop(event)
        elif event.type == "message_delta":
            return self._handle_message_delta(event)
        elif event.type == "message_stop":
            return None
        else:
            logger.warning("Unknown event type", anthropic_event=event)

    def _handle_message_start(self, event: MessageEvent) -> None:
        """Handle message start events with usage information."""
        self.id = event.message.id
        self.anthropic_model = event.message.model
        self.content = []
        self.content_blocks.clear()
        self._start_usage = getattr(event.message, "usage", None)

    def _handle_content_block_start(self, event: MessageEvent) -> TimbalDeltaItem | None:
        """Handle content block start events."""
        content_block_id = f"{self.id}-{event.index}"
        if event.index in self.content_blocks:
            raise ValueError("Messages content block index already in use")
        if event.content_block.type in ("tool_use", "server_tool_use"):
            # Claude normally starts with {}. Some gateways send the complete input here.
            initial = getattr(event.content_block, "input", {})
            if not isinstance(initial, dict):
                raise ValueError("Messages tool input must be an object")
            arguments = json.dumps(initial, ensure_ascii=False) if initial else ""
            self.content.append(
                {
                    "type": event.content_block.type,
                    "id": event.content_block.id,
                    "name": event.content_block.name,
                    "input": arguments,
                    "block_id": content_block_id,
                }
            )
            self.content_blocks[event.index] = self.content[-1]
            return TimbalToolUse(
                id=content_block_id,
                name=event.content_block.name,
                input=arguments,
                is_server_tool_use=event.content_block.type == "server_tool_use",
            )
        elif event.content_block.type in CustomContent.MESSAGES_ONLY:
            # Replay in the original order, without emitting opaque data to the stream.
            block = event.content_block
            raw = block.model_dump(mode="json", exclude_none=True) if hasattr(block, "model_dump") else dict(block)
            if block.type != "redacted_thinking":
                raw = {key: raw[key] for key in ("type", "tool_use_id", "content")}
            self.content.append(raw)
        elif event.content_block.type == "thinking":
            self.content.append(
                {
                    "type": "thinking",
                    "thinking": event.content_block.thinking,
                    "signature": getattr(event.content_block, "signature", None) or None,
                    "block_id": content_block_id,
                }
            )
            self.content_blocks[event.index] = self.content[-1]
            return TimbalThinking(
                id=content_block_id,
                thinking=event.content_block.thinking,
            )
        elif event.content_block.type == "text":
            self.content.append(
                {
                    "type": "text",
                    "citations": [],
                    "text": event.content_block.text or "",
                    "block_id": content_block_id,
                }
            )
            self.content_blocks[event.index] = self.content[-1]
            return TimbalText(
                id=content_block_id,
                text=event.content_block.text,
            )
        else:
            logger.warning("Unhandled content block start event", raw_content_block_start_event=event)

    def _handle_content_block_delta(self, event: MessageEvent) -> TimbalDeltaItem | None:
        """Handle content block delta events."""
        content_block = self.content_blocks.get(event.index)
        if content_block is None:
            if event.delta.type in _DELTA_FIELDS:
                raise ValueError("Messages delta without an active content block")
            return None
        if event.delta.type == "input_json_delta":
            tool_delta = event.delta.partial_json
            content_block["input"] += tool_delta
            return TimbalToolUseDelta(
                id=content_block["block_id"],
                input_delta=tool_delta,
            )
        elif event.delta.type == "text_delta":
            text_delta = event.delta.text
            content_block["text"] += text_delta
            return TimbalTextDelta(
                id=content_block["block_id"],
                text_delta=text_delta,
            )
        elif event.delta.type == "thinking_delta":
            thinking_delta = event.delta.thinking
            content_block["thinking"] += thinking_delta
            return TimbalThinkingDelta(
                id=content_block["block_id"],
                thinking_delta=thinking_delta,
            )
        elif event.delta.type == "citations_delta":
            if event.delta.citation.type == "web_search_result_location":
                content_block["citations"].append(event.delta.citation)
            else:
                logger.warning("Unhandled citation delta event", citation_delta_event=event.delta.citation)
        elif event.delta.type == "signature_delta":
            content_block["signature"] = event.delta.signature
            return None
        else:
            logger.warning("Unhandled content block delta event", raw_content_block_delta_event=event)

    def _handle_content_block_stop(self, event: MessageEvent) -> TimbalDeltaItem | None:
        """Handle content block stop events."""
        block = self.content_blocks.pop(event.index, None)
        return TimbalContentBlockStop(id=block["block_id"]) if block else None

    def _handle_message_delta(self, event: MessageEvent) -> None:
        """Handle message delta events with output usage information."""
        # Capture stop_reason from the delta event
        # Possible values: 'end_turn', 'max_tokens', 'stop_sequence', 'tool_use', 'pause_turn', 'refusal'
        if getattr(event.delta, "stop_reason", None):
            self._stop_reason = event.delta.stop_reason

        usage = getattr(event, "usage", None)
        self._output_tokens = _first_usage_int("output_tokens", usage)
        self._record_usage(delta_usage=usage)

    def _record_usage(self, *, delta_usage: Any = None) -> None:
        """Record this message's billable usage exactly once.

        Anthropic's ``usage`` is a set of *disjoint* buckets, each priced at its own rate,
        plus breakdowns that must not be billed on top of the bucket they detail:

        - ``input_tokens`` / ``cache_read_input_tokens`` / ``output_tokens`` — disjoint.
        - ``cache_creation_input_tokens`` = ``cache_creation.ephemeral_5m_input_tokens``
          + ``cache_creation.ephemeral_1h_input_tokens``. 5m writes bill at 1.25x input,
          1h writes at 2x, so the per-TTL units are emitted whenever the breakdown is
          present and reconciles; otherwise the aggregate is emitted. Never both.
          The breakdown only ships on ``message_start``; ``message_delta`` repeats the
          aggregate.
        - ``output_tokens_details.thinking_tokens`` is a *subset* of ``output_tokens``
          (already billed at the output rate) and is therefore not emitted.
        - ``server_tool_use.*_requests`` are per-call fees, emitted as-is.
        - Prompts over a catalog long-context threshold suffix every token unit
          with ``_long_context`` (Haiku 5.5: >100K across all three input buckets).
          Per-call tool fees stay unsuffixed.
        - ``usage.speed == "fast"`` (Opus fast mode, 2x) suffixes every token unit with
          ``_fast`` when the catalog prices that tier for the model.

        Called from ``message_delta`` with the final cumulative totals, or from
        ``result()`` when the stream ended without one (interrupted / cancelled): the
        prompt side is charged by Anthropic regardless, so it is billed from
        ``message_start``; output is unknown in that case and left unbilled.
        """
        if self._usage_recorded:
            return
        start_usage = self._start_usage
        if delta_usage is None and start_usage is None:
            return
        run_context = get_run_context()
        if not run_context:
            return
        self._usage_recorded = True
        billing_id = get_billing_id() or getattr(self, "anthropic_model", None)
        if not billing_id:
            return

        # Anthropic splits the prompt into disjoint uncached/read/write buckets.
        # All three count toward the long-context threshold; the TTL breakdown is
        # a subset of cache_creation_input_tokens and must not be added again.
        input_tokens = _first_usage_int("input_tokens", delta_usage, start_usage)
        cache_read_tokens = _first_usage_int("cache_read_input_tokens", delta_usage, start_usage)
        cache_creation_total = _first_usage_int("cache_creation_input_tokens", delta_usage, start_usage)
        prompt_tokens = input_tokens + cache_read_tokens + cache_creation_total
        context = LONG_CONTEXT_USAGE_SUFFIX if uses_long_context_pricing(billing_id, prompt_tokens) else ""
        speed = getattr(start_usage, "speed", None) if start_usage is not None else None
        tier = context + (service_tier_usage_suffix(billing_id, "fast") if speed == "fast" else "")

        def _emit(unit: str, value: int, *, suffix: str = tier) -> None:
            if value > 0:
                run_context.update_usage(f"{billing_id}:{unit}{suffix}", value)

        # Request side: the delta repeats these; fall back to message_start when it does not.
        _emit("input_tokens", input_tokens)
        _emit("cache_read_input_tokens", cache_read_tokens)

        breakdown = getattr(start_usage, "cache_creation", None) if start_usage is not None else None
        ephemeral_5m = _first_usage_int("ephemeral_5m_input_tokens", breakdown)
        ephemeral_1h = _first_usage_int("ephemeral_1h_input_tokens", breakdown)
        if cache_creation_total > 0 and ephemeral_5m + ephemeral_1h == cache_creation_total:
            _emit("ephemeral_5m_input_tokens", ephemeral_5m)
            _emit("ephemeral_1h_input_tokens", ephemeral_1h)
        else:
            _emit("cache_creation_input_tokens", cache_creation_total)

        # Response side: only the delta knows the final count (message_start reports a
        # placeholder of a few tokens while generation is still in flight).
        if delta_usage is not None:
            _emit("output_tokens", _first_usage_int("output_tokens", delta_usage))

        server_tool_use = getattr(delta_usage, "server_tool_use", None) if delta_usage is not None else None
        if server_tool_use is None and start_usage is not None:
            server_tool_use = getattr(start_usage, "server_tool_use", None)
        if hasattr(server_tool_use, "model_dump"):
            server_tool_use = server_tool_use.model_dump()
        if isinstance(server_tool_use, dict):
            for name, value in server_tool_use.items():
                if name.endswith("_requests") and isinstance(value, int) and not isinstance(value, bool):
                    _emit(name, value, suffix="")

    @override
    def result(self) -> Message:
        """Returns structured Anthropic response."""
        # Stream ended without a ``message_delta`` (interrupted / cancelled): Anthropic
        # still charges the prompt, so bill what ``message_start`` reported.
        self._record_usage()

        run_context = get_run_context()
        if run_context:
            if self._first_token:
                span = run_context.current_span()
                ttft = self._first_token - self._start
                span.metadata["ttft"] = ttft
                tps = self._output_tokens / (time.perf_counter() - self._first_token)
                span.metadata["tps"] = tps

        content = []
        for content_block in self.content:
            if content_block["type"] == "tool_use":
                # A cut-off tool header must not become a call with default arguments.
                if self._stop_reason == "max_tokens" and not content_block["input"].strip():
                    raise ValueError("Messages stream stopped before the tool arguments arrived")
                content.append(
                    ToolUseContent(
                        id=content_block["id"],
                        name=content_block["name"],
                        input=content_block["input"],
                    )
                )
            elif content_block["type"] == "server_tool_use":
                content.append(
                    ToolUseContent(
                        id=content_block["id"],
                        name=content_block["name"],
                        input=content_block["input"],
                        is_server_tool_use=True,
                    )
                )
            elif content_block["type"] in CustomContent.MESSAGES_ONLY:
                content.append(CustomContent(value=content_block))
            elif content_block["type"] == "thinking":
                content.append(
                    ThinkingContent(thinking=content_block["thinking"], signature=content_block.get("signature"))
                )
            elif content_block["type"] == "text":
                text = content_block["text"]
                # TODO Make an effort to deduplicate these
                for citation in content_block["citations"]:
                    domain = urlparse(citation.url).netloc
                    domain = domain.removeprefix("www.")
                    text += f" [[{domain}]({citation.url})]"
                if not text:
                    continue
                if len(content) > 0 and isinstance(content[-1], TextContent):
                    content[-1].text += text
                else:
                    content.append(TextContent(text=text))
            else:
                # Unreachable
                raise AssertionError(f"Unknown content block type: {content_block['type']}")

        return Message(role="assistant", content=content, stop_reason=self._stop_reason)


class _MessageChunk(WireFields, total=False):
    type: str
    index: int
    delta: dict
    content_block: dict


_DELTA_FIELDS = {
    "text_delta": "text",
    "input_json_delta": "partial_json",
    "thinking_delta": "thinking",
    "signature_delta": "signature",
}


class MessageEvent(ProviderEvent):
    __slots__ = ()
    collector = MessagesCollector
    decoder = TypeAdapter(_MessageChunk)

    @classmethod
    def decode(cls, event, kind):
        if kind not in MESSAGE_EVENTS:
            return None, False
        if kind.startswith("content_block_") and "index" not in event:
            raise ValueError(f"Missing index in {kind}")
        if kind == "content_block_start":
            block = event.get("content_block", {})
            if not isinstance(block.get("type"), str):
                raise ValueError("Missing content block type")
            if block["type"] == "redacted_thinking" and not isinstance(block.get("data"), str):
                raise ValueError("Missing redacted thinking data")
            if block["type"] in ("tool_use", "server_tool_use") and not all(
                isinstance(block.get(key), str) and block[key] for key in ("id", "name")
            ):
                raise ValueError("Incomplete tool use header")
        if kind == "content_block_delta":
            delta = event.get("delta", {})
            if not isinstance(delta.get("type"), str):
                raise ValueError("Missing content block delta type")
            field = _DELTA_FIELDS.get(delta["type"])
            if field and not isinstance(delta.get(field), str):
                raise ValueError("Invalid content_block_delta fragment")
        event.setdefault("type", kind)
        return cls(event), kind == "message_stop"
