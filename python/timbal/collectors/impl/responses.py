from __future__ import annotations

import json
import time
from typing import Any, Literal, NotRequired

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

import structlog
from pydantic import TypeAdapter
from uuid_extensions import uuid7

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
from ..harmony_leak import LEAKED_TOOL_CALL_UNRECOVERED, contains_leak, leak_state, parse_leaked_tool_calls
from . import ProviderEvent, WireFields
from ._completion import (
    CompletionCollector,
    _bounded_usage_detail,
    _optional_int,
    _record_input_usage,
    _usage_tier_suffix,
)

logger = structlog.get_logger(__name__)


def _is_first_output_event(event: Any) -> bool:
    """A Responses event that carries model output: text, reasoning, or a tool call."""
    if event.type in _TEXT_DELTAS or event.type == "response.custom_tool_call_input.delta":
        return bool(event.delta)
    if event.type == "response.output_item.added":
        return event.item.type in {"function_call", "web_search_call", "custom_tool_call"}
    if event.type == "response.output_item.done":
        return event.item.type == "function_call"
    if event.type == "response.content_part.added":
        return event.part.type == "output_text" and bool(event.part.text)
    return False


def _check_arguments(expected: str, actual: str) -> None:
    """Allow equivalent JSON with different spacing or key order."""
    if expected == actual:
        return
    if json.dumps(json.loads(expected), sort_keys=True) != json.dumps(json.loads(actual), sort_keys=True):
        raise ValueError("Conflicting Responses function call arguments")


@register_collector
class ResponseCollector(CompletionCollector):
    """Collector for OpenAI responses streaming events."""

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(start, **kwargs)
        self.model = ""
        self._first_token: float | None = None
        self._output_tokens: int = 0
        self._stop_reason: str | None = None
        self._refusals: dict[str, str] = {}
        self.content_blocks: set[str] = set()
        self.content: dict[str, dict[str, Any]] = {}
        # Replay and execution use call_id. A gateway can change the stream item ID on .done.
        self._function_items: dict[str, str] = {}
        self._pending_arguments: list[ResponseEvent] = []
        # `phase` per message item id (`commentary` / `final_answer`), from the
        # item's `.added` / `.done`; the text block is keyed by the same id.
        self._message_phase: dict[str, str | None] = {}
        # Once a text block is a leaked tool call, every later text block of this
        # response is the model narrating work that never ran ("Invoice Triage is
        # built…"). It is neither streamed nor kept; the real answer comes after
        # the recovered call has actually run.
        self._leak_seen: bool = False

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        return isinstance(event, ResponseEvent) or (
            type(event).__module__.startswith("openai.types.")
            and str(getattr(event, "type", "")).startswith("response.")
        )

    @override
    def process(self, event: ResponseEvent) -> Any:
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
            case "response.content_part.done" if event.part.type == "refusal":
                return self._refusal(event.item_id, event.part.refusal, final=True)
            case "response.refusal.delta":
                return self._refusal(event.item_id, event.delta)
            case "response.refusal.done":
                return self._refusal(event.item_id, event.refusal, final=True)
            case "response.output_text.delta":
                return self._append_text(event.item_id, event.delta)
            case "response.function_call_arguments.delta" | "response.function_call_arguments.done":
                if event.item_id not in self.content:
                    # The header may be missing, late or under a different item ID.
                    self._pending_arguments.append(event)
                    return None
                if event.type == "response.function_call_arguments.delta":
                    return self._handle_function_call_arguments_delta(event)
                return self._finish_function_call(event.item_id, event, event.arguments)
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

    def _handle_created(self, event: ResponseEvent) -> None:
        """Handle created events from OpenAI."""
        self.model = getattr(getattr(event, "response", None), "model", None) or self.model

    def _usage_billing_id(self) -> str:
        return get_billing_id() or self.model

    def _handle_output_item_added(self, event: ResponseEvent) -> Any:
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
            return self._start_function_call(event.item, self._resolve_arguments(event, event.item.id) or "")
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

    def _handle_content_part_added(self, event: ResponseEvent) -> None:
        """Handle content part added events from OpenAI.

        The text block is *held* until its first characters show whether it is prose
        or a leaked tool call (`` to=functions.…``, see ``harmony_leak``). Prose is
        released as one ``Text`` carrying what accumulated meanwhile; a leak is never
        streamed — it is recovered as a tool call in ``result()``.
        """
        if event.part.type == "refusal":
            return self._refusal(event.item_id, event.part.refusal)
        if event.part.type == "output_text":
            return self._start_text(event.item_id, event.part.text)
        logger.warning("Unhandled content part added event", response_content_part_added_event=event)

    def _start_text(self, item_id: str, text: str):
        # A message can have several output_text parts. They share one stream block.
        if item_id in self.content:
            return self._append_text(item_id, text) if text else None
        self.content[item_id] = {
            "type": "text",
            "citations": [],
            "text": text,
            "phase": self._message_phase.get(item_id),
            "held": True,
            "leak": False,
        }
        return self._release_text_if_decided(item_id)

    def _refusal(self, item_id: str, text: str, *, final: bool = False):
        # Keep refusals out of the tool-call recovery parser, even if they quote a call.
        previous = self._refusals.get(item_id, "")
        if final:
            if not text.startswith(previous):
                raise ValueError("Refusal does not match streamed text")
            text = text.removeprefix(previous)
        self._refusals[item_id] = previous + text
        if not text:
            return None
        if item_id in self.content_blocks:
            return TimbalTextDelta(id=item_id, text_delta=text)
        self.content_blocks.add(item_id)
        return TimbalText(id=item_id, text=text)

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

    def _append_text(self, item_id: str, text: str):
        entry = self.content.get(item_id)
        if entry is None:
            return self._start_text(item_id, text)
        entry["text"] += text
        if entry.get("held"):
            return self._release_text_if_decided(item_id)
        if entry.get("leak") or entry.get("after_leak"):
            return None
        assert item_id in self.content_blocks, "Text delta event without content block start event"
        return TimbalTextDelta(id=item_id, text_delta=text)

    def _handle_output_text_annotation_added(self, event: ResponseEvent) -> None:
        """Handle output text annotation added events from OpenAI."""
        self.content[event.item_id]["citations"].append(event.annotation)

    def _start_function_call(self, item: Any, arguments: str) -> TimbalToolUse:
        if item.id in self.content or item.call_id in self._function_items:
            raise ValueError("Duplicate Responses function call item")
        self._function_items[item.call_id] = item.id
        self.content[item.id] = {
            "type": "tool_use",
            "id": item.call_id,
            "name": item.name,
            "input": arguments,
            "namespace": getattr(item, "namespace", None),
        }
        self.content_blocks.add(item.id)
        return TimbalToolUse(id=item.id, name=item.name, input=arguments, is_server_tool_use=False)

    def _handle_function_call_arguments_delta(self, event: ResponseEvent) -> TimbalToolUseDelta:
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

    def _resolve_arguments(self, event: ResponseEvent, item_id: str) -> str | None:
        """Reconcile fragments and final arguments received before the item header."""
        item = event.item
        arguments = getattr(item, "arguments", None)
        if not self._pending_arguments:
            return arguments
        header = self.content.get(item_id, {})
        call_id = getattr(item, "call_id", None) or header.get("id")
        name = getattr(item, "name", None) or header.get("name")
        index = getattr(event, "output_index", None)
        remaining = []
        fragments = []
        for pending in self._pending_arguments:
            pending_id = getattr(pending, "call_id", None)
            pending_name = getattr(pending, "name", None)
            # A renamed item can still share a call ID or output index. Never
            # borrow arguments already bound to another open call.
            same_item = pending.item_id in (item_id, getattr(item, "id", None))
            same_call = call_id and call_id == pending_id
            same_index = index is not None and index == getattr(pending, "output_index", None)
            renamed = pending.item_id not in self.content and (same_call or same_index)
            if not (same_item or renamed):
                remaining.append(pending)
                continue
            if (pending_name and pending_name != name) or (pending_id and pending_id != call_id):
                raise ValueError("Conflicting Responses function call identity")
            if pending.type == "response.function_call_arguments.delta":
                fragments.append(pending.delta)
                continue
            if arguments and pending.arguments:
                _check_arguments(arguments, pending.arguments)
            arguments = arguments or pending.arguments
        self._pending_arguments = remaining
        if fragments:
            prefix = "".join(fragments)
            if arguments and not arguments.startswith(prefix):
                _check_arguments(prefix, arguments)
            return arguments or prefix
        return arguments

    def _finish_function_call(self, item_id: str, final: Any, arguments: str | None) -> TimbalToolUseDelta | None:
        """Check both done events against the call that was shown to the client."""
        call = self.content[item_id]
        name = getattr(final, "name", None)
        call_id = getattr(final, "call_id", None)
        if (name and name != call["name"]) or (call_id and call_id != call["id"]):
            raise ValueError("Conflicting Responses function call identity")
        if namespace := getattr(final, "namespace", None):
            call["namespace"] = namespace
        if getattr(final, "status", None) == "incomplete":
            call["incomplete"] = True
        if not arguments:
            return
        if not call["input"]:
            # Some gateways omit every argument delta. Publish the missing input once.
            if item_id not in self.content_blocks:
                raise ValueError("Responses arguments arrived after the function call closed")
            call["input"] = arguments
            return TimbalToolUseDelta(id=item_id, input_delta=arguments)
        _check_arguments(call["input"], arguments)

    def _reasoning_entry(self, item: ResponseEvent | None = None, item_id: str | None = None) -> dict[str, Any]:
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
            summary = "\n\n".join(
                part.text for part in (getattr(item, "summary", None) or []) if getattr(part, "text", "")
            )
            if summary:
                entry["thinking"] = summary
        return entry

    def _handle_reasoning_summary_part_added(self, event: ResponseEvent) -> None:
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

    def _handle_reasoning_summary_text_delta(self, event: ResponseEvent) -> None:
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

    def _handle_reasoning_text_delta(self, event: ResponseEvent) -> None:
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

    def _handle_output_item_done(self, event: ResponseEvent) -> Any:
        """Handle output item done events from OpenAI."""
        if getattr(event.item, "type", None) in CustomContent.OPENAI_ITEMS:
            # Keep hosted search items for replay and convert a completed picture to a persistable File.
            item = event.item
            # Hosted search can explicitly return call_id=null. Preserve it on replay.
            value = item.model_dump(mode="json", exclude_unset=True) if hasattr(item, "model_dump") else dict(item)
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
            entry = self.content.get(content_block_id)
            if not entry or not entry["text"]:
                # Some gateways send the text or refusal only on the completed message.
                parts = getattr(event.item, "content", None) or ()
                for part in parts:
                    if part.type == "refusal":
                        released = self._refusal(content_block_id, part.refusal, final=True)
                        break
                else:
                    text = "".join(part.text for part in parts if part.type == "output_text")
                    if text:
                        released = self._start_text(content_block_id, text)
            if released is None and content_block_id in self.content:
                # A block still held at the end (too short to decide) is prose.
                released = self._release_text_if_decided(content_block_id, force=True)
            if content_block_id in self.content_blocks:
                return self._emit_stream_items([released, TimbalContentBlockStop(id=content_block_id)])
            return None
        elif event.item.type == "function_call":
            return self._handle_function_call_done(event)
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

    def _handle_function_call_done(self, event: ResponseEvent) -> Any:
        item = event.item
        reported_id = getattr(item, "id", None)
        call_id = getattr(item, "call_id", None)
        item_id = reported_id if reported_id in self.content else self._function_items.get(call_id, reported_id)
        args = self._resolve_arguments(event, item_id)
        if item_id in self.content:
            update = self._finish_function_call(item_id, item, args)
        else:
            # A gateway may send the whole call in .done without a preceding .added.
            if (
                not item_id
                or not call_id
                or not getattr(item, "name", None)
                or getattr(item, "status", None) not in (None, "completed")
                or not isinstance(args, str)
                or (not args.strip() and not self._is_parameterless_tool(item.name))
            ):
                raise ValueError("Incomplete function call in Responses output_item.done")
            update = self._start_function_call(item, args)
        if item_id not in self.content_blocks:
            return None
        self.content_blocks.remove(item_id)
        stop = TimbalContentBlockStop(id=item_id)
        return self._emit_stream_items([update, stop]) if update else stop

    def _handle_completed(self, event: ResponseEvent) -> None:
        """Handle completed events from OpenAI."""
        # Capture stop reason from the response
        # status can be: 'completed', 'failed', 'in_progress', 'cancelled', 'queued', 'incomplete'
        # incomplete_details.reason can be: 'max_output_tokens', 'content_filter'
        status = getattr(event.response, "status", None) or event.type.removeprefix("response.")
        if status == "incomplete" and getattr(event.response, "incomplete_details", None):
            self._stop_reason = event.response.incomplete_details.reason  # 'max_output_tokens' or 'content_filter'
        else:
            self._stop_reason = status

        self.model = self.model or getattr(event.response, "model", None) or ""
        usage = getattr(event.response, "usage", None)
        if usage is None:
            return
        raw_input = _optional_int(usage, "input_tokens")
        raw_output = _optional_int(usage, "output_tokens")
        if raw_input is None or raw_output is None:
            return
        total_tokens = _optional_int(usage, "total_tokens") or 0
        run_context = get_run_context()
        billing_id = self._usage_billing_id()
        # Long-context tier is decided on the raw prompt size (cache hits included)
        # and applies to every token bucket of this request.
        tier = _usage_tier_suffix(billing_id, raw_input, getattr(event.response, "service_tier", None))

        _record_input_usage(run_context, billing_id, tier, raw_input, getattr(usage, "input_tokens_details", None))

        # See `_handle_usage` in ChatCompletionCollector: collapse all
        # billed-as-output tokens (visible + reasoning + hidden thinking)
        # into a single bucket via `total - raw_input`.
        output_tokens = max(total_tokens - raw_input, raw_output) if total_tokens > 0 else raw_output
        self._output_tokens += output_tokens
        output_audio_tokens = _bounded_usage_detail(
            getattr(usage, "output_tokens_details", None), "audio_tokens", output_tokens
        )
        if output_audio_tokens:
            output_tokens -= output_audio_tokens
            run_context.update_usage(f"{billing_id}:output_audio_tokens", output_audio_tokens)
        run_context.update_usage(f"{billing_id}:output_text_tokens{tier}", output_tokens)

    @override
    def result(self) -> Message:
        """Returns structured OpenAI response."""
        if self._pending_arguments:
            raise ValueError("Responses function arguments missing a matching call")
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
            # A refusal keeps reasoning for replay but cannot dispatch or recover tools.
            if self._refusals and content_block["type"] != "thinking":
                continue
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
                        logger.warning(
                            "Leaked tool-call text alongside structured tool calls; dropped",
                            names=[n for n, _ in calls],
                            text=text[:300],
                        )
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
            logger.warning(
                "Recovered tool calls from leaked assistant text", count=recovered, model=getattr(self, "model", None)
            )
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
                logger.warning(
                    "Leaked tool call with no recoverable arguments; turn needs a retry",
                    model=getattr(self, "model", None),
                )
                get_run_context().update_usage("unrecovered_tool_call_leaks", 1)

        if self._refusals:
            content.extend(TextContent(text=text) for text in self._refusals.values())
        if any(isinstance(c, ThinkingContent) and c.encrypted_content for c in content):
            metadata = {**(metadata or {}), "reasoning_model": self.model}
        stop_reason = "refusal" if self._refusals else self._stop_reason
        return Message(role="assistant", content=content, stop_reason=stop_reason, metadata=metadata)


class _Item(WireFields, total=False):
    type: str
    id: str
    call_id: str
    name: str
    arguments: str | None


class _HostedSearchItem(WireFields):
    """Server-side search carries structured arguments and may have no client call ID."""

    type: Literal["tool_search_call", "tool_search_output"]
    id: str
    call_id: NotRequired[str | None]
    arguments: NotRequired[dict[str, Any]]


class _ResponseChunk(WireFields, total=False):
    item: _Item | _HostedSearchItem
    type: str
    item_id: str
    output_index: int
    content_index: int
    sequence_number: int
    refusal: str


_TEXT_DELTAS = {
    "response.output_text.delta",
    "response.refusal.delta",
    "response.reasoning_text.delta",
    "response.reasoning_summary_text.delta",
    "response.function_call_arguments.delta",
}


class ResponseEvent(ProviderEvent):
    __slots__ = ()
    collector = ResponseCollector
    decoder = TypeAdapter(_ResponseChunk)

    @classmethod
    def decode(cls, event, kind):
        if not kind.startswith("response."):
            return None, False
        if kind in _TEXT_DELTAS and (not event.get("item_id") or not isinstance(event.get("delta"), str)):
            raise ValueError(f"Invalid {kind} fragment")
        if kind == "response.output_item.added":
            item = event.get("item", {})
            if item.get("type") == "function_call" and not all(item.get(k) for k in ("id", "call_id", "name")):
                raise ValueError("Incomplete function call header")
        if kind == "response.refusal.done" and (not event.get("item_id") or "refusal" not in event):
            raise ValueError("Invalid response.refusal.done fragment")
        if kind == "response.function_call_arguments.done" and not isinstance(event.get("arguments"), str):
            raise ValueError("Invalid function arguments")
        event.setdefault("type", kind)
        return cls(event), kind in ("response.completed", "response.incomplete")
