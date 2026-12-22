"""Anthropic Messages API request adapter (anthropic)."""

import re
from collections.abc import AsyncIterator, Callable, Collection
from typing import TYPE_CHECKING, Any

from ...types.message import Message
from ...utils import transform_schema
from .prompt_cache import SystemPrompt, anthropic_system_param

if TYPE_CHECKING:
    from pydantic import BaseModel

    from ..runnable import Runnable


# Claude models whose API rejects non-default sampling parameters with a 400 (Opus 4.7+, the Opus/Sonnet/Haiku 5
# generations, Fable and Mythos). Anthropic's model docs say to omit `temperature`, `top_p` and `top_k` for them.
_NO_SAMPLING_PARAMS = re.compile(r"^claude-(?:(?:fable|mythos)-|opus-(?:4-[78]|5)|sonnet-5|haiku-5)")


def rejects_temperature(model_name: str) -> bool:
    """Whether the Anthropic API rejects a ``temperature`` value for this model (dated ids included)."""
    return _NO_SAMPLING_PARAMS.match(model_name) is not None


ANTHROPIC_TOOL_SEARCH_TYPE = "tool_search_tool_bm25_20251119"
ANTHROPIC_TOOL_SEARCH_NAME = "tool_search_tool_bm25"


def _drop_stale_tool_references(messages: list[dict[str, Any]], offered: set[str]) -> list[dict[str, Any]]:
    """Drop past tool-search references to tools this request doesn't offer.

    The API expands every ``tool_reference`` it is sent and rejects one with no definition in
    ``tools`` (HTTP 400). A tool found earlier can be gone now: a narrower ``tool_policy``, a
    forced tool-less final call, the denial breaker. Replaces only the blocks it changes (the
    content lists are fresh per request), so memory keeps the verbatim result, and a request
    whose tools still cover every reference is sent byte-identical.
    """
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, block in enumerate(content):
            if not isinstance(block, dict) or block.get("type") != "tool_search_tool_result":
                continue
            result = block.get("content")
            references = result.get("tool_references") if isinstance(result, dict) else None
            if not references:
                continue
            kept = [ref for ref in references if ref.get("tool_name") in offered]
            if len(kept) != len(references):
                content[index] = {**block, "content": {**result, "tool_references": kept}}
    return messages


def _system_cache_control(request: dict[str, Any], system_prompt: str | SystemPrompt | None) -> dict[str, Any] | None:
    """Check tool TTLs against automatic caching and choose a marker for a split system prompt."""
    marker = request.get("cache_control")
    if not marker:
        return None
    one_hour = marker.get("ttl") == "1h"
    split = (
        "system" not in request
        and isinstance(system_prompt, SystemPrompt)
        and bool(system_prompt.static and system_prompt.dynamic)
    )
    if not split and not one_hour:
        return None

    count = 0
    for tool in request.get("tools") or ():
        earlier = tool.get("cache_control")
        if earlier is not None:
            # Tools precede both the system and the automatic breakpoint at the end of the request.
            # Omitting our system marker cannot repair conflicting caller-supplied TTLs.
            if one_hour and earlier.get("ttl") != "1h":
                raise ValueError(
                    "Anthropic's one-hour automatic cache cannot follow a five-minute tool breakpoint. "
                    "Set the tool's cache_control.ttl to '1h' or use '5m' for the request."
                )
            count += 1
    # Automatic caching already reserves one of the four slots.
    if not split or count >= 3:
        return None
    messages = request["messages"]
    if not isinstance(messages, (list, tuple)):
        return None  # Scanning a one-shot SDK iterable would consume the caller's messages.
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        if not isinstance(content, (list, tuple)):
            return None
        for block in content:
            if not isinstance(block, dict):
                return None  # The SDK also accepts its native content objects.
            later = block.get("cache_control")
            if later is not None:
                # The system comes before messages. A five-minute write cannot precede a one-hour write.
                if later.get("ttl") == "1h" and not one_hour:
                    return None
                count += 1
    return marker if count < 3 else None


def prepare_messages_request(
    *,
    client: Any,
    model_name: str,
    request_headers: dict[str, str],
    system_prompt: str | SystemPrompt | None,
    messages: list[Message],
    tools: "list[Runnable] | None",
    max_tokens: int | None,
    temperature: float | None,
    output_model: "type[BaseModel] | None",
    provider_params: dict[str, Any],
    deferred_tools: "Collection[str] | None" = None,
) -> tuple[Callable[[], AsyncIterator[Any]], str]:
    """Build the Messages API kwargs and return (create_stream, context_label).

    ``deferred_tools``: names sent with ``defer_loading`` behind Anthropic's own
    tool search (``Agent.tool_search``), which is added to the tools when any are.
    """
    serialized = (message.to_anthropic_input() for message in messages)
    anthropic_kwargs = {
        "model": model_name,
        "messages": [item for item in serialized if item["content"]],
        "max_tokens": max_tokens,
        "stream": True,
    }

    if tools:
        if not deferred_tools:
            anthropic_tools = [tool.anthropic_schema for tool in tools]
        else:
            deferred = set(deferred_tools)
            anthropic_tools = [
                {**tool.anthropic_schema, "defer_loading": True} if tool.name in deferred else tool.anthropic_schema
                for tool in tools
            ]
            if deferred.intersection(tool.name for tool in tools):
                anthropic_tools.append({"type": ANTHROPIC_TOOL_SEARCH_TYPE, "name": ANTHROPIC_TOOL_SEARCH_NAME})
        if anthropic_tools:
            anthropic_kwargs["tools"] = anthropic_tools

    # Deterministic callers (LLM judges pin temperature=0.0) would 400 on these models, so the value is dropped
    # for them. Sending it anyway via ``model_params={"temperature": ...}`` still reaches the API unchanged.
    if temperature is not None and not rejects_temperature(model_name):
        anthropic_kwargs["temperature"] = temperature

    # Server-side automatic prompt caching (anthropic SDK >= 0.83): the API
    # places a breakpoint on the last cacheable block and advances it as the
    # conversation grows. Cache-read rates and minimum cacheable prefix lengths
    # vary by model; short prefixes are simply not cached, so this is
    # safe to default on. Opt out with model_params={"cache_control": None}.
    anthropic_kwargs["cache_control"] = {"type": "ephemeral"}

    # provider_params may carry provider-native (server-side) tool defs, e.g.
    # {"type": "web_search_20250305", ...}. Merge them with the client tools
    # instead of letting dict.update clobber the generated list.
    provider_params = dict(provider_params)
    extra_tools = provider_params.pop("tools", None)
    # Caller headers (e.g. `anthropic-beta: fast-mode-2026-02-01` for `speed: "fast"`)
    # are merged under Timbal's own tracing headers instead of colliding with them.
    extra_headers = {**(provider_params.pop("extra_headers", None) or {}), **request_headers}
    anthropic_kwargs.update(provider_params)
    if extra_tools:
        anthropic_kwargs["tools"] = [*anthropic_kwargs.get("tools", []), *extra_tools]
    if anthropic_kwargs.get("cache_control") is None:
        anthropic_kwargs.pop("cache_control", None)
    # After provider_params, so an override TTL is the breakpoint's TTL too and
    # cache_control=None stays a full opt-out (no block marker either).
    # The SDK merges extra_body last. Validate the TTLs that the provider will actually receive.
    effective = anthropic_kwargs | (provider_params.get("extra_body") or {})
    marker = _system_cache_control(effective, system_prompt)
    if "system" not in effective:
        system = anthropic_system_param(system_prompt, marker)
        if system is not None:
            anthropic_kwargs["system"] = system
    _drop_stale_tool_references(
        anthropic_kwargs["messages"], {tool.get("name") for tool in anthropic_kwargs.get("tools") or ()}
    )

    async def _create_stream():
        if output_model is not None:
            anthropic_kwargs["output_config"] = {
                **anthropic_kwargs.get("output_config", {}),
                "format": {
                    "type": "json_schema",
                    "schema": transform_schema(output_model),
                },
            }
        res = await client.messages.create(extra_headers=extra_headers, **anthropic_kwargs)
        try:
            async for chunk in res:
                yield chunk
        finally:
            if hasattr(res, "aclose"):
                await res.aclose()

    return _create_stream, "Anthropic"
