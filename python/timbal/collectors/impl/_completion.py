from collections import deque
from typing import Any

from ...core.models import (
    CACHE_WRITE_12H_USAGE_SUFFIX,
    LONG_CONTEXT_USAGE_SUFFIX,
    _catalog_entry,
    has_cache_write_pricing,
    service_tier_usage_suffix,
    uses_long_context_pricing,
)
from ...state import RunContext, get_run_context
from ..base import BaseCollector


class CompletionCollector(BaseCollector):
    """One Chat Completions or Responses chunk can produce several Timbal items."""

    def __init__(self, start: float, **kwargs: Any):
        super().__init__(**kwargs)
        self._start = start
        self._pending_stream_items: deque[Any] = deque()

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

    @staticmethod
    def _is_parameterless_tool(name: str) -> bool:
        """Only an explicitly empty schema rules out missing argument fragments."""
        context = get_run_context()
        params = context.current_span().input if context else None
        tools = params.get("tools") if isinstance(params, dict) else None
        return any(
            tool.name == name and tool.format_params_model_schema().get("properties") == {} for tool in tools or ()
        )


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


def _usage_field(obj: Any, attr: str) -> Any:
    """Read native event dictionaries and SDK objects, including untyped extras."""
    return obj.get(attr) if isinstance(obj, dict) else getattr(obj, attr, None)


def _optional_int(obj: Any, attr: str) -> int:
    """Read a non-negative optional integer, tolerating malformed provider extras."""
    value = _usage_field(obj, attr)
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


def _extended_cache_writes(billing_id: str, details: Any, writes: int) -> int:
    """Use the default write rate unless both lifetime counts reconcile with the aggregate."""
    if not writes or (_catalog_entry(billing_id) or {}).get("cache_write_12h_price") is None:
        return 0
    breakdown = _usage_field(details, "cache_write_tokens_details")
    writes_30m = _usage_field(breakdown, "ttl_30m_tokens")
    writes_12h = _usage_field(breakdown, "ttl_12h_tokens")
    if type(writes_30m) is not int or type(writes_12h) is not int:
        return 0
    if writes_30m < 0 or writes_12h < 0 or writes_30m + writes_12h != writes:
        return 0
    return writes_12h


def _record_input_usage(run_context: RunContext, billing_id: str, tier: str, remaining: int, details: Any) -> None:
    """Split Chat and Responses input into disjoint billing units at the request's tier."""
    record = run_context.update_usage
    cached = _bounded_usage_detail(details, "cached_tokens", remaining)
    if cached:
        remaining -= cached
        record(f"{billing_id}:input_cached_tokens{tier}", cached)

    # Leave writes at the ordinary input rate when no cache-write price is published.
    if has_cache_write_pricing(billing_id):
        writes = _bounded_usage_detail(details, "cache_write_tokens", remaining)
        remaining -= writes
        extended = _extended_cache_writes(billing_id, details, writes)
        if extended:
            record(f"{billing_id}:input_cache_write_tokens{CACHE_WRITE_12H_USAGE_SUFFIX}{tier}", extended)
            writes -= extended
        if writes:
            record(f"{billing_id}:input_cache_write_tokens{tier}", writes)

    audio = _bounded_usage_detail(details, "audio_tokens", remaining)
    if audio:
        remaining -= audio
        audio_tier = tier if (_catalog_entry(billing_id) or {}).get("audio_input_price") is not None else ""
        record(f"{billing_id}:input_audio_tokens{audio_tier}", audio)
    record(f"{billing_id}:input_text_tokens{tier}", remaining)
