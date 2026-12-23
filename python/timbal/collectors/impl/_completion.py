from collections import deque
from typing import Any

from ...core.models import (
    LONG_CONTEXT_USAGE_SUFFIX,
    has_cache_write_pricing,
    service_tier_usage_suffix,
    uses_long_context_pricing,
)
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
