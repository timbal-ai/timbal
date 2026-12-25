"""Classify Timbal HTTP errors and any SDK exceptions raised by user code.

Do not import provider libraries just to classify exceptions. Only modules
already loaded by this process can have produced the exception.
"""

import sys


def provider_error_classes() -> dict[str, tuple[type, ...]]:
    """Build fresh tuples so later imports in a fallback chain are recognized."""
    modules = [
        sys.modules[name]
        for name in ("timbal.core.llm.http_transport", "openai", "anthropic")
        if sys.modules.get(name) is not None
    ]
    return {
        "rate_limit": tuple(m.RateLimitError for m in modules),
        "timeout": tuple(m.APITimeoutError for m in modules),
        "connection": tuple(m.APIConnectionError for m in modules),
        "status": tuple(m.APIStatusError for m in modules),
    }


def retryable_http_status(exc: BaseException, *, rate_limited: bool = False) -> bool:
    """Match the provider clients' HTTP retry hints within Timbal's retry budget."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    hint = headers.get("x-should-retry") if headers else None
    if hint in ("true", "false"):
        return hint == "true"
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(response, "status_code", None)
    return rate_limited or status in (408, 409, 429) or (isinstance(status, int) and 500 <= status < 600)
