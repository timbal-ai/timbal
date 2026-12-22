"""Cached HTTPX clients, platform proxy fallback and warmup."""

import asyncio
import os
import ssl
import time
from types import SimpleNamespace
from typing import Any

import structlog

from ...errors import APIKeyNotFoundError
from .registry import _PROVIDERS, _ProviderConfig

logger = structlog.get_logger("timbal.core.llm")

# HTTPX connections and their locks belong to the loop that opened them.
# Reusing clients preserves the underlying httpx connection pool, avoiding a
# fresh TCP+TLS handshake on every LLM call (~200-300ms saved per request).
# Per-request tracing headers (run_id, call_id) are passed via extra_headers
# on each individual .create() call instead.
# On a cold async lookup, recheck after awaiting trust loading. Pool creation
# and insertion have no intervening await, so concurrent callers on the same
# loop never open duplicate clients for a key.
_ClientKey = tuple[type, str, str | None, str, bool]
_CLIENT_CACHE: dict[tuple[asyncio.AbstractEventLoop | None, *_ClientKey], Any] = {}

# Shared httpx client for async file loading. Reused across LLM calls to
# preserve connection pools to file origins (CDNs, S3, etc.). Lazy-initialized
# on first use — never created if the conversation has no files.
# Loop-aware: httpx.AsyncClient is bound to the event loop at creation time.
# When the loop changes (e.g. between pytest-asyncio tests with per-function
# loop scope), the old client becomes unusable ("Event loop is closed").
# We detect this and transparently recreate the client.
_FILE_CLIENT: Any = None
_FILE_CLIENT_LOOP: Any = None


def _get_file_client() -> Any:
    global _FILE_CLIENT, _FILE_CLIENT_LOOP
    loop = asyncio.get_running_loop()
    if _FILE_CLIENT is not None and (_FILE_CLIENT.is_closed or _FILE_CLIENT_LOOP is not loop):
        _FILE_CLIENT = None
    if _FILE_CLIENT is None:
        import httpx

        _FILE_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
        _FILE_CLIENT_LOOP = loop
    return _FILE_CLIENT


def _get_client(
    cls: type,
    api_key: str,
    base_url: str | None,
    provider: str,
    platform_proxy: bool = False,
    *,
    verify: ssl.SSLContext | None = None,
) -> Any:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # Synchronous construction before a loop starts.
        loop = None
    cache_key = (loop, cls, api_key, base_url, provider, platform_proxy)
    if cache_key not in _CLIENT_CACHE:
        # Forget closed asyncio.run() loops on a miss. A transport cannot
        # be closed from a different event loop.
        for key in list(_CLIENT_CACHE):
            if key[0] is not None and key[0].is_closed():
                _CLIENT_CACHE.pop(key, None)
        kwargs: dict[str, Any] = {"api_key": api_key, "default_headers": {"x-provider": provider}}
        if verify is not None:
            kwargs["verify"] = verify
        if base_url:
            kwargs["base_url"] = base_url
        _CLIENT_CACHE[cache_key] = cls(**kwargs)
    return _CLIENT_CACHE[cache_key]


async def close_idle_clients(idle_seconds: float) -> None:
    """Retire unused pools, including those for credentials that no longer receive traffic."""
    cutoff = time.monotonic() - idle_seconds
    loop = asyncio.get_running_loop()
    for key, client in list(_CLIENT_CACHE.items()):
        # Another cleanup can run while a previous pool is closing. Check
        # identity and remove before awaiting so a new caller gets a fresh pool.
        if key[0] is not loop or _CLIENT_CACHE.get(key) is not client:
            continue
        try:
            if client.users or client.idle_since > cutoff:
                await client.close_idle_pools(cutoff)
                continue
            del _CLIENT_CACHE[key]
            client.retired = True
            await client.close()
        except Exception as exc:
            logger.warning("llm_pool_close_failed", error_type=type(exc).__name__)


def _client_key(
    provider: str,
    config: _ProviderConfig,
    api_key: str | None,
    base_url: str | None,
    run_context: Any,
) -> tuple[_ClientKey, str | None]:
    """Resolve provider credentials and routing before constructing a transport."""
    platform_proxy = False
    if not api_key and not config.platform_only:
        api_key = os.getenv(config.env_key)
    if not api_key:
        if (
            config.supports_platform_proxy
            and run_context.platform_config is not None
            and run_context.platform_config.subject is not None
        ):
            platform_proxy = True
            api_key = run_context.platform_config.auth.header_value
            base_url = (
                f"https://{run_context.platform_config.host}"
                f"/orgs/{run_context.platform_config.subject.org_id}"
                f"/proxies/{config.proxy_name}{config.proxy_suffix}"
            )
    if not api_key:
        if config.platform_only:
            raise APIKeyNotFoundError(
                f"'{provider}/…' models are served by the Timbal platform; run with a platform "
                "subject (TIMBAL_API_KEY + a deployed app) or pass base_url/api_key explicitly."
            )
        raise APIKeyNotFoundError(f"{config.env_key} not found.")

    # Lazy transport import: after the first call this is a sys.modules lookup (~1µs).
    if config.client_type == "anthropic":
        from .anthropic_http import AnthropicClient

        return (AnthropicClient, api_key, base_url, "anthropic", platform_proxy), base_url
    from .openai_http import OpenAIClient

    return (OpenAIClient, api_key, base_url or config.default_base_url, provider, platform_proxy), base_url


def _resolve_client(
    provider: str, config: _ProviderConfig, api_key: str | None, base_url: str | None, run_context: Any
) -> tuple[Any, str | None]:
    """Synchronous entry point retained for direct callers."""
    key, resolved_url = _client_key(provider, config, api_key, base_url, run_context)
    return _get_client(*key), resolved_url


async def _resolve_client_async(
    provider: str, config: _ProviderConfig, api_key: str | None, base_url: str | None, run_context: Any
) -> tuple[Any, str | None]:
    """Keep warm requests synchronous and load CA certificates off-loop on a miss."""
    key, resolved_url = _client_key(provider, config, api_key, base_url, run_context)
    client = _CLIENT_CACHE.get((asyncio.get_running_loop(), *key))
    if client is None:
        from .._http_trust import load_trust

        client = _get_client(*key, verify=await load_trust())
    return client, resolved_url


async def warmup_llm_connection(model: str) -> None:
    """Pre-establish the provider's HTTPS connection pool for ``model``.

    The first LLM call of a process pays TCP+TLS(+HTTP/2) setup before any
    token arrives — measured ~1.3s extra TTFT cold vs warm against
    api.openai.com. This issues one lightweight authenticated GET
    (``/models``) through the same cached client the real calls will use,
    so the pool is hot by the time the first request fires.

    Best-effort and side-effect free: any failure (no API key, unsupported
    endpoint on OpenAI-compatible providers, timeout) is logged at DEBUG and
    ignored. Callers fire-and-forget (e.g. voice sessions at startup).
    """
    try:
        provider, _ = model.split("/", 1)
    except ValueError:
        return
    config = _PROVIDERS.get(provider)
    if config is None:
        return
    try:
        # _client_key only reads run_context.platform_config; don't create
        # a real RunContext here (warmup must not touch tracing state).
        ctx = SimpleNamespace(platform_config=None)
        client, _ = await _resolve_client_async(provider, config, None, None, ctx)
        await asyncio.wait_for(client.models.list(), timeout=5.0)
        logger.debug("llm_connection_warmed", model=model)
    except Exception as e:
        logger.debug("llm_warmup_skipped", model=model, error=str(e))
