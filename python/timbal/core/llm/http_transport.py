"""Streaming LLM transport. Timbal's retry loop owns retries."""

import asyncio
import json
import os
import ssl
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from functools import partial
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
from httpx_sse import EventSource, SSEError
from pydantic import BaseModel

from ...collectors.impl import ProviderEvent
from ...utils.serialization import compact_json_bytes
from .._http_pool import HTTPPool


class APIStatusError(Exception):
    """Keep the response and JSON body for Retry-After, effort remapping and diagnostics."""

    def __init__(self, response: httpx.Response):
        self.response = response
        self.status_code = response.status_code
        try:
            self.body = response.json()
        except ValueError:
            self.body = None
        super().__init__(f"Provider returned HTTP {self.status_code}")


class RateLimitError(APIStatusError):
    pass


class APIConnectionError(Exception):
    pass


class APITimeoutError(APIConnectionError):
    pass


def _provider_json_default(value: Any) -> Any:
    # Native content blocks are Pydantic models. Keep explicit nulls and omit unset fields.
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _request_body(http: httpx.AsyncClient, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    # Encoding large histories in one borrower can delay other borrowers between
    # their socket expiry check and their first write. Match HTTPX's encoding
    # on the slow path, with support for nested provider models.
    body = compact_json_bytes(payload)
    if body is None:
        body = json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=_provider_json_default
        ).encode("utf-8")
    if "content-type" not in http.headers and not any(k.lower() == "content-type" for k in headers):
        headers["Content-Type"] = "application/json"
    return {"content": body}


@asynccontextmanager
async def _open_stream(http: httpx.AsyncClient, path: str, **kwargs: Any) -> AsyncIterator[httpx.Response]:
    """Allow gateways to redirect a POST without forwarding credentials to a different origin."""
    request = http.build_request("POST", path, **kwargs)
    for _ in range(http.max_redirects + 1):
        response = await http.send(request, stream=True, follow_redirects=False)
        try:
            following = response.next_request
            if response.status_code in (307, 308) and following is not None:
                current, target = request.url, following.url
                if (current.scheme, current.host, current.port) == (target.scheme, target.host, target.port):
                    request = following
                    continue
            yield response
            return
        finally:
            await response.aclose()
            # HTTPX's bound stream points back to the response. Break the cycle
            # after close so a large request body needn't wait for cyclic GC.
            response.stream = httpx.ByteStream(b"")
    raise httpx.TooManyRedirects("Too many provider redirects", request=request)


class StreamingEndpoint:
    def __init__(self, client: "ProviderClient", path: str, event_type: type[ProviderEvent]):
        self.client = client
        self.path = path
        self.event_type = event_type

    async def create(
        self,
        *,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_query: dict[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
        **payload: Any,
    ) -> AsyncIterator[ProviderEvent]:
        """Match the request builders' interface. Timbal's retry loop owns retries."""
        payload.update(extra_body or {})
        if payload.get("stream") is not True:
            raise ValueError("Timbal requires stream=True")
        return self._stream(payload, dict(extra_headers or {}), extra_query, timeout)

    async def _stream(self, payload, headers, query, timeout) -> AsyncIterator[ProviderEvent]:
        emitted = finished = False
        options = {"timeout": timeout} if timeout is not None else {}
        try:
            headers.update({"Accept": "text/event-stream", "Cache-Control": "no-store"})
            async with (
                self.client.borrow() as http,
                _open_stream(
                    http, self.path, headers=headers, params=query, **_request_body(http, headers, payload), **options
                ) as response,
            ):
                if not response.is_success:
                    await response.aread()
                    error = RateLimitError if response.status_code == 429 else APIStatusError
                    raise error(response)
                # Some gateways omit Content-Type. Still require a real event in
                # that case so an HTML response cannot trigger an empty-stream retry.
                missing_type = not response.headers.get("content-type")
                if missing_type:
                    response.headers["content-type"] = "text/event-stream"
                messages = EventSource(response).aiter_sse()
                async for message in messages:
                    if not message.data or message.event == "ping":
                        continue
                    if self.event_type.read_after_finish and message.data.strip() == "[DONE]":
                        finished = True
                        break
                    event = self.event_type.decoder.validate_json(message.data)
                    kind = event.get("type", message.event)
                    if (
                        event.get("error")
                        or message.event == "error"
                        or kind in ("error", "response.failed", "response.cancelled")
                    ):
                        error = event.get("error") or (event.get("response") or {}).get("error") or event
                        detail = error.get("message") if isinstance(error, dict) else str(error)
                        raise RuntimeError(f"Provider stream failed: {detail or kind}")
                    event, terminal = self.event_type.decode(event, kind)
                    finished |= terminal
                    if event is not None:
                        emitted = True
                        yield event
                    if terminal and not self.event_type.read_after_finish:
                        break
                if finished:
                    # Bound the EOF wait but respect httpcore's AnyIO shield while
                    # returning the socket. asyncio.timeout can interrupt that release.
                    with anyio.move_on_after(0.01), suppress(httpx.TransportError):
                        async for _ in messages:
                            pass
                if emitted and not finished:
                    raise RuntimeError("Provider stream ended without a terminal event")
                if missing_type and not emitted:
                    raise RuntimeError("Expected a provider event stream")
        except SSEError as exc:
            raise RuntimeError("Expected a provider event stream") from exc
        except httpx.TransportError as exc:
            # Replaying a partially consumed stream would duplicate output or tools.
            if emitted:
                raise RuntimeError("Provider stream interrupted after output") from exc
            failure = APITimeoutError if isinstance(exc, httpx.TimeoutException) else APIConnectionError
            raise failure(str(exc)) from exc


# Keep one pool for light traffic. Split the 1,000-connection ceiling evenly
# and keep enough idle sockets to reuse a full 128-stream burst.
_MAX_POOLS = 8
_GROW_AT = 4
# A five-second peer starts its timer when it sends EOF. HTTPX starts later,
# after the response is consumed, and socket assignment can precede the first
# write by several loop turns. Allow 250 ms for that delay without retrying a POST.
_KEEPALIVE_EXPIRY = 4.75


class ProviderClient:
    """Reusable HTTP/1.1 pools scoped to one provider, credential and base URL."""

    models_path = "models"

    def __init__(self, api_key: str, base_url: str, headers: dict[str, str], *, verify: ssl.SSLContext | None = None):
        self.api_key = api_key
        self.loop = None
        self.retired = False
        self._new_http = partial(
            httpx.AsyncClient,
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(600, connect=5),
            # Load the default trust store once, even when a burst needs more pools.
            verify=verify if verify is not None else httpx.create_ssl_context(),
            limits=httpx.Limits(
                max_connections=1000 // _MAX_POOLS,
                max_keepalive_connections=128 // _MAX_POOLS,
                keepalive_expiry=_KEEPALIVE_EXPIRY,
            ),
        )
        self._pools = [HTTPPool(self._new_http())]
        self.base_url = self.http.base_url
        self.models = SimpleNamespace(list=self._list_models)

    @property
    def http(self) -> httpx.AsyncClient:
        return self._pools[0].http

    @property
    def users(self) -> int:
        return sum(pool.users for pool in self._pools)

    @property
    def idle_since(self) -> float:
        return max(pool.idle_since for pool in self._pools)

    @asynccontextmanager
    async def borrow(self) -> AsyncIterator[httpx.AsyncClient]:
        loop = asyncio.get_running_loop()
        if self.loop is None:
            self.loop = loop
        # A prepared request may outlive eviction or move to another loop.
        if self.retired or self.loop is not loop:
            async with self._new_http() as http:
                yield http
            return

        # Include queued borrowers in the load. At low concurrency the first
        # idle pool wins ties, so a warmup and the next request share a socket.
        pool = min(self._pools, key=lambda p: p.users)
        if pool.users >= _GROW_AT and len(self._pools) < _MAX_POOLS:
            pool = HTTPPool(self._new_http())
            self._pools.append(pool)
        pool.users += 1
        try:
            await pool.wait_to_start(loop)
            yield pool.http
        finally:
            pool.users -= 1
            if not pool.users:
                pool.idle_since = time.monotonic()

    async def _list_models(self):
        async with self.borrow() as http:
            return (await http.get(self.models_path)).raise_for_status().json()

    async def close_idle_pools(self, cutoff: float) -> None:
        """Reclaim burst capacity while the provider still has traffic."""
        expired = [pool for pool in self._pools if not pool.users and pool.idle_since <= cutoff]
        if expired and len(expired) < len(self._pools):
            # Detach before yielding so concurrent borrowers cannot take a closing client.
            self._pools = [pool for pool in self._pools if pool not in expired]
            await asyncio.gather(*(pool.http.aclose() for pool in expired))

    async def close(self):
        await asyncio.gather(*(pool.http.aclose() for pool in self._pools))


class OpenAIClient(ProviderClient):
    def __init__(
        self,
        *,
        api_key: str,
        default_headers: dict[str, str],
        base_url: str | None = None,
        verify: ssl.SSLContext | None = None,
    ):
        authorization = api_key if api_key.startswith("Bearer ") else f"Bearer {api_key}"
        headers = {"Authorization": authorization, **default_headers}
        if default_headers.get("x-provider") == "openai":
            for env, name in (("OPENAI_ORG_ID", "OpenAI-Organization"), ("OPENAI_PROJECT_ID", "OpenAI-Project")):
                if value := os.getenv(env):
                    headers[name] = value
        super().__init__(
            api_key, base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1", headers, verify=verify
        )
        from ...collectors.impl.chat_completions import ChatCompletionEvent
        from ...collectors.impl.responses import ResponseEvent

        self.responses = StreamingEndpoint(self, "responses", ResponseEvent)
        self.chat = SimpleNamespace(completions=StreamingEndpoint(self, "chat/completions", ChatCompletionEvent))


class AnthropicClient(ProviderClient):
    models_path = "v1/models"

    def __init__(
        self,
        *,
        api_key: str,
        default_headers: dict[str, str],
        base_url: str | None = None,
        verify: ssl.SSLContext | None = None,
    ):
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", **default_headers}
        super().__init__(
            api_key, base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com", headers, verify=verify
        )
        from ...collectors.impl.messages import MessageEvent

        self.messages = StreamingEndpoint(self, "v1/messages", MessageEvent)
