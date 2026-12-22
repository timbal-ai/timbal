"""Streaming LLM transport. Timbal's retry loop owns retries."""

import asyncio
import json
import ssl
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx
from httpx_sse import SSEError, aconnect_sse
from pydantic_core import to_json

from ...collectors.impl import ProviderEvent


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


def _plain_json(value: Any) -> bool:
    # Only use the fast encoder for values with identical JSON on the wire.
    # In particular, keep HTTPX's float formatting and non-finite value rejection.
    kind = type(value)
    if value is None or kind is str or kind is bool:
        return True
    if kind is int:
        return value.bit_length() <= 63
    if kind is dict:
        return all(type(k) is str and _plain_json(v) for k, v in value.items())
    if kind is list:
        return all(_plain_json(v) for v in value)
    return False


def _request_body(http: httpx.AsyncClient, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    # Encoding large histories in one borrower can delay other borrowers between
    # their socket expiry check and their first write. Keep HTTPX's normal path
    # for custom types, cycles, deep nesting and invalid Unicode.
    try:
        if _plain_json(payload):
            body = to_json(payload)
            if "content-type" not in http.headers and not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"
            return {"content": body}
    except (ValueError, RecursionError):
        pass
    return {"json": payload}


class StreamingEndpoint:
    event_type: type[ProviderEvent]
    # Chat Completions may send a final usage chunk after finish_reason.
    read_after_finish = False

    def decode(self, event: ProviderEvent, kind: str) -> tuple[ProviderEvent | None, bool]:
        """Return the event to forward (if any) and whether a terminal marker was seen."""
        raise NotImplementedError

    def __init__(self, client: "ProviderClient", path: str, *, platform_proxy: bool):
        self.platform_proxy = platform_proxy
        self.client = client
        self.path = path
        self._decoder = json.JSONDecoder(object_hook=self.event_type)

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
            async with (
                self.client.borrow() as http,
                aconnect_sse(
                    http,
                    "POST",
                    self.path,
                    headers=headers,
                    params=query,
                    **_request_body(http, headers, payload),
                    **options,
                ) as source,
            ):
                response = source.response
                if not response.is_success:
                    await response.aread()
                    error = RateLimitError if response.status_code == 429 else APIStatusError
                    raise error(response)
                # Timbal platform proxies may forward a valid SSE body without
                # Content-Type. Preserve explicit content types and the strict
                # checks on direct provider endpoints.
                if not response.headers.get("content-type") and self.platform_proxy:
                    response.headers["content-type"] = "text/event-stream"
                async for message in source.aiter_sse():
                    if not message.data or message.event == "ping":
                        continue
                    if finished and not self.read_after_finish:
                        continue
                    if message.data.strip() == "[DONE]" and self.read_after_finish:
                        finished = True
                        continue
                    event = self._decoder.decode(message.data)
                    if not isinstance(event, ProviderEvent):
                        raise ValueError("Expected a JSON object in the provider stream")
                    kind = event.get("type", message.event)
                    if (
                        event.get("error")
                        or message.event == "error"
                        or kind in ("error", "response.failed", "response.cancelled")
                    ):
                        error = event.get("error") or (event.get("response") or {}).get("error") or event
                        detail = error.get("message") if isinstance(error, dict) else str(error)
                        raise RuntimeError(f"Provider stream failed: {detail or kind}")
                    event, terminal = self.decode(event, kind)
                    finished |= terminal
                    if event is not None:
                        emitted = True
                        yield event
                    # Keep reading to EOF so HTTPX can reuse the connection.
            if emitted and not finished:
                raise RuntimeError("Provider stream ended without a terminal event")
        except SSEError as exc:
            # Protocol errors inherit TransportError, but retrying the same
            # invalid response can charge for another generation.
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
# write by several loop turns. Leave a small margin without retrying a POST.
_KEEPALIVE_EXPIRY = 4.97


class _Pool:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http
        self.users = 0
        self.idle_since = time.monotonic()
        self.start_gate = asyncio.Lock()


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
        self._pools = [_Pool(self._new_http())]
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
        # A prepared request can outlive cache eviction during a long file
        # download or retry backoff. Give that attempt its own scoped pool.
        if self.retired:
            async with self._new_http() as http:
                yield http
            return
        loop = asyncio.get_running_loop()
        if self.loop is not loop:
            self.loop = loop
            self._replacement_gate = asyncio.Lock()
            self._paced_starts = 0
            for pool in self._pools:
                pool.start_gate = asyncio.Lock()

        # Include queued borrowers in the load. At low concurrency the first
        # idle pool wins ties, so a warmup and the next request share a socket.
        pool = min(self._pools, key=lambda p: p.users)
        if pool.users >= _GROW_AT and len(self._pools) < _MAX_POOLS:
            pool = _Pool(self._new_http())
            self._pools.append(pool)
        pool.users += 1
        try:
            # Interrupted HTTP/1.1 streams generally need fresh sockets.
            # While interruptions continue, spread their replacements across
            # loop turns so connection setup doesn't starve cancel requests.
            # Resume parallel starts after a success or one round of starts
            # without another interruption. Neither gate waits on the network.
            await pool.start_gate.acquire()
            try:
                paced = self._paced_starts > 0
                if paced:
                    await self._replacement_gate.acquire()
                    loop.call_soon(self._replacement_gate.release)
                    self._paced_starts = max(0, self._paced_starts - 1)
            finally:
                # Give httpcore two turns to claim an assigned idle socket
                # before the next request in this pool looks for one.
                loop.call_soon(loop.call_soon, pool.start_gate.release)
            try:
                yield pool.http
            except (asyncio.CancelledError, GeneratorExit):
                # A stray cancellation during a busy, healthy burst should
                # not slow its peers. Start pacing when demand drains, then
                # renew it only if the replacement streams also abort.
                if paced or self.users <= _MAX_POOLS:
                    self._paced_starts = _MAX_POOLS
                raise
            else:
                self._paced_starts = 0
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
