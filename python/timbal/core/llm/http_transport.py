"""Streaming LLM transport. Timbal's retry loop owns retries."""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx
from httpx_sse import SSEError, aconnect_sse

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
                aconnect_sse(http, "POST", self.path, json=payload, headers=headers, params=query, **options) as source,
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
                    event = json.loads(message.data, object_hook=self.event_type)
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


class ProviderClient:
    """One reusable connection pool per provider, key and base URL."""

    models_path = "models"

    def __init__(self, api_key: str, base_url: str, headers: dict[str, str]):
        self.api_key = api_key
        self.users = 0
        self.idle_since = time.monotonic()
        self.loop = None
        self.retired = False
        self._new_http = partial(
            httpx.AsyncClient,
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(600, connect=5),
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
        )
        self.http = self._new_http()
        self.base_url = self.http.base_url
        self.models = SimpleNamespace(list=self._list_models)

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
            self._start_slot = asyncio.Semaphore(1)
        self.users += 1
        try:
            # Under bursts httpcore can assign the same idle HTTP/1.1 socket to
            # many tasks before the first task claims it, then rescan the pool
            # for each loser. Space starts by one loop turn per pool. Release
            # independently of network I/O so active streams still overlap.
            await self._start_slot.acquire()
            loop.call_soon(self._start_slot.release)
            yield self.http
        finally:
            self.users -= 1
            if not self.users:
                self.idle_since = time.monotonic()

    async def _list_models(self):
        async with self.borrow() as http:
            return (await http.get(self.models_path)).raise_for_status().json()

    async def close(self):
        await self.http.aclose()
