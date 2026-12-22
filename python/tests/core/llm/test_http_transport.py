"""Regression cases for the platform's streaming HTTP response headers."""

from types import SimpleNamespace

import httpx
import pytest
from timbal.core.llm import _PROVIDERS, _resolve_client, _retry_on_error
from timbal.core.llm.clients import _resolve_client_async
from timbal.state.config import PlatformConfig


def proxy_context():
    return SimpleNamespace(
        platform_config=PlatformConfig(
            host="api.example.invalid",
            auth={"type": "bearer", "token": "test-token"},
            subject={"org_id": "org_1"},
        )
    )


@pytest.mark.parametrize(
    "provider, path, body",
    [
        ("openai", "responses", b'data: {"type":"response.completed"}\n\n'),
        ("anthropic", "messages", b'event: message_stop\ndata: {"type":"message_stop"}\n\n'),
        ("timbal", "chat", b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'),
    ],
)
async def test_platform_stream_without_content_type(provider, path, body, wire, monkeypatch):
    cfg = _PROVIDERS[provider]
    monkeypatch.delenv(cfg.env_key, raising=False)
    calls, replies = wire
    replies.append(httpx.Response(200, content=body))
    client, url = await _resolve_client_async(provider, cfg, None, None, proxy_context())
    assert _resolve_client(provider, cfg, None, None, proxy_context()) == (client, url)
    endpoint = client.chat.completions if path == "chat" else getattr(client, path)
    events = await endpoint.create(stream=True)
    assert len([item async for item in events]) == 1
    assert len(calls) == 1
    assert calls[0].url.host == "api.example.invalid"
    assert calls[0].url.path.startswith(f"/orgs/org_1/proxies/{cfg.proxy_name}/")
    auth = "x-api-key" if provider == "anthropic" else "authorization"
    assert calls[0].headers[auth] == "Bearer test-token"


@pytest.mark.parametrize("status", [307, 308])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_same_origin_redirect_preserves_post_without_content_type(wire, status, provider):
    calls, replies = wire
    client, _ = _resolve_client(provider, _PROVIDERS[provider], "local", None, proxy_context())
    endpoint = client.messages if provider == "anthropic" else client.responses
    terminal = "message_stop" if provider == "anthropic" else "response.completed"
    replies.append(httpx.Response(status, headers={"location": "/v2/stream?version=1"}))
    replies.append(httpx.Response(200, content=f'data: {{"type":"{terminal}"}}\n\n'.encode()))
    events = await endpoint.create(stream=True, model="test")
    assert [event.type async for event in events] == [terminal]
    original, redirected = calls
    assert redirected.method == "POST"
    assert redirected.url.raw_path == b"/v2/stream?version=1"
    assert await redirected.aread() == original.content
    auth = "x-api-key" if provider == "anthropic" else "authorization"
    assert redirected.headers[auth] == original.headers[auth]


@pytest.mark.parametrize("target", ["https://other.invalid", "http://example.invalid", "https://example.invalid:8443"])
async def test_redirect_never_forwards_provider_request_across_origins(wire, target):
    from timbal.core.llm.http_transport import APIStatusError

    calls, replies = wire
    client, _ = _resolve_client("anthropic", _PROVIDERS["anthropic"], "local", None, proxy_context())
    replies.append(httpx.Response(307, headers={"location": target}))
    with pytest.raises(APIStatusError):
        await anext(await client.messages.create(stream=True))
    assert len(calls) == 1 and not client.users


@pytest.mark.parametrize(
    "proxy,headers", [(False, {}), (False, {"content-type": "text/html"}), (True, {"content-type": "application/json"})]
)
async def test_invalid_content_type_does_not_retry(proxy, headers, wire, monkeypatch):
    calls, replies = wire
    replies.append(httpx.Response(200, headers=headers, content=b"not a stream"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], None if proxy else "local", None, proxy_context())

    async def create():
        async for event in await client.responses.create(stream=True):
            yield event

    with pytest.raises(RuntimeError, match="Expected a provider event stream"):
        _ = [e async for e in _retry_on_error(create, max_retries=2, retry_delay=0, context="test")]
    assert len(calls) == 1


@pytest.mark.parametrize(
    "status,hint,expected",
    [
        (408, None, True),
        (409, None, True),
        (529, None, True),
        (500, "false", False),
        (429, "false", False),
        (422, "true", True),
        (400, None, False),
        (401, None, False),
    ],
)
async def test_http_retry_parity(status, hint, expected, wire):
    from timbal.core.fallback_model import is_retryable_provider_error
    from timbal.core.llm.http_transport import APIStatusError

    calls, replies = wire
    replies.extend(
        [
            httpx.Response(status, headers={"x-should-retry": hint} if hint else {}),
            httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=b'data: {"type":"response.completed"}\n\n'
            ),
        ]
    )
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "local", None, proxy_context())
    errors = []

    async def create():
        try:
            async for event in await client.responses.create(stream=True):
                yield event
        except APIStatusError as exc:
            errors.append(exc)
            raise

    events = _retry_on_error(create, max_retries=1, retry_delay=0, context="test")
    if expected:
        assert [e.type async for e in events] == ["response.completed"]
    else:
        with pytest.raises(APIStatusError):
            _ = [e async for e in events]
    assert len(calls) == 1 + int(expected)
    assert is_retryable_provider_error(errors[0]) is expected


def test_retry_delay_ms_and_http_date(monkeypatch):
    from timbal.core.llm.retry import _retry_after_seconds

    exc = SimpleNamespace(response=httpx.Response(429, headers={"retry-after-ms": "1500", "Retry-After": "9"}))
    assert _retry_after_seconds(exc) == 1.5
    monkeypatch.setattr("time.time", lambda: 1609459200)
    exc.response = httpx.Response(
        429, headers={"retry-after-ms": "bad", "Retry-After": "Fri, 01 Jan 2021 00:00:03 GMT"}
    )
    assert _retry_after_seconds(exc) == 3


async def test_late_timeout_never_restarts_stream():
    from timbal.core.llm.http_transport import APITimeoutError

    async def create():
        yield "first"
        raise APITimeoutError("late timeout")

    events = _retry_on_error(create, max_retries=2, retry_delay=0, context="test")
    assert await anext(events) == "first"
    with pytest.raises(APITimeoutError):
        await anext(events)


def _sse_reply():
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=b'data: {"type":"response.completed"}\n\n'
    )


async def test_idle_cleanup_respects_overlapping_streams(wire):
    from timbal.core.llm import clients

    _, replies = wire
    replies.extend([_sse_reply(), _sse_reply()])
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    first = await client.responses.create(stream=True)
    second = await client.responses.create(stream=True)
    await anext(first)
    await anext(second)
    await first.aclose()
    await clients.close_idle_clients(0)
    assert not client.http.is_closed and client.users == 1
    await second.aclose()
    await clients.close_idle_clients(60)
    assert not client.http.is_closed and client.users == 0
    await clients.close_idle_clients(0)
    assert client.http.is_closed and not clients._CLIENT_CACHE


async def test_prepared_request_survives_pool_retirement(wire):
    from timbal.core.llm import clients

    calls, replies = wire
    replies.append(_sse_reply())
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    prepared = await client.responses.create(stream=True)
    await clients.close_idle_clients(0)
    replacement, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    assert replacement is not client and client.http.is_closed
    assert [event.type async for event in prepared] == ["response.completed"]
    assert len(calls) == 1 and len(clients._CLIENT_CACHE) == 1
    assert not replacement.http.is_closed


@pytest.mark.usefixtures("wire")
async def test_idle_cleanup_after_cancellation(monkeypatch):
    import asyncio

    from timbal.core.llm import clients

    entered = asyncio.Event()

    async def wait_for_response(_self, _request):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", wait_for_response)
    client, _ = _resolve_client("anthropic", _PROVIDERS["anthropic"], "test", None, proxy_context())
    task = asyncio.create_task(client.models.list())
    await asyncio.wait_for(entered.wait(), 2)
    await clients.close_idle_clients(0)
    assert not client.http.is_closed
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await clients.close_idle_clients(0)
    assert client.http.is_closed


@pytest.mark.usefixtures("wire")
async def test_burst_starts_overlap_and_cancel_while_queued():
    import asyncio

    from timbal.core.llm import clients

    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    entered = []
    overlapping = asyncio.Event()
    release = asyncio.Event()

    async def borrow(index):
        async with client.borrow():
            entered.append(index)
            if len(entered) == 3:
                overlapping.set()
            await release.wait()

    tasks = [asyncio.create_task(borrow(index)) for index in range(4)]
    try:
        # The first start gets a turn to claim a connection. Queued borrowers
        # count as users even if they have not started network I/O yet.
        await asyncio.sleep(0)
        assert entered == [0] and client.users == 4
        tasks[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[1]
        await asyncio.wait_for(overlapping.wait(), 2)
        assert entered == [0, 2, 3] and client.users == 3
        await clients.close_idle_clients(0)
        assert not client.http.is_closed
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert client.users == 0
    await clients.close_idle_clients(0)
    assert client.http.is_closed


@pytest.mark.usefixtures("wire")
async def test_provider_pools_grow_on_demand_and_shrink_during_traffic():
    from collections import Counter
    from contextlib import AsyncExitStack

    from timbal.core.llm import clients

    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    async with client.borrow() as first:
        assert first is client.http
    async with client.borrow() as active:
        assert active is first
        async with AsyncExitStack() as stack:
            others = [await stack.enter_async_context(client.borrow()) for _ in range(127)]
            counts = Counter([first, *others])
            assert len(counts) == 8 and set(counts.values()) == {16}
            assert client.users == 128
            assert all(http.headers["authorization"] == "Bearer test" for http in counts)
            assert all(http.base_url == first.base_url for http in counts)
            await clients.close_idle_clients(0)
            assert all(not http.is_closed for http in counts)
        # Keep the first pool busy while the other pools drain and get reused.
        async with client.borrow() as reused:
            assert reused is not first and reused in counts
        await clients.close_idle_clients(60)
        assert all(not http.is_closed for http in counts)
        await clients.close_idle_clients(0)
        assert client.users == 1 and not active.is_closed
        assert all(http.is_closed for http in counts if http is not first)
    async with client.borrow() as next_http:
        assert next_http is first
    await clients.close_idle_clients(0)
    assert first.is_closed and not clients._CLIENT_CACHE


@pytest.mark.usefixtures("wire")
async def test_pool_growth_starts_independently_and_cancellation_releases_all_pools():
    import asyncio

    from timbal.core.llm import clients

    client, _ = _resolve_client("anthropic", _PROVIDERS["anthropic"], "test", None, proxy_context())
    started = set()

    async def hold():
        async with client.borrow() as http:
            started.add(http)
            await asyncio.Event().wait()

    tasks = [asyncio.create_task(hold()) for _ in range(8)]
    try:
        await asyncio.sleep(0)
        assert len(started) == 2 and client.users == 8
        await clients.close_idle_clients(0)
        assert all(not http.is_closed for http in started)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert client.users == 0
    await clients.close_idle_clients(0)
    assert all(http.is_closed for http in started)
    assert not clients._CLIENT_CACHE


@pytest.mark.usefixtures("wire")
async def test_cancelled_replacements_do_not_block_other_pools():
    import asyncio

    from timbal.core.llm import clients

    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    entered = []
    release = asyncio.Event()

    async def hold():
        async with client.borrow() as http:
            entered.append(http)
            await release.wait()

    # Start on two separate pools and interrupt both, with other tasks queued.
    tasks = [asyncio.create_task(hold()) for _ in range(5)]
    await asyncio.sleep(0)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert len(set(entered)) == 2 and client.users == 0
    assert client._paced_starts > 0

    # The second replacement can be cancelled while waiting for the first.
    entered.clear()
    tasks = [asyncio.create_task(hold()) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        assert len(entered) == 1 and client.users == 2
        tasks[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[1]
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert client.users == 0
    assert client._paced_starts == 0

    # Both pools can start on the same turn again without waiting on I/O.
    entered.clear()
    release.clear()
    tasks = [asyncio.create_task(hold()) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        assert len(set(entered)) == 2 and client.users == 2
    finally:
        release.set()
        await asyncio.gather(*tasks)
    await clients.close_idle_clients(0)
    assert client.users == 0 and not clients._CLIENT_CACHE


@pytest.mark.usefixtures("wire")
async def test_one_interrupted_stream_does_not_slow_a_busy_provider():
    import asyncio
    from contextlib import AsyncExitStack

    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "test", None, proxy_context())
    async with AsyncExitStack() as stack:
        for _ in range(16):
            await stack.enter_async_context(client.borrow())
        with pytest.raises(asyncio.CancelledError):
            async with client.borrow():
                raise asyncio.CancelledError
        assert client.users == 16
        assert client._paced_starts == 0
    assert client.users == 0


@pytest.mark.parametrize("chat", [False, True])
async def test_idle_socket_margin_before_first_write(monkeypatch, chat):
    """Advance the HTTP/1.1 expiry clock without timing real sleeps or replaying a POST."""
    from unittest.mock import AsyncMock

    import httpcore
    from httpcore._async import http11
    from timbal.core.llm.openai_http import OpenAIClient

    body = b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n' if chat else _sse_reply().content
    reply = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body
    )
    backend = httpcore.AsyncMockBackend([reply, reply])
    connect = AsyncMock(wraps=backend.connect_tcp)
    clock = 0.0
    monkeypatch.setattr(http11, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setenv("NO_PROXY", "*")
    client = OpenAIClient(api_key="test", default_headers={}, base_url="http://example.invalid/v1")
    monkeypatch.setattr(client.http._transport._pool._network_backend, "connect_tcp", connect)
    try:
        # A request well inside the normal idle window should use the first socket.
        # With 10 ms left the peer could close it before HTTPX writes the headers.
        for gap, expected_connections in ((0, 1), (4.5, 1), (4.99, 2)):
            clock += gap
            endpoint = client.chat.completions if chat else client.responses
            events = await endpoint.create(stream=True)
            assert len([event async for event in events]) == 1
            assert connect.await_count == expected_connections
    finally:
        await client.close()


@pytest.mark.parametrize(
    "extra",
    [
        {
            "input": [{"role": "user", "content": "á漢字 🌍" + "".join(chr(i) for i in range(128)) + "x" * 122880}],
            "tools": [{"strict": True, "parameters": {"nullable": None, "limit": 2**50}}],
        },
        {"input": "x", "temperature": 1e-5, "n": 2**90},
        {"input": ("one", "two"), "options": {2: False}},
    ],
)
async def test_stream_body_matches_httpx_bytes_and_headers(wire, extra):
    calls, replies = wire
    replies.extend([_sse_reply(), _sse_reply()])
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "local", None, proxy_context())
    for headers in ({}, {"cOnTeNt-TyPe": "application/vnd.example+json"}):
        events = await client.responses.create(stream=True, extra_body=extra, extra_headers=headers)
        assert [event.type async for event in events] == ["response.completed"]
        expected = httpx.Request("POST", "https://example.invalid", json={"stream": True, **extra}, headers=headers)
        assert calls[-1].content == expected.content
        for key in ("content-length", "content-type"):
            assert calls[-1].headers.get_list(key) == expected.headers.get_list(key)


@pytest.mark.parametrize(
    ("value", "exc"),
    [(float("nan"), ValueError), (float("inf"), ValueError), (b"binary", TypeError), ("\ud800", UnicodeEncodeError)],
)
async def test_invalid_provider_json_still_fails_before_network(wire, value, exc):
    calls, _ = wire
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "local", None, proxy_context())
    events = await client.responses.create(stream=True, input=value)
    with pytest.raises(exc):
        await anext(events)
    assert not calls and not client.users


async def test_read_failure_before_first_event_does_not_replay_post(wire):
    from timbal.core.llm.http_transport import APIConnectionError

    calls, replies = wire
    replies.extend([httpx.ReadError("idle peer closed"), _sse_reply()])
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "local", None, proxy_context())
    events = await client.responses.create(stream=True, input="x" * 122880)
    with pytest.raises(APIConnectionError) as error:
        await anext(events)
    assert isinstance(error.value.__cause__, httpx.ReadError)
    assert len(calls) == 1 and not client.users


async def test_stream_body_respects_client_content_type_and_caller_headers(wire):
    calls, replies = wire
    replies.append(_sse_reply())
    client, _ = _resolve_client("openai", _PROVIDERS["openai"], "local", None, proxy_context())
    client.http.headers["Content-Type"] = "application/vnd.example+json"
    headers = {"X-Test": "test"}
    events = await client.responses.create(stream=True, input="test", extra_headers=headers)
    assert [event.type async for event in events] == ["response.completed"]
    assert calls[0].headers.get_list("content-type") == ["application/vnd.example+json"]
    assert headers == {"X-Test": "test"}
