"""Cold provider initialization, with real clients and no external network."""

import asyncio
import threading

import httpx
import pytest
from timbal.core.llm import clients

pytestmark = pytest.mark.usefixtures("wire")


async def resolve(provider, key):
    client, _ = await clients._resolve_client_async(provider, clients._PROVIDERS[provider], key, None, None)
    return client


async def test_cold_burst_shares_only_the_trust_load(monkeypatch):
    create_context = httpx.create_ssl_context
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    owner = threading.get_ident()
    calls = []

    def delayed():
        calls.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return create_context()

    monkeypatch.setattr(httpx, "create_ssl_context", delayed)
    cancelled = asyncio.create_task(resolve("openai", "abandoned"))
    keys = [(provider, f"key-{i}") for provider in ("openai", "anthropic") for i in range(16)]
    tasks = [asyncio.create_task(resolve(*key)) for key in keys * 4]
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert not clients._CLIENT_CACHE
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
    finally:
        release.set()

    resolved = await asyncio.gather(*tasks)
    assert len(calls) == 1 and calls[0] != owner
    assert len(clients._CLIENT_CACHE) == len(keys)
    assert len({client.http for client in resolved}) == len(keys)
    for (provider, key), client in zip(keys * 4, resolved, strict=True):
        assert await resolve(provider, key) is client
        headers = client.http.headers
        if provider == "openai":
            assert headers["authorization"] == f"Bearer {key}" and "x-api-key" not in headers
        else:
            assert headers["x-api-key"] == key and "authorization" not in headers
    assert len(calls) == 1
    await resolve("openai", "new")
    assert len(calls) == 2


async def test_failed_load_can_retry_with_corrected_trust(monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
        errors = await asyncio.gather(resolve("openai", "a"), resolve("anthropic", "b"), return_exceptions=True)
    assert all(isinstance(exc, FileNotFoundError) for exc in errors)
    assert not clients._CLIENT_CACHE
    client = await resolve("openai", "a")
    assert client.http.headers["authorization"] == "Bearer a"


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
async def test_concurrent_different_trust_settings_are_separate(monkeypatch, variable, tmp_path):
    create_context = httpx.create_ssl_context
    release = threading.Event()
    calls = []

    def delayed():
        assert release.wait(5)
        calls.append(threading.get_ident())
        return create_context(trust_env=False)

    monkeypatch.setattr(httpx, "create_ssl_context", delayed)
    first = asyncio.create_task(resolve("openai", "first"))
    try:
        await asyncio.sleep(0)
        monkeypatch.setenv(variable, str(tmp_path / "another-store"))
        second = asyncio.create_task(resolve("anthropic", "second"))
        await asyncio.sleep(0)
    finally:
        release.set()
    await asyncio.gather(first, second)
    assert len(calls) == 2


async def test_warmup_and_first_call_reuse_the_same_client(wire):
    requests, replies = wire
    replies.append(httpx.Response(200, json={"data": []}))
    await clients.warmup_llm_connection("openai/gpt-4.1-mini")
    assert len(requests) == 1 and requests[0].url.path.endswith("/models")
    warmed = next(iter(clients._CLIENT_CACHE.values()))
    assert await resolve("openai", "local-test") is warmed
