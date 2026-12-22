"""HTTP fixtures shared by the streaming provider tests."""

import httpx
import pytest


@pytest.fixture
async def wire(monkeypatch):
    calls = []
    replies = []

    async def send(_self, request):
        calls.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr("timbal.core.llm.clients._CLIENT_CACHE", {})
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/proxy/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid/proxy")
    from timbal.core.llm import clients

    try:
        yield calls, replies
    finally:
        for client in clients._CLIENT_CACHE.values():
            await client.close()
