"""HTTP fixtures shared by the streaming provider tests."""

from typing import NamedTuple

import httpx
import pytest


class Wire(NamedTuple):
    calls: list
    replies: list

    def respond(self, request):
        self.calls.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
async def wire(monkeypatch):
    exchange = Wire([], [])

    async def send(_self, request):
        return exchange.respond(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr("timbal.core.llm.clients._CLIENT_CACHE", {})
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/proxy/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid/proxy")
    from timbal.core.llm import clients

    try:
        yield exchange
    finally:
        for client in clients._CLIENT_CACHE.values():
            await client.close()
