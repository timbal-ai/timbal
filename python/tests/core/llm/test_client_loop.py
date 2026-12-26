"""HTTP pools belong to the event loop that made the requests."""

import asyncio

import pytest
from timbal.core.llm import clients


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_client_reuse_is_local_to_the_event_loop(monkeypatch, provider):
    monkeypatch.setattr(clients, "_CLIENT_CACHE", {})

    async def get_client():
        return clients._get_client(dict, "test-key", None, provider)

    with asyncio.Runner() as first, asyncio.Runner() as second:
        a = first.run(get_client())
        b = second.run(get_client())
        assert a is not b
        assert first.run(get_client()) is a
        assert second.run(get_client()) is b

    c = asyncio.run(get_client())
    assert c is not a and c is not b
    assert list(clients._CLIENT_CACHE.values()) == [c]
