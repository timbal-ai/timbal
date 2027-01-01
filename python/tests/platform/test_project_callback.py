"""Interoperability with the Elysia service callback verifier."""

from contextlib import asynccontextmanager

import httpx
import pytest
from timbal.platform._callback import callback_auth

HEADERS = {"Authorization": "Bearer t3_proj_sk_test_only"}
API = "https://e58.deployments.timbal.ai/api/tasks"


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setenv("TIMBAL_PROJECT_ID", "42")
    monkeypatch.setenv("TIMBAL_PROJECT_ENV_ID", "58")
    monkeypatch.setenv("TIMBAL_CALLBACK_KEY", "ab" * 32)
    monkeypatch.setenv("TIMBAL_PROJECT_SECRET", "t3_proj_sk_test_only")


async def test_callback_wire_format(monkeypatch):
    monkeypatch.setattr("time.time", lambda: 1800000000)
    monkeypatch.setattr("secrets.token_hex", lambda size: "12" * size)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: httpx.Response(200))) as client:
        res = await client.post(API + "?q=a%20b", headers=HEADERS, json={"id": 7}, auth=callback_auth("api", HEADERS))
    assert res.request.headers["x-timbal-callback"] == (
        "v1.1800000000.12121212121212121212121212121212."
        "a3c90e3b7448d23d9eacebd0ebf15cae100e21f9b2c688f3f9d238edcd26d67f."
        "1a0d035f65ad691db30f3ae937616a7343e99ea074cb912d0b2a49a8c2bcc519"
    )


@pytest.mark.parametrize(
    "target", [API.replace("e58.", "e59."), API.replace("https:", "http:"), API + "/../auth/login"]
)
async def test_no_signing_for_other_destinations(target):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: pytest.fail("unexpected send"))) as client:
        with pytest.raises(ValueError, match="Invalid project API"):
            await client.get(target, headers=HEADERS, auth=callback_auth("api", HEADERS))


def test_no_implicit_authority(monkeypatch):
    for service in (None, "ui", "another-workflow"):
        assert callback_auth(service, HEADERS) is None
    assert callback_auth("api", {"Authorization": "Bearer user"}) is None
    assert callback_auth("api", {}) is None
    monkeypatch.delenv("TIMBAL_CALLBACK_KEY")
    assert callback_auth("api", HEADERS) is None


async def test_real_request_retries_with_fresh_proof(monkeypatch):
    from timbal.platform import utils

    seen = []

    def handle(req):
        seen.append(req.headers["x-timbal-callback"])
        assert req.headers["authorization"] == HEADERS["Authorization"]
        return httpx.Response(503 if len(seen) == 1 else 200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    @asynccontextmanager
    async def borrow(_timeout):
        yield client

    monkeypatch.setattr(utils, "request_client", borrow)
    monkeypatch.setattr(utils, "_resolve_url_and_headers", lambda *_args: (API, HEADERS))
    async with client:
        await utils._request("GET", "tasks", service="api", backoff=lambda _n: 0)
    assert len(set(seen)) == 2


async def test_mcp_signs_each_project_request():
    from timbal.core.mcp import MCPServer

    service = MCPServer(transport="http", service="api")
    server = service._new_project_server(API, HEADERS)
    assert server.auth is not None
    assert not server.follow_redirects
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200)), auth=server.auth, headers=HEADERS
    ) as client:
        one = await client.post(API, json={})
        two = await client.post(API, json={})
    assert one.request.headers["x-timbal-callback"] != two.request.headers["x-timbal-callback"]


async def test_stream_signs_post(monkeypatch):
    from timbal.platform import utils

    def handle(req):
        assert req.headers["x-timbal-callback"].startswith("v1.")
        return httpx.Response(200, text='data: {"ok":true}\n\n')

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(utils, "_resolve_url_and_headers", lambda *_args: (API, HEADERS))
    monkeypatch.setattr(utils.httpx, "AsyncClient", lambda **_kwargs: client)
    assert [event async for event in utils._stream("POST", "tasks", json={}, service="api")] == [{"ok": True}]
