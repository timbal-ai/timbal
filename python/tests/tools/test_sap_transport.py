"""Hosted HTTP policy applies to the exchange and the configured SAP destination."""

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import BaseModel
from timbal.tools import SAPAccess, SAPAgentGetTask, SAPODataRead, SAPODataWrite, SAPTokenExchange
from timbal.tools.sap._access import SAPHTTPError


def _exchange():
    return SAPTokenExchange(
        endpoint="https://identity.example/token",
        resource="orders",
        client_id="client",
        client_secret="test-secret",
        subject_token=AsyncMock(return_value="test-subject"),
    )


async def test_shared_exchange_uses_each_tools_transport_for_both_requests(monkeypatch):
    subject_exchange = _exchange()
    client = MagicMock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=AssertionError()))
    observed = []

    def factory(label):
        def handle(request):
            observed.append((label, request.url.host))
            if request.url.host == "identity.example":
                assert b"subject_token=test-subject" in request.content
                return httpx.Response(200, json={"access_token": label, "token_type": "Bearer"})
            assert request.headers["authorization"] == f"Bearer {label}"
            return httpx.Response(200, json={"value": []})

        return lambda: httpx.MockTransport(handle)

    reader = SAPODataRead(
        access=SAPAccess(transport_factory=factory("reader")),
        endpoint="https://erp.example/Orders",
        object_name="Orders",
        properties=["ID"],
        order_by=["ID"],
        token_provider=subject_exchange,
    )
    gateway = SAPAgentGetTask(
        access=SAPAccess(transport_factory=factory("gateway")),
        endpoint="https://gateway.example/tasks",
        object_name="Tasks",
        token_provider=subject_exchange,
    )
    await reader.handler()
    await gateway.handler(task_id="task1")
    assert observed == [
        ("reader", "identity.example"),
        ("reader", "erp.example"),
        ("gateway", "identity.example"),
        ("gateway", "gateway.example"),
    ]
    assert len(client.call_args_list) == 4
    for call in client.call_args_list:
        assert call.kwargs["trust_env"] is False
        assert call.kwargs["follow_redirects"] is False


async def test_unhosted_exchange_matches_the_ordinary_http_client_policy(monkeypatch):
    client = MagicMock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", client)
    replies = AsyncMock(
        side_effect=[
            httpx.Response(200, json={"access_token": "individual", "token_type": "Bearer"}),
            httpx.Response(200, json={"value": []}),
        ]
    )
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", replies)
    reader = SAPODataRead(
        access=SAPAccess(),
        endpoint="https://erp.example/Orders",
        object_name="Orders",
        properties=["ID"],
        order_by=["ID"],
        token_provider=_exchange(),
    )
    await reader.handler()
    assert len(client.call_args_list) == 2
    for call in client.call_args_list:
        assert call.kwargs.get("trust_env", True) is True
        assert call.kwargs["follow_redirects"] is False


async def test_exchange_redirect_never_reaches_another_destination(monkeypatch):
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=AssertionError()))
    requests = []

    def refuse(request):
        requests.append(request)
        return httpx.Response(307, headers={"Location": "https://other.example/token"})

    tool = SAPAgentGetTask(
        access=SAPAccess(transport_factory=lambda: httpx.MockTransport(refuse)),
        endpoint="https://gateway.example/tasks",
        object_name="Tasks",
        token_provider=_exchange(),
    )
    with pytest.raises(SAPHTTPError, match="HTTP 307"):
        await tool.handler(task_id="task1")
    assert [r.url.host for r in requests] == ["identity.example"]


async def test_csrf_without_a_token_closes_the_stream_without_reading_the_service_document():
    class Payload(BaseModel):
        value: str

    async def service_document():
        yield b"x" * 2048

    response = httpx.Response(200, content=service_document())
    requests = []

    def fetch(request):
        requests.append(request)
        return response

    tool = SAPODataWrite(
        access=SAPAccess(max_bytes=32, transport_factory=lambda: httpx.MockTransport(fetch)),
        endpoint="https://erp.example/Orders",
        object_name="Orders",
        token_provider=AsyncMock(return_value="test-token"),
        csrf_endpoint="https://erp.example/",
        method="POST",
        input_model=Payload,
        document_types=[],
    )
    with pytest.raises(RuntimeError, match="CSRF token"):
        await tool.handler(payload={"value": "test"})
    assert [r.method for r in requests] == ["GET"]
    assert response.is_closed and not response.is_stream_consumed
