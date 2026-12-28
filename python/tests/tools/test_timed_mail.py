"""Mail sent at a chosen time: Outlook holds it, Gmail keeps a draft to send later (network mocked)."""

import base64
import json
from datetime import UTC, datetime, timedelta
from email import message_from_bytes
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from timbal.platform.integrations import Integration
from timbal.tools.gmail import GmailReply, GmailSendDraft
from timbal.tools.outlook import OutlookForward, OutlookSend

LATER = (datetime.now(UTC) + timedelta(days=30)).replace(hour=7, minute=0, second=0, microsecond=0)
LATER_IN_MADRID = LATER.astimezone(datetime.strptime("+0100", "%z").tzinfo).isoformat()
DEFERRED = [{"id": "SystemTime 0x3FEF", "value": LATER.strftime("%Y-%m-%dT%H:%M:%SZ")}]
MAIL = {"to": ["ana@example.com"], "subject": "Weekly report", "body": "Hello"}

ORIGINAL = {
    "threadId": "thread1",
    "payload": {
        "mimeType": "text/plain",
        "headers": [
            {"name": "Subject", "value": "Weekly report"},
            {"name": "From", "value": "Ana <ana@example.com>"},
            {"name": "Message-ID", "value": "<original@example.com>"},
        ],
        "body": {"data": base64.urlsafe_b64encode(b"How did it go?").decode()},
    },
}


@pytest.fixture
def network(monkeypatch):
    """The requests a tool makes, answered by path; a path in `failing` answers 500."""

    class Network:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict | None]] = []
            self.failing: set[str] = set()

        def respond(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path.split("/me", 1)[1]
            self.requests.append((request.method, path, json.loads(request.content) if request.content else None))
            if f"{request.method} {path}" in self.failing:
                return httpx.Response(500)
            return httpx.Response(200, json=ORIGINAL if request.method == "GET" else {"id": "draft1"})

    net = Network()
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(net.respond), **kwargs)
    )
    return net


async def _call(tool_class, **arguments):
    tool = tool_class()
    integration = MagicMock(spec=Integration)
    integration.resolve = AsyncMock(return_value={"token": "token"})
    tool.integration = integration
    return await tool(**arguments).collect()


class TestOutlookSendAt:
    async def test_send_is_held_until_the_time_in_one_request(self, network):
        result = await _call(OutlookSend, **MAIL, send_at=LATER_IN_MADRID)
        assert result.output == {"scheduled": True, "send_at": DEFERRED[0]["value"]}
        [(method, path, body)] = network.requests
        assert (method, path) == ("POST", "/sendMail")
        assert body["message"]["singleValueExtendedProperties"] == DEFERRED
        assert body["message"]["toRecipients"] == [{"emailAddress": {"address": "ana@example.com"}}]

    async def test_without_a_time_nothing_changes(self, network):
        assert (await _call(OutlookSend, **MAIL)).output == {"sent": True}
        assert "singleValueExtendedProperties" not in network.requests[0][2]["message"]
        assert (await _call(OutlookForward, message_id="m1", to=["ana@example.com"])).output == {"forwarded": True}
        assert [path for _, path, _ in network.requests] == ["/sendMail", "/messages/m1/forward"]

    async def test_forward_takes_the_time_before_it_is_sent(self, network):
        result = await _call(
            OutlookForward, message_id="m1", to=["ana@example.com"], comment="FYI", send_at=LATER_IN_MADRID
        )
        assert result.output == {"scheduled": True, "send_at": DEFERRED[0]["value"]}
        recipients = [{"emailAddress": {"address": "ana@example.com"}}]
        assert network.requests == [
            ("POST", "/messages/m1/createForward", {"toRecipients": recipients, "comment": "FYI"}),
            ("PATCH", "/messages/draft1", {"singleValueExtendedProperties": DEFERRED}),
            ("POST", "/messages/draft1/send", None),
        ]

    async def test_a_forward_that_could_not_take_the_time_is_not_sent(self, network):
        network.failing.add("PATCH /messages/draft1")
        result = await _call(OutlookForward, message_id="m1", to=["ana@example.com"], send_at=LATER_IN_MADRID)
        assert result.status.code == "error"
        assert "/messages/draft1/send" not in [path for _, path, _ in network.requests]

    @pytest.mark.parametrize(
        ("send_at", "reason"),
        [
            ("2020-01-01T08:00:00+01:00", "in the past"),
            ("2999-01-01T08:00:00", "UTC offset"),
            ("next Monday", "ISO 8601"),
        ],
    )
    @pytest.mark.parametrize(
        ("tool_class", "arguments"),
        [(OutlookSend, MAIL), (OutlookForward, {"message_id": "m1", "to": ["ana@example.com"]})],
    )
    async def test_a_time_it_cannot_honour_sends_nothing(self, network, tool_class, arguments, send_at, reason):
        result = await _call(tool_class, **arguments, send_at=send_at)
        assert reason in result.error["message"]
        assert network.requests == []


class TestGmailDrafts:
    async def test_send_draft_sends_it_by_id(self, network):
        result = await _call(GmailSendDraft, draft_id="draft1")
        assert result.status.code == "success"
        assert network.requests == [("POST", "/drafts/send", {"id": "draft1"})]

    async def test_a_reply_draft_is_the_reply_that_would_be_sent(self, network):
        reply = {"email_conversation": "m1", "reply_message": "Very well"}
        await _call(GmailReply, **reply)
        await _call(GmailReply, **reply, save_as_draft=True)
        (_, sent_to, sent), (_, saved_to, saved) = (r for r in network.requests if r[0] == "POST")
        assert (sent_to, saved_to) == ("/messages/send", "/drafts")
        assert saved == {"message": sent}
        assert saved["message"]["threadId"] == "thread1"
        message = message_from_bytes(base64.urlsafe_b64decode(sent["raw"]))
        assert message["In-Reply-To"] == "<original@example.com>"
