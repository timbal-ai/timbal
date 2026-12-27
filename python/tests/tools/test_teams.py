"""Microsoft Teams tools against a simulated Microsoft Graph.

No network: requests stop at httpx's transport. The answers copy the examples of Microsoft's documentation, they were
not recorded from an account.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import timbal.tools
from pydantic import ValidationError
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import teams
from timbal.tools.teams import TeamsError
from timbal.types.file import File

TOKEN = "eyJ0eXAiOiJKV1QiLCJub25jZSI6Im1hZGUtdXAifQ.made-up.signature"
API = "https://graph.microsoft.com/v1.0"
TEAM = "fbe2bf47-16c8-47cf-b4a5-4b9b187c508b"
OTHER_TEAM = "893075dd-5678-5634-925f-022c42e20265"
CHANNEL = "19:4a95f7d8db4c4e7fae857bcebe0623e6@thread.tacv2"
CHAT = "19:561082c0f3f847a58069deb8eb300807@thread.v2"
MESSAGE = "1616989510408"
REPLY = "1616989753153"
ROBIN = "8ea0e38b-efb3-4757-924a-5f94061cf8c2"
JANE = "ef1c916a-3135-4417-ba27-8eb7bd084193"
EVENT = "AAMkAGI1AAAt9AHjAAA="
MEETING = "MSo1N2Y5ZGFjYy03MWJmLTQ3NDMtYjQxMy01M2EdFGkdRWHJlQ"
TRANSCRIPT = "MSMjMCMjZDAwYWU3NjUtNmM2Yi00NjQxLTgwMWQtMTkzMmFmMjEzNzdh"
IMAGE = "aWQ9eF8wLXd1cy1kMS02YmI3Nzk3ZGU2MmRjODdjODA4YmQ1ZmI0OWM4NjI2ZA=="
JOIN_URL = (
    "https://teams.microsoft.com/l/meetup-join/19%3ameeting_NTg0NmQ3NTctZDVkZC00YzRh%40thread.v2/0"
    "?context=%7b%22Tid%22%3a%22aa67bd4c%22%7d"
)
FILE = "https://contoso-my.sharepoint.com/:w:/g/personal/robin_contoso_com/Eah_j2YpgedNsyv?e=0H2Ibm"

IN_CHANNEL = {"team_id": TEAM, "channel_id": CHANNEL}
CHANNEL_PATH = f"teams/{TEAM}/channels/{CHANNEL}"
CHAT_PATH = f"chats/{CHAT}"

TOOLS = [
    cls
    for name, cls in sorted(vars(teams).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("Teams")
]
READERS = {
    "TeamsCreateDraftLink",
    "TeamsFindPeople",
    "TeamsGetChat",
    "TeamsGetMeeting",
    "TeamsGetMessage",
    "TeamsGetPresence",
    "TeamsGetTeam",
    "TeamsGetTranscript",
    "TeamsListChannelMessages",
    "TeamsListChannels",
    "TeamsListChatMessages",
    "TeamsListChats",
    "TeamsListMeetings",
    "TeamsListMembers",
    "TeamsListReplies",
    "TeamsListTeams",
    "TeamsListTranscripts",
    "TeamsSearchMessages",
}

Reply = httpx.Response | Exception


def ok(answer: Any, status: int = 200, **headers: str) -> httpx.Response:
    return httpx.Response(status, json=answer, headers=headers)


def done(status: int = 204) -> httpx.Response:
    return httpx.Response(status)


def refused(
    status: int, code: str = "BadRequest", message: str = "Refused", inner: str | None = None, **headers: str
) -> httpx.Response:
    details = {"date": "2026-12-01T10:00:00", "request-id": "94fb3b52-452a-4535-a601-69e0a90e3aa2"}
    if inner:
        details["code"] = inner
    return ok({"error": {"code": code, "message": message, "innerError": details}}, status, **headers)


def items(*values: Any, following: str | None = None) -> httpx.Response:
    answer = {"@odata.context": f"{API}/$metadata#made-up", "@odata.count": len(values), "value": list(values)}
    return ok(answer | ({"@odata.nextLink": following} if following else {}))


def me() -> httpx.Response:
    return ok({"id": ROBIN, "mail": "robin@contoso.com", "userPrincipalName": "robin.kline@contoso.com"})


def a_message(**changes: Any) -> dict[str, Any]:
    """A message of a channel, as in the example of "List channel messages"."""
    return {
        "id": MESSAGE,
        "replyToId": None,
        "etag": MESSAGE,
        "messageType": "message",
        "createdDateTime": "2021-03-28T21:11:12.395Z",
        "lastModifiedDateTime": "2021-03-28T21:11:12.395Z",
        "lastEditedDateTime": None,
        "deletedDateTime": None,
        "subject": None,
        "summary": None,
        "chatId": None,
        "importance": "normal",
        "locale": "en-us",
        "webUrl": f"https://teams.microsoft.com/l/message/{CHANNEL}/{MESSAGE}",
        "policyViolation": None,
        "eventDetail": None,
        "from": {
            "application": None,
            "device": None,
            "user": {"id": ROBIN, "displayName": "Robin Kline", "userIdentityType": "aadUser"},
        },
        "body": {"contentType": "html", "content": "Hello World"},
        "channelIdentity": {"teamId": TEAM, "channelId": CHANNEL},
        "attachments": [],
        "mentions": [],
        "reactions": [],
        **changes,
    }


def an_event(**changes: Any) -> dict[str, Any]:
    return {
        "id": EVENT,
        "subject": "Launch",
        "isCancelled": False,
        "isOrganizer": True,
        "isOnlineMeeting": True,
        "onlineMeetingProvider": "teamsForBusiness",
        "onlineMeeting": {"joinUrl": JOIN_URL},
        "webLink": "https://outlook.office365.com/owa/?itemid=AAMk",
        "responseStatus": {"response": "organizer", "time": "0001-01-01T00:00:00Z"},
        "start": {"dateTime": "2027-01-15T09:00:00.0000000", "timeZone": "UTC"},
        "end": {"dateTime": "2027-01-15T10:00:00.0000000", "timeZone": "UTC"},
        "attendees": [
            {
                "type": "required",
                "status": {"response": "none", "time": "0001-01-01T00:00:00Z"},
                "emailAddress": {"name": "Samantha Booth", "address": "samanthab@contoso.com"},
            }
        ],
        "organizer": {"emailAddress": {"name": "Robin Kline", "address": "robin@contoso.com"}},
        **changes,
    }


class Graph:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def call(self, index: int = -1) -> str:
        """Method and path, without what every address has."""
        request = self.requests[index]
        assert (request.url.scheme, request.url.host, request.url.port) == ("https", "graph.microsoft.com", None)
        return f"{request.method} {request.url.path.removeprefix('/v1.0/')}"

    def params(self, index: int = -1) -> dict[str, str]:
        return dict(self.requests[index].url.params)

    def body(self, index: int = -1) -> Any:
        content = self.requests[index].content
        return json.loads(content) if content else None


@pytest.fixture
def graph(monkeypatch: pytest.MonkeyPatch) -> Graph:
    simulated = Graph()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        await request.aread()
        simulated.requests.append(request)
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return simulated


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """How long the tools wait, without waiting."""
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(teams.asyncio, "sleep", sleep)
    return waited


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEAMS_ACCESS_TOKEN", TOKEN)
    monkeypatch.setattr(teams, "_READ_RETRIES", (0, 0))


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("teams", "1")


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 31
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_names(self) -> None:
        for cls in TOOLS:
            snake = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", cls.__name__).lower()
            assert cls().name == snake

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_connection_is_not_an_argument(self, cls: type[Tool]) -> None:
        assert not {"token", "integration"} & set(cls().params_model.model_fields)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_token(self, cls: Callable[..., Tool]) -> None:
        tool = cls(token=TOKEN)
        assert TOKEN not in json.dumps(tool.get_config(), default=str)
        assert TOKEN not in repr(tool)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_description_says_which_permission_and_who_approves_it(self, cls: type[Tool]) -> None:
        said = str(cls().description)
        if cls is teams.TeamsCreateDraftLink:
            assert "needs no permission" in said
            return
        named = set(re.findall(r"\b[A-Z][A-Za-z]+\.[A-Z][A-Za-z]+(?:\.All)?\b", said))
        assert named, said
        for permission in named & teams._ADMIN - {"TeamMember.ReadWrite.All"}:
            assert f"{permission} (an administrator has to approve it)" in said

    def test_what_writes_says_so(self) -> None:
        for cls in TOOLS:
            tool = cls()
            if tool.name.startswith("teams_send"):
                assert "in the name of the person who signed in" in str(tool.description)
                assert "sees it" in str(tool.description)


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class TestConnection:
    async def test_the_field_comes_first(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        graph.answers(items())
        tool = teams.TeamsListTeams(token="from-the-field", integration=integration(monkeypatch, token="from-it"))
        await call(tool)
        assert graph.last.headers["authorization"] == "Bearer from-the-field"

    async def test_then_the_integration(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        graph.answers(items())
        await call(teams.TeamsListTeams(integration=integration(monkeypatch, token="from-it")))
        assert graph.last.headers["authorization"] == "Bearer from-it"

    async def test_then_the_environment(self, graph: Graph) -> None:
        graph.answers(items())
        await call(teams.TeamsListTeams())
        assert graph.last.headers["authorization"] == f"Bearer {TOKEN}"

    @pytest.mark.parametrize("holds", [{}, {"token": ""}, {"api_key": "another"}], ids=["nothing", "empty", "another"])
    async def test_the_environment_never_completes_an_integration(
        self, graph: Graph, monkeypatch: pytest.MonkeyPatch, holds: dict[str, str]
    ) -> None:
        with pytest.raises(ValueError, match="token") as caught:
            await call(teams.TeamsListTeams(integration=integration(monkeypatch, **holds)))
        # That one would let the platform run the tool in the name of someone else.
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert "TEAMS_ACCESS_TOKEN" not in str(caught.value)
        assert not graph.requests

    @pytest.mark.parametrize("value", [None, "", "  "], ids=["unset", "empty", "blank"])
    async def test_nothing_configured(self, graph: Graph, monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
        monkeypatch.delenv("TEAMS_ACCESS_TOKEN")
        if value is not None:
            monkeypatch.setenv("TEAMS_ACCESS_TOKEN", value)
        with pytest.raises(CredentialNotAvailable, match="TEAMS_ACCESS_TOKEN"):
            await call(teams.TeamsListTeams())
        assert not graph.requests

    async def test_a_token_that_cannot_be_one(self, graph: Graph) -> None:
        with pytest.raises(ValueError, match="characters") as caught:
            await call(teams.TeamsListTeams(token="one\r\nX-Other: two"))
        assert "X-Other" not in str(caught.value)
        assert not graph.requests

    async def test_the_token_stays_out_of_everything(
        self, graph: Graph, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        graph.answers(items({"id": TEAM, "displayName": "Contoso Team"}), refused(403, message=f"No for {TOKEN}"))
        good = await teams.TeamsListTeams(tracing_provider=provider)().collect()
        bad = await teams.TeamsListTeams(tracing_provider=provider)().collect()
        assert (good.status.code, bad.status.code) == ("success", "error")
        told = [
            good.model_dump_json(),
            bad.model_dump_json(),
            repr(provider._storage),
            caplog.text,
            *capfd.readouterr(),
        ]
        assert "[token]" in told[1]
        assert not [text for text in told if TOKEN in text]

    async def test_a_cut_with_the_token_in_its_reason(self, graph: Graph) -> None:
        graph.answers(httpx.ReadError(f"broken {TOKEN}"))
        with pytest.raises(TeamsError) as caught:
            await call(teams.TeamsSendChatMessage(), chat_id=CHAT, text="Hi")
        assert TOKEN not in str(caught.value)
        # The traceback of the cause would show it.
        assert caught.value.__cause__ is None
        assert caught.value.__suppress_context__


# ---------------------------------------------------------------------------
# What each tool asks for
# ---------------------------------------------------------------------------

BIND = f"{API}/users('{{}}')"


def member_of(user: str, *roles: str) -> dict[str, Any]:
    return {
        "@odata.type": "#microsoft.graph.aadUserConversationMember",
        "roles": list(roles),
        "user@odata.bind": BIND.format(user),
    }


def html_of(content: str) -> dict[str, Any]:
    return {"body": {"contentType": "html", "content": content}}


KINDS = {"prefer": "include-unknown-enum-members"}

#: Tool, arguments, what is asked, its options, its body, the headers that matter and the answer.
REQUESTS: list[tuple[type[Tool], dict[str, Any], str, dict[str, str], Any, dict[str, str], Callable[[], Reply]]] = [
    (teams.TeamsListTeams, {}, "GET me/joinedTeams", {}, None, {}, items),
    (teams.TeamsGetTeam, {"team_id": TEAM}, f"GET teams/{TEAM}", {}, None, {}, lambda: ok({"id": TEAM})),
    (
        teams.TeamsListChannels,
        {"team_id": TEAM, "type": "shared"},
        f"GET teams/{TEAM}/allChannels",
        {
            "$select": "id,displayName,description,membershipType,webUrl,isArchived,tenantId",
            "$filter": "membershipType eq 'shared'",
        },
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsCreateChannel,
        {"team_id": TEAM, "name": "Launch 2027", "description": "All about it"},
        f"POST teams/{TEAM}/channels",
        {},
        {"displayName": "Launch 2027", "membershipType": "standard", "description": "All about it"},
        {},
        lambda: ok({"id": CHANNEL}, 201),
    ),
    (
        teams.TeamsCreateChannel,
        {"team_id": TEAM, "name": "Secret", "type": "private", "owner": ROBIN},
        f"POST teams/{TEAM}/channels",
        {},
        {
            "@odata.type": "#Microsoft.Graph.channel",
            "displayName": "Secret",
            "membershipType": "private",
            "members": [member_of(ROBIN, "owner")],
        },
        {},
        lambda: ok({"id": CHANNEL}, 201),
    ),
    (teams.TeamsListMembers, {"team_id": TEAM}, f"GET teams/{TEAM}/members", {"$top": "100"}, None, {}, items),
    (teams.TeamsListMembers, {**IN_CHANNEL, "limit": 5}, f"GET {CHANNEL_PATH}/members", {"$top": "5"}, None, {}, items),
    (teams.TeamsListMembers, {"chat_id": CHAT}, f"GET {CHAT_PATH}/members", {}, None, {}, items),
    (
        teams.TeamsAddMember,
        {"team_id": TEAM, "user": "ana.o'neil@contoso.com"},
        f"POST teams/{TEAM}/members",
        {},
        member_of("ana.o''neil@contoso.com"),
        {},
        lambda: ok({"displayName": "Ana"}, 201),
    ),
    (
        teams.TeamsAddMember,
        {**IN_CHANNEL, "user": JANE, "role": "owner"},
        f"POST {CHANNEL_PATH}/members",
        {},
        member_of(JANE, "owner"),
        {},
        lambda: ok({"displayName": "Jane"}, 201),
    ),
    (
        teams.TeamsAddMember,
        {"chat_id": CHAT, "user": JANE, "share_history": True},
        f"POST {CHAT_PATH}/members",
        {},
        {**member_of(JANE, "owner"), "visibleHistoryStartDateTime": "0001-01-01T00:00:00Z"},
        {},
        lambda: done(201),
    ),
    (
        teams.TeamsAddMember,
        {"chat_id": CHAT, "user": JANE, "role": "guest"},
        f"POST {CHAT_PATH}/members",
        {},
        member_of(JANE, "guest"),
        {},
        lambda: done(201),
    ),
    (teams.TeamsListChannelMessages, IN_CHANNEL, f"GET {CHANNEL_PATH}/messages", {"$top": "20"}, None, KINDS, items),
    (
        teams.TeamsListChannelMessages,
        {**IN_CHANNEL, "replies": 2, "limit": 50},
        f"GET {CHANNEL_PATH}/messages",
        {"$top": "50", "$expand": "replies"},
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsListReplies,
        {**IN_CHANNEL, "message_id": MESSAGE},
        f"GET {CHANNEL_PATH}/messages/{MESSAGE}/replies",
        {"$top": "20"},
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsSendChannelMessage,
        {**IN_CHANNEL, "text": "Hello", "subject": "News", "importance": "high"},
        f"POST {CHANNEL_PATH}/messages",
        {},
        {**html_of("Hello"), "subject": "News", "importance": "high"},
        {},
        lambda: ok(a_message(), 201),
    ),
    (
        teams.TeamsSendChannelMessage,
        {**IN_CHANNEL, "text": "Hello", "reply_to": MESSAGE},
        f"POST {CHANNEL_PATH}/messages/{MESSAGE}/replies",
        {},
        html_of("Hello"),
        {},
        lambda: ok(a_message(), 201),
    ),
    (
        teams.TeamsListChats,
        {},
        "GET me/chats",
        {"$top": "20", "$expand": "members", "$orderby": "lastMessagePreview/createdDateTime desc"},
        None,
        {},
        items,
    ),
    (teams.TeamsGetChat, {"chat_id": CHAT}, f"GET {CHAT_PATH}", {"$expand": "members"}, None, {}, lambda: ok({})),
    (
        teams.TeamsListChatMessages,
        {"chat_id": CHAT},
        f"GET {CHAT_PATH}/messages",
        {"$top": "20", "$orderby": "createdDateTime desc"},
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsListChatMessages,
        {"chat_id": CHAT, "until": "2027-01-16T00:00:00+01:00"},
        f"GET {CHAT_PATH}/messages",
        {
            "$top": "20",
            "$orderby": "createdDateTime desc",
            "$filter": "createdDateTime lt 2027-01-15T23:00:00.000Z",
        },
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsListChatMessages,
        {"chat_id": CHAT, "since": "2027-01-15T09:00:00Z", "until": "2027-01-16T09:00:00Z"},
        f"GET {CHAT_PATH}/messages",
        {
            "$top": "20",
            "$orderby": "lastModifiedDateTime desc",
            "$filter": "lastModifiedDateTime gt 2027-01-15T09:00:00.000Z and "
            "lastModifiedDateTime lt 2027-01-16T09:00:00.000Z",
        },
        None,
        KINDS,
        items,
    ),
    (
        teams.TeamsSendChatMessage,
        {"chat_id": CHAT, "text": "Hello"},
        f"POST {CHAT_PATH}/messages",
        {},
        html_of("Hello"),
        {},
        lambda: ok(a_message(), 201),
    ),
    (
        teams.TeamsSendChatMessage,
        {"chat_id": CHAT, "text": "Yes", "quote_ids": [MESSAGE]},
        f"POST {CHAT_PATH}/messages/replyWithQuote",
        {},
        {"messageIds": [MESSAGE], "replyMessage": html_of("Yes")},
        {},
        lambda: ok(a_message(), 201),
    ),
    (
        teams.TeamsGetMessage,
        {"chat_id": CHAT, "message_id": MESSAGE},
        f"GET {CHAT_PATH}/messages/{MESSAGE}",
        {},
        None,
        KINDS,
        lambda: ok(a_message()),
    ),
    (
        teams.TeamsGetMessage,
        {**IN_CHANNEL, "message_id": MESSAGE, "reply_id": REPLY},
        f"GET {CHANNEL_PATH}/messages/{MESSAGE}/replies/{REPLY}",
        {},
        None,
        KINDS,
        lambda: ok(a_message()),
    ),
    (
        teams.TeamsSearchMessages,
        {"query": "budget from:ana", "offset": 25},
        "POST search/query",
        {},
        {
            "requests": [
                {
                    "entityTypes": ["chatMessage"],
                    "query": {"queryString": "budget from:ana"},
                    "from": 25,
                    "size": 25,
                }
            ]
        },
        {},
        items,
    ),
    (
        teams.TeamsReact,
        {"chat_id": CHAT, "message_id": MESSAGE, "emoji": "💘"},
        f"POST {CHAT_PATH}/messages/{MESSAGE}/setReaction",
        {},
        {"reactionType": "💘"},
        {},
        done,
    ),
    (
        teams.TeamsReact,
        {**IN_CHANNEL, "message_id": MESSAGE, "reply_id": REPLY, "emoji": "💘", "remove": True},
        f"POST {CHANNEL_PATH}/messages/{MESSAGE}/replies/{REPLY}/unsetReaction",
        {},
        {"reactionType": "💘"},
        {},
        done,
    ),
    (
        teams.TeamsEditMessage,
        {"chat_id": CHAT, "message_id": MESSAGE, "text": "Better"},
        f"PATCH {CHAT_PATH}/messages/{MESSAGE}",
        {},
        html_of("Better"),
        {},
        done,
    ),
    (
        teams.TeamsDeleteMessage,
        {**IN_CHANNEL, "message_id": MESSAGE},
        f"POST {CHANNEL_PATH}/messages/{MESSAGE}/softDelete",
        {},
        None,
        {},
        done,
    ),
    (
        teams.TeamsGetMessageImage,
        {**IN_CHANNEL, "message_id": MESSAGE, "image_id": IMAGE},
        f"GET {CHANNEL_PATH}/messages/{MESSAGE}/hostedContents/{IMAGE}/$value",
        {},
        None,
        {},
        lambda: httpx.Response(200, content=b"made up", headers={"content-type": "image/png"}),
    ),
    (
        teams.TeamsFindPeople,
        {"query": 'Ana "Ruiz" & co'},
        "GET users",
        {
            "$search": '"displayName:Ana Ruiz co" OR "mail:Ana Ruiz co" OR "userPrincipalName:Ana Ruiz co"',
            "$select": "id,displayName,mail,userPrincipalName",
            "$count": "true",
            "$top": "10",
        },
        None,
        {"consistencylevel": "eventual"},
        items,
    ),
    (teams.TeamsGetPresence, {}, "GET me/presence", {}, None, {}, lambda: ok({"id": ROBIN})),
    (
        teams.TeamsGetPresence,
        {"user_ids": [ROBIN, JANE]},
        "POST communications/getPresencesByUserId",
        {},
        {"ids": [ROBIN, JANE]},
        {},
        items,
    ),
    (
        teams.TeamsListMeetings,
        {"start": "2027-01-15T00:00:00+01:00", "end": "2027-01-16T00:00:00+01:00", "timezone": "Europe/Madrid"},
        "GET me/calendarView",
        {
            "startDateTime": "2027-01-14T23:00:00.000Z",
            "endDateTime": "2027-01-15T23:00:00.000Z",
            "$select": "id,subject,start,end,organizer,isOrganizer,responseStatus,attendees,isCancelled,"
            "isOnlineMeeting,onlineMeeting,webLink",
            "$orderby": "start/dateTime",
            "$top": "50",
        },
        None,
        {"prefer": 'outlook.timezone="Europe/Madrid"'},
        items,
    ),
    (
        teams.TeamsGetMeeting,
        {"meeting_id": MEETING},
        f"GET me/onlineMeetings/{MEETING}",
        {},
        None,
        {},
        lambda: ok({"id": MEETING}),
    ),
    (
        teams.TeamsGetMeeting,
        {"join_url": JOIN_URL},
        "GET me/onlineMeetings",
        {"$filter": f"JoinWebUrl eq '{JOIN_URL}'"},
        None,
        {},
        lambda: items({"id": MEETING}),
    ),
    (
        teams.TeamsCreateMeeting,
        {
            "subject": "Launch",
            "start": "2027-01-15T10:00:00",
            "end": "2027-01-15T11:00:00",
            "timezone": "Europe/Madrid",
            "attendees": ["samanthab@contoso.com"],
            "optional_attendees": ["luis@fabrikam.com"],
            "agenda": "Dates",
        },
        "POST me/events",
        {},
        {
            "subject": "Launch",
            "start": {"dateTime": "2027-01-15T10:00:00", "timeZone": "Europe/Madrid"},
            "end": {"dateTime": "2027-01-15T11:00:00", "timeZone": "Europe/Madrid"},
            "attendees": [
                {"emailAddress": {"address": "samanthab@contoso.com"}, "type": "required"},
                {"emailAddress": {"address": "luis@fabrikam.com"}, "type": "optional"},
            ],
            "isOnlineMeeting": True,
            "onlineMeetingProvider": "teamsForBusiness",
            "body": {"contentType": "text", "content": "Dates"},
        },
        {},
        lambda: ok(an_event(), 201),
    ),
    (
        teams.TeamsUpdateMeeting,
        {
            "event_id": EVENT,
            "subject": "Later",
            "start": "2027-01-15T12:00:00+01:00",
            "end": "2027-01-15T12:30:00+01:00",
        },
        f"PATCH me/events/{EVENT}",
        {},
        {
            "subject": "Later",
            "start": {"dateTime": "2027-01-15T11:00:00", "timeZone": "UTC"},
            "end": {"dateTime": "2027-01-15T11:30:00", "timeZone": "UTC"},
        },
        {},
        lambda: ok(an_event()),
    ),
    (
        teams.TeamsCancelMeeting,
        {"event_id": EVENT, "comment": "Not this week"},
        f"POST me/events/{EVENT}/cancel",
        {},
        {"comment": "Not this week"},
        {},
        lambda: done(202),
    ),
    (
        teams.TeamsListTranscripts,
        {"meeting_id": MEETING},
        f"GET me/onlineMeetings/{MEETING}/transcripts",
        {},
        None,
        {},
        items,
    ),
    (
        teams.TeamsGetTranscript,
        {"meeting_id": MEETING, "transcript_id": TRANSCRIPT},
        f"GET me/onlineMeetings/{MEETING}/transcripts/{TRANSCRIPT}/content",
        {},
        None,
        {"accept": "text/vtt"},
        lambda: httpx.Response(200, text="WEBVTT\n"),
    ),
]
#: These ask who signed in first, and have their own tests.
TWO_STEPS = {"TeamsCreateChat", "TeamsSetPresence"}


class TestRequests:
    @pytest.mark.parametrize(
        ("cls", "arguments", "asked", "params", "body", "headers", "reply"),
        REQUESTS,
        ids=[f"{index}-{row[0].__name__}" for index, row in enumerate(REQUESTS)],
    )
    async def test_exact(
        self,
        graph: Graph,
        cls: Callable[..., Tool],
        arguments: dict[str, Any],
        asked: str,
        params: dict[str, str],
        body: Any,
        headers: dict[str, str],
        reply: Callable[[], Reply],
    ) -> None:
        graph.answers(reply())
        await call(cls(), **arguments)
        assert len(graph.requests) == 1
        assert (graph.call(), graph.params(), graph.body()) == (asked, params, body)
        assert graph.last.headers["authorization"] == f"Bearer {TOKEN}"
        assert {name: graph.last.headers[name] for name in headers} == headers

    def test_every_tool_is_here(self) -> None:
        assert {row[0].__name__ for row in REQUESTS} | TWO_STEPS | {"TeamsCreateDraftLink"} == {
            cls.__name__ for cls in TOOLS
        }

    async def test_the_join_link_is_encoded_once_more(self, graph: Graph) -> None:
        """Its own %3a has to reach Graph as %253a, as in the example of "Get onlineMeeting"."""
        graph.answers(items({"id": MEETING}))
        await call(teams.TeamsGetMeeting(), join_url=JOIN_URL)
        assert b"19%253ameeting_" in graph.last.url.raw_path

    async def test_an_id_with_a_slash_stays_in_its_place(self, graph: Graph) -> None:
        graph.answers(ok(an_event()))
        await call(teams.TeamsUpdateMeeting(), event_id="AAMkAGI1/BBB+CCC=", subject="Other")
        assert graph.last.url.raw_path == b"/v1.0/me/events/AAMkAGI1%2FBBB%2BCCC="


class TestArguments:
    @pytest.mark.parametrize(
        ("cls", "arguments", "said"),
        [
            (teams.TeamsGetTeam, {"team_id": "Marketing"}, "teams_list_teams"),
            (teams.TeamsGetTeam, {"team_id": f"{TEAM}/../../me"}, "teams_list_teams"),
            (teams.TeamsListReplies, {**IN_CHANNEL, "channel_id": "General", "message_id": MESSAGE}, "teams_list_chan"),
            (teams.TeamsListReplies, {**IN_CHANNEL, "message_id": "../../x"}, "only has digits"),
            (teams.TeamsGetChat, {"chat_id": "19:..@thread.v2"}, "teams_list_chats"),
            (teams.TeamsGetChat, {"chat_id": "19:a/messages@thread.v2"}, "teams_list_chats"),
            (teams.TeamsGetChat, {"chat_id": "19:a%2Fmessages@thread.v2"}, "teams_list_chats"),
            (teams.TeamsGetMessage, {"message_id": MESSAGE}, "Give chat_id"),
            (teams.TeamsGetMessage, {"message_id": MESSAGE, "chat_id": CHAT, **IN_CHANNEL}, "Give chat_id"),
            (teams.TeamsGetMessage, {"message_id": MESSAGE, "team_id": TEAM}, "Give chat_id"),
            (teams.TeamsGetMessage, {"message_id": MESSAGE, "chat_id": CHAT, "reply_id": REPLY}, "only for channels"),
            (teams.TeamsListMembers, {}, "Give chat_id"),
            (teams.TeamsListMembers, {"team_id": TEAM, "chat_id": CHAT}, "Give chat_id"),
            (teams.TeamsAddMember, {"team_id": TEAM, "user": "Ana Ruiz"}, "teams_find_people"),
            (teams.TeamsAddMember, {"team_id": TEAM, "user": "ana_x.com#EXT#@contoso.com"}, "Guests only work"),
            (teams.TeamsAddMember, {"team_id": TEAM, "user": JANE, "share_history": True}, "only for chats"),
            (teams.TeamsAddMember, {"team_id": TEAM, "user": JANE, "role": "guest"}, "as guest to a team"),
            (teams.TeamsAddMember, {"chat_id": CHAT, "user": JANE, "role": "owner"}, "as owner to a chat"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "R&D"}, "cannot have"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "_drafts"}, "cannot have"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "A..b"}, "cannot have"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "Drafts."}, "cannot have"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "  "}, "cannot have"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "A", "type": "private"}, "owner is needed"),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "A", "owner": JANE}, "owner is needed"),
            (teams.TeamsSendChannelMessage, {**IN_CHANNEL, "text": " "}, "empty"),
            (
                teams.TeamsSendChannelMessage,
                {**IN_CHANNEL, "text": "Hi", "subject": "A", "reply_to": MESSAGE},
                "no subject",
            ),
            (teams.TeamsListChatMessages, {"chat_id": CHAT, "since": "2027-01-15T09:00:00"}, "offset from UTC"),
            (teams.TeamsListChatMessages, {"chat_id": CHAT, "until": "yesterday"}, "not a date"),
            (teams.TeamsReact, {"chat_id": CHAT, "message_id": MESSAGE, "emoji": "like"}, "not an emoji"),
            (teams.TeamsFindPeople, {"query": '"&"'}, "Write a name"),
            (teams.TeamsGetPresence, {"user_ids": ["ana@contoso.com"]}, "teams_find_people"),
            (teams.TeamsSetPresence, {"status": "Automatic", "minutes": 30}, "no duration"),
            (teams.TeamsGetMeeting, {}, "Give join_url or meeting_id"),
            (teams.TeamsGetMeeting, {"join_url": JOIN_URL, "meeting_id": MEETING}, "Give join_url or meeting_id"),
            (teams.TeamsGetMeeting, {"join_url": "x' or 1 eq 1"}, "not a link"),
            (teams.TeamsCancelMeeting, {"event_id": "../../me/messages/1"}, "teams_list_meetings"),
            (teams.TeamsUpdateMeeting, {"event_id": EVENT}, "Say what to change"),
            (teams.TeamsUpdateMeeting, {"event_id": EVENT, "start": "2027-01-15T10:00:00Z"}, "together"),
            (teams.TeamsUpdateMeeting, {"event_id": EVENT, "subject": "A", "timezone": "UTC"}, "goes with start"),
        ],
    )
    async def test_refused_before_asking(
        self, graph: Graph, cls: Callable[..., Tool], arguments: dict[str, Any], said: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(said)):
            await call(cls(), **arguments)
        assert not graph.requests

    @pytest.mark.parametrize(
        ("cls", "arguments"),
        [
            (teams.TeamsListChats, {"limit": 51}),
            (teams.TeamsListChannelMessages, {**IN_CHANNEL, "limit": 51}),
            (teams.TeamsListChannels, {"team_id": TEAM, "type": "secret"}),
            (teams.TeamsCreateChannel, {"team_id": TEAM, "name": "x" * 51}),
            (teams.TeamsSendChatMessage, {"chat_id": CHAT, "text": "Hi", "importance": "low"}),
            (teams.TeamsSendChatMessage, {"chat_id": CHAT, "text": "Hi", "quote_ids": [MESSAGE] * 11}),
            (teams.TeamsSendChatMessage, {"chat_id": CHAT, "text": "Hi", "mentions": [{"name": "A", "email": "a"}]}),
            (teams.TeamsGetPresence, {"user_ids": [JANE] * 651}),
            (teams.TeamsSetPresence, {"status": "Lunch"}),
        ],
    )
    def test_refused_by_the_schema(self, cls: Callable[..., Tool], arguments: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            cls().params_model.model_validate(arguments)

    async def test_an_id_copied_from_a_link(self, graph: Graph) -> None:
        graph.answers(ok({}))
        await call(teams.TeamsGetChat(), chat_id="19%3A561082c0f3f847a58069deb8eb300807%40thread.v2")
        assert graph.call() == f"GET {CHAT_PATH}"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


class TestPages:
    async def test_the_next_page_is_the_address_as_it_came(self, graph: Graph) -> None:
        following = f"{API}/teams/{TEAM}/channels/{CHANNEL}/messages?$top=5&$skiptoken=%5b%7b%22a%22%3a1%7d%5d"
        graph.answers(items(a_message(), following=following), items(a_message(id="2")))
        first = await call(teams.TeamsListChannelMessages(), **IN_CHANNEL, limit=5)
        assert (first["count"], first["has_more"], first["next_cursor"]) == (1, True, following)
        second = await call(teams.TeamsListChannelMessages(), **IN_CHANNEL, limit=5, cursor=first["next_cursor"])
        assert str(graph.last.url) == following
        assert graph.last.headers["prefer"] == "include-unknown-enum-members"
        assert (second["count"], second["has_more"], second["next_cursor"]) == (1, False, None)

    @pytest.mark.parametrize(
        "path",
        [
            f"teams/{TEAM}/channels/{CHANNEL}/messages",
            f"teams('{TEAM}')/channels('{CHANNEL.replace(':', '%3A').replace('@', '%40')}')/messages",
            f"teams/{TEAM.upper()}/channels/{CHANNEL}/messages/",
        ],
    )
    async def test_the_ways_graph_writes_an_address(self, graph: Graph, path: str) -> None:
        graph.answers(items())
        await call(teams.TeamsListChannelMessages(), **IN_CHANNEL, cursor=f"{API}/{path}?$skiptoken=1")
        assert len(graph.requests) == 1

    @pytest.mark.parametrize("path", ["me/chats", "chats", f"users/{ROBIN}/chats", f"users('{ROBIN}')/chats"])
    async def test_the_ways_graph_writes_who_signed_in(self, graph: Graph, path: str) -> None:
        graph.answers(items())
        await call(teams.TeamsListChats(), cursor=f"{API}/{path}?$skiptoken=1")
        assert len(graph.requests) == 1

    @pytest.mark.parametrize(
        "cursor",
        [
            "https://graph.microsoft.com.evil.example/v1.0/me/chats?$skiptoken=1",
            "https://evil.example/v1.0/me/chats?$skiptoken=1",
            "http://graph.microsoft.com/v1.0/me/chats?$skiptoken=1",
            "https://graph.microsoft.com:8443/v1.0/me/chats?$skiptoken=1",
            "https://user@graph.microsoft.com/v1.0/me/chats?$skiptoken=1",
            "https://graph.microsoft.com@evil.example/v1.0/me/chats?$skiptoken=1",
            f"{API}/me/messages",
            f"{API}/me/chats/../messages",
            f"{API}/me/chats/{CHAT}/messages",
            f"{API}/users/{ROBIN}/messages",
            "https://graph.microsoft.com/beta/me/chats",
            "2",
        ],
    )
    async def test_a_cursor_only_continues_its_list(self, graph: Graph, cursor: str) -> None:
        with pytest.raises(ValueError, match="Nothing was sent"):
            await call(teams.TeamsListChats(), cursor=cursor)
        assert not graph.requests

    async def test_a_cursor_of_another_channel(self, graph: Graph) -> None:
        cursor = f"{API}/teams/{OTHER_TEAM}/channels/{CHANNEL}/messages?$skiptoken=1"
        with pytest.raises(ValueError, match="another list"):
            await call(teams.TeamsListChannelMessages(), **IN_CHANNEL, cursor=cursor)
        assert not graph.requests

    async def test_an_answer_without_the_list(self, graph: Graph) -> None:
        graph.answers(ok({"id": "1"}))
        with pytest.raises(TeamsError, match="without the list of the chats"):
            await call(teams.TeamsListChats())


# ---------------------------------------------------------------------------
# What goes wrong
# ---------------------------------------------------------------------------


async def failure(graph: Graph, tool: Tool, *replies: Reply, **arguments: Any) -> TeamsError:
    graph.answers(*replies)
    with pytest.raises(TeamsError) as caught:
        await call(tool, **arguments)
    assert not graph.replies
    return caught.value


class TestErrors:
    async def test_it_carries_what_microsoft_says(self, graph: Graph) -> None:
        error = await failure(
            graph, teams.TeamsGetTeam(), refused(400, "BadRequest", "Invalid id.", "InvalidGuid"), team_id=TEAM
        )
        assert (error.status, error.code) == (400, "InvalidGuid")
        assert error.request_id == "94fb3b52-452a-4535-a601-69e0a90e3aa2"
        for part in ("refused the team: Invalid id.", "InvalidGuid", "HTTP 400", str(error.request_id)):
            assert part in str(error)

    async def test_an_expired_token(self, graph: Graph) -> None:
        reply = refused(401, "InvalidAuthenticationToken", "Lifetime validation failed, the token is expired.")
        assert "new sign-in" in str(await failure(graph, teams.TeamsListTeams(), reply))

    async def test_a_permission_an_administrator_approves(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsListChannelMessages(), refused(403, "Forbidden"), **IN_CHANNEL))
        assert "ChannelMessage.Read.All (an administrator has to approve it)" in said
        assert "belongs to the team" in said
        assert "never an application" not in said

    async def test_a_permission_a_person_accepts(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsListChats(), refused(403, "Forbidden")))
        assert "Chat.ReadBasic" in said
        assert "administrator" not in said

    async def test_sending_is_only_for_people(self, graph: Graph) -> None:
        reply = refused(403, "Forbidden", "Missing scope permissions on the request.")
        said = str(await failure(graph, teams.TeamsSendChannelMessage(), reply, **IN_CHANNEL, text="Hi"))
        assert "ChannelMessage.Send" in said
        assert "never an application on its own" in said

    async def test_an_application_on_its_own(self, graph: Graph) -> None:
        reply = refused(400, message="/me request is only valid with delegated authentication flow.")
        assert "sign-in of a person" in str(await failure(graph, teams.TeamsListTeams(), reply))

    async def test_what_is_not_there(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsGetTeam(), refused(404, "NotFound"), team_id=TEAM))
        assert "Check the ids" in said

    async def test_a_conflict_says_what_microsoft_says(self, graph: Graph) -> None:
        reply = refused(409, "Conflict", "Channel name already existed, please use other name.")
        error = await failure(graph, teams.TeamsCreateChannel(), reply, team_id=TEAM, name="General")
        assert "already existed" in str(error)
        assert "may have been" not in str(error)

    async def test_a_long_reason_keeps_the_advice(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsListChats(), refused(403, "Forbidden", "word " * 5_000)))
        assert len(said) < 2_000
        assert "Chat.ReadBasic" in said

    async def test_transcripts_turned_off_by_the_organization(self, graph: Graph) -> None:
        reply = refused(403, "Forbidden", "Disabled for this tenant.", "GraphAccessToTranscriptsDisabled")
        said = str(await failure(graph, teams.TeamsListTranscripts(), reply, meeting_id=MEETING))
        assert "turned off the access to transcripts" in said
        assert "OnlineMeetingTranscript" not in said

    @pytest.mark.parametrize("status", [200, 302, 404, 502])
    async def test_an_answer_that_is_not_of_graph(self, graph: Graph, status: int) -> None:
        def page() -> httpx.Response:
            return httpx.Response(status, html="<h1>Proxy</h1>", headers={"location": "https://evil.example/"})

        error = await failure(
            graph, teams.TeamsGetTeam(), *[page() for _ in range(3 if status == 502 else 1)], team_id=TEAM
        )
        assert f"not one of Microsoft Graph (HTTP {status})" in str(error)
        assert "Proxy" not in str(error)

    async def test_redirects_are_not_followed(self, graph: Graph) -> None:
        moved = httpx.Response(307, headers={"location": "https://evil.example/v1.0/chats"})
        said = str(await failure(graph, teams.TeamsSendChatMessage(), moved, chat_id=CHAT, text="Hi"))
        assert "may have been sent" in said
        assert len(graph.requests) == 1


class TestRepeating:
    @pytest.mark.parametrize(
        "passing",
        [lambda: refused(503, "ServiceUnavailable"), lambda: httpx.ConnectError("no"), lambda: httpx.ReadError("cut")],
        ids=["503", "connect", "cut"],
    )
    async def test_a_read_is_tried_again(self, graph: Graph, passing: Callable[[], Reply]) -> None:
        graph.answers(passing(), passing(), items({"id": TEAM}))
        assert (await call(teams.TeamsListTeams()))["count"] == 1
        assert len(graph.requests) == 3

    async def test_a_read_is_not_tried_for_ever(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsListTeams(), *[refused(503) for _ in range(3)]))
        assert "temporary" in said

    async def test_a_read_that_took_the_whole_time_is_not_tried_again(self, graph: Graph) -> None:
        await failure(graph, teams.TeamsListTeams(), httpx.ReadTimeout("slow"))
        assert len(graph.requests) == 1

    async def test_searches_are_reads(self, graph: Graph) -> None:
        graph.answers(refused(503), items(), refused(503), items())
        await call(teams.TeamsSearchMessages(), query="budget")
        await call(teams.TeamsGetPresence(), user_ids=[JANE])
        assert len(graph.requests) == 4

    async def test_a_limit_is_waited_for(self, graph: Graph, waits: list[float]) -> None:
        graph.answers(refused(429, "TooManyRequests", **{"retry-after": "3"}), items())
        await call(teams.TeamsListTeams())
        assert waits == [3]

    async def test_a_long_limit_is_reported(self, graph: Graph, waits: list[float]) -> None:
        reply = refused(429, "TooManyRequests", **{"retry-after": "120"})
        error = await failure(graph, teams.TeamsListTeams(), reply)
        assert (error.retry_after, waits) == (120, [])
        assert "Wait 120 seconds" in str(error)

    #: Every tool that changes something, with its last request about to be made.
    WRITES = [row for row in REQUESTS if not row[0]().read_only and row[0] is not teams.TeamsGetMessageImage]

    @pytest.mark.parametrize("row", WRITES, ids=[f"{index}-{row[0].__name__}" for index, row in enumerate(WRITES)])
    @pytest.mark.parametrize(
        ("reply", "doubtful"),
        [
            (lambda: httpx.ReadError("cut"), True),
            (lambda: httpx.ReadTimeout("slow"), True),
            (lambda: httpx.RemoteProtocolError("closed"), True),
            (lambda: refused(503, "ServiceUnavailable"), True),
            (lambda: httpx.Response(504, html="<h1>Timeout</h1>"), True),
            (lambda: httpx.ConnectError("no"), False),
            (lambda: refused(429, "TooManyRequests", **{"retry-after": "1"}), False),
        ],
        ids=["cut", "timeout", "closed", "503", "504", "connect", "429"],
    )
    async def test_a_change_is_never_repeated(
        self, graph: Graph, waits: list[float], row: Any, reply: Callable[[], Reply], doubtful: bool
    ) -> None:
        cls, arguments = row[:2]
        error = await failure(graph, cls(), reply(), **arguments)
        assert len(graph.requests) == 1
        assert not waits
        assert ("may have been" in str(error)) is doubtful
        assert ("Nothing was changed" in str(error)) is not doubtful

    @pytest.mark.parametrize(
        ("cls", "arguments"),
        [
            (teams.TeamsSendChatMessage, {"chat_id": CHAT, "text": "Hi"}),
            (teams.TeamsSendChannelMessage, {**IN_CHANNEL, "text": "Hi"}),
        ],
    )
    @pytest.mark.parametrize(
        "reply", [lambda: ok({}, 201), lambda: httpx.Response(201, text="<html>"), lambda: done(201)]
    )
    async def test_an_answer_that_does_not_say_the_message(
        self, graph: Graph, cls: Callable[..., Tool], arguments: dict[str, Any], reply: Callable[[], Reply]
    ) -> None:
        said = str(await failure(graph, cls(), reply(), **arguments))
        assert "Look at the conversation before you send it again" in said


# ---------------------------------------------------------------------------
# Reading messages
# ---------------------------------------------------------------------------


async def read(graph: Graph, **changes: Any) -> dict[str, Any]:
    graph.answers(ok(a_message(**changes)))
    return await call(teams.TeamsGetMessage(), **IN_CHANNEL, message_id=MESSAGE)


async def text_of(graph: Graph, content: str) -> str:
    return (await read(graph, body={"contentType": "html", "content": content}))["text"]


class TestReading:
    async def test_a_message(self, graph: Graph) -> None:
        mention = {
            "id": 0,
            "mentionText": "Jane Smith",
            "mentioned": {
                "application": None,
                "device": None,
                "conversation": None,
                "user": {"id": JANE, "displayName": "Jane Smith", "userIdentityType": "aadUser"},
            },
        }
        reactions = [{"reactionType": "like"}, {"reactionType": "like"}, {"reactionType": "💘"}]
        reactions.append({"reactionType": "custom", "displayName": "party parrot"})
        assert await read(
            graph,
            body={"contentType": "html", "content": 'Hello World <at id="0">Jane Smith</at>'},
            mentions=[mention],
            reactions=reactions,
            subject="Launch",
            importance="urgent",
            lastEditedDateTime="2021-03-28T22:00:00Z",
        ) == {
            "id": MESSAGE,
            "from": {"name": "Robin Kline", "id": ROBIN},
            "created": "2021-03-28T21:11:12.395Z",
            "edited": "2021-03-28T22:00:00Z",
            "subject": "Launch",
            "importance": "urgent",
            "text": "Hello World @Jane Smith",
            "mentions": [{"name": "Jane Smith", "id": JANE}],
            "reactions": {"like": 2, "💘": 1, "party parrot": 1},
            "link": f"https://teams.microsoft.com/l/message/{CHANNEL}/{MESSAGE}",
        }

    async def test_plain_text_is_not_html(self, graph: Graph) -> None:
        body = {"contentType": "text", "content": "if a <b> c & d"}
        assert (await read(graph, body=body))["text"] == "if a <b> c & d"

    @pytest.mark.parametrize(
        ("content", "text"),
        [
            ("<p>One</p><p>&nbsp;</p>\n<p>Two</p>", "One\n\nTwo"),
            ("<div><div>One</div>\n<div>Two<br>Three</div></div>", "One\nTwo\nThree"),
            ("a &lt;b&gt; &amp; c&nbsp;d", "a <b> & c d"),
            (
                'see <a href="https://x.example/a?b=1&amp;c=2">the plan</a>',
                "see the plan (https://x.example/a?b=1&c=2)",
            ),
            ('<a href="https://x.example/">https://x.example</a>', "https://x.example"),
            ('<a href="javascript:alert(1)">click</a>', "click"),
            ("<ul><li>one</li><li><p>two</p><ol><li>a</li><li>b</li></ol></li></ul>", "- one\n- two\n  1. a\n  2. b"),
            ("<blockquote><p>one</p><p>two</p></blockquote>answer", "> one\n> two\nanswer"),
            (
                '<codeblock class="Python"><code>def f():<br>    return 1</code></codeblock>',
                "```\ndef f():\n    return 1\n```",
            ),
            ("<table><tr><td><p>a</p></td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>", "a | b\nc | d"),
            ('<emoji id="smile" alt="😀" title="Smile"></emoji> ok', "😀 ok"),
            ('<customemoji id="x" alt="parrot" source="https://x.example"></customemoji>', ":parrot:"),
            ('<img src="https://x.example/a.gif" alt="a cat">', "[image: a cat]"),
            ("ok<script>alert(1)</script><style>p {}</style>", "ok"),
            ("<b>unclosed <i>tags", "unclosed tags"),
        ],
    )
    async def test_html_as_a_person_reads_it(self, graph: Graph, content: str, text: str) -> None:
        assert await text_of(graph, content) == text

    async def test_images_have_an_id_to_see_them(self, graph: Graph) -> None:
        source = f"{API}/{CHANNEL_PATH}/messages/{MESSAGE}/hostedContents/{IMAGE}/$value"
        content = f'<p>Look</p><p><img height="145" src="{source}" alt="image"></p>'
        message = await read(graph, body={"contentType": "html", "content": content})
        assert (message["text"], message["image_ids"]) == ("Look\n[image 1]", [IMAGE])

    async def test_files(self, graph: Graph) -> None:
        attachment = {"id": "1", "contentType": "reference", "contentUrl": FILE, "content": None, "name": "Plan.docx"}
        content = 'Here <attachment id="1"></attachment>'
        message = await read(graph, body={"contentType": "html", "content": content}, attachments=[attachment])
        assert message["text"] == "Here [file: Plan.docx]"
        assert message["attachments"] == [{"type": "file", "name": "Plan.docx", "link": FILE}]

    async def test_a_quoted_message(self, graph: Graph) -> None:
        sender = {"application": None, "device": None, "user": {"id": ROBIN, "displayName": "Adele Vance"}}
        quoted = {"messageId": "1728422677844", "messagePreview": "Hello World Jane Smith", "messageSender": sender}
        attachment = {"id": "1728422677844", "contentType": "messageReference", "content": json.dumps(quoted)}
        content = '<p></p>\n<attachment id="1728422677844"></attachment>\ntest reply\n<p></p>'
        message = await read(graph, body={"contentType": "html", "content": content}, attachments=[attachment])
        assert message["text"] == '[quotes Adele Vance: "Hello World Jane Smith"]\ntest reply'
        assert message["attachments"] == [
            {"type": "quoted message", "message_id": "1728422677844", "sender": "Adele Vance"}
        ]

    async def test_a_forwarded_message(self, graph: Graph) -> None:
        forwarded = {
            "originalMessageId": "1727881360458",
            "originalMessageContent": "<p>The <b>dates</b></p>",
            "originalMessageSender": {"user": {"id": ROBIN, "displayName": "Adele Vance"}},
        }
        attachment = {"id": "7", "contentType": "forwardedMessageReference", "content": json.dumps(forwarded)}
        body = {"contentType": "html", "content": '<attachment id="7"></attachment>'}
        message = await read(graph, body=body, attachments=[attachment])
        assert message["text"] == '[forwards Adele Vance: "The dates"]'

    async def test_the_words_of_a_card(self, graph: Graph) -> None:
        card = {
            "type": "AdaptiveCard",
            "body": [
                {"type": "TextBlock", "text": "Build failed"},
                {
                    "type": "FactSet",
                    "facts": [{"title": "Branch", "value": "main"}, {"title": "Base", "value": "main"}],
                },
            ],
            "actions": [{"type": "Action.OpenUrl", "title": "Open", "url": "https://x.example"}],
        }
        attachment = {"id": "9", "contentType": "application/vnd.microsoft.card.adaptive", "content": json.dumps(card)}
        body = {"contentType": "html", "content": '<attachment id="9"></attachment>'}
        message = await read(graph, body=body, attachments=[attachment])
        assert message["text"] == "[card]"
        assert message["attachments"] == [{"type": "card", "text": "Build failed\nBranch: main\nBase: main\nOpen"}]

    async def test_the_words_of_a_connector_card(self, graph: Graph) -> None:
        facts = [{"name": "Status", "value": "Yes"}, {"name": "Signed", "value": "Yes"}]
        card = {"summary": "Order 7", "title": "Order 7", "sections": [{"facts": facts}]}
        content_type = "application/vnd.microsoft.card.office365connector"
        attachment = {"id": "9", "contentType": content_type, "content": json.dumps(card)}
        message = await read(graph, attachments=[attachment])
        assert message["attachments"] == [{"type": "card", "text": "Order 7\nStatus: Yes\nSigned: Yes"}]

    @pytest.mark.parametrize(
        "nested", ["<ul><li>x", "<blockquote>x", '<a href="https://x.example/">x', "<table><tr><td>x"]
    )
    async def test_a_message_as_deep_as_it_fits(self, graph: Graph, nested: str) -> None:
        """Anyone can write one: what it takes to read it does not grow with its depth."""
        times = 100_000 // len(nested)
        closing = "</a>" * times if nested.startswith("<a") else ""
        body = {"contentType": "html", "content": nested * times + closing}
        content = teams._read_html(body["content"])[0]
        assert content.count("x") >= times
        assert len(content) < 40 * times
        assert len((await read(graph, body=body))["text"]) <= 50_000

    @pytest.mark.parametrize("content", ["not json", "[1]", None, "[" * 200_000])
    async def test_an_attachment_that_cannot_be_read(self, graph: Graph, content: str | None) -> None:
        attachment = {"id": "9", "contentType": "application/vnd.microsoft.card.adaptive", "content": content}
        message = await read(graph, attachments=[attachment])
        assert message["attachments"] == [{"type": "card"}]

    async def test_an_event(self, graph: Graph) -> None:
        detail = {"@odata.type": "#microsoft.graph.membersAddedEventMessageDetail"}
        body = {"contentType": "html", "content": "<systemEventMessage/>"}
        message = await read(graph, messageType="systemEventMessage", eventDetail=detail, body=body, **{"from": None})
        assert (message["event"], message["text"]) == ("members added", "")
        assert "from" not in message

    async def test_a_deleted_message(self, graph: Graph) -> None:
        body = {"contentType": "html", "content": ""}
        message = await read(graph, deletedDateTime="2021-03-28T22:00:00Z", body=body)
        assert (message["deleted"], message["text"]) == ("2021-03-28T22:00:00Z", "")

    async def test_a_message_of_an_application(self, graph: Graph) -> None:
        sender = {"device": None, "user": None, "application": {"id": "1", "displayName": "Build bot"}}
        message = await read(graph, **{"from": sender})
        assert message["from"] == {"name": "Build bot", "id": "1", "type": "application"}

    async def test_long_messages_are_cut_in_lists_and_whole_on_their_own(self, graph: Graph) -> None:
        long = a_message(body={"contentType": "text", "content": "x" * 30_000})
        graph.answers(items(long), items(*[long] * 50), ok(long))
        one = (await call(teams.TeamsListChatMessages(), chat_id=CHAT))["messages"]
        assert [(len(message["text"]), message["truncated"]) for message in one] == [(4_000, True)]
        many = (await call(teams.TeamsListChatMessages(), chat_id=CHAT, limit=50))["messages"]
        assert sum(len(message["text"]) for message in many) <= 60_000
        whole = await call(teams.TeamsGetMessage(), chat_id=CHAT, message_id=MESSAGE)
        assert len(whole["text"]) == 30_000
        assert "truncated" not in whole

    async def test_threads_with_their_latest_replies(self, graph: Graph) -> None:
        def reply(minute: int) -> dict[str, Any]:
            return a_message(id=str(minute), replyToId=MESSAGE, createdDateTime=f"2021-03-29T03:{minute}:00Z")

        busy = {**a_message(), "replies": [reply(49), reply(47), reply(48)]}
        paged = {**a_message(id="2"), "replies": [reply(50)], "replies@odata.nextLink": f"{API}/more"}
        quiet = {**a_message(id="3"), "replies": []}
        graph.answers(items(busy, paged, quiet))
        threads = (await call(teams.TeamsListChannelMessages(), **IN_CHANNEL, replies=2))["messages"]
        assert [thread["id"] for thread in threads] == [MESSAGE, "2", "3"]
        assert [[answer["id"] for answer in thread["replies"]] for thread in threads] == [["48", "49"], ["50"], []]
        assert [thread.get("more_replies") for thread in threads] == [True, True, None]


# ---------------------------------------------------------------------------
# Writing messages
# ---------------------------------------------------------------------------


async def written(graph: Graph, text: str, **arguments: Any) -> dict[str, Any]:
    graph.answers(ok(a_message(), 201))
    await call(teams.TeamsSendChannelMessage(), **IN_CHANNEL, text=text, **arguments)
    return graph.body()


class TestWriting:
    async def test_what_it_returns(self, graph: Graph) -> None:
        graph.answers(ok(a_message(), 201))
        assert await call(teams.TeamsSendChannelMessage(), **IN_CHANNEL, text="Hi") == {
            "sent": True,
            "message_id": MESSAGE,
            "created": "2021-03-28T21:11:12.395Z",
            "link": f"https://teams.microsoft.com/l/message/{CHANNEL}/{MESSAGE}",
        }

    @pytest.mark.parametrize(
        ("text", "content"),
        [
            ("a <b> & 'c' \"d\"", "a &lt;b&gt; &amp; 'c' \"d\""),
            ('<img src=x onerror="x()">', '&lt;img src=x onerror="x()"&gt;'),
            ("one\ntwo\r\n\r\nthree", "one<br>two<br><br>three"),
            ("- a\n  - b", "- a<br>&nbsp; - b"),
            (
                "See https://x.example/a?b=1&c=2.",
                'See <a href="https://x.example/a?b=1&amp;c=2">https://x.example/a?b=1&amp;c=2</a>.',
            ),
            ("(https://x.example/a_(b))", '(<a href="https://x.example/a_(b)">https://x.example/a_(b)</a>)'),
            ("write to a@Ana.example", "write to a@Ana.example"),
        ],
    )
    async def test_plain_text_is_shown_as_written(self, graph: Graph, text: str, content: str) -> None:
        assert await written(graph, text) == html_of(content)

    async def test_what_is_sent_reads_the_same(self, graph: Graph) -> None:
        text = "Hi <all> & co:\n\n- one\n  - two\nhttps://x.example/?a=1&b=2"
        sent = (await written(graph, text))["body"]["content"]
        assert await text_of(graph, sent) == text

    async def test_html_only_when_asked(self, graph: Graph) -> None:
        assert await written(graph, "<b>Hi</b>", format="html") == html_of("<b>Hi</b>")

    async def test_mentions(self, graph: Graph) -> None:
        people = [{"name": "Ana", "id": JANE}, {"name": "@Ana Ruiz", "id": ROBIN}]
        message = await written(graph, "@Ana Ruiz & @Ana, look <here>", mentions=people)
        assert message["body"]["content"] == '<at id="0">Ana Ruiz</at> &amp; <at id="1">Ana</at>, look &lt;here&gt;'
        assert message["mentions"] == [
            {
                "id": 0,
                "mentionText": "Ana Ruiz",
                "mentioned": {"user": {"displayName": "Ana Ruiz", "id": ROBIN, "userIdentityType": "aadUser"}},
            },
            {
                "id": 1,
                "mentionText": "Ana",
                "mentioned": {"user": {"displayName": "Ana", "id": JANE, "userIdentityType": "aadUser"}},
            },
        ]

    @pytest.mark.parametrize("after", ["", ".", ". Hi", ", hi", "- hi", "...", "'s turn", ")", "?", ":\nhi"])
    async def test_what_can_follow_a_mention(self, graph: Graph, after: str) -> None:
        message = await written(graph, f"@Ana{after}", mentions=[{"name": "Ana", "id": JANE}])
        assert message["body"]["content"] == f'<at id="0">Ana</at>{after}'.replace("\n", "<br>")

    async def test_a_mention_skips_the_longer_name_of_someone_else(self, graph: Graph) -> None:
        message = await written(graph, "@Ana-Maria told @Ana", mentions=[{"name": "Ana", "id": JANE}])
        assert message["body"]["content"] == '@Ana-Maria told <at id="0">Ana</at>'

    async def test_mentions_of_a_channel_and_a_team(self, graph: Graph) -> None:
        both = [{"name": "General", "id": CHANNEL, "type": "channel"}, {"name": "R&D", "id": TEAM, "type": "team"}]
        message = await written(graph, "<p>@General and @R&amp;D</p>", format="html", mentions=both)
        assert message["body"]["content"] == '<p><at id="0">General</at> and <at id="1">R&amp;D</at></p>'
        assert [mention["mentioned"] for mention in message["mentions"]] == [
            {"conversation": {"id": CHANNEL, "displayName": "General", "conversationIdentityType": "channel"}},
            {"conversation": {"id": TEAM, "displayName": "R&D", "conversationIdentityType": "team"}},
        ]

    async def test_an_at_inside_a_tag_is_not_a_mention(self, graph: Graph) -> None:
        text = '<a title="@Ana" href="https://x.example">x</a> @Ana'
        message = await written(graph, text, format="html", mentions=[{"name": "Ana", "id": JANE}])
        assert message["body"]["content"] == '<a title="@Ana" href="https://x.example">x</a> <at id="0">Ana</at>'

    @pytest.mark.parametrize(
        ("text", "mention", "said"),
        [
            ("Hi Ana", {"name": "Ana", "id": JANE}, 'has to say "@Ana"'),
            ("Hi @Anabel", {"name": "Ana", "id": JANE}, 'has to say "@Ana"'),
            ("Hi @Ana-Maria", {"name": "Ana", "id": JANE}, "not as the start of a longer name"),
            ("Hi @Ana\u2011Maria", {"name": "Ana", "id": JANE}, "not as the start of a longer name"),
            ("Hi @Ana.Ruiz", {"name": "Ana", "id": JANE}, "not as the start of a longer name"),
            ("Hi @Ana", {"name": "Ana", "id": "ana@contoso.com"}, "teams_find_people"),
            ("Hi @all", {"name": "all", "id": TEAM, "type": "team"}, "only people can be mentioned"),
        ],
    )
    async def test_a_mention_that_would_notify_nobody(
        self, graph: Graph, text: str, mention: dict[str, str], said: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(said)):
            await call(teams.TeamsSendChatMessage(), chat_id=CHAT, text=text, mentions=[mention])
        assert not graph.requests

    async def test_files_by_their_link(self, graph: Graph) -> None:
        message = await written(graph, "The plan", files=[FILE, FILE])
        first, second = message["attachments"]
        assert first["id"] != second["id"]
        assert first == {"id": first["id"], "contentType": "reference", "contentUrl": FILE}
        assert message["body"]["content"] == (
            f'The plan<attachment id="{first["id"]}"></attachment><attachment id="{second["id"]}"></attachment>'
        )

    async def test_a_file_without_text(self, graph: Graph) -> None:
        assert len((await written(graph, "", files=[FILE]))["attachments"]) == 1

    @pytest.mark.parametrize(
        "link",
        [
            "https://drive.google.com/file/d/1",
            "http://contoso.sharepoint.com/a.docx",
            "https://sharepoint.com.evil.example/a.docx",
            "https://evilsharepoint.com/a.docx",
            "/Users/ana/plan.docx",
            "https://[bad",
        ],
    )
    async def test_a_link_teams_does_not_take_as_a_file(self, graph: Graph, link: str) -> None:
        with pytest.raises(ValueError, match="SharePoint or OneDrive"):
            await call(teams.TeamsSendChatMessage(), chat_id=CHAT, text="Hi", files=[link])
        assert not graph.requests

    async def test_too_long(self, graph: Graph) -> None:
        with pytest.raises(ValueError, match="Teams takes about 100"):
            await call(teams.TeamsSendChatMessage(), chat_id=CHAT, text="ñ" * 60_000)
        assert not graph.requests

    async def test_deleting_in_a_chat_needs_who_signed_in(self, graph: Graph) -> None:
        graph.answers(me(), done())
        await call(teams.TeamsDeleteMessage(), chat_id=CHAT, message_id=MESSAGE)
        assert graph.call(0) == "GET me"
        assert graph.call() == f"POST users/{ROBIN}/{CHAT_PATH}/messages/{MESSAGE}/softDelete"

    async def test_an_image(self, graph: Graph) -> None:
        graph.answers(httpx.Response(200, content=b"made up", headers={"content-type": "image/png; q=1"}))
        details, file = await call(teams.TeamsGetMessageImage(), chat_id=CHAT, message_id=MESSAGE, image_id=IMAGE)
        assert details == {"type": "image/png", "size_bytes": 7}
        assert isinstance(file, File)
        assert (file.read(), file.extension) == (b"made up", ".png")

    @pytest.mark.parametrize("kind", ["text/html", "image/svg+xml", ""])
    async def test_what_is_not_an_image(self, graph: Graph, kind: str) -> None:
        graph.answers(httpx.Response(200, content=b"<svg/>", headers={"content-type": kind}))
        with pytest.raises(ValueError, match="not an image that can be shown"):
            await call(teams.TeamsGetMessageImage(), chat_id=CHAT, message_id=MESSAGE, image_id=IMAGE)


class TestDraftLink:
    async def test_it_sends_nothing(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEAMS_ACCESS_TOKEN")
        drafted = await call(
            teams.TeamsCreateDraftLink(),
            to=["ana+x@contoso.com", "luis@contoso.com"],
            topic="R&D plan",
            text="Hi all,\n50% done?",
        )
        assert drafted["sent"] is False
        assert drafted["link"] == (
            "https://teams.microsoft.com/l/chat/0/0?users=ana%2Bx@contoso.com,luis@contoso.com"
            "&topicName=R%26D%20plan&message=Hi%20all%2C%0A50%25%20done%3F"
        )
        assert parse_qs(urlsplit(drafted["link"]).query)["message"] == ["Hi all,\n50% done?"]
        assert not graph.requests

    @pytest.mark.parametrize(
        ("arguments", "said"),
        [({"to": [JANE]}, "not an email"), ({"to": ["ana@contoso.com"], "topic": "Plan"}, "two people")],
    )
    async def test_what_these_links_do_not_take(self, arguments: dict[str, Any], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(teams.TeamsCreateDraftLink(), **arguments)


# ---------------------------------------------------------------------------
# Teams, chats and people
# ---------------------------------------------------------------------------


class TestTeamsAndChannels:
    async def test_a_channel_of_another_team_says_which(self, graph: Graph) -> None:
        own = {"@odata.id": f"{API}/tenants/b3246f44/teams/{TEAM}/channels/{CHANNEL}", "id": CHANNEL}
        shared = {
            "@odata.id": f"{API}/tenants/b3246f44/teams/{OTHER_TEAM}/channels/19:561f@thread.tacv2",
            "id": "19:561f@thread.tacv2",
            "displayName": "Shared channel from Contoso",
            "membershipType": "shared",
            "isArchived": False,
        }
        graph.answers(items(own, shared))
        assert (await call(teams.TeamsListChannels(), team_id=TEAM.upper()))["channels"] == [
            {"id": CHANNEL},
            {
                "id": "19:561f@thread.tacv2",
                "team_id": OTHER_TEAM,
                "name": "Shared channel from Contoso",
                "type": "shared",
            },
        ]

    async def test_a_shared_channel_is_created_in_a_while(self, graph: Graph) -> None:
        graph.answers(done(202))
        created = await call(teams.TeamsCreateChannel(), team_id=TEAM, name="A", type="shared", owner=ROBIN)
        assert created["status"] == "being_created"
        assert "do not create it again" in created["note"]

    async def test_members(self, graph: Graph) -> None:
        owner = {"id": "ZWU=", "roles": ["owner"], "displayName": "Jane", "userId": JANE, "email": "jane@contoso.com"}
        graph.answers(items(owner, {"id": "ZWV=", "roles": [], "displayName": "Robin", "userId": ROBIN, "email": None}))
        assert (await call(teams.TeamsListMembers(), team_id=TEAM))["members"] == [
            {"name": "Jane", "email": "jane@contoso.com", "user_id": JANE, "role": "owner"},
            {"name": "Robin", "user_id": ROBIN, "role": "member"},
        ]

    @pytest.mark.parametrize(
        ("arguments", "permission"),
        [
            ({"team_id": TEAM}, "TeamMember.ReadWriteNonOwnerRole.All"),
            ({"team_id": TEAM, "role": "owner"}, "TeamMember.ReadWrite.All"),
            (IN_CHANNEL, "ChannelMember.ReadWrite.All"),
            ({"chat_id": CHAT}, "Chat.ReadWrite,"),
        ],
    )
    async def test_the_permission_to_add_someone(
        self, graph: Graph, arguments: dict[str, str], permission: str
    ) -> None:
        error = await failure(graph, teams.TeamsAddMember(), refused(403), user=JANE, **arguments)
        assert f"needs the permission {permission}" in str(error)


class TestChats:
    async def test_listed(self, graph: Graph) -> None:
        member = {"roles": [], "displayName": "Tony Stark", "userId": JANE, "email": "starkt@contoso.com"}
        chat = {
            "id": CHAT,
            "topic": None,
            "createdDateTime": "2020-12-03T19:41:07.054Z",
            "lastUpdatedDateTime": "2020-12-08T23:53:11.012Z",
            "chatType": "group",
            "webUrl": "https://teams.microsoft.com/l/chat/x",
            "members": [member] * 25,
        }
        graph.answers(items(chat), ok(chat))
        listed = (await call(teams.TeamsListChats()))["chats"][0]
        assert (len(listed["members"]), listed["more_members"]) == (10, True)
        assert listed["renamed_or_members_changed"] == "2020-12-08T23:53:11.012Z"
        whole = await call(teams.TeamsGetChat(), chat_id=CHAT)
        assert len(whole["members"]) == 25
        assert "more_members" not in whole

    async def test_with_one_person(self, graph: Graph) -> None:
        graph.answers(me(), ok({"id": CHAT, "chatType": "oneOnOne"}, 201))
        opened = await call(teams.TeamsCreateChat(), members=["jane@contoso.com"])
        assert opened == {"id": CHAT, "type": "oneOnOne"}
        assert [graph.call(0), graph.call(1)] == ["GET me", "POST chats"]
        assert graph.body() == {
            "chatType": "oneOnOne",
            "members": [member_of(ROBIN, "owner"), member_of("jane@contoso.com", "owner")],
        }

    async def test_a_group(self, graph: Graph) -> None:
        graph.answers(me(), ok({"id": CHAT}, 201))
        # The person who signed in is only there once, however they are written.
        members = ["Robin.Kline@contoso.com", ROBIN.upper(), "jane@contoso.com"]
        await call(teams.TeamsCreateChat(), members=members, guests=[JANE], topic="Launch")
        assert graph.body() == {
            "chatType": "group",
            "topic": "Launch",
            "members": [
                member_of(ROBIN, "owner"),
                member_of("jane@contoso.com", "owner"),
                member_of(JANE, "guest"),
            ],
        }

    async def test_a_topic_makes_a_group_of_two(self, graph: Graph) -> None:
        graph.answers(me(), ok({"id": CHAT}, 201))
        await call(teams.TeamsCreateChat(), members=[JANE], topic="Launch")
        assert graph.body()["chatType"] == "group"

    async def test_with_nobody(self, graph: Graph) -> None:
        graph.answers(me())
        with pytest.raises(ValueError, match="who the chat is with"):
            await call(teams.TeamsCreateChat(), members=["robin@contoso.com"])
        assert len(graph.requests) == 1

    async def test_it_is_created_once(self, graph: Graph) -> None:
        error = await failure(graph, teams.TeamsCreateChat(), me(), httpx.ReadError("cut"), members=[JANE])
        assert "may have been made" in str(error)
        assert len(graph.requests) == 2

    async def test_who_signed_in_has_to_be_known(self, graph: Graph) -> None:
        error = await failure(graph, teams.TeamsCreateChat(), ok({"id": "../x"}), members=[JANE])
        assert "who signed in" in str(error)


class TestSearch:
    async def test_found(self, graph: Graph) -> None:
        def hit(**where: Any) -> dict[str, Any]:
            sender = {"emailAddress": {"name": "Goncalo Torres", "address": "gtorres@contoso.com"}}
            return {
                "hitId": "AAMk",
                "rank": 1,
                "summary": "...<c0>Test</c0> with the TDF account &amp; more",
                "resource": {
                    "@odata.type": "microsoft.graph.chatMessage",
                    "id": "1657782060227",
                    "createdDateTime": "2022-07-14T07:01:01Z",
                    "subject": "",
                    "from": sender,
                    "webLink": "https://outlook.office365.com/owa/?ItemID=AAMk",
                    **where,
                },
            }

        in_channel = hit(channelIdentity={"teamId": TEAM, "channelId": CHANNEL})
        box = {"hits": [hit(channelIdentity={}, chatId=CHAT), in_channel], "total": 2, "moreResultsAvailable": True}
        graph.answers(items({"searchTerms": ["test"], "hitsContainers": [box]}))
        found = await call(teams.TeamsSearchMessages(), query="test", offset=50)
        assert (found["count"], found["has_more"], found["next_offset"]) == (2, True, 52)
        assert found["messages"][0] == {
            "id": "1657782060227",
            "chat_id": CHAT,
            "from": {"name": "Goncalo Torres", "email": "gtorres@contoso.com"},
            "created": "2022-07-14T07:01:01Z",
            "fragment": "...Test with the TDF account & more",
            "link": "https://outlook.office365.com/owa/?ItemID=AAMk",
        }
        assert (found["messages"][1]["team_id"], found["messages"][1]["channel_id"]) == (TEAM, CHANNEL)

    @pytest.mark.parametrize(("parent", "reply_to"), [("1657782000000", "1657782000000"), ("1657782060227", None)])
    async def test_the_thread_of_a_reply_comes_from_its_link(
        self, graph: Graph, parent: str, reply_to: str | None
    ) -> None:
        """A search leaves out `replyToId`, and a reply cannot be read without the first message of its thread."""
        link = f"https://teams.microsoft.com/l/message/{CHANNEL}/1657782060227?groupId={TEAM}&parentMessageId={parent}"
        message = {"id": "1657782060227", "webUrl": link, "channelIdentity": {"teamId": TEAM, "channelId": CHANNEL}}
        graph.answers(items({"hitsContainers": [{"hits": [{"resource": message}]}]}))
        found = (await call(teams.TeamsSearchMessages(), query="test"))["messages"][0]
        assert (found["id"], found.get("reply_to_id"), found["link"]) == ("1657782060227", reply_to, link)

    async def test_nothing_found(self, graph: Graph) -> None:
        graph.answers(items({"hitsContainers": [{"total": 0, "moreResultsAvailable": False}]}))
        assert await call(teams.TeamsSearchMessages(), query="test") == {
            "messages": [],
            "count": 0,
            "has_more": False,
            "next_offset": None,
        }

    async def test_both_permissions(self, graph: Graph) -> None:
        said = str(await failure(graph, teams.TeamsSearchMessages(), refused(403), query="test"))
        assert "Chat.Read and ChannelMessage.Read.All (an administrator has to approve it)" in said


class TestPeople:
    async def test_found(self, graph: Graph) -> None:
        person = {"id": JANE, "displayName": "Jane", "mail": None, "userPrincipalName": "jane@contoso.com"}
        graph.answers(items(person))
        assert (await call(teams.TeamsFindPeople(), query="jane"))["people"] == [
            {"id": JANE, "name": "Jane", "sign_in": "jane@contoso.com"}
        ]

    async def test_the_next_page_searches_too(self, graph: Graph) -> None:
        graph.answers(items())
        await call(
            teams.TeamsFindPeople(), query="jane", cursor=f"{API}/users?$search=%22displayName:jane%22&$skiptoken=1"
        )
        assert graph.last.headers["consistencylevel"] == "eventual"

    async def test_presence(self, graph: Graph) -> None:
        busy = {
            "id": ROBIN,
            "availability": "Busy",
            "activity": "InAMeeting",
            "statusMessage": {"message": {"content": "<p>Back at 5</p>", "contentType": "html"}},
            "outOfOfficeSettings": {"message": None, "isOutOfOffice": False},
        }
        away = {
            "id": JANE,
            "availability": "Away",
            "activity": "Away",
            "outOfOfficeSettings": {"message": "On holiday", "isOutOfOffice": True},
        }
        graph.answers(items(busy, away))
        assert (await call(teams.TeamsGetPresence(), user_ids=[ROBIN, JANE]))["people"] == [
            {"user_id": ROBIN, "availability": "Busy", "activity": "InAMeeting", "status_message": "Back at 5"},
            {
                "user_id": JANE,
                "availability": "Away",
                "activity": "Away",
                "out_of_office": True,
                "out_of_office_message": "On holiday",
            },
        ]

    @pytest.mark.parametrize(
        ("arguments", "action", "body"),
        [
            (
                {"status": "DoNotDisturb", "minutes": 90},
                "setUserPreferredPresence",
                {"availability": "DoNotDisturb", "activity": "DoNotDisturb", "expirationDuration": "PT90M"},
            ),
            ({"status": "Offline"}, "setUserPreferredPresence", {"availability": "Offline", "activity": "OffWork"}),
            ({"status": "Automatic"}, "clearUserPreferredPresence", {}),
        ],
    )
    async def test_the_own_status(self, graph: Graph, arguments: dict[str, Any], action: str, body: Any) -> None:
        graph.answers(me(), done(200))
        assert await call(teams.TeamsSetPresence(), **arguments) == {"status": arguments["status"]}
        assert graph.call() == f"POST users/{ROBIN}/presence/{action}"
        assert graph.body() == body


# ---------------------------------------------------------------------------
# Meetings
# ---------------------------------------------------------------------------


class TestMeetings:
    async def test_only_the_online_ones_are_listed(self, graph: Graph) -> None:
        following = f"{API}/me/calendarView?startDateTime=a&endDateTime=b&$skip=2"
        graph.answers(items(an_event(), an_event(isOnlineMeeting=False, onlineMeeting=None), following=following))
        listed = await call(teams.TeamsListMeetings(), start="2027-01-15T00:00:00Z", end="2027-01-16T00:00:00Z")
        assert (listed["count"], listed["next_cursor"]) == (1, following)
        assert listed["meetings"] == [
            {
                "event_id": EVENT,
                "subject": "Launch",
                "start": "2027-01-15T09:00:00.0000000",
                "end": "2027-01-15T10:00:00.0000000",
                "timezone": "UTC",
                "organizer": {"name": "Robin Kline", "email": "robin@contoso.com"},
                "is_organizer": True,
                "response": "organizer",
                "attendees": ["samanthab@contoso.com"],
                "join_url": JOIN_URL,
                "link": "https://outlook.office365.com/owa/?itemid=AAMk",
            }
        ]

    @pytest.mark.parametrize(
        ("changes", "said"),
        [
            ({"end": "2027-01-15T00:00:00Z"}, "end has to be after start"),
            ({"start": "2027-01-15T00:00:00"}, "offset from UTC"),
            ({"timezone": 'UTC"\r\nX: y'}, "not the name of a timezone"),
        ],
    )
    async def test_between_two_moments(self, graph: Graph, changes: dict[str, str], said: str) -> None:
        dates = {"start": "2027-01-15T00:00:00Z", "end": "2027-01-16T00:00:00Z", **changes}
        with pytest.raises(ValueError, match=said):
            await call(teams.TeamsListMeetings(), **dates)
        assert not graph.requests

    async def test_found_by_its_link(self, graph: Graph) -> None:
        def person(name: str, id: str, role: str) -> dict[str, Any]:
            user = {"id": id, "displayName": name, "tenantId": None}
            return {"identity": {"application": None, "user": user}, "upn": f"{name}@contoso.com", "role": role}

        meeting = {
            "id": MEETING,
            "subject": "Test Meeting.",
            "startDateTime": "2027-01-15T09:00:00Z",
            "endDateTime": "2027-01-15T10:00:00Z",
            "joinWebUrl": JOIN_URL,
            "chatInfo": {"threadId": CHAT, "messageId": "0"},
            "participants": {
                "attendees": [person("tyler", JANE, "attendee")],
                "organizer": person("jasmine", ROBIN, "presenter"),
            },
            "lobbyBypassSettings": {"scope": "organization", "isDialInBypassEnabled": False},
            "allowedPresenters": "everyone",
            "allowTranscription": True,
            "recordAutomatically": False,
            "joinMeetingIdSettings": {"isPasscodeRequired": True, "joinMeetingId": "123", "passcode": "S3cret"},
        }
        graph.answers(items(meeting))
        found = await call(teams.TeamsGetMeeting(), join_url=JOIN_URL)
        assert found == {
            "meeting_id": MEETING,
            "subject": "Test Meeting.",
            "start": "2027-01-15T09:00:00Z",
            "end": "2027-01-15T10:00:00Z",
            "organizer": {"email": "jasmine@contoso.com", "name": "jasmine", "id": ROBIN, "role": "presenter"},
            "attendees": [{"email": "tyler@contoso.com", "name": "tyler", "id": JANE}],
            "chat_id": CHAT,
            "join_url": JOIN_URL,
            "options": {
                "who_skips_the_lobby": "organization",
                "who_presents": "everyone",
                "transcription_allowed": True,
            },
        }

    async def test_not_found_by_its_link(self, graph: Graph) -> None:
        error = await failure(graph, teams.TeamsGetMeeting(), items(), join_url=JOIN_URL)
        assert "no meeting with that link" in str(error)

    async def test_a_quote_in_the_link_does_not_end_the_filter(self, graph: Graph) -> None:
        graph.answers(items({"id": MEETING}))
        await call(teams.TeamsGetMeeting(), join_url="https://teams.microsoft.com/x'or'1")
        assert graph.params() == {"$filter": "JoinWebUrl eq 'https://teams.microsoft.com/x''or''1'"}

    async def test_created_without_a_link(self, graph: Graph) -> None:
        graph.answers(ok(an_event(onlineMeeting=None), 201))
        dates = {"start": "2027-01-15T10:00:00Z", "end": "2027-01-15T11:00:00Z"}
        created = await call(teams.TeamsCreateMeeting(), subject="Launch", **dates)
        assert "do not create it again" in created["note"]

    async def test_a_cut_while_inviting(self, graph: Graph) -> None:
        dates = {"start": "2027-01-15T10:00:00Z", "end": "2027-01-15T11:00:00Z"}
        error = await failure(graph, teams.TeamsCreateMeeting(), httpx.ReadError("cut"), subject="Launch", **dates)
        assert "teams_list_meetings before trying again" in str(error)

    @pytest.mark.parametrize(
        ("changes", "said"),
        [
            ({"start": "2027-01-15T10:00:00"}, "the same way"),
            ({"start": "2027-01-15T10:00:00", "end": "2027-01-15T11:00:00"}, "or a timezone"),
            ({"timezone": "Europe/Madrid"}, "not with both"),
            ({"end": "2027-01-15T10:00:00Z"}, "has to end after"),
            ({"attendees": ["Ana Ruiz"]}, "not an email address"),
        ],
    )
    async def test_a_meeting_that_makes_no_sense(self, graph: Graph, changes: dict[str, Any], said: str) -> None:
        meeting = {"start": "2027-01-15T10:00:00Z", "end": "2027-01-15T11:00:00Z", **changes}
        with pytest.raises(ValueError, match=said):
            await call(teams.TeamsCreateMeeting(), subject="Launch", **meeting)
        assert not graph.requests

    async def test_the_people_already_invited_stay(self, graph: Graph) -> None:
        def invited(address: str, kind: str = "required") -> dict[str, Any]:
            status = {"response": "accepted", "time": "2027-01-01T00:00:00Z"}
            return {"type": kind, "status": status, "emailAddress": {"name": address, "address": address}}

        now = [invited("a@contoso.com", "optional"), invited("b@contoso.com"), invited("room@contoso.com", "resource")]
        graph.answers(ok({"id": EVENT, "attendees": now}), ok(an_event()))
        await call(
            teams.TeamsUpdateMeeting(),
            event_id=EVENT,
            add_attendees=["c@contoso.com", "A@contoso.com"],
            remove_attendees=["B@contoso.com"],
        )
        assert (graph.call(0), graph.params(0)) == (f"GET me/events/{EVENT}", {"$select": "attendees"})
        assert graph.call() == f"PATCH me/events/{EVENT}"
        assert graph.body() == {
            "attendees": [
                {"emailAddress": {"name": "a@contoso.com", "address": "a@contoso.com"}, "type": "optional"},
                {"emailAddress": {"name": "room@contoso.com", "address": "room@contoso.com"}, "type": "resource"},
                {"emailAddress": {"address": "c@contoso.com"}, "type": "required"},
            ]
        }

    async def test_removing_who_is_not_invited(self, graph: Graph) -> None:
        graph.answers(ok({"attendees": []}))
        with pytest.raises(ValueError, match="is not invited"):
            await call(teams.TeamsUpdateMeeting(), event_id=EVENT, remove_attendees=["b@contoso.com"])
        assert len(graph.requests) == 1

    async def test_an_unknown_list_of_people_is_not_replaced(self, graph: Graph) -> None:
        error = await failure(
            graph, teams.TeamsUpdateMeeting(), ok({}), event_id=EVENT, add_attendees=["b@contoso.com"]
        )
        assert "Nothing was changed" in str(error)


VTT = """WEBVTT

00:00:01.500 --> 00:00:04.000\x20
<v Ana Ruiz>Hello, thanks for joining.</v>

00:00:04.000 --> 00:00:07.200\x20
<v Ana Ruiz>Shall we &lt;start&gt;?</v>

01:02:08.000 --> 01:02:09.000
<v Luis>Yes.</v>
"""


class TestTranscripts:
    async def test_listed(self, graph: Graph) -> None:
        transcript = {
            "id": TRANSCRIPT,
            "meetingId": MEETING,
            "createdDateTime": "2021-09-17T06:09:24.8968037Z",
            "endDateTime": "2021-09-17T07:27:25.2346000Z",
            "transcriptContentUrl": f"{API}/$metadata#made-up",
        }
        graph.answers(items(transcript))
        assert (await call(teams.TeamsListTranscripts(), meeting_id=MEETING))["transcripts"] == [
            {"id": TRANSCRIPT, "start": "2021-09-17T06:09:24.8968037Z", "end": "2021-09-17T07:27:25.2346000Z"}
        ]

    async def test_read(self, graph: Graph) -> None:
        graph.answers(httpx.Response(200, text=VTT))
        said = await call(teams.TeamsGetTranscript(), meeting_id=MEETING, transcript_id=TRANSCRIPT)
        text = "[00:00:01] Ana Ruiz: Hello, thanks for joining. Shall we <start>?\n[01:02:08] Luis: Yes."
        assert said == {"text": text, "total_chars": len(text), "has_more": False, "next_offset": None}

    @pytest.mark.parametrize(
        ("cues", "text"),
        [
            (["<v Ana>One.</v>", "<v Ana>Two\nthree.</v>"], "[00:00:00] Ana: One. Two three."),
            (["<v Ana>One.</v>", "<v Luis>Two\nthree.</v>"], "[00:00:00] Ana: One.\n[00:00:10] Luis: Two three."),
            (["<v Ana>\nOne.</v>"], "[00:00:00] Ana: One."),
            (["<v Ana>One.</v>\n<v Luis>Two\nthree.</v>"], "[00:00:00] Ana: One.\n[00:00:00] Luis: Two three."),
            (["<v Ana>One.</v>", "Two."], "[00:00:00] Ana: One.\n[00:00:10] Two."),
            (["One", "two\nthree."], "[00:00:00] One\n[00:00:10] two three."),
        ],
    )
    async def test_turns_of_several_lines(self, graph: Graph, cues: list[str], text: str) -> None:
        vtt = "\n\n".join(f"00:00:{index}0.000 --> 00:00:{index}9.000\n{cue}" for index, cue in enumerate(cues))
        graph.answers(httpx.Response(200, text=f"WEBVTT\n\n{vtt}\n"))
        said = await call(teams.TeamsGetTranscript(), meeting_id=MEETING, transcript_id=TRANSCRIPT)
        assert said["text"] == text

    async def test_in_parts(self, graph: Graph) -> None:
        cues = "".join(
            f"\n00:{index:02}:00.000 --> 00:{index:02}:09.000\n<v {'AB'[index % 2]}>{'word ' * 20}</v>\n"
            for index in range(60)
        )
        graph.answers(*[httpx.Response(200, text=f"WEBVTT\n{cues}") for _ in range(2)])
        ids = {"meeting_id": MEETING, "transcript_id": TRANSCRIPT, "max_chars": 5_000}
        first = await call(teams.TeamsGetTranscript(), **ids)
        assert (len(first["text"]), first["has_more"], first["next_offset"]) == (5_000, True, 5_000)
        second = await call(teams.TeamsGetTranscript(), **ids, offset=5_000)
        assert second["has_more"] is False
        assert len(first["text"] + second["text"]) == first["total_chars"]

    async def test_without_who_said_it(self, graph: Graph) -> None:
        graph.answers(
            refused(403, "Forbidden", "Disabled for this tenant.", "SpeakerAttributionNotAllowed"),
            httpx.Response(200, text="WEBVTT\n\n00:00:16.246 --> 00:00:17.726\nThis is a\ntest.\n"),
        )
        said = await call(teams.TeamsGetTranscript(), meeting_id=MEETING, transcript_id=TRANSCRIPT)
        assert graph.last.headers["accept"] == "application/vnd.microsoft.graph.transcript+text"
        assert said["text"] == "[00:00:16] This is a test."
        assert "who said" in said["note"]

    async def test_another_refusal_is_not_tried_again(self, graph: Graph) -> None:
        ids = {"meeting_id": MEETING, "transcript_id": TRANSCRIPT}
        error = await failure(graph, teams.TeamsGetTranscript(), refused(403, "Forbidden"), **ids)
        assert "OnlineMeetingTranscript.Read.All (an administrator has to approve it)" in str(error)
