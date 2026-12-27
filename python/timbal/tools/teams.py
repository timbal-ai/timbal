"""Microsoft Teams tools over Microsoft Graph v1.0: teams, channels, chats, messages, people, meetings and presence.

Connection, first match wins:

- Tool field ``token``.
- ``Integration("teams")`` credentials, with the token in ``token`` as in the other Microsoft tools.
- Env ``TEAMS_ACCESS_TOKEN``, read only without an integration, so a server's settings never complete someone else's
  connection.

The token is the sign-in of a person (delegated permissions), and the tools do what that person can do. Renewing it is
up to the integration. An application on its own can read teams and channels, but Microsoft does not let it send
messages, so there is no client id and secret here. The token only goes to ``graph.microsoft.com``. Redirects are not
followed, and a ``next_cursor``, which is a whole address, is checked before it is used.

What shapes these tools, from https://learn.microsoft.com/en-us/graph/teams-concept-overview:

- Every description names the least permission the tool needs, and whether an administrator has to approve it
  (https://learn.microsoft.com/en-us/graph/permissions-reference). Reading channel messages, members and transcripts
  does, sending does not.
- Messages are HTML. They are read as text, and what a model writes is escaped unless it asks for HTML.
- Nothing that changes something is ever repeated: when the connection is cut, the message may already be there.
- Teams is not to be polled: Microsoft's terms allow to look for changes once a day at most, and give change
  notifications for the rest (https://learn.microsoft.com/en-us/graph/api/resources/teams-api-overview).

Reading tools declare ``read_only``. The others write to people or change something, and ``TeamsGetMessageImage``
leaves a copy of the image wherever the run keeps its files.
"""

import asyncio
import html
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple
from urllib.parse import quote, unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ..types.file import File
from ._address import provider_url

if TYPE_CHECKING:
    import httpx

_PROVIDER = "Microsoft Teams"
_HOST = "graph.microsoft.com"
_API = f"https://{_HOST}/v1.0"
_ENV = "TEAMS_ACCESS_TOKEN"
_MAX_ERROR = 1_000
#: Seconds between the attempts of a read. Writes have one attempt.
_READ_RETRIES = (0.5, 2.0)
#: The longest wait a limit can ask for before it is reported instead.
_MAX_WAIT = 10.0

#: Characters of one message in a list, and of all of them together.
_MAX_LISTED_TEXT = 4_000
_MAX_LIST = 60_000
_MAX_TEXT = 50_000
#: People shown of each chat in a list.
_MAX_LISTED_MEMBERS = 10
_MAX_CARD = 2_000
#: What Teams takes for a message with everything in it.
#: https://learn.microsoft.com/en-us/microsoftteams/limits-specifications-teams
_MAX_MESSAGE_BYTES = 100 * 1024
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_IMAGES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}

_TOKEN = re.compile(r"[\x21-\x7e]+")
_GUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_THREAD = re.compile(r"[0-9]+:(?!.*\.\.)[A-Za-z0-9_.@=+-]+")
_MESSAGE = re.compile(r"[0-9]{1,32}")
_OPAQUE = re.compile(r"(?!.*\.\.)[A-Za-z0-9_=+/:@.-]{8,2048}")
_EMAIL = re.compile(r"[^\s@/\\?#%\"<>]+@[^\s@/\\?#%\"<>]+\.[^\s@/\\?#%\"<>.]+")
_LINK = re.compile(r"https?://[^\s<>\"]+")
_TAG = re.compile(r"<[^<>]*>")
_PARENT = re.compile(r"[?&]parentMessageId=([0-9]+)")
_HOSTED = re.compile(r"/hostedContents/([^/]+)/\$value")
#: ``teams('<id>')`` is how an address of Graph can write ``teams/<id>``.
_KEY = re.compile(r"\('([^'/]*)'\)")
_TIMEZONE = re.compile(r"[A-Za-z0-9_/+() .-]{1,64}")
_CUE = re.compile(r"((?:\d{2,}:)?\d{2}:\d{2})\.\d{3}\s+-->\s")
_VOICE = re.compile(r"<v(?:\.[^\s>]*)?\s([^>]*)>")
_CHANNEL_NAME = re.compile(r"[~#%&*{}+/\\:<>?|'\",]|\.\.|^[_.]|\.$")

#: Delegated permissions that an administrator of the organization has to approve. People accept the others
#: themselves, unless their organization does not let them.
_ADMIN = frozenset(
    {
        "Channel.Create",
        "ChannelMember.Read.All",
        "ChannelMember.ReadWrite.All",
        "ChannelMessage.Read.All",
        "ChannelMessage.ReadWrite",
        "OnlineMeetingTranscript.Read.All",
        "TeamMember.Read.All",
        "TeamMember.ReadWrite.All",
        "TeamMember.ReadWriteNonOwnerRole.All",
    }
)
#: What Microsoft only lets a person do.
_PEOPLE_ONLY = frozenset({"ChannelMessage.Send", "ChatMessage.Send"})

_MAY_BE_SENT = (
    "The message may have been sent. Look at the conversation before you send it again: a second one would reach "
    "everyone too."
)
_MAY_BE_DONE = "The change may have been made: check it before trying again."
_MAY_BE_INVITED = (
    "The change may have been made, and the people of the meeting told. Check it with teams_list_meetings before "
    "trying again."
)

_TOKEN_ADVICE = "The access token is not valid or has expired. The connection needs a new sign-in to Microsoft."
_PERSON_ADVICE = (
    "This needs the sign-in of a person (delegated permissions). The token belongs to an application on its own."
)
_ID_ADVICE = (
    "Check the ids, and that the person who signed in can see it: Teams also answers this about what they cannot see."
)
_INNER_ADVICE = {
    "GraphAccessToTranscriptsDisabled": "The organization has turned off the access to transcripts for applications. "
    "Only its Teams administrator can change it.",
}

_Format = Literal["text", "html"]
_Importance = Literal["normal", "high", "urgent"]


class TeamsError(ValueError):
    """Microsoft Graph refused a request, or did not answer it. ``code`` is the most detailed one it gives."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        temporary: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.retry_after = retry_after
        self.temporary = temporary


class TeamsMention(BaseModel):
    """Someone, a channel or a team to notify."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1, description="Name exactly as it comes after an @ in the text: 'Ana Ruiz' for '@Ana Ruiz'."
    )
    id: str = Field(description="Id of the person, from teams_find_people or the members, of the channel or the team.")
    type: Literal["user", "channel", "team"] = Field(
        "user", description="'channel' and 'team' notify everyone there, and only work in a channel."
    )


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class _Connection(NamedTuple):
    token: str

    def scrub(self, text: str) -> str:
        return text.replace(self.token, "[token]")


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


async def _connect(tool: Any) -> _Connection:
    token = _secret(tool.token)
    connected = isinstance(tool.integration, Integration)
    if not token:
        token = _secret((await tool.integration.resolve()).get("token")) if connected else _secret(os.getenv(_ENV))
    if not token:
        error = CredentialNotAvailable(_PROVIDER, missing=["token"], env_vars=[] if connected else [_ENV])
        # That error lets the platform run the tool with a connection of its own: never instead of the one chosen
        # here, since the message would then leave in someone else's name.
        raise ValueError(str(error)) if connected else error
    if not _TOKEN.fullmatch(token):
        raise ValueError("The Microsoft Teams token has characters no token has. Copy it again.")
    return _Connection(token)


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _permission(name: str) -> str:
    return f"{name} (an administrator has to approve it)" if name in _ADMIN else name


def _error_code(error: dict[str, Any]) -> str | None:
    """The code of the deepest inner error: Microsoft asks to use the most detailed one that is understood."""
    code = None
    for _ in range(10):
        code = error.get("code") or code
        inner = error.get("innerError") or error.get("innererror")
        if not isinstance(inner, dict):
            break
        error = inner
    return str(code) if code else None


def _retry_after(response: "httpx.Response") -> float | None:
    value = response.headers.get("retry-after", "").strip()
    return float(value) if value.isascii() and value.isdigit() else None


def _failure(
    connection: _Connection, response: "httpx.Response", what: str, needs: str, doubt: str | None
) -> TeamsError:
    """What went wrong, in words that say what to do. `doubt` is what to say when a write may have happened."""
    status = response.status_code
    try:
        answer = response.json()
    except ValueError:
        answer = None
    error = answer.get("error") if isinstance(answer, dict) else None
    wait = _retry_after(response)
    if not isinstance(error, dict):
        message = f"The answer about {what} is not one of Microsoft Graph (HTTP {status})."
        code = request_id = None
        said = ""
    else:
        said = str(error.get("message") or "")
        detail = connection.scrub(" ".join(said.split())) or "no reason given"
        if len(detail) > _MAX_ERROR:
            detail = f"{detail[:_MAX_ERROR]}..."
        code = _error_code(error)
        inner = error.get("innerError") or error.get("innererror")
        request_id = str(inner.get("request-id") or "") or None if isinstance(inner, dict) else None
        facts = [code, f"HTTP {status}", f"request-id {request_id}" if request_id else None]
        facts = [connection.scrub(fact) for fact in facts if fact]
        message = f"Microsoft Graph refused {what}: {detail.rstrip('.')}. ({', '.join(facts)})"

    if code in _INNER_ADVICE:
        advice = _INNER_ADVICE[code]
    elif "delegated authentication" in said:
        advice = _PERSON_ADVICE
    elif status == 401:
        advice = _TOKEN_ADVICE
    elif status == 403:
        advice = (
            f"This needs the permission {_permission(needs)}, and that the person who signed in belongs to the team, "
            "channel, chat or meeting and is allowed to do it there."
        )
        if needs in _PEOPLE_ONLY:
            advice += " Microsoft only lets a person do it, never an application on its own."
    elif status == 404:
        advice = _ID_ADVICE
    elif status == 429:
        when = f"Wait {wait:g} seconds" if wait is not None else "Wait"
        advice = f"There were too many requests. {when} before trying again."
        advice += " Nothing was changed." if doubt else ""
    elif doubt and not 400 <= status < 500:
        advice = doubt
    elif status >= 500:
        advice = "This may be temporary: try once more in a while."
    else:
        advice = ""
    return TeamsError(
        f"{message} {advice}".strip(),
        status=status,
        code=code,
        request_id=request_id,
        retry_after=wait,
        temporary=status == 429 or status >= 500,
    )


def _cut(connection: _Connection, exc: Exception, what: str, doubt: str | None) -> TeamsError:
    """The error of a request without an answer."""
    import httpx

    reason = connection.scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
    if doubt and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
        return TeamsError(f"The connection failed before Microsoft answered about {what} ({reason}). {doubt}")
    # A read that waited for the whole timeout is not worth another one.
    passing = not isinstance(exc, httpx.TimeoutException)
    return TeamsError(f"Could not reach Microsoft for {what} ({reason}). Nothing was changed.", temporary=passing)


def _client() -> "httpx.AsyncClient":
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=False)


async def _request(
    connection: _Connection,
    method: str,
    address: "str | httpx.URL",
    *,
    what: str,
    needs: str,
    doubt: str | None = None,
    headers: dict[str, str] | None = None,
    **content: Any,
) -> "httpx.Response":
    """One request to Graph, made once. `address` is a path, or a cursor that was already checked."""
    import httpx

    url = f"{_API}/{address}" if isinstance(address, str) else address
    sent = {"Authorization": f"Bearer {connection.token}", **(headers or {})}
    try:
        async with _client() as client:
            response = await client.request(method, url, headers=sent, **content)
    except httpx.RequestError as exc:
        raise _cut(connection, exc, what, doubt) from None
    if not response.is_success:
        raise _failure(connection, response, what, needs, doubt)
    return response


def _object(response: "httpx.Response", what: str, doubt: str | None = None) -> dict[str, Any]:
    try:
        answer = response.json()
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        message = f"The answer about {what} is not one of Microsoft Graph (HTTP {response.status_code})."
        raise TeamsError(f"{message} {doubt or ''}".strip(), status=response.status_code)
    return answer


async def _repeated(read: Callable[[], Awaitable[Any]]) -> Any:
    """`read`, tried again when what failed may be passing. Only for requests that change nothing."""
    for delay in _READ_RETRIES:
        try:
            return await read()
        except TeamsError as error:
            wait = max(delay, error.retry_after or 0)
            if not error.temporary or wait > _MAX_WAIT:
                raise
        await asyncio.sleep(wait)
    return await read()


async def _get(
    connection: _Connection,
    address: "str | httpx.URL",
    *,
    what: str,
    needs: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    given = {name: str(value) for name, value in (params or {}).items() if value is not None}
    # An empty `params` would take away the ones a cursor has.
    options = {"params": given} if given else {}

    async def _read() -> dict[str, Any]:
        response = await _request(connection, "GET", address, what=what, needs=needs, headers=headers, **options)
        return _object(response, what)

    return await _repeated(_read)


async def _write(
    connection: _Connection, method: str, path: str, body: Any, *, what: str, needs: str, doubt: str = _MAY_BE_DONE
) -> dict[str, Any]:
    """A change, asked for once. Those that answer without content give an empty object."""
    response = await _request(connection, method, path, what=what, needs=needs, doubt=doubt, json=body)
    if response.status_code in (202, 204) or not response.content:
        return {}
    return _object(response, what, doubt)


def _plain(path: str) -> str:
    return _KEY.sub(r"/\1", path).strip("/").casefold()


def _cursor_url(cursor: str, path: str) -> "httpx.URL":
    """The address of the next page, if it is one of `path`.

    It carries the token and comes back through a model, so it can only continue the list it was given for. Graph may
    write the ``me`` of a path as ``users/<id>``, or leave it out.
    """
    url = provider_url(cursor, _HOST, provider=_PROVIDER)
    asked, own = _plain(url.path).removeprefix("v1.0/"), _plain(unquote(path))
    if own.startswith("me/"):
        own = own.removeprefix("me/")
        asked = re.sub(r"^(?:me|users/[^/]+)/", "", asked)
    if asked != own:
        raise ValueError(
            "That cursor is of another list. Use the next_cursor of this same tool with the same ids, or none to start "
            "again. Nothing was sent."
        )
    return url


async def _page(
    connection: _Connection,
    path: str,
    cursor: str | None,
    *,
    what: str,
    needs: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The items of a page, and what tells how to go on."""
    address = _cursor_url(cursor, path) if cursor else path
    options = {} if cursor else {"params": params}
    answer = await _get(connection, address, what=what, needs=needs, headers=headers, **options)
    items = answer.get("value")
    if not isinstance(items, list):
        raise TeamsError(f"Microsoft Graph answered without the list of {what}.")
    items = [item for item in items if isinstance(item, dict)]
    following = answer.get("@odata.nextLink") or None
    return items, {"count": len(items), "has_more": following is not None, "next_cursor": following}


# ---------------------------------------------------------------------------
# Ids and arguments
# ---------------------------------------------------------------------------


def _segment(value: str) -> str:
    return quote(value, safe=":@=")


def _team(value: str) -> str:
    if not _GUID.fullmatch(value.strip()):
        raise ValueError(
            f"{value!r} is not the id of a team, which looks like fbe2bf47-16c8-47cf-b4a5-4b9b187c508b. "
            "teams_list_teams gives them."
        )
    return value.strip()


def _thread(value: str, what: Literal["channel", "chat"]) -> str:
    # In a link of Teams they come encoded, as 19%3A...%40thread.v2.
    thread = unquote(value.strip())
    if not _THREAD.fullmatch(thread):
        finder = "teams_list_channels" if what == "channel" else "teams_list_chats"
        raise ValueError(
            f"{value!r} is not the id of a {what}, which looks like 19:4a95f7d8db4c4e7f@thread.tacv2. {finder} gives "
            "them."
        )
    return thread


def _message(value: str) -> str:
    if not _MESSAGE.fullmatch(value.strip()):
        raise ValueError(f"{value!r} is not the id of a message: it only has digits, such as 1616989510408.")
    return value.strip()


def _opaque(value: str, what: str, finder: str) -> str:
    value = value.strip()
    if not _OPAQUE.fullmatch(value):
        raise ValueError(f"{value[:80]!r} is not the id of {what}. {finder} gives them.")
    return quote(value, safe="=")


def _user(value: str) -> str:
    """A person, as their id or the email they sign in with."""
    value = value.strip()
    if not _GUID.fullmatch(value) and not _EMAIL.fullmatch(value):
        raise ValueError(
            f"{value!r} is neither the email of a person of the organization nor their id. teams_find_people gives "
            "both. Guests only work with their id."
        )
    return value


def _user_id(value: str) -> str:
    if not _GUID.fullmatch(value.strip()):
        raise ValueError(f"{value!r} is not the id of a person. teams_find_people gives it from their name or email.")
    return value.strip()


def _membership(user: str, *roles: str) -> dict[str, Any]:
    bound = _user(user).replace("'", "''")
    return {
        "@odata.type": "#microsoft.graph.aadUserConversationMember",
        "roles": list(roles),
        "user@odata.bind": f"{_API}/users('{bound}')",
    }


def _group(team_id: str | None, channel_id: str | None, chat_id: str | None) -> tuple[str, str]:
    """Where people belong, and what it is: a team, a channel or a chat."""
    if team_id and not channel_id and not chat_id:
        return f"teams/{_team(team_id)}", "team"
    place = _place(team_id, channel_id, chat_id)
    return place.path, "chat" if place.is_chat else "channel"


class _Place(NamedTuple):
    """Where a message is, or goes."""

    path: str
    is_chat: bool

    def needs(self, chat: str, channel: str) -> str:
        return chat if self.is_chat else channel


def _place(team_id: str | None, channel_id: str | None, chat_id: str | None) -> _Place:
    if chat_id and not team_id and not channel_id:
        return _Place(f"chats/{_segment(_thread(chat_id, 'chat'))}", True)
    if team_id and channel_id and not chat_id:
        return _Place(f"teams/{_team(team_id)}/channels/{_segment(_thread(channel_id, 'channel'))}", False)
    raise ValueError("Give chat_id for a chat, or team_id and channel_id for a channel.")


def _in_place(place: _Place, message_id: str, reply_id: str | None) -> str:
    path = f"{place.path}/messages/{_message(message_id)}"
    if not reply_id:
        return path
    if place.is_chat:
        raise ValueError("reply_id is only for channels. In a chat every message is found by its message_id.")
    return f"{path}/replies/{_message(reply_id)}"


def _moment(value: str, what: str) -> datetime:
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{what} is not a date and time such as 2027-01-15T10:00:00+01:00, but {value!r}.") from None


def _utc(value: str, what: str) -> str:
    """A moment that names its offset from UTC, so nobody has to guess it, written in UTC."""
    moment = _moment(value, what)
    if moment.tzinfo is None:
        raise ValueError(f"{what} needs its offset from UTC, as in 2027-01-15T10:00:00+01:00 or 2027-01-15T09:00:00Z.")
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _zone(value: str) -> str:
    if not _TIMEZONE.fullmatch(value.strip()):
        raise ValueError(f"{value!r} is not the name of a timezone, such as Europe/Madrid or Romance Standard Time.")
    return value.strip()


def _schedule(start: str, end: str, timezone: str | None) -> dict[str, Any]:
    """The start and end of an event, as local times of `timezone`."""
    moments = [_moment(start, "start"), _moment(end, "end")]
    aware = [moment.tzinfo is not None for moment in moments]
    if any(aware) != all(aware):
        raise ValueError("Write start and end the same way: both with their offset from UTC, or none.")
    if not all(aware) and not timezone:
        raise ValueError(
            "start and end need an offset from UTC, as in 2027-01-15T10:00:00+01:00, or a timezone such as "
            "Europe/Madrid."
        )
    if all(aware) and timezone:
        raise ValueError("Give the times with their offset from UTC or with a timezone, not with both.")
    if moments[1] <= moments[0]:
        raise ValueError("The meeting has to end after it starts.")
    if all(aware):
        moments = [moment.astimezone(UTC).replace(tzinfo=None) for moment in moments]
    zone = _zone(timezone) if timezone else "UTC"
    return {
        name: {"dateTime": moment.isoformat(timespec="seconds"), "timeZone": zone}
        for name, moment in zip(("start", "end"), moments, strict=True)
    }


def _attendees(required: list[str], optional: list[str]) -> list[dict[str, Any]]:
    people = [(email, "required") for email in required] + [(email, "optional") for email in optional]
    for email, _ in people:
        if not _EMAIL.fullmatch(email.strip()):
            raise ValueError(f"{email!r} is not an email address.")
    return [{"emailAddress": {"address": email.strip()}, "type": kind} for email, kind in people]


async def _me(connection: _Connection) -> dict[str, Any]:
    me = await _get(
        connection,
        "me",
        what="the person who signed in",
        needs="User.Read",
        params={"$select": "id,mail,userPrincipalName"},
    )
    if not _GUID.fullmatch(str(me.get("id") or "")):
        raise TeamsError("Microsoft Graph did not say who signed in.")
    return me


# ---------------------------------------------------------------------------
# Reading messages
# ---------------------------------------------------------------------------


_BLOCKS = frozenset(
    "address article blockquote codeblock div dl dd dt figure footer h1 h2 h3 h4 h5 h6 header hr ol p pre section "
    "table tr ul".split()
)
_VERBATIM = frozenset({"pre", "codeblock"})
_HIDDEN = frozenset({"script", "style", "head", "title"})
#: Quotes and lists inside others that are shown as such. Anyone can write a message, and make it as deep as it fits.
_MAX_DEPTH = 8


class _Reader(HTMLParser):
    """The HTML of a message as the text a person sees."""

    def __init__(self, shown: dict[str, str]) -> None:
        super().__init__(convert_charrefs=True)
        self.shown = shown
        """What stands for each attachment, by its id."""
        self.images: list[str] = []
        self._pieces: list[str] = []
        self._last = "\n"
        self._filled = False
        """Whether the line has something besides the mark of a list."""
        self._quotes = 0
        self._verbatim = 0
        self._hidden = 0
        self._in_cell = False
        self._lists: list[int | None] = []
        self._link: tuple[str, int] | None = None
        """Where the open link goes, and where its text starts. A link cannot have another one inside."""

    def text(self) -> str:
        lines = [line.rstrip() for line in "".join(self._pieces).split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")

    def _put(self, text: str) -> None:
        for index, line in enumerate(text.split("\n")):
            if index:
                self._pieces.append("\n")
                self._last, self._filled = "\n", False
            if line:
                if self._last == "\n":
                    self._pieces.append("> " * min(self._quotes, _MAX_DEPTH))
                self._pieces.append(line)
                self._last, self._filled = line[-1], True

    def _break(self) -> None:
        if self._in_cell:
            self._put("" if self._last in "\n " else " ")
        elif self._filled:
            self._put("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        given = {name: value or "" for name, value in attrs}
        if tag in _HIDDEN:
            self._hidden += 1
        elif tag == "br":
            self._put(" " if self._in_cell else "\n")
        elif tag == "li":
            self._start_item()
        elif tag in _BLOCKS:
            self._in_cell = self._in_cell and tag not in ("table", "tr")
            self._break()
            if tag == "blockquote":
                self._quotes += 1
            elif tag in ("ul", "ol"):
                self._lists.append(0 if tag == "ol" else None)
            elif tag in _VERBATIM:
                if not self._verbatim:
                    self._put("```\n")
                self._verbatim += 1
        elif tag in ("td", "th"):
            if self._filled:
                self._put("| " if self._last == " " else " | ")
            self._in_cell = True
        elif tag == "a":
            self._link = (given.get("href", ""), len(self._pieces))
        elif tag == "at":
            self._put("@")
        elif tag in ("emoji", "customemoji"):
            name = given.get("alt") or given.get("title") or ""
            self._put(name if tag == "emoji" or not name else f":{name.strip(':')}:")
        elif tag == "img":
            self._image(given)
        elif tag == "attachment":
            self._put(self.shown.get(given.get("id", ""), ""))

    def handle_endtag(self, tag: str) -> None:
        if tag in _HIDDEN:
            self._hidden = max(0, self._hidden - 1)
        elif tag == "a" and self._link:
            (href, start), self._link = self._link, None
            label = "".join(self._pieces[start:]).strip()
            if href.startswith(("http://", "https://")) and label.rstrip("/") != href.rstrip("/"):
                self._put(f" ({href})" if label else href)
        elif tag in _BLOCKS or tag in ("li", "td", "th"):
            self._in_cell = self._in_cell and tag not in ("table", "tr", "td", "th")
            if tag not in ("td", "th"):
                self._break()
            if tag == "blockquote":
                self._quotes = max(0, self._quotes - 1)
            elif tag in ("ul", "ol") and self._lists:
                self._lists.pop()
            elif tag in _VERBATIM and self._verbatim:
                self._verbatim -= 1
                if not self._verbatim:
                    self._put("```\n")

    def handle_data(self, data: str) -> None:
        if self._hidden:
            return
        if not self._verbatim:
            data = re.sub(r"[ \t\r\n\f]+", " ", data)
            if self._last in "\n ":
                data = data.removeprefix(" ")
        # Kept at the start of a line: a paragraph with only one of these is how Teams writes an empty line.
        self._put(data.replace("\xa0", " "))

    def _start_item(self) -> None:
        if self._last != "\n":
            self._put("\n")
        mark = "- "
        if self._lists and self._lists[-1] is not None:
            self._lists[-1] += 1
            mark = f"{self._lists[-1]}. "
        self._put("  " * min(len(self._lists) - 1, _MAX_DEPTH) + mark)
        self._filled = False

    def _image(self, given: dict[str, str]) -> None:
        name = given.get("alt", "").strip()
        described = f": {name}" if name and name.lower() != "image" else ""
        hosted = _HOSTED.search(given.get("src", ""))
        if hosted:
            self.images.append(unquote(hosted.group(1)))
            self._put(f"[image {len(self.images)}{described}]")
        else:
            self._put(f"[image{described}]")


def _read_html(content: str, shown: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """The text of `content`, and the ids of its images."""
    reader = _Reader(shown or {})
    reader.feed(content)
    reader.close()
    return reader.text(), reader.images


def _compact(**values: Any) -> dict[str, Any]:
    """`values` without the ones that say nothing."""
    return {name: value for name, value in values.items() if value not in (None, "", [], {}, False)}


def _identity(identities: Any) -> dict[str, Any]:
    """Who an identity set names: a person, an application or a conversation."""
    if not isinstance(identities, dict):
        return {}
    for kind, value in identities.items():
        if isinstance(value, dict) and (value.get("id") or value.get("displayName")):
            kind = value.get("conversationIdentityType") or kind
            return _compact(name=value.get("displayName"), id=value.get("id"), type=None if kind == "user" else kind)
    return {}


def _parsed(content: Any) -> dict[str, Any]:
    """The content of an attachment, which is an object written as text."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except (ValueError, RecursionError):
            return {}
    return content if isinstance(content, dict) else {}


_CARD_WORDS = ("name", "title", "subtitle", "summary", "text", "value")


def _card_text(card: Any, most: int) -> str:
    """The words of a card, in the order they are written."""
    words: list[str] = []
    pending = [card]
    while pending and len(words) < 200:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(reversed(node))
        elif isinstance(node, dict):
            given = {name: node[name] for name in _CARD_WORDS if isinstance(node.get(name), str)}
            label = given.pop("name", None) or given.get("title")
            if label and "value" in given:  # a fact
                given = {"fact": f"{label}: {given['value']}"}
            words += [_read_html(word)[0] for word in given.values() if not _LINK.match(word)]
            pending.extend(reversed([value for value in node.values() if isinstance(value, dict | list)]))
    words = [word for index, word in enumerate(words) if word and words[index - 1 : index] != [word]]
    text = "\n".join(words)
    most = min(most, _MAX_CARD)
    return text if len(text) <= most else f"{text[:most]}..."


def _attachment(attachment: dict[str, Any], most: int) -> tuple[str, dict[str, Any]]:
    """What stands for an attachment in the text, and what is told about it."""
    kind = str(attachment.get("contentType") or "")
    name = attachment.get("name")
    if kind == "messageReference":
        quoted = _parsed(attachment.get("content"))
        preview = _read_html(str(quoted.get("messagePreview") or ""))[0]
        sender = _identity(quoted.get("messageSender")).get("name")
        return f'[quotes {sender or "a message"}: "{preview}"]\n', _compact(
            type="quoted message", message_id=quoted.get("messageId"), sender=sender
        )
    if kind == "forwardedMessageReference":
        forwarded = _parsed(attachment.get("content"))
        original = _read_html(str(forwarded.get("originalMessageContent") or ""))[0][:most]
        sender = _identity(forwarded.get("originalMessageSender")).get("name")
        return f'[forwards {sender or "a message"}: "{original}"]\n', _compact(
            type="forwarded message", message_id=forwarded.get("originalMessageId"), sender=sender
        )
    if kind.startswith("application/vnd.microsoft.card."):
        return "[card]", _compact(type="card", name=name, text=_card_text(_parsed(attachment.get("content")), most))
    if kind == "reference":
        return f"[file: {name}]", _compact(type="file", name=name, link=attachment.get("contentUrl"))
    return f"[{name or kind or 'attachment'}]", _compact(
        type=kind.removesuffix("Reference"), name=name, link=attachment.get("contentUrl")
    )


def _objects(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _read_message(message: dict[str, Any], most: int = _MAX_LISTED_TEXT) -> dict[str, Any]:
    """A message with what matters of it, and its text as a person reads it."""
    body = message.get("body")
    body = body if isinstance(body, dict) else {}
    text, images = str(body.get("content") or ""), []
    attached = [
        (attachment.get("id"), _attachment(attachment, most)) for attachment in _objects(message.get("attachments"))
    ]
    if body.get("contentType") == "html":
        text, images = _read_html(text, {str(id): shown for id, (shown, _) in attached})
    reactions: dict[str, int] = {}
    for reaction in _objects(message.get("reactions")):
        kind = str(reaction.get("reactionType") or "")
        kind = str(reaction.get("displayName") or kind) if kind == "custom" else kind
        reactions[kind] = reactions.get(kind, 0) + 1
    event = message.get("eventDetail")
    event = str(event.get("@odata.type") or "") if isinstance(event, dict) else ""
    event = event.rpartition(".")[2].removesuffix("EventMessageDetail")
    importance = message.get("importance")
    return {
        "id": message.get("id"),
        **_compact(
            **{"from": _identity(message.get("from"))},
            created=message.get("createdDateTime"),
            edited=message.get("lastEditedDateTime"),
            deleted=message.get("deletedDateTime"),
            reply_to_id=message.get("replyToId"),
            subject=message.get("subject"),
            importance=None if importance == "normal" else importance,
            event=re.sub(r"(?<=[a-z])(?=[A-Z])", " ", event).lower(),
        ),
        "text": text[:most],
        **_compact(
            truncated=len(text) > most,
            mentions=[
                found for mention in _objects(message.get("mentions")) if (found := _identity(mention.get("mentioned")))
            ],
            attachments=[told for _, (_, told) in attached],
            image_ids=images,
            reactions=reactions,
            link=message.get("webUrl"),
        ),
    }


def _read_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages of a list, with their text cut so that all of them fit."""
    most = min(_MAX_LISTED_TEXT, _MAX_LIST // max(1, len(messages)))
    return [_read_message(message, most) for message in messages]


#: Without it, the members that join, the calls and the renames come as ``unknownFutureValue``.
_ALL_KINDS = {"Prefer": "include-unknown-enum-members"}


# ---------------------------------------------------------------------------
# Writing messages
# ---------------------------------------------------------------------------


_OPENS = {")": "(", "]": "["}
#: Ana is not the one named in "@Anabel", "@Ana-Maria" or "@Ana.Ruiz", and is in "@Ana." and "@Ana's".
_NAME_END = r"(?![-.\u2010\u2011]?\w)"


def _escaped(text: str) -> str:
    text = html.escape(text, quote=False).replace("\r\n", "\n").replace("\t", "    ")
    return text.replace("  ", "&nbsp; ").replace("\n", "<br>")


def _written(text: str) -> str:
    """Plain text as HTML that shows the same, with its links working."""
    pieces, at = [], 0
    for match in _LINK.finditer(text):
        link = match.group()
        # What closes a sentence or a parenthesis opened before the link is not part of it.
        while link[-1] in ".,;:!?'*" or (link[-1] in ")]" and link.count(link[-1]) > link.count(_OPENS[link[-1]])):
            link = link[:-1]
        pieces += [_escaped(text[at : match.start()]), f'<a href="{html.escape(link)}">{html.escape(link)}</a>']
        at = match.start() + len(link)
    return "".join([*pieces, _escaped(text[at:])])


def _mentioned(mention: TeamsMention, is_chat: bool) -> dict[str, Any]:
    name = mention.name.strip().removeprefix("@")
    if mention.type == "user":
        id = _user_id(mention.id)
        return {"user": {"displayName": name, "id": id, "userIdentityType": "aadUser"}}
    if is_chat:
        raise ValueError("In a chat only people can be mentioned, not a channel or a team.")
    id = _team(mention.id) if mention.type == "team" else _thread(mention.id, "channel")
    return {"conversation": {"id": id, "displayName": name, "conversationIdentityType": mention.type}}


def _content(text: str, format: _Format, mentions: list[TeamsMention], is_chat: bool) -> dict[str, Any]:
    """The body of a message and who it mentions."""
    is_html = format == "html"
    taken = [match.span() for match in _TAG.finditer(text)] if is_html else []
    spots: list[tuple[int, int, TeamsMention]] = []
    # The longest names first, so that "@Ana Ruiz" is not taken for "@Ana".
    for mention in sorted(mentions, key=lambda mention: -len(mention.name)):
        name = mention.name.strip().removeprefix("@")
        written = html.escape(name, quote=False) if is_html else name
        for match in re.finditer(rf"(?<![\w/])@{re.escape(written)}{_NAME_END}", text):
            start, end = match.span()
            if all(end <= other_start or start >= other_end for other_start, other_end in taken):
                taken.append((start, end))
                spots.append((start, end, mention))
                break
        else:
            raise ValueError(
                f'The text has to say "@{name}" where the mention goes, once for each mention, and not as the start of '
                "a longer name."
            )
    pieces, listed, at = [], [], 0
    for index, (start, end, mention) in enumerate(sorted(spots, key=lambda spot: spot[0])):
        name = mention.name.strip().removeprefix("@")
        before = text[at:start]
        pieces += [before if is_html else _written(before), f'<at id="{index}">{html.escape(name, quote=False)}</at>']
        listed.append({"id": index, "mentionText": name, "mentioned": _mentioned(mention, is_chat)})
        at = end
    pieces.append(text[at:] if is_html else _written(text[at:]))
    return {"content": "".join(pieces), "mentions": listed}


def _file_link(link: str) -> str:
    try:
        url = urlsplit(link.strip())
        known = url.scheme == "https" and (url.hostname or "").endswith(".sharepoint.com")
    except ValueError:
        known = False
    if not known:
        raise ValueError(
            f"{link!r} is not the link of a file in SharePoint or OneDrive for work, which starts with "
            "https://<organization>.sharepoint.com/. Upload the file there first, and copy its link."
        )
    return link.strip()


def _compose(
    text: str,
    format: _Format,
    mentions: list[TeamsMention] | None,
    files: list[str] | None,
    *,
    is_chat: bool,
    importance: _Importance = "normal",
    subject: str | None = None,
) -> dict[str, Any]:
    """A message as Graph takes it."""
    if not text.strip() and not files:
        raise ValueError("The message is empty.")
    written = _content(text, format, mentions or [], is_chat)
    attachments = [
        {"id": str(uuid.uuid4()), "contentType": "reference", "contentUrl": _file_link(f)} for f in files or []
    ]
    marks = "".join(f'<attachment id="{attachment["id"]}"></attachment>' for attachment in attachments)
    message: dict[str, Any] = {"body": {"contentType": "html", "content": f"{written['content']}{marks}"}}
    if subject:
        message["subject"] = subject
    if importance != "normal":
        message["importance"] = importance
    if written["mentions"]:
        message["mentions"] = written["mentions"]
    if attachments:
        message["attachments"] = attachments
    size = len(json.dumps(message, ensure_ascii=False).encode())
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError(
            f"The message has {size // 1024} KB, and Teams takes about {_MAX_MESSAGE_BYTES // 1024}. Shorten it, or put "
            "the text in a file and send its link."
        )
    return message


def _sent(answer: dict[str, Any]) -> dict[str, Any]:
    if not answer.get("id"):
        raise TeamsError(f"Microsoft Graph did not give the id of the message. {_MAY_BE_SENT}")
    return {
        "sent": True,
        "message_id": answer["id"],
        **_compact(created=answer.get("createdDateTime"), link=answer.get("webUrl")),
    }


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class _TeamsTool(Tool):
    """Connection fields shared by every Teams tool."""

    integration: Annotated[str, Integration("teams")] | None = None
    token: SecretStr | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config({"integration": self.integration, "token": self.token}),
        }


class _TeamsReadTool(_TeamsTool):
    """A tool that changes nothing, and saves nothing."""

    read_only: bool = True


def _needs(name: str) -> str:
    return f"Permission: {_permission(name)}."


def _needs_in(chat: str, channel: str) -> str:
    return f"Permission: {_permission(chat)} for chats, {_permission(channel)} for channels."


def _limit(default: int, most: int) -> Any:
    return Field(default, ge=1, le=most, description=f"How many at most, up to {most}.")


def _cursor() -> Any:
    return Field(
        None,
        description="next_cursor of the previous page, whole and unchanged, with the other arguments as they were.",
    )


_TEAM_ID = "Id of the team, from teams_list_teams."
_CHANNEL_ID = "Id of the channel, from teams_list_channels, such as 19:4a95f7d8db4c4e7f@thread.tacv2."
_CHAT_ID = "Id of the chat, from teams_list_chats or teams_create_chat."
_IN_CHAT = "For a chat: its id. Without team_id and channel_id."
_IN_TEAM = "For a channel: id of its team. With channel_id."
_IN_CHANNEL = "For a channel: its id. With team_id."
_MESSAGE_ID = "Id of the message. In a channel, of the first message of the thread."
_REPLY_ID = "Id of the reply, when it is a reply in a channel."
_TEXT = (
    "The message, as plain text: line breaks are kept and links work. Markdown is not interpreted. To mention someone, "
    "write @ and their name here, and list them in mentions."
)
_FORMAT = (
    "'html' if the text is HTML, for bold, lists, tables or named links. Then everything that is not a tag has to be "
    "escaped."
)
_MENTIONS = "Who to notify. Without this, an @name is only text and notifies nobody."
_FILES = (
    "Links of files that are already in SharePoint or OneDrive for work, as 'Copy link' gives them. Sending one does "
    "not give access to it: the people of the conversation need to have it."
)


def _member(member: dict[str, Any]) -> dict[str, Any]:
    roles = member.get("roles")
    return _compact(
        name=member.get("displayName"),
        email=member.get("email"),
        user_id=member.get("userId"),
        role=", ".join(map(str, roles)) if isinstance(roles, list) and roles else "member",
    )


def _host_team(channel: dict[str, Any], team_id: str) -> str | None:
    """The team a channel belongs to, when it is not `team_id`."""
    found = re.search(r"/teams/([^/]+)/channels/", str(channel.get("@odata.id") or ""))
    if not found or found.group(1).casefold() == team_id.strip().casefold():
        return None
    return found.group(1)


class TeamsListTeams(_TeamsReadTool):
    name: str = "teams_list_teams"
    description: str | None = (
        f"List the Microsoft Teams teams the person who signed in belongs to. {_needs('Team.ReadBasic.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_teams(
            cursor: str | None = _cursor(),
        ) -> Any:
            connection = await _connect(self)
            teams, page = await _page(
                connection, "me/joinedTeams", cursor, what="the teams", needs="Team.ReadBasic.All"
            )
            return {
                "teams": [
                    _compact(
                        id=team.get("id"),
                        name=team.get("displayName"),
                        description=team.get("description"),
                        archived=team.get("isArchived"),
                    )
                    for team in teams
                ],
                **page,
            }

        super().__init__(handler=_list_teams, **kwargs)


class TeamsGetTeam(_TeamsReadTool):
    name: str = "teams_get_team"
    description: str | None = (
        "Get a team: name, description, whether it is public or private, archived, its settings and its link. "
        f"{_needs('Team.ReadBasic.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_team(team_id: str = Field(..., description=_TEAM_ID)) -> Any:
            path = f"teams/{_team(team_id)}"
            connection = await _connect(self)
            team = await _get(connection, path, what="the team", needs="Team.ReadBasic.All")
            return _compact(
                id=team.get("id"),
                name=team.get("displayName"),
                description=team.get("description"),
                visibility=team.get("visibility"),
                archived=team.get("isArchived"),
                created=team.get("createdDateTime"),
                link=team.get("webUrl"),
                member_settings=team.get("memberSettings"),
                guest_settings=team.get("guestSettings"),
                messaging_settings=team.get("messagingSettings"),
            )

        super().__init__(handler=_get_team, **kwargs)


class TeamsListChannels(_TeamsReadTool):
    name: str = "teams_list_channels"
    description: str | None = (
        "List the channels of a team. One with a team_id of its own is shared by another team: use that team_id with "
        "it. "
        f"{_needs('Channel.ReadBasic.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_channels(
            team_id: str = Field(..., description=_TEAM_ID),
            type: Literal["standard", "private", "shared"] | None = Field(None, description="Only channels of a type."),
            cursor: str | None = _cursor(),
        ) -> Any:
            path = f"teams/{_team(team_id)}/allChannels"
            connection = await _connect(self)
            channels, page = await _page(
                connection,
                path,
                cursor,
                what="the channels",
                needs="Channel.ReadBasic.All",
                # Without the email, which Microsoft says is slow to get.
                params={
                    "$select": "id,displayName,description,membershipType,webUrl,isArchived,tenantId",
                    "$filter": f"membershipType eq '{type}'" if type else None,
                },
                # Without it, the shared ones come as unknownFutureValue.
                headers=_ALL_KINDS,
            )
            return {
                "channels": [
                    _compact(
                        id=channel.get("id"),
                        team_id=_host_team(channel, team_id),
                        name=channel.get("displayName"),
                        description=channel.get("description"),
                        type=channel.get("membershipType"),
                        archived=channel.get("isArchived"),
                        link=channel.get("webUrl"),
                    )
                    for channel in channels
                ],
                **page,
            }

        super().__init__(handler=_list_channels, **kwargs)


class TeamsCreateChannel(_TeamsTool):
    name: str = "teams_create_channel"
    description: str | None = (
        "Create a channel in a team. Everyone in the team sees a standard one, and only its members a private or "
        f"shared one. {_needs('Channel.Create')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_channel(
            team_id: str = Field(..., description=_TEAM_ID),
            name: str = Field(..., min_length=1, max_length=50, description="Name, different from the other channels."),
            description: str | None = Field(None, max_length=1024, description="What the channel is for."),
            type: Literal["standard", "private", "shared"] = Field(
                "standard", description="It cannot be changed later."
            ),
            owner: str | None = Field(
                None,
                description="Email or id of who will own it. Only for a private or shared channel, which needs it.",
            ),
        ) -> Any:
            path = f"teams/{_team(team_id)}/channels"
            name = name.strip()
            if not name or _CHANNEL_NAME.search(name):
                raise ValueError(
                    "The name of a channel cannot have any of ~ # % & * { } + / \\ : < > ? | ' \" , or two dots "
                    "together, start with _ or a dot, or end with a dot."
                )
            if (type != "standard") != bool(owner):
                raise ValueError("owner is needed for a private or shared channel, and only for them.")
            body: dict[str, Any] = {"displayName": name, "membershipType": type}
            if description:
                body["description"] = description
            if owner:
                body |= {"@odata.type": "#Microsoft.Graph.channel", "members": [_membership(owner, "owner")]}
            connection = await _connect(self)
            channel = await _write(connection, "POST", path, body, what="the new channel", needs="Channel.Create")
            if not channel:
                return {
                    "status": "being_created",
                    "note": "Teams creates shared channels in a while. Look for it with teams_list_channels, and do "
                    "not create it again.",
                }
            return {
                "status": "created",
                **_compact(
                    id=channel.get("id"),
                    name=channel.get("displayName"),
                    type=channel.get("membershipType"),
                    link=channel.get("webUrl"),
                ),
            }

        super().__init__(handler=_create_channel, **kwargs)


class TeamsListMembers(_TeamsReadTool):
    name: str = "teams_list_members"
    description: str | None = (
        "List who is in a team, in a channel or in a chat, with their emails, ids and roles. Permission: "
        f"{_permission('TeamMember.Read.All')} for teams, {_permission('ChannelMember.Read.All')} for channels, "
        "Chat.ReadBasic for chats."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_members(
            team_id: str | None = Field(None, description="Id of the team. On its own, for the members of the team."),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            limit: int = Field(
                100, ge=1, le=999, description="How many at most, up to 999. The people of a chat always come all."
            ),
            cursor: str | None = _cursor(),
        ) -> Any:
            path, what = _group(team_id, channel_id, chat_id)
            # The members of a chat come all together, and take no options.
            params = {"$top": limit} if not chat_id else None
            needs = {
                "team": "TeamMember.Read.All",
                "channel": "ChannelMember.Read.All",
                "chat": "Chat.ReadBasic",
            }[what]
            connection = await _connect(self)
            members, page = await _page(
                connection, f"{path}/members", cursor, what=f"the members of the {what}", needs=needs, params=params
            )
            return {"members": [_member(member) for member in members], **page}

        super().__init__(handler=_list_members, **kwargs)


class TeamsAddMember(_TeamsTool):
    name: str = "teams_add_member"
    description: str | None = (
        "Add someone of the organization to a team, to a private or shared channel, or to a group chat. Teams tells "
        f"them. Permission: {_permission('TeamMember.ReadWriteNonOwnerRole.All')} for teams, or TeamMember.ReadWrite."
        f"All to add an owner; {_permission('ChannelMember.ReadWrite.All')} for channels; Chat.ReadWrite for chats."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _add_member(
            user: str = Field(..., description="Email the person signs in with, or their id. Guests need the id."),
            team_id: str | None = Field(None, description="Id of the team. On its own, to add them to the team."),
            channel_id: str | None = Field(
                None,
                description="For a private or shared channel: its id. With team_id. Everyone in the team is in a "
                "standard one.",
            ),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            role: Literal["member", "owner", "guest"] = Field(
                "member",
                description="'owner' is for teams and channels. 'guest' is only for a chat, for a guest of the "
                "organization.",
            ),
            share_history: bool = Field(
                False, description="Only for a chat: let them read everything that was written before."
            ),
        ) -> Any:
            path, what = _group(team_id, channel_id, chat_id)
            if share_history and what != "chat":
                raise ValueError("share_history is only for chats. In a team or a channel they see what is there.")
            if (role == "owner" and what == "chat") or (role == "guest" and what != "chat"):
                raise ValueError(f"Nobody is added as {role} to a {what}. Leave role out.")
            # Everyone in a chat who is not a guest is what Graph calls an owner.
            roles = {"member": ["owner"] if what == "chat" else [], "owner": ["owner"], "guest": ["guest"]}[role]
            member = _membership(user, *roles)
            if share_history:
                member["visibleHistoryStartDateTime"] = "0001-01-01T00:00:00Z"
            needs = {
                "team": "TeamMember.ReadWrite.All" if role == "owner" else "TeamMember.ReadWriteNonOwnerRole.All",
                "channel": "ChannelMember.ReadWrite.All",
                "chat": "Chat.ReadWrite",
            }[what]
            connection = await _connect(self)
            added = await _write(
                connection, "POST", f"{path}/members", member, what=f"the new member of the {what}", needs=needs
            )
            return {"added": True, "to": what, **(_member(added) if added else {"user": user.strip()})}

        super().__init__(handler=_add_member, **kwargs)


class TeamsListChannelMessages(_TeamsReadTool):
    name: str = "teams_list_channel_messages"
    description: str | None = (
        "List the threads of a channel, starting with the one that moved last. Each one is its first message, and "
        f"can bring its latest replies. {_needs('ChannelMessage.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_channel_messages(
            team_id: str = Field(..., description=_TEAM_ID),
            channel_id: str = Field(..., description=_CHANNEL_ID),
            replies: int = Field(0, ge=0, le=20, description="How many of the latest replies to show of each thread."),
            limit: int = _limit(20, 50),
            cursor: str | None = _cursor(),
        ) -> Any:
            place = _place(team_id, channel_id, None)
            connection = await _connect(self)
            threads, page = await _page(
                connection,
                f"{place.path}/messages",
                cursor,
                what="the messages of the channel",
                needs="ChannelMessage.Read.All",
                params={"$top": limit, "$expand": "replies" if replies else None},
                headers=_ALL_KINDS,
            )
            shown = []
            for thread in threads:
                answers = sorted(_objects(thread.get("replies")), key=lambda reply: str(reply.get("createdDateTime")))
                more = len(answers) > replies or bool(thread.get("replies@odata.nextLink"))
                shown.append((thread, answers[-replies:] if replies else [], more))
            read = iter(_read_messages([message for thread, latest, _ in shown for message in (thread, *latest)]))
            messages = []
            for _, latest, more in shown:
                message = next(read)
                if replies:
                    message["replies"] = [next(read) for _ in latest]
                    if more:
                        message["more_replies"] = True
                messages.append(message)
            return {"messages": messages, **page}

        super().__init__(handler=_list_channel_messages, **kwargs)


class TeamsListReplies(_TeamsReadTool):
    name: str = "teams_list_replies"
    description: str | None = (
        "List the replies of a thread of a channel, the newest first. The message that starts it is not among them. "
        f"{_needs('ChannelMessage.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_replies(
            team_id: str = Field(..., description=_TEAM_ID),
            channel_id: str = Field(..., description=_CHANNEL_ID),
            message_id: str = Field(..., description="Id of the first message of the thread."),
            limit: int = _limit(20, 50),
            cursor: str | None = _cursor(),
        ) -> Any:
            path = _in_place(_place(team_id, channel_id, None), message_id, None)
            connection = await _connect(self)
            replies, page = await _page(
                connection,
                f"{path}/replies",
                cursor,
                what="the replies of the thread",
                needs="ChannelMessage.Read.All",
                params={"$top": limit},
                headers=_ALL_KINDS,
            )
            return {"replies": _read_messages(replies), **page}

        super().__init__(handler=_list_replies, **kwargs)


class TeamsSendChannelMessage(_TeamsTool):
    name: str = "teams_send_channel_message"
    description: str | None = (
        "Write in a channel, in the name of the person who signed in: a new thread, or a reply with reply_to. "
        f"Everyone in the channel sees it. {_needs('ChannelMessage.Send')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_channel_message(
            team_id: str = Field(..., description=_TEAM_ID),
            channel_id: str = Field(..., description=_CHANNEL_ID),
            text: str = Field("", description=_TEXT),
            reply_to: str | None = Field(
                None, description="Id of the first message of the thread to reply to. Empty starts a new thread."
            ),
            subject: str | None = Field(None, max_length=255, description="Title, only for a new thread."),
            format: _Format = Field("text", description=_FORMAT),
            mentions: list[TeamsMention] = Field(default_factory=list, max_length=50, description=_MENTIONS),
            files: list[str] = Field(default_factory=list, max_length=10, description=_FILES),
            importance: _Importance = Field("normal", description="How it is marked."),
        ) -> Any:
            place = _place(team_id, channel_id, None)
            if subject and reply_to:
                raise ValueError("A reply has no subject. Leave subject or reply_to out.")
            path = f"{_in_place(place, reply_to, None)}/replies" if reply_to else f"{place.path}/messages"
            message = _compose(text, format, mentions, files, is_chat=False, importance=importance, subject=subject)
            connection = await _connect(self)
            answer = await _write(
                connection,
                "POST",
                path,
                message,
                what="the message",
                needs="ChannelMessage.Send",
                doubt=_MAY_BE_SENT,
            )
            return _sent(answer)

        super().__init__(handler=_send_channel_message, **kwargs)


def _chat(chat: dict[str, Any], most: int | None = None) -> dict[str, Any]:
    meeting = chat.get("onlineMeetingInfo")
    members = _objects(chat.get("members"))
    return _compact(
        id=chat.get("id"),
        type=chat.get("chatType"),
        topic=chat.get("topic"),
        members=[_member(member) for member in members[:most]],
        more_members=most is not None and len(members) > most,
        created=chat.get("createdDateTime"),
        # Of the chat itself, its name or its members. A new message does not change it.
        renamed_or_members_changed=chat.get("lastUpdatedDateTime"),
        join_url=meeting.get("joinWebUrl") if isinstance(meeting, dict) else None,
        link=chat.get("webUrl"),
    )


class TeamsListChats(_TeamsReadTool):
    name: str = "teams_list_chats"
    description: str | None = (
        "List the chats of the person who signed in, starting with the one with the newest message: one to one, group "
        f"and meeting chats, with who is in them, {_MAX_LISTED_MEMBERS} people at most. To write to one person, teams_create_chat gives "
        f"the chat with them without looking for it. {_needs('Chat.ReadBasic')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_chats(limit: int = _limit(20, 50), cursor: str | None = _cursor()) -> Any:
            connection = await _connect(self)
            chats, page = await _page(
                connection,
                "me/chats",
                cursor,
                what="the chats",
                needs="Chat.ReadBasic",
                params={
                    "$top": limit,
                    "$expand": "members",
                    "$orderby": "lastMessagePreview/createdDateTime desc",
                },
            )
            return {"chats": [_chat(chat, _MAX_LISTED_MEMBERS) for chat in chats], **page}

        super().__init__(handler=_list_chats, **kwargs)


class TeamsGetChat(_TeamsReadTool):
    name: str = "teams_get_chat"
    description: str | None = f"Get a chat: its type, its topic and who is in it. {_needs('Chat.ReadBasic')}"

    def __init__(self, **kwargs: Any) -> None:
        async def _get_chat(chat_id: str = Field(..., description=_CHAT_ID)) -> Any:
            place = _place(None, None, chat_id)
            connection = await _connect(self)
            chat = await _get(
                connection, place.path, what="the chat", needs="Chat.ReadBasic", params={"$expand": "members"}
            )
            return _chat(chat)

        super().__init__(handler=_get_chat, **kwargs)


class TeamsCreateChat(_TeamsTool):
    name: str = "teams_create_chat"
    description: str | None = (
        "Open a chat with one or more people, and get its id to write in it. With one person it gives the chat there "
        "already is with them, if any. With several, or with a topic, it creates a new group each time. Permission: "
        "Chat.Create and User.Read."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_chat(
            members: list[str] = Field(
                default_factory=list,
                max_length=200,
                description="The other people: the email they sign in with, or their id. The person who signed in is "
                "added on their own.",
            ),
            guests: list[str] = Field(
                default_factory=list, max_length=200, description="Ids of guests of the organization to add."
            ),
            topic: str | None = Field(None, max_length=250, description="Name of a group chat."),
        ) -> Any:
            others = [_user(member) for member in members]
            guests = [_user_id(guest) for guest in guests]
            connection = await _connect(self)
            me = await _me(connection)
            own = {str(value).casefold() for value in (me.get("id"), me.get("mail"), me.get("userPrincipalName"))}
            people = {user.casefold(): _membership(user, "owner") for user in others if user.casefold() not in own}
            people |= {guest.casefold(): _membership(guest, "guest") for guest in guests}
            if not people:
                raise ValueError("Say who the chat is with. Nothing was created.")
            is_group = len(people) > 1 or bool(topic)
            body: dict[str, Any] = {
                "chatType": "group" if is_group else "oneOnOne",
                "members": [_membership(me["id"], "owner"), *people.values()],
            }
            if topic:
                body["topic"] = topic
            chat = await _write(connection, "POST", "chats", body, what="the new chat", needs="Chat.Create")
            if not chat.get("id"):
                raise TeamsError(f"Microsoft Graph did not give the id of the chat. {_MAY_BE_DONE}")
            return _chat(chat)

        super().__init__(handler=_create_chat, **kwargs)


class TeamsListChatMessages(_TeamsReadTool):
    name: str = "teams_list_chat_messages"
    description: str | None = f"List the messages of a chat, the newest first. {_needs('Chat.Read')}"

    def __init__(self, **kwargs: Any) -> None:
        async def _list_chat_messages(
            chat_id: str = Field(..., description=_CHAT_ID),
            since: str | None = Field(
                None,
                description="Only what was written or changed after this moment, with its offset from UTC: "
                "2027-01-15T09:00:00Z.",
            ),
            until: str | None = Field(None, description="Only what was written before this moment."),
            limit: int = _limit(20, 50),
            cursor: str | None = _cursor(),
        ) -> Any:
            place = _place(None, None, chat_id)
            # Teams only filters by the date it sorts by, and only the last change can be filtered from a moment on.
            field = "lastModifiedDateTime" if since else "createdDateTime"
            filters = [f"{field} gt {_utc(since, 'since')}"] if since else []
            filters += [f"{field} lt {_utc(until, 'until')}"] if until else []
            connection = await _connect(self)
            messages, page = await _page(
                connection,
                f"{place.path}/messages",
                cursor,
                what="the messages of the chat",
                needs="Chat.Read",
                params={"$top": limit, "$orderby": f"{field} desc", "$filter": " and ".join(filters) or None},
                headers=_ALL_KINDS,
            )
            return {"messages": _read_messages(messages), **page}

        super().__init__(handler=_list_chat_messages, **kwargs)


class TeamsSendChatMessage(_TeamsTool):
    name: str = "teams_send_chat_message"
    description: str | None = (
        "Write in a chat, in the name of the person who signed in. Everyone in the chat sees it. "
        f"{_needs('ChatMessage.Send')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_chat_message(
            chat_id: str = Field(..., description=_CHAT_ID),
            text: str = Field("", description=_TEXT),
            quote_ids: list[str] = Field(
                default_factory=list, max_length=10, description="Ids of messages of this chat to answer, quoting them."
            ),
            format: _Format = Field("text", description=_FORMAT),
            mentions: list[TeamsMention] = Field(default_factory=list, max_length=50, description=_MENTIONS),
            files: list[str] = Field(default_factory=list, max_length=10, description=_FILES),
            importance: _Importance = Field(
                "normal", description="How it is marked. 'urgent' notifies again and again for 20 minutes."
            ),
        ) -> Any:
            path = f"{_place(None, None, chat_id).path}/messages"
            message = _compose(text, format, mentions, files, is_chat=True, importance=importance)
            if quote_ids:
                path = f"{path}/replyWithQuote"
                message = {"messageIds": [_message(quoted) for quoted in quote_ids], "replyMessage": message}
            connection = await _connect(self)
            answer = await _write(
                connection, "POST", path, message, what="the message", needs="ChatMessage.Send", doubt=_MAY_BE_SENT
            )
            return _sent(answer)

        super().__init__(handler=_send_chat_message, **kwargs)


class TeamsCreateDraftLink(_TeamsReadTool):
    name: str = "teams_create_draft_link"
    description: str | None = (
        "Make a link that opens Teams with a message ready to send to one or more people. Nothing is sent: whoever "
        "opens it reads it, changes it and sends it in their own name. It needs no permission."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_draft_link(
            to: list[str] = Field(
                ..., min_length=1, max_length=50, description="Emails the people sign in with. Not their ids."
            ),
            text: str = Field("", max_length=2_000, description="The message, as plain text."),
            topic: str | None = Field(None, max_length=250, description="Name of the chat, with two people or more."),
        ) -> Any:
            for email in to:
                if not _EMAIL.fullmatch(email.strip()):
                    raise ValueError(f"{email!r} is not an email, which is all these links take.")
            if topic and len(to) < 2:
                raise ValueError("Only a chat with two people or more has a topic.")
            options = {"users": ",".join(quote(email.strip(), safe="@") for email in to)}
            options |= {"topicName": quote(topic, safe="")} if topic else {}
            options |= {"message": quote(text, safe="")} if text else {}
            query = "&".join(f"{name}={value}" for name, value in options.items())
            return {"link": f"https://teams.microsoft.com/l/chat/0/0?{query}", "sent": False}

        super().__init__(handler=_create_draft_link, **kwargs)


class TeamsGetMessage(_TeamsReadTool):
    name: str = "teams_get_message"
    description: str | None = (
        "Get one message of a chat or a channel with its whole text. A link to a message has its ids: "
        "/l/message/{channel_id}/{message_id}?groupId={team_id}, and in a reply parentMessageId is the message_id and "
        f"the other one the reply_id. {_needs_in('Chat.Read', 'ChannelMessage.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_message(
            message_id: str = Field(..., description=_MESSAGE_ID),
            reply_id: str | None = Field(None, description=_REPLY_ID),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            team_id: str | None = Field(None, description=_IN_TEAM),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
        ) -> Any:
            place = _place(team_id, channel_id, chat_id)
            path = _in_place(place, message_id, reply_id)
            connection = await _connect(self)
            needs = place.needs("Chat.Read", "ChannelMessage.Read.All")
            message = await _get(connection, path, what="the message", needs=needs, headers=_ALL_KINDS)
            return _read_message(message, _MAX_TEXT)

        super().__init__(handler=_get_message, **kwargs)


class TeamsSearchMessages(_TeamsReadTool):
    name: str = "teams_search_messages"
    description: str | None = (
        "Search the messages of every chat and channel the person who signed in can see. It gives a fragment of each "
        "one and its ids: read it whole with teams_get_message. Permission: Chat.Read for chats and "
        f"{_permission('ChannelMessage.Read.All')} for channels. Both are asked for."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _search_messages(
            query: str = Field(
                ...,
                min_length=1,
                max_length=1_000,
                description="Words, and conditions such as from:ana, to:luis, sent>2027-01-15, sent<2027-02-01, "
                'hasAttachment:true, IsMentioned:true. For example: "purchase order" from:ana sent>2027-01-15. With '
                "several from or to, write OR between them.",
            ),
            limit: int = Field(25, ge=1, le=100, description="How many at most, up to 100."),
            offset: int = Field(0, ge=0, description="next_offset of the previous page."),
        ) -> Any:
            request = {
                "entityTypes": ["chatMessage"],
                "query": {"queryString": query},
                "from": offset,
                "size": limit,
            }
            connection = await _connect(self)

            async def _search() -> dict[str, Any]:
                # A POST that changes nothing, so it can be repeated.
                response = await _request(
                    connection,
                    "POST",
                    "search/query",
                    what="the search",
                    needs=f"Chat.Read and {_permission('ChannelMessage.Read.All')}",
                    json={"requests": [request]},
                )
                return _object(response, "the search")

            answer = await _repeated(_search)
            found = [box for reply in _objects(answer.get("value")) for box in _objects(reply.get("hitsContainers"))]
            hits = [hit for box in found for hit in _objects(box.get("hits"))]
            has_more = any(box.get("moreResultsAvailable") for box in found)
            return {
                "messages": [_hit(hit) for hit in hits],
                "count": len(hits),
                "has_more": has_more,
                "next_offset": offset + len(hits) if has_more and hits else None,
            }

        super().__init__(handler=_search_messages, **kwargs)


def _hit(hit: dict[str, Any]) -> dict[str, Any]:
    message = hit.get("resource")
    message = message if isinstance(message, dict) else {}
    channel = message.get("channelIdentity")
    channel = channel if isinstance(channel, dict) else {}
    sender = message.get("from")
    email = sender.get("emailAddress") if isinstance(sender, dict) else None
    # The words that matched come between tags.
    fragment, _ = _read_html(str(hit.get("summary") or ""))
    # A search does not say which thread a reply is of, and it cannot be read without it. Its link does.
    parent = _PARENT.search(str(message.get("webUrl") or ""))
    thread = message.get("replyToId") or (parent.group(1) if parent else None)
    return _compact(
        id=message.get("id"),
        chat_id=message.get("chatId"),
        team_id=channel.get("teamId"),
        channel_id=channel.get("channelId"),
        reply_to_id=None if thread == message.get("id") else thread,
        **{"from": _compact(name=email.get("name"), email=email.get("address")) if isinstance(email, dict) else None},
        created=message.get("createdDateTime"),
        subject=message.get("subject"),
        fragment=fragment[:_MAX_LISTED_TEXT],
        link=message.get("webUrl") or message.get("webLink"),
    )


class TeamsReact(_TeamsTool):
    name: str = "teams_react"
    description: str | None = (
        "Add a reaction to a message of a chat or a channel, or take back your own. "
        f"{_needs_in('ChatMessage.Send', 'ChannelMessage.Send')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _react(
            message_id: str = Field(..., description=_MESSAGE_ID),
            emoji: str = Field(..., min_length=1, max_length=32, description="The emoji itself, such as 👍."),
            remove: bool = Field(False, description="Take back the reaction instead of adding it."),
            reply_id: str | None = Field(None, description=_REPLY_ID),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            team_id: str | None = Field(None, description=_IN_TEAM),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
        ) -> Any:
            emoji = emoji.strip()
            if not emoji or emoji.isascii():
                raise ValueError(f"{emoji!r} is not an emoji. Give the character itself, such as 👍 or ❤️.")
            place = _place(team_id, channel_id, chat_id)
            path = f"{_in_place(place, message_id, reply_id)}/{'unsetReaction' if remove else 'setReaction'}"
            connection = await _connect(self)
            needs = place.needs("ChatMessage.Send", "ChannelMessage.Send")
            await _write(connection, "POST", path, {"reactionType": emoji}, what="the reaction", needs=needs)
            return {"removed" if remove else "added": emoji}

        super().__init__(handler=_react, **kwargs)


class TeamsEditMessage(_TeamsTool):
    name: str = "teams_edit_message"
    description: str | None = (
        "Change a message that the person who signed in wrote. The new text takes the place of all of it, its files "
        "and mentions included, so give again the ones to keep. The message shows that it was edited. "
        f"{_needs_in('Chat.ReadWrite', 'ChannelMessage.ReadWrite')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _edit_message(
            message_id: str = Field(..., description=_MESSAGE_ID),
            text: str = Field(..., min_length=1, description=_TEXT),
            reply_id: str | None = Field(None, description=_REPLY_ID),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            team_id: str | None = Field(None, description=_IN_TEAM),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
            format: _Format = Field("text", description=_FORMAT),
            mentions: list[TeamsMention] = Field(default_factory=list, max_length=50, description=_MENTIONS),
            files: list[str] = Field(default_factory=list, max_length=10, description=_FILES),
        ) -> Any:
            place = _place(team_id, channel_id, chat_id)
            path = _in_place(place, message_id, reply_id)
            message = _compose(text, format, mentions, files, is_chat=place.is_chat)
            connection = await _connect(self)
            needs = place.needs("Chat.ReadWrite", "ChannelMessage.ReadWrite")
            await _write(connection, "PATCH", path, message, what="the change to the message", needs=needs)
            return {"edited": True, "message_id": reply_id or message_id}

        super().__init__(handler=_edit_message, **kwargs)


class TeamsDeleteMessage(_TeamsTool):
    name: str = "teams_delete_message"
    description: str | None = (
        "Delete a message that the person who signed in wrote. Everyone sees that there was one, and the person can "
        "undo it in Teams. The replies of a thread stay. Permission: Chat.ReadWrite and User.Read for chats, "
        f"{_permission('ChannelMessage.ReadWrite')} for channels."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_message(
            message_id: str = Field(..., description=_MESSAGE_ID),
            reply_id: str | None = Field(None, description=_REPLY_ID),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            team_id: str | None = Field(None, description=_IN_TEAM),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
        ) -> Any:
            place = _place(team_id, channel_id, chat_id)
            path = f"{_in_place(place, message_id, reply_id)}/softDelete"
            connection = await _connect(self)
            if place.is_chat:
                path = f"users/{(await _me(connection))['id']}/{path}"
            needs = place.needs("Chat.ReadWrite", "ChannelMessage.ReadWrite")
            await _write(connection, "POST", path, None, what="the deletion of the message", needs=needs)
            return {"deleted": True, "message_id": reply_id or message_id}

        super().__init__(handler=_delete_message, **kwargs)


class TeamsGetMessageImage(_TeamsTool):
    # Not read_only: a run keeps the files of its results, on disk or in the platform.
    name: str = "teams_get_message_image"
    description: str | None = (
        "See an image pasted in a message. Its id is in the image_ids of the message. "
        f"{_needs_in('Chat.Read', 'ChannelMessage.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_message_image(
            message_id: str = Field(..., description=_MESSAGE_ID),
            image_id: str = Field(..., description="Id of the image, from image_ids."),
            reply_id: str | None = Field(None, description=_REPLY_ID),
            chat_id: str | None = Field(None, description=_IN_CHAT),
            team_id: str | None = Field(None, description=_IN_TEAM),
            channel_id: str | None = Field(None, description=_IN_CHANNEL),
        ) -> Any:
            place = _place(team_id, channel_id, chat_id)
            image = _opaque(image_id, "an image", "teams_get_message")
            path = f"{_in_place(place, message_id, reply_id)}/hostedContents/{image}/$value"
            connection = await _connect(self)
            needs = place.needs("Chat.Read", "ChannelMessage.Read.All")
            response = await _repeated(lambda: _request(connection, "GET", path, what="the image", needs=needs))
            data = response.content
            kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            if kind not in _IMAGES:
                raise ValueError(f"It is not an image that can be shown, but {kind or 'something without a type'}.")
            if len(data) > _MAX_IMAGE_BYTES:
                raise ValueError(f"The image has {len(data) // (1024 * 1024)} MB, which is too much to show.")
            file = File(data, extension=_IMAGES[kind], name=f"teams-{reply_id or message_id}{_IMAGES[kind]}")
            return [{"type": kind, "size_bytes": len(data)}, file]

        super().__init__(handler=_get_message_image, **kwargs)


class TeamsFindPeople(_TeamsReadTool):
    name: str = "teams_find_people"
    description: str | None = (
        "Find people of the organization by their name or the start of their email, to get the id and the email that "
        f"the other tools ask for. {_needs('User.ReadBasic.All')} Guests cannot use it."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _find_people(
            query: str = Field(
                ..., min_length=1, max_length=200, description="Whole words of the name, or the start of the email."
            ),
            limit: int = _limit(10, 100),
            cursor: str | None = _cursor(),
        ) -> Any:
            # An & breaks the search of Graph, even encoded, and a quote would end the text.
            words = " ".join(re.sub(r'[&"\\]', " ", query).split())
            if not words:
                raise ValueError("Write a name, or the start of an email.")
            search = " OR ".join(f'"{name}:{words}"' for name in ("displayName", "mail", "userPrincipalName"))
            connection = await _connect(self)
            people, page = await _page(
                connection,
                "users",
                cursor,
                what="the search of people",
                needs="User.ReadBasic.All",
                params={
                    "$search": search,
                    "$select": "id,displayName,mail,userPrincipalName",
                    "$count": "true",
                    "$top": limit,
                },
                # Graph only searches people with this.
                headers={"ConsistencyLevel": "eventual"},
            )
            return {
                "people": [
                    _compact(
                        id=person.get("id"),
                        name=person.get("displayName"),
                        email=person.get("mail"),
                        sign_in=person.get("userPrincipalName"),
                    )
                    for person in people
                ],
                **page,
            }

        super().__init__(handler=_find_people, **kwargs)


def _presence(presence: dict[str, Any]) -> dict[str, Any]:
    away = presence.get("outOfOfficeSettings")
    away = away if isinstance(away, dict) else {}
    status = presence.get("statusMessage")
    status = status.get("message") if isinstance(status, dict) else None
    status = str(status.get("content") or "") if isinstance(status, dict) else ""
    return _compact(
        user_id=presence.get("id"),
        availability=presence.get("availability"),
        activity=presence.get("activity"),
        status_message=_read_html(status)[0],
        out_of_office=away.get("isOutOfOffice"),
        out_of_office_message=_read_html(str(away.get("message") or ""))[0],
    )


class TeamsGetPresence(_TeamsReadTool):
    name: str = "teams_get_presence"
    description: str | None = (
        "See whether people are available, busy, in a meeting or away right now. Permission: Presence.Read.All, or "
        "Presence.Read for your own."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_presence(
            user_ids: list[str] = Field(
                default_factory=list,
                max_length=650,
                description="Ids of the people, from teams_find_people. Empty for the person who signed in.",
            ),
        ) -> Any:
            ids = [_user_id(user) for user in user_ids]
            connection = await _connect(self)
            if not ids:
                own = await _get(connection, "me/presence", what="the presence", needs="Presence.Read")
                return {"people": [_presence(own)]}

            async def _read() -> dict[str, Any]:
                # A POST that changes nothing, so it can be repeated.
                response = await _request(
                    connection,
                    "POST",
                    "communications/getPresencesByUserId",
                    what="the presence",
                    needs="Presence.Read.All",
                    json={"ids": ids},
                )
                return _object(response, "the presence")

            return {"people": [_presence(person) for person in _objects((await _repeated(_read)).get("value"))]}

        super().__init__(handler=_get_presence, **kwargs)


#: What Teams calls the activity of each availability a person can choose.
_ACTIVITIES = {"Offline": "OffWork"}


class TeamsSetPresence(_TeamsTool):
    name: str = "teams_set_presence"
    description: str | None = (
        "Set the status of the person who signed in, or give it back to Teams with 'Automatic'. It only shows while "
        "they have Teams open somewhere. Permission: Presence.ReadWrite and User.Read."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _set_presence(
            status: Literal["Available", "Busy", "DoNotDisturb", "BeRightBack", "Away", "Offline", "Automatic"] = Field(
                ..., description="'Offline' is shown as appearing offline. 'Automatic' lets Teams decide again."
            ),
            minutes: int | None = Field(
                None,
                ge=5,
                le=10_080,
                description="For how long. By default, one day for Busy and DoNotDisturb and seven for the others.",
            ),
        ) -> Any:
            if status == "Automatic" and minutes:
                raise ValueError("'Automatic' has no duration. Leave minutes out.")
            connection = await _connect(self)
            path = f"users/{(await _me(connection))['id']}/presence"
            body: dict[str, Any] = {}
            if status != "Automatic":
                body = {"availability": status, "activity": _ACTIVITIES.get(status, status)}
                if minutes:
                    body["expirationDuration"] = f"PT{minutes}M"
            action = "clearUserPreferredPresence" if status == "Automatic" else "setUserPreferredPresence"
            await _write(connection, "POST", f"{path}/{action}", body, what="the status", needs="Presence.ReadWrite")
            return {"status": status}

        super().__init__(handler=_set_presence, **kwargs)


def _event(event: dict[str, Any]) -> dict[str, Any]:
    """A meeting as the calendar has it."""
    online = event.get("onlineMeeting")
    organizer = event.get("organizer")
    organizer = organizer.get("emailAddress") if isinstance(organizer, dict) else None
    start, end, response = (event.get(name) for name in ("start", "end", "responseStatus"))
    start, end, response = (value if isinstance(value, dict) else {} for value in (start, end, response))
    people = [
        str(person["emailAddress"].get("address") or "")
        for person in _objects(event.get("attendees"))
        if isinstance(person.get("emailAddress"), dict)
    ]
    return _compact(
        event_id=event.get("id"),
        subject=event.get("subject"),
        start=start.get("dateTime"),
        end=end.get("dateTime"),
        timezone=start.get("timeZone"),
        organizer=_compact(name=organizer.get("name"), email=organizer.get("address"))
        if isinstance(organizer, dict)
        else None,
        is_organizer=event.get("isOrganizer"),
        response=response.get("response"),
        attendees=people[:50],
        attendee_count=len(people) if len(people) > 50 else None,
        cancelled=event.get("isCancelled"),
        join_url=online.get("joinUrl") if isinstance(online, dict) else None,
        link=event.get("webLink"),
    )


_EVENT_FIELDS = "id,subject,start,end,organizer,isOrganizer,responseStatus,attendees,isCancelled,isOnlineMeeting,onlineMeeting,webLink"
_START = "When it starts: 2027-01-15T10:00:00+01:00, or 2027-01-15T10:00:00 with timezone."
_TIMEZONE_HELP = "Timezone of start and end when they have no offset from UTC, such as Europe/Madrid."


class TeamsListMeetings(_TeamsReadTool):
    name: str = "teams_list_meetings"
    description: str | None = (
        "List the online meetings in the calendar of the person who signed in between two moments, each repetition on "
        "its own. Other events are left out, so a page can have fewer than limit, or none, and there be more. "
        f"{_needs('Calendars.ReadBasic')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_meetings(
            start: str = Field(..., description="From this moment, with its offset from UTC: 2027-01-15T00:00:00Z."),
            end: str = Field(..., description="Until this moment, with its offset from UTC."),
            timezone: str = Field("UTC", description="Timezone for the times of the answer, such as Europe/Madrid."),
            limit: int = _limit(50, 200),
            cursor: str | None = _cursor(),
        ) -> Any:
            params = {
                "startDateTime": _utc(start, "start"),
                "endDateTime": _utc(end, "end"),
                "$select": _EVENT_FIELDS,
                "$orderby": "start/dateTime",
                "$top": limit,
            }
            if params["endDateTime"] <= params["startDateTime"]:
                raise ValueError("end has to be after start.")
            headers = {"Prefer": f'outlook.timezone="{_zone(timezone)}"'}
            connection = await _connect(self)
            events, page = await _page(
                connection,
                "me/calendarView",
                cursor,
                what="the meetings",
                needs="Calendars.ReadBasic",
                params=params,
                headers=headers,
            )
            meetings = [_event(event) for event in events if event.get("isOnlineMeeting")]
            return {"meetings": meetings, **page, "count": len(meetings)}

        super().__init__(handler=_list_meetings, **kwargs)


class TeamsGetMeeting(_TeamsReadTool):
    name: str = "teams_get_meeting"
    description: str | None = (
        "Get a Teams meeting by its join link: its meeting_id, which the transcripts need, the chat_id of its chat, "
        "who organizes it, who was invited and its options. It works for meetings the person organized or was invited "
        f"to. {_needs('OnlineMeetings.Read')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_meeting(
            join_url: str | None = Field(None, description="Link to join, whole, from teams_list_meetings."),
            meeting_id: str | None = Field(None, description="Id of the meeting, if you have it already."),
        ) -> Any:
            if bool(join_url) == bool(meeting_id):
                raise ValueError("Give join_url or meeting_id.")
            path, params = "me/onlineMeetings", None
            if join_url:
                wanted = join_url.strip()
                if not _LINK.fullmatch(wanted):
                    raise ValueError("join_url is not a link.")
                params = {"$filter": f"JoinWebUrl eq '{wanted.replace(chr(39), chr(39) * 2)}'"}
            else:
                path = f"{path}/{_opaque(str(meeting_id), 'a meeting', 'teams_get_meeting, with the join_url,')}"
            connection = await _connect(self)
            answer = await _get(connection, path, what="the meeting", needs="OnlineMeetings.Read", params=params)
            if join_url:
                found = _objects(answer.get("value"))
                if not found:
                    raise TeamsError("There is no meeting with that link that the person who signed in can see.")
                answer = found[0]
            return _meeting(answer)

        super().__init__(handler=_get_meeting, **kwargs)


def _meeting(meeting: dict[str, Any]) -> dict[str, Any]:
    """A meeting as Teams has it. Its passcode is left out: the link is enough to join."""
    people = meeting.get("participants")
    people = people if isinstance(people, dict) else {}
    chat, lobby = (meeting.get(name) for name in ("chatInfo", "lobbyBypassSettings"))
    organizer = people.get("organizer")
    return _compact(
        meeting_id=meeting.get("id"),
        subject=meeting.get("subject"),
        start=meeting.get("startDateTime"),
        end=meeting.get("endDateTime"),
        organizer=_participant(organizer) if isinstance(organizer, dict) else None,
        attendees=[_participant(person) for person in _objects(people.get("attendees"))],
        chat_id=chat.get("threadId") if isinstance(chat, dict) else None,
        join_url=meeting.get("joinWebUrl"),
        options=_compact(
            who_skips_the_lobby=lobby.get("scope") if isinstance(lobby, dict) else None,
            who_presents=meeting.get("allowedPresenters"),
            transcription_allowed=meeting.get("allowTranscription"),
            recorded_automatically=meeting.get("recordAutomatically"),
        ),
    )


def _participant(person: dict[str, Any]) -> dict[str, Any]:
    role = person.get("role")
    return _compact(
        email=person.get("upn"), **_identity(person.get("identity")), role=None if role == "attendee" else role
    )


class TeamsCreateMeeting(_TeamsTool):
    name: str = "teams_create_meeting"
    description: str | None = (
        "Create a Teams meeting in the calendar of the person who signed in, and get its link. Everyone in attendees "
        "receives an invitation by email. Without them, it only makes the link. "
        f"{_needs('Calendars.ReadWrite')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_meeting(
            subject: str = Field(..., min_length=1, max_length=255, description="Title of the meeting."),
            start: str = Field(..., description=_START),
            end: str = Field(..., description="When it ends, written like start."),
            timezone: str | None = Field(None, description=_TIMEZONE_HELP),
            attendees: list[str] = Field(
                default_factory=list, max_length=500, description="Emails to invite, of the organization or not."
            ),
            optional_attendees: list[str] = Field(
                default_factory=list, max_length=500, description="Emails to invite as optional."
            ),
            agenda: str | None = Field(None, description="Text of the invitation, as plain text."),
        ) -> Any:
            body: dict[str, Any] = {
                "subject": subject,
                **_schedule(start, end, timezone),
                "attendees": _attendees(attendees, optional_attendees),
                "isOnlineMeeting": True,
                "onlineMeetingProvider": "teamsForBusiness",
            }
            if agenda:
                body["body"] = {"contentType": "text", "content": agenda}
            connection = await _connect(self)
            event = await _write(
                connection,
                "POST",
                "me/events",
                body,
                what="the new meeting",
                needs="Calendars.ReadWrite",
                doubt=_MAY_BE_INVITED,
            )
            if not event.get("id"):
                raise TeamsError(f"Microsoft Graph did not give the id of the meeting. {_MAY_BE_INVITED}")
            meeting = _event(event)
            if not meeting.get("join_url"):
                meeting["note"] = (
                    "The event was created without a link: Teams adds it in a moment, or the account has no Teams. "
                    "Look for it with teams_list_meetings, and do not create it again."
                )
            return meeting

        super().__init__(handler=_create_meeting, **kwargs)


class TeamsUpdateMeeting(_TeamsTool):
    name: str = "teams_update_meeting"
    description: str | None = (
        "Change the title or the time of a meeting that the person who signed in organizes, or who is invited. "
        "Outlook tells the people invited about it. Its link stays the same. "
        f"{_needs('Calendars.ReadWrite')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_meeting(
            event_id: str = Field(..., description="event_id of the meeting, from teams_list_meetings."),
            subject: str | None = Field(None, min_length=1, max_length=255, description="New title."),
            start: str | None = Field(None, description=f"New start. {_START}"),
            end: str | None = Field(None, description="New end, written like start. Both change together."),
            timezone: str | None = Field(None, description=_TIMEZONE_HELP),
            add_attendees: list[str] = Field(default_factory=list, max_length=500, description="Emails to invite."),
            remove_attendees: list[str] = Field(
                default_factory=list, max_length=500, description="Emails to take out of the meeting."
            ),
        ) -> Any:
            path = f"me/events/{_opaque(event_id, 'a meeting of the calendar', 'teams_list_meetings')}"
            if bool(start) != bool(end):
                raise ValueError("Give start and end together.")
            if timezone and not start:
                raise ValueError("timezone goes with start and end.")
            changes: dict[str, Any] = {"subject": subject} if subject else {}
            if start and end:
                changes |= _schedule(start, end, timezone)
            added = _attendees(add_attendees, [])
            if not changes and not added and not remove_attendees:
                raise ValueError("Say what to change.")
            connection = await _connect(self)
            if added or remove_attendees:
                # Graph takes the whole list, and whoever is not in it is out.
                event = await _get(
                    connection,
                    path,
                    what="the meeting",
                    needs="Calendars.ReadWrite",
                    params={"$select": "attendees"},
                )
                changes["attendees"] = _changed_attendees(event.get("attendees"), added, remove_attendees)
            event = await _write(
                connection,
                "PATCH",
                path,
                changes,
                what="the change to the meeting",
                needs="Calendars.ReadWrite",
                doubt=_MAY_BE_INVITED,
            )
            return {"updated": True, **_event(event)}

        super().__init__(handler=_update_meeting, **kwargs)


def _changed_attendees(now: Any, added: list[dict[str, Any]], removed: list[str]) -> list[dict[str, Any]]:
    if not isinstance(now, list):
        raise TeamsError("Microsoft Graph did not say who is invited to the meeting. Nothing was changed.")
    people = {str(person["emailAddress"].get("address")).casefold(): person for person in now}
    for email in removed:
        if people.pop(email.strip().casefold(), None) is None:
            raise ValueError(f"{email!r} is not invited to the meeting. Nothing was changed.")
    for person in added:
        people.setdefault(person["emailAddress"]["address"].casefold(), person)
    return [
        {"emailAddress": person["emailAddress"], "type": person.get("type", "required")} for person in people.values()
    ]


class TeamsCancelMeeting(_TeamsTool):
    name: str = "teams_cancel_meeting"
    description: str | None = (
        "Cancel a meeting that the person who signed in organizes. It leaves the calendars, and everyone invited "
        f"receives the cancellation by email. It cannot be undone. {_needs('Calendars.ReadWrite')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _cancel_meeting(
            event_id: str = Field(..., description="event_id of the meeting, from teams_list_meetings."),
            comment: str | None = Field(None, max_length=2_000, description="Text for the people invited."),
        ) -> Any:
            path = f"me/events/{_opaque(event_id, 'a meeting of the calendar', 'teams_list_meetings')}/cancel"
            connection = await _connect(self)
            await _write(
                connection,
                "POST",
                path,
                {"comment": comment} if comment else {},
                what="the cancellation of the meeting",
                needs="Calendars.ReadWrite",
                doubt=_MAY_BE_INVITED,
            )
            return {"cancelled": True}

        super().__init__(handler=_cancel_meeting, **kwargs)


_MEETING_ID = "meeting_id of the meeting, from teams_get_meeting. It is not the event_id of the calendar."


class TeamsListTranscripts(_TeamsReadTool):
    name: str = "teams_list_transcripts"
    description: str | None = (
        "List the transcripts of a meeting that has ended. There is one for each time someone turned transcription "
        f"on, and none if nobody did. {_needs('OnlineMeetingTranscript.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_transcripts(
            meeting_id: str = Field(..., description=_MEETING_ID),
            cursor: str | None = _cursor(),
        ) -> Any:
            meeting = _opaque(meeting_id, "a meeting", "teams_get_meeting")
            connection = await _connect(self)
            transcripts, page = await _page(
                connection,
                f"me/onlineMeetings/{meeting}/transcripts",
                cursor,
                what="the transcripts",
                needs="OnlineMeetingTranscript.Read.All",
            )
            return {
                "transcripts": [
                    _compact(
                        id=transcript.get("id"),
                        start=transcript.get("createdDateTime"),
                        end=transcript.get("endDateTime"),
                    )
                    for transcript in transcripts
                ],
                **page,
            }

        super().__init__(handler=_list_transcripts, **kwargs)


class TeamsGetTranscript(_TeamsReadTool):
    name: str = "teams_get_transcript"
    description: str | None = (
        "Read what was said in a meeting: who, when and what. A long one comes in parts. "
        f"{_needs('OnlineMeetingTranscript.Read.All')}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_transcript(
            meeting_id: str = Field(..., description=_MEETING_ID),
            transcript_id: str = Field(..., description="Id of the transcript, from teams_list_transcripts."),
            offset: int = Field(0, ge=0, description="next_offset of the previous part."),
            max_chars: int = Field(30_000, ge=1_000, le=100_000, description="Characters of the part at most."),
        ) -> Any:
            meeting = _opaque(meeting_id, "a meeting", "teams_get_meeting")
            transcript = _opaque(transcript_id, "a transcript", "teams_list_transcripts")
            path = f"me/onlineMeetings/{meeting}/transcripts/{transcript}/content"
            connection = await _connect(self)

            async def _read(kind: str) -> "httpx.Response":
                return await _request(
                    connection,
                    "GET",
                    path,
                    what="the transcript",
                    needs="OnlineMeetingTranscript.Read.All",
                    headers={"Accept": kind},
                )

            note = None
            try:
                response = await _repeated(lambda: _read("text/vtt"))
            except TeamsError as error:
                if error.code != "SpeakerAttributionNotAllowed":
                    raise
                response = await _repeated(lambda: _read("application/vnd.microsoft.graph.transcript+text"))
                note = "The organization does not let applications know who said each thing."
            text = _transcript(response.content.decode("utf-8", errors="replace"))
            end = offset + max_chars
            return {
                "text": text[offset:end],
                "total_chars": len(text),
                "has_more": end < len(text),
                "next_offset": end if end < len(text) else None,
                **_compact(note=note),
            }

        super().__init__(handler=_get_transcript, **kwargs)


def _transcript(vtt: str) -> str:
    """A WebVTT transcript as a line for each turn: ``[00:00:16] Ana Ruiz: ...``."""
    turns: list[tuple[str, str, list[str]]] = []
    moment, speaker, begun = None, "", False
    for line in vtt.splitlines():
        cue = _CUE.match(line)
        if cue:
            moment, speaker, begun = cue.group(1), "", False
        elif not line.strip():
            moment = None
        elif moment is not None:
            # Only the first line of a cue says who speaks.
            voice = _VOICE.search(line)
            speaker = html.unescape(voice.group(1)).strip() if voice else speaker
            words = html.unescape(_TAG.sub("", line)).strip()
            if not words:
                continue
            if turns and turns[-1][1] == speaker and (speaker or begun):
                turns[-1][2].append(words)
            else:
                turns.append((moment, speaker, [words]))
            begun = True
    return "\n".join(
        f"[{moment}] {f'{speaker}: ' if speaker else ''}{' '.join(words)}" for moment, speaker, words in turns
    )
