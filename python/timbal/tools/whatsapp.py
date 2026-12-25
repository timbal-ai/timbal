"""WhatsApp tools over Meta's official Cloud API: messages, templates, media, numbers and business profile.

Connection, first match wins for each value:

- Tool fields ``access_token``, ``phone_number_id`` and ``business_account_id``.
- ``Integration("whatsapp")`` credentials with those same names.
- Env ``WHATSAPP_ACCESS_TOKEN``, ``WHATSAPP_PHONE_NUMBER_ID`` and ``WHATSAPP_BUSINESS_ACCOUNT_ID``, read only without
  an integration, so a server's settings never complete someone else's connection.

``access_token`` is a system user token (or a business token) with ``whatsapp_business_messaging`` for messages and
media, and ``whatsapp_business_management`` for templates, numbers and profile. Those permissions, and the accounts
assigned to the token, are the real boundary. ``phone_number_id`` is the number that writes. ``business_account_id``
holds the templates: Meta now calls it the Messaging account, and it keeps the id of the old WhatsApp Business account.
None of them is an argument of a tool, so a model cannot write from another number. The token goes to
``graph.facebook.com`` and, for downloads, to the one host that serves WhatsApp media. Redirects are not followed.

What shapes these tools, from https://developers.facebook.com/documentation/business-messaging/whatsapp:

- Free-form messages only reach people who wrote in the last 24 hours. Everyone else takes an approved template.
- An answered request means accepted, not delivered. The delivery, the reading and many failures, a closed window
  included, are only reported to the app's webhook. These tools do not receive webhooks and say so in what they return.
- Nothing that changes something is ever repeated: when the connection is cut, the message may already be on its way.
- A number without its country code gets the one of the business in front, and reaches a stranger. It is refused here.

Reading tools declare ``read_only``. The others write to a person or change the account, and ``WhatsAppDownloadMedia``
saves a copy of the files a model cannot be shown.
"""

import asyncio
import json
import mimetypes
import os
import re
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple
from urllib.parse import quote

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SecretStr, WithJsonSchema

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ..types.content.file import _safe_file_name
from ..types.file import File, _SignedContentUrl
from ._address import provider_url

if TYPE_CHECKING:
    import httpx

_PROVIDER = "WhatsApp"
_API = "https://graph.facebook.com/v27.0"
#: The host of the temporary addresses of media. They only answer to the token.
_MEDIA_HOST = "lookaside.fbsbx.com"
_MAX_MESSAGE = 1_000
#: Seconds between the attempts of a read. Writes have one attempt.
_READ_RETRIES = (0.5, 2.0)

_MB = 1024 * 1024
_MAX_BYTES = {"image": 5 * _MB, "video": 16 * _MB, "audio": 16 * _MB, "document": 100 * _MB}
#: What each kind of message takes. A document can be anything, and these are the ones WhatsApp supports.
_TYPES = {
    "image": {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"},
    "video": {"video/mp4": ".mp4", "video/3gpp": ".3gp"},
    "audio": {
        "audio/ogg": ".ogg",
        "audio/mpeg": ".mp3",
        "audio/mp4": ".m4a",
        "audio/aac": ".aac",
        "audio/amr": ".amr",
    },
    "document": {
        "application/pdf": ".pdf",
        "text/plain": ".txt",
        "application/msword": ".doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.ms-excel": ".xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "application/vnd.ms-powerpoint": ".ppt",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    },
}
_EXTENSIONS = {mime: extension for types in _TYPES.values() for mime, extension in types.items()}
#: Looked up here before ``mimetypes``, whose answers depend on the operating system.
_BY_EXTENSION = {extension: mime for mime, extension in _EXTENSIONS.items()} | {
    ".jpeg": "image/jpeg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
}
_ALIASES = {
    "image/jpg": "image/jpeg",
    "audio/mp3": "audio/mpeg",
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/mp4a-latm": "audio/mp4",
    "audio/x-aac": "audio/aac",
    "audio/vnd.dlna.adts": "audio/aac",
    "audio/opus": "audio/ogg",
    "application/ogg": "audio/ogg",
}
_UNKNOWN_TYPE = "application/octet-stream"
#: Downloads a model can be shown. Anything else would reach it as noise, or be refused by its provider.
_READABLE_TYPES = {*_TYPES["image"], "application/pdf", "text/plain"} | {
    mime for mime, extension in _EXTENSIONS.items() if extension in (".docx", ".xlsx")
}
_MAX_READABLE_BYTES = 10 * _MB

_NODE_ID = re.compile(r"[0-9]{1,64}")
_TOKEN = re.compile(r"[\x21-\x7e]+")
#: A user id that only means something to this business, for people who hide their number behind a username.
_USER_ID = re.compile(r"[A-Z]{2}\.(?:ENT\.)?[A-Za-z0-9]{1,128}")
_PHONE_PUNCTUATION = re.compile("[\\s().\\-\u200e\u200f\u2010-\u2015\u202a-\u202e]")
_PHONE = re.compile(r"\+[1-9][0-9]{6,14}")
_VARIABLE = re.compile(r"\{\{\s*([^{}]*?)\s*\}\}")
_VARIABLE_NAME = re.compile(r"[a-z][a-z0-9_]*")
_STRAY_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")

_ACCEPTED = {
    "accepted": "Accepted by WhatsApp, not delivered yet. Whether it is delivered, read or fails later is only "
    "reported to the app's webhook, with this message_id.",
    "held_for_quality_assessment": "Not sent yet: WhatsApp is holding it while it checks the quality of the template.",
    "paused": "Not sent: WhatsApp has paused the delivery of this template.",
}
_MAY_BE_SENT = (
    "The message may have been sent. Do not send it again unless you can check that it did not arrive: "
    "a second one would reach the person too."
)
_MAY_BE_DONE = "The change may have been made: check it before trying again."

_TOKEN_ADVICE = "The access token is not valid or has expired. Put a new one in the connection."
_ACCESS_ADVICE = (
    "The token needs whatsapp_business_messaging for messages and media, whatsapp_business_management for templates, "
    "numbers and profile, and access to this account."
)
_ID_ADVICE = "Check the id, phone_number_id and business_account_id, and that the token has access to them."
_WAIT_ADVICE = "There were too many requests. Wait before trying again."
_NOT_MARKETING_ADVICE = "WhatsApp chose not to deliver this marketing message. Do not send it again for 24 hours."
_RESTRICTED_ADVICE = "The account is restricted. Someone has to look at it in WhatsApp Manager."
_VARIABLES_ADVICE = "Look at the variables, header and buttons of the template with whatsapp_get_template."
_FILE_ADVICE = "Check the type of the file and, in audio and video, its codec."
_TEMPORARY_ADVICE = "This may be temporary: try once more in a while."

#: What to do about an error, by its code. Meta asks to rely on the code: messages change.
_ADVICE = {
    0: _TOKEN_ADVICE,
    190: _TOKEN_ADVICE,
    3: _ACCESS_ADVICE,
    10: _ACCESS_ADVICE,
    131005: _ACCESS_ADVICE,
    33: _ID_ADVICE,
    803: _ID_ADVICE,
    4: _WAIT_ADVICE,
    80007: _WAIT_ADVICE,
    80008: _WAIT_ADVICE,
    130429: _WAIT_ADVICE,
    131056: "Too many messages to this person in a short time: about one every 6 seconds is allowed. Wait before "
    "writing to them again. Other people are not affected.",
    131048: "The number is limited because people blocked or reported its messages. Stop sending and check its quality "
    "with whatsapp_get_phone_number.",
    131064: "The account is limited because its templates were in the wrong category. It is lifted after a while.",
    368: _RESTRICTED_ADVICE,
    131031: _RESTRICTED_ADVICE,
    130497: "The account may not write to people in that country.",
    131021: "The number that writes and the recipient are the same.",
    131026: "The number may not be on WhatsApp, or its app is too old. Do not keep trying: use another channel.",
    131030: "A test number only writes to the recipients added in the app's dashboard.",
    131042: "There is a problem with the payment method of the account.",
    131045: "The phone number is not registered for Cloud API.",
    133010: "The phone number is not registered for Cloud API.",
    131047: "The 24-hour window is closed: this person has not written in the last 24 hours. Only an approved template "
    "can reach them now. Find one with whatsapp_list_templates and send it with whatsapp_send_template.",
    130472: _NOT_MARKETING_ADVICE,
    131049: _NOT_MARKETING_ADVICE,
    131050: "This person has stopped the marketing messages of the business. Do not try again.",
    131052: _FILE_ADVICE,
    131053: _FILE_ADVICE,
    131057: "The account is in maintenance. Try again later.",
    131062: "An authentication template needs the phone number of the person, not their user id.",
    132000: _VARIABLES_ADVICE,
    132012: _VARIABLES_ADVICE,
    132018: _VARIABLES_ADVICE,
    132001: "Check the name and the exact language with whatsapp_list_templates. The template has to be approved in "
    "that language.",
    132015: "The template is paused because of its low quality. Use another one.",
    132016: "The template was disabled because of its low quality. Use another one.",
    1: _TEMPORARY_ADVICE,
    2: _TEMPORARY_ADVICE,
    131000: _TEMPORARY_ADVICE,
    131016: _TEMPORARY_ADVICE,
    133004: _TEMPORARY_ADVICE,
}
#: Limits that say when they are lifted in a header.
_THROTTLED = frozenset({4, 80007, 80008, 130429})
#: Errors of the service itself. After the first two, what was asked may have happened all the same.
_UNKNOWN_OUTCOME = frozenset({1, 2})
_TEMPORARY = _UNKNOWN_OUTCOME | {131000, 131016, 133004}

_TEMPLATE_FIELDS = "id,name,language,status,category,parameter_format,components"
_TEMPLATE_DETAILS = f"{_TEMPLATE_FIELDS},quality_score,rejected_reason,previous_category,last_updated_time"
_NUMBER_FIELDS = "id,display_phone_number,verified_name,status,quality_rating,code_verification_status"
_NUMBER_DETAILS = (
    f"{_NUMBER_FIELDS},name_status,throughput,is_official_business_account,"
    "whatsapp_business_manager_messaging_limit,health_status"
)
_PROFILE_FIELDS = "about,address,description,email,profile_picture_url,websites,vertical"

_Kind = Literal["image", "video", "audio", "document"]
_HeaderKind = Literal["image", "video", "document"]


class WhatsAppError(ValueError):
    """WhatsApp refused a request, or did not answer it. ``code`` and ``trace_id`` are the ones Meta gives."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: int | None = None,
        subcode: int | None = None,
        trace_id: str | None = None,
        temporary: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.subcode = subcode
        self.trace_id = trace_id
        self.temporary = temporary


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WhatsAppPhone(_Arguments):
    """A phone of a contact card."""

    number: str = Field(description="Number with + and country code, e.g. +16505551234.")
    type: str | None = Field(None, description="Such as mobile, work or home.")
    on_whatsapp: bool = Field(
        False, description="True only if you know the number uses WhatsApp. Otherwise the card offers to invite it."
    )


class WhatsAppContact(_Arguments):
    """A contact card."""

    name: str = Field(min_length=1, description="Full name, as it is shown.")
    first_name: str | None = None
    last_name: str | None = None
    phones: list[WhatsAppPhone] = Field(default_factory=list)
    emails: list[str] = Field(default_factory=list)
    company: str | None = None
    job_title: str | None = None
    websites: list[str] = Field(default_factory=list)


class WhatsAppLocation(_Arguments):
    """A place on the map."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    name: str | None = Field(None, description="Name of the place.")
    address: str | None = None


class WhatsAppButton(_Arguments):
    """A button that answers with its title."""

    title: str = Field(min_length=1, max_length=20)
    id: str | None = Field(
        None,
        min_length=1,
        max_length=256,
        description="What the webhook receives when it is tapped. The title if empty.",
    )


class WhatsAppListRow(_Arguments):
    """An option of a list."""

    title: str = Field(min_length=1, max_length=24)
    description: str | None = Field(None, max_length=72)
    id: str | None = Field(
        None,
        min_length=1,
        max_length=200,
        description="What the webhook receives when it is chosen. The title if empty.",
    )


class WhatsAppListSection(_Arguments):
    """Options under one title."""

    title: str | None = Field(None, max_length=24, description="Required when there are several sections.")
    rows: list[WhatsAppListRow] = Field(min_length=1, max_length=10)


class WhatsAppTemplateButtonValue(_Arguments):
    """The value of a button of a template that takes one."""

    index: int = Field(ge=0, le=9, description="Position of the button in the template, from 0.")
    type: Literal["url", "quick_reply", "copy_code"]
    value: str = Field(
        min_length=1,
        description="'url': what replaces the variable of its address. 'quick_reply': what the webhook receives when "
        "it is tapped. 'copy_code': the code to copy.",
    )


class WhatsAppTemplateNewButton(_Arguments):
    """A button of a template being written."""

    type: Literal["QUICK_REPLY", "URL", "PHONE_NUMBER", "COPY_CODE"]
    text: str | None = Field(None, max_length=40, description="Label. All but COPY_CODE need it.")
    url: str | None = Field(None, description="Address of a URL button. It can end with the variable {{1}}.")
    phone_number: str | None = Field(None, description="Number a PHONE_NUMBER button calls, with + and country code.")
    example: str | None = Field(None, description="Example of the code, or of the value of the variable in the url.")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class _Connection(NamedTuple):
    token: str
    phone_number_id: str
    business_account_id: str

    def scrub(self, text: str) -> str:
        return text.replace(self.token, "[token]")


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


async def _connect(tool: Any, *needed: str) -> _Connection:
    """The connection of `tool`. The token is always needed, and `needed` are the ids it cannot do without."""
    given: dict[str, Any] = {}
    env_vars: dict[str, str] = {}
    names = ("access_token", "phone_number_id", "business_account_id")
    if isinstance(tool.integration, Integration):
        given = await tool.integration.resolve()
    else:
        env_vars = {name: f"WHATSAPP_{name.upper()}" for name in names}
    found = {
        name: _secret(getattr(tool, name)) or _secret(given.get(name)) or _secret(os.getenv(env_vars.get(name, "")))
        for name in names
    }
    missing = [name for name in ("access_token", *needed) if not found[name]]
    if missing:
        error = CredentialNotAvailable(
            _PROVIDER, missing=missing, env_vars=[env_vars[name] for name in missing if name in env_vars]
        )
        # That error lets the platform run the tool with a connection of its own: never when this one has a token
        # or a number, since the message would then leave from another number.
        raise error if not any(found.values()) and not given else ValueError(str(error))
    if not _TOKEN.fullmatch(str(found["access_token"])):
        raise ValueError("The WhatsApp access_token has characters no token has. Copy it again.")
    for name in names[1:]:
        if found[name] and not _NODE_ID.fullmatch(str(found[name])):
            raise ValueError(f"The WhatsApp {name} is the number Meta gives as its id, not {found[name]!r}.")
    return _Connection(
        token=str(found["access_token"]),
        phone_number_id=found["phone_number_id"] or "",
        business_account_id=found["business_account_id"] or "",
    )


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _wait(response: "httpx.Response") -> str:
    """When a limit is lifted, if the answer says it."""
    try:
        usage = json.loads(response.headers.get("x-business-use-case-usage", ""))
        minutes = max(int(use["estimated_time_to_regain_access"]) for uses in usage.values() for use in uses)
    except (ValueError, TypeError, KeyError, AttributeError):
        return ""
    return f" It is lifted in about {minutes} minutes." if minutes > 0 else ""


def _number(value: Any) -> int | None:
    return (
        int(value)
        if isinstance(value, int) or (isinstance(value, str) and value.isascii() and value.isdigit())
        else None
    )


def _failure(
    connection: _Connection, response: "httpx.Response", answer: Any, what: str, doubt: str | None
) -> WhatsAppError:
    """What went wrong, in words that say what to do. `doubt` is what to say when a write may have happened."""
    status = response.status_code
    error = answer.get("error") if isinstance(answer, dict) else None
    if not isinstance(error, dict):
        message = f"The answer about {what} is not one of WhatsApp's Cloud API (HTTP {status})."
        if doubt and not 400 <= status < 500:
            message = f"{message} {doubt}"
        return WhatsAppError(message, status=status, temporary=status >= 500)

    code, subcode = _number(error.get("code")), _number(error.get("error_subcode"))
    trace_id = str(error.get("fbtrace_id") or "") or None
    data = error.get("error_data")
    said = [
        re.sub(r"^\(#\d+\)\s*", "", str(error.get("message") or "")),
        str(data.get("details") or "") if isinstance(data, dict) else "",
        str(error.get("error_user_msg") or ""),
    ]
    detail = " ".join(dict.fromkeys(text.strip().rstrip(".") + "." for text in said if text.strip(" .")))
    detail = connection.scrub(detail)
    if len(detail) > _MAX_MESSAGE:
        detail = f"{detail[:_MAX_MESSAGE]}..."
    facts = [f"code {code}" if code is not None else "", f"subcode {subcode}" if subcode is not None else ""]
    facts += [f"HTTP {status}", f"fbtrace_id {trace_id}" if trace_id else ""]

    uncertain = code in _UNKNOWN_OUTCOME or (code is None and status >= 500)
    if code == 100 and subcode == 33:
        advice = _ID_ADVICE
    elif code is not None and 200 <= code < 300:
        advice = _ACCESS_ADVICE
    elif doubt and uncertain:
        advice = doubt
    else:
        advice = _ADVICE.get(code, "") if code is not None else ""
    if code in _THROTTLED:
        advice += _wait(response)
    return WhatsAppError(
        f"WhatsApp refused {what}: {detail or 'no reason given.'} ({', '.join(filter(None, facts))}) {advice}".strip(),
        status=status,
        code=code,
        subcode=subcode,
        trace_id=trace_id,
        temporary=code in _TEMPORARY if code is not None else status >= 500,
    )


def _cut(connection: _Connection, exc: Exception, what: str, doubt: str | None) -> WhatsAppError:
    """The error of a request without an answer."""
    import httpx

    reason = connection.scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
    if doubt and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
        return WhatsAppError(f"The connection failed before WhatsApp answered about {what} ({reason}). {doubt}")
    # A read that waited for the whole timeout is not worth another one.
    passing = not isinstance(exc, httpx.TimeoutException)
    return WhatsAppError(f"Could not reach WhatsApp for {what} ({reason}). Nothing was changed.", temporary=passing)


def _client() -> "httpx.AsyncClient":
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=False)


async def _request(
    connection: _Connection, method: str, path: str, what: str, doubt: str | None = None, **content: Any
) -> dict[str, Any]:
    """One request to the Graph API, made once."""
    import httpx

    headers = {"Authorization": f"Bearer {connection.token}"}
    try:
        async with _client() as client:
            response = await client.request(method, f"{_API}/{path}", headers=headers, **content)
    except httpx.RequestError as exc:
        raise _cut(connection, exc, what, doubt) from None
    try:
        answer = response.json()
    except ValueError:
        answer = None
    if not response.is_success or not isinstance(answer, dict) or "error" in answer:
        raise _failure(connection, response, answer, what, doubt)
    return answer


async def _repeated(read: Callable[[], Awaitable[Any]]) -> Any:
    """`read`, tried again when what failed may be passing. Only for requests that change nothing."""
    for delay in _READ_RETRIES:
        try:
            return await read()
        except WhatsAppError as error:
            if not error.temporary:
                raise
        await asyncio.sleep(delay)
    return await read()


async def _get(connection: _Connection, path: str, what: str, **params: Any) -> dict[str, Any]:
    given = {name: str(value) for name, value in params.items() if value is not None}
    return await _repeated(lambda: _request(connection, "GET", path, what, params=given))


async def _change(connection: _Connection, method: str, path: str, what: str, **content: Any) -> dict[str, Any]:
    """A write that answers ``{"success": true}``."""
    answer = await _request(connection, method, path, what, _MAY_BE_DONE, **content)
    if answer.get("success") is not True:
        raise WhatsAppError(f"WhatsApp did not confirm the change to {what}. {_MAY_BE_DONE}")
    return answer


async def _page(
    connection: _Connection, path: str, what: str, *, limit: int, cursor: str | None, **params: Any
) -> dict[str, Any]:
    """A page of a list. The ``paging.next`` of the answer carries the token, so only its cursor is returned."""
    answer = await _get(connection, path, what, limit=limit, after=cursor, **params)
    items = answer.get("data")
    if not isinstance(items, list):
        raise WhatsAppError(f"WhatsApp answered without the list of {what}.")
    paging = answer.get("paging") or {}
    has_more = bool(paging.get("next"))
    return {
        "items": items,
        "count": len(items),
        "has_more": has_more,
        "next_cursor": (paging.get("cursors") or {}).get("after") if has_more else None,
    }


def _node(value: str, what: str) -> str:
    """An id that goes in the path of a request, where another text could name something else."""
    if not _NODE_ID.fullmatch(value.strip()):
        raise ValueError(f"{value!r} is not the id of a {what}: it only has digits.")
    return value.strip()


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


def _phone(text: str) -> str:
    """`text` as +<country code><number>."""
    number = _PHONE_PUNCTUATION.sub("", text)
    number = f"+{number[2:]}" if number.startswith("00") else number
    if "(0)" in text.replace(" ", "") or not _PHONE.fullmatch(number):
        raise ValueError(
            f"{text!r} is not a phone number with + and country code, such as +16505551234. Without them WhatsApp "
            "would add the country code of the business and could write to someone else. The number of an incoming "
            "message already has its country code: put a + in front."
        )
    return number


def _recipient(to: str) -> dict[str, str]:
    to = to.strip()
    return {"recipient": to} if _USER_ID.fullmatch(to) else {"to": _phone(to)}


def _distinct(values: list[str], what: str) -> None:
    repeated = [value for index, value in enumerate(values) if value in values[:index]]
    if repeated:
        raise ValueError(f"Two {what} are {repeated[0]!r}. Each one has to be different.")


class _Asset:
    """A file for a message: one WhatsApp has, one it fetches from a link, or one to upload first."""

    def __init__(self, kind: _Kind, **described: str | None) -> None:
        self.kind = kind
        self.object = {name: value for name, value in described.items() if value}
        self.upload: tuple[bytes, str, str] | None = None
        """Content, type and extension."""


def _mime(file: File) -> str:
    declared = str(file.__content_type__ or "").partition(";")[0].strip().lower()
    declared = _ALIASES.get(declared, declared)
    if declared in _EXTENSIONS:
        return declared
    known = _BY_EXTENSION.get(str(file.extension or "").lower())
    if known:
        return known
    # The only text WhatsApp lists. A .csv keeps its name, and opens as one.
    return "text/plain" if declared.startswith("text/") else declared or _UNKNOWN_TYPE


def _kind_of(mime: str) -> _Kind:
    return next((kind for kind in ("image", "video", "audio") if mime.startswith(f"{kind}/")), "document")


def _is_link(file: File) -> bool:
    """Whether WhatsApp can fetch the file itself. The platform's own files need a signature that expires."""
    return file.__source_scheme__ == "url" and _SignedContentUrl.resolve(str(file)) is None


def _check_type(kind: _Kind, mime: str) -> None:
    allowed = _TYPES[kind]
    if kind != "document" and mime not in allowed:
        names = ", ".join(sorted(extension.lstrip(".") for extension in allowed.values()))
        raise ValueError(f"WhatsApp takes {names} as {kind}, not {mime}. Convert it, or send it as a document.")


async def _content(file: File, kind: _Kind) -> tuple[bytes, str, str]:
    """What to upload: content, type and extension, already checked against what WhatsApp takes."""
    import httpx

    try:
        await file.load()
        file.seek(0)
        data = file.read()
    except httpx.HTTPError as exc:  # its text has the signed address
        raise ValueError(f"The file could not be fetched ({type(exc).__name__}). No message was sent.") from None
    except OSError as exc:
        raise ValueError(f"The file could not be read ({type(exc).__name__}). No message was sent.") from None
    mime = _mime(file)
    _check_type(kind, mime)
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > _MAX_BYTES[kind]:
        size, most = len(data) / _MB, _MAX_BYTES[kind] // _MB
        raise ValueError(f"The file has {size:.1f} MB, and WhatsApp takes {most} MB at most as {kind}.")
    if kind == "audio" and mime == "audio/ogg" and b"OpusHead" not in data[:65_536]:
        raise ValueError("WhatsApp only takes OGG audio with the Opus codec. Convert it, or send it as MP3 or M4A.")
    return data, mime, _EXTENSIONS.get(mime) or str(file.extension or "")


async def _asset(
    kind: _Kind | None,
    file: File | None,
    media_id: str | None,
    *,
    caption: str | None = None,
    filename: str | None = None,
) -> _Asset:
    """The file of a message, checked. Without `kind` it is the one its type says."""
    if (file is None) == (media_id is None):
        raise ValueError("Give the file or the id of an uploaded one, and not both.")
    if file is None:
        if kind is None:
            raise ValueError("Say what the media id is: image, video or document.")
        return _Asset(kind, id=_node(str(media_id), "media file"), caption=caption, filename=filename)
    if kind is None:
        kind = _kind_of(_mime(file))
    if kind == "document":
        filename = (
            filename or _safe_file_name(file) or f"document{_EXTENSIONS.get(_mime(file)) or file.extension or ''}"
        )
    else:
        filename = None
    if _is_link(file):
        if _mime(file) != _UNKNOWN_TYPE:
            _check_type(kind, _mime(file))
        return _Asset(kind, link=str(file), caption=caption, filename=filename)
    asset = _Asset(kind, caption=caption, filename=filename)
    asset.upload = await _content(file, kind)
    return asset


async def _upload(connection: _Connection, content: tuple[bytes, str, str], doubt: str) -> str:
    data, mime, extension = content
    declared = "audio/ogg; codecs=opus" if mime == "audio/ogg" else mime
    answer = await _request(
        connection,
        "POST",
        f"{connection.phone_number_id}/media",
        "the file",
        doubt,
        data={"messaging_product": "whatsapp", "type": declared},
        files={"file": (f"file{extension}", data, declared)},
    )
    media_id = answer.get("id")
    if not isinstance(media_id, str) or not media_id:
        raise WhatsAppError(f"WhatsApp answered without the id of the file. {doubt}")
    return media_id


async def _send(
    tool: Any, to: str, content: dict[str, Any], *, asset: _Asset | None = None, reply_to: str | None = None
) -> dict[str, Any]:
    """Send one message, once. `content` holds ``asset.object``, which gets the id of what is uploaded here."""
    recipient = _recipient(to)
    connection = await _connect(tool, "phone_number_id")
    if asset is not None and asset.upload is not None:
        asset.object["id"] = await _upload(connection, asset.upload, "No message was sent.")
    body: dict[str, Any] = {"messaging_product": "whatsapp", "recipient_type": "individual", **recipient, **content}
    if connection.business_account_id:
        # A number can have several of them. This is the one that is charged.
        body["messaging_account_id"] = connection.business_account_id
    if reply_to:
        body["context"] = {"message_id": reply_to}
    try:
        answer = await _request(
            connection, "POST", f"{connection.phone_number_id}/messages", "the message", _MAY_BE_SENT, json=body
        )
    except WhatsAppError as error:
        if asset is not None and asset.upload is not None:
            error.args = (f"{error} The file is uploaded, with media id {asset.object['id']}.",)
        raise
    messages, contacts = answer.get("messages"), answer.get("contacts")
    message = messages[0] if isinstance(messages, list) and messages and isinstance(messages[0], dict) else {}
    if not message.get("id"):
        raise WhatsAppError(f"WhatsApp answered without the id of the message. {_MAY_BE_SENT}")
    status = str(message.get("message_status") or "accepted")
    return {
        "message_id": message["id"],
        "status": status,
        "recipient": contacts[0] if isinstance(contacts, list) and contacts else {"input": to},
        "note": _ACCEPTED.get(status, _ACCEPTED["accepted"]),
    }


def _place(location: WhatsAppLocation) -> dict[str, str]:
    place = {
        "latitude": format(Decimal(str(location.latitude)), "f"),
        "longitude": format(Decimal(str(location.longitude)), "f"),
        "name": location.name,
        "address": location.address,
    }
    return {name: value for name, value in place.items() if value}


def _card(contact: WhatsAppContact) -> dict[str, Any]:
    phones = []
    for phone in contact.phones:
        number = _phone(phone.number)
        phones.append(
            {"phone": number}
            | ({"type": phone.type} if phone.type else {})
            | ({"wa_id": number.lstrip("+")} if phone.on_whatsapp else {})
        )
    name = {"formatted_name": contact.name, "first_name": contact.first_name, "last_name": contact.last_name}
    if not (contact.first_name or contact.last_name):
        name["first_name"] = contact.name  # the examples always send a part of it too
    card = {
        "name": {part: value for part, value in name.items() if value},
        "phones": phones,
        "emails": [{"email": email} for email in contact.emails],
        "urls": [{"url": url} for url in contact.websites],
        "org": {part: value for part, value in (("company", contact.company), ("title", contact.job_title)) if value},
    }
    return {part: value for part, value in card.items() if value}


async def _message_header(
    text: str | None, file: File | None, media_id: str | None, kind: _HeaderKind | None
) -> tuple[dict[str, Any], _Asset | None]:
    """The header of a message with buttons: a text, a file or nothing."""
    if file is None and media_id is None:
        return ({"header": {"type": "text", "text": text}} if text else {}), None
    if text:
        raise ValueError("The header is a text or a file, not both.")
    asset = await _header_asset(file, media_id, kind)
    return {"header": {"type": asset.kind, asset.kind: asset.object}}, asset


async def _header_asset(
    file: File | None, media_id: str | None, kind: _HeaderKind | None, filename: str | None = None
) -> _Asset:
    asset = await _asset(kind, file, media_id, filename=filename)
    if asset.kind == "audio":
        raise ValueError("A header takes an image, a video or a document, not an audio.")
    return asset


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


def _parameters(values: list[str] | dict[str, str] | None, what: str) -> list[dict[str, str]]:
    """The values of the variables of a text, by position or by name."""
    named = values.items() if isinstance(values, dict) else ((None, value) for value in values or ())
    parameters = []
    for name, value in named:
        if not value.strip():
            raise ValueError(f"A variable of the {what} is empty. WhatsApp needs a text for each one.")
        parameters.append({"type": "text", **({"parameter_name": name} if name else {}), "text": value})
    return parameters


def _button_parameter(button: WhatsAppTemplateButtonValue) -> dict[str, str]:
    if button.type == "quick_reply":
        return {"type": "payload", "payload": button.value}
    if button.type == "copy_code":
        return {"type": "coupon_code", "coupon_code": button.value}
    # It can be a path with a query of its own, or be encoded already. WhatsApp refuses the rest without encoding.
    return {"type": "text", "text": quote(_STRAY_PERCENT.sub("%25", button.value), safe="/?&=#%")}


def _variables(text: str, what: str) -> list[str]:
    """The names of the variables of a text, once each. All of them are numbers, from 1, or none is."""
    names = list(dict.fromkeys(_VARIABLE.findall(text)))
    if "{{" in _VARIABLE.sub("", text) or "}}" in _VARIABLE.sub("", text):
        raise ValueError(f"The braces of a variable in the {what} do not match. Write it as {{{{1}}}} or {{{{name}}}}.")
    if any(name.isdigit() for name in names):
        if sorted(names) != sorted(str(number) for number in range(1, len(names) + 1)):
            raise ValueError(f"The variables of the {what} are numbered from {{{{1}}}}, without gaps or names.")
        return sorted(names, key=int)
    wrong = [name for name in names if not _VARIABLE_NAME.fullmatch(name)]
    if wrong:
        raise ValueError(f"{wrong[0]!r} is not the name of a variable: use lowercase letters, numbers and _.")
    return names


def _examples(
    text: str, given: list[str] | dict[str, str] | None, what: str, key: str
) -> tuple[bool | None, dict[str, Any]]:
    """Whether the variables of `text` have names (None without variables), and the examples Meta reviews them with."""
    names = _variables(text, what)
    if isinstance(given, dict):
        found = given if set(given) == set(names) else None
    else:
        found = dict(zip(names, given or (), strict=False)) if len(given or ()) == len(names) else None
    if found is None or not all(value.strip() for value in found.values()):
        raise ValueError(
            f"The {what} needs one example for each of its variables ({', '.join(names)})."
            if names
            else f"The {what} has no variables, so it takes no examples."
        )
    if not names:
        return None, {}
    if not names[0].isdigit():
        params = [{"param_name": name, "example": found[name]} for name in names]
        return True, {"example": {f"{key}_named_params": params}}
    ordered = [found[name] for name in names]
    return False, {"example": {key: [ordered] if key == "body_text" else ordered}}


def _new_button(button: WhatsAppTemplateNewButton) -> dict[str, Any]:
    needs = {
        "QUICK_REPLY": ("text",),
        "URL": ("text", "url"),
        "PHONE_NUMBER": ("text", "phone_number"),
        "COPY_CODE": ("example",),
    }[button.type]
    takes = (*needs, "example") if button.type == "URL" else needs
    given = {name: value for name, value in button.model_dump(exclude={"type"}).items() if value}
    for name in needs:
        if name not in given:
            raise ValueError(f"A {button.type} button needs {name}.")
    for name in given:
        if name not in takes:
            raise ValueError(f"A {button.type} button does not take {name}.")
    if button.type == "PHONE_NUMBER":
        given["phone_number"] = _phone(given["phone_number"])
    if button.type == "URL":
        if ("{{" in given["url"]) != ("example" in given):
            raise ValueError("A URL button needs an example when its url has a variable, and only then.")
        if "example" in given:
            given["example"] = [given["example"]]
    return {"type": button.type, **given}


def _components(
    body: str,
    body_examples: list[str] | dict[str, str] | None,
    header: str | None,
    header_example: str | None,
    footer: str | None,
    buttons: list[WhatsAppTemplateNewButton] | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """The parameter format and the components of a template."""
    components: list[dict[str, Any]] = []
    named_header = None
    if header:
        named_header, example = _examples(header, [header_example] if header_example else None, "header", "header_text")
        components.append({"type": "HEADER", "format": "TEXT", "text": header, **example})
    elif header_example:
        raise ValueError("There is an example for a header, and no header.")
    named_body, example = _examples(body, body_examples, "body", "body_text")
    components.append({"type": "BODY", "text": body, **example})
    if None not in (named_header, named_body) and named_header != named_body:
        raise ValueError("The variables of a template are all numbers or all names, header included.")
    if footer:
        components.append({"type": "FOOTER", "text": footer})
    if buttons:
        components.append({"type": "BUTTONS", "buttons": [_new_button(button) for button in buttons]})
    named = named_body if named_body is not None else named_header
    return (None if named is None else "named" if named else "positional"), components


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _outside_file(value: Any) -> Any:
    """What a model writes names a file of the internet, never one of this machine: it could be sent to anyone."""
    if isinstance(value, str) and not value.lower().startswith(("https://", "data:")):
        raise ValueError("Give an https:// address or a data URL. Files of this machine have to come as a File object.")
    return value


_OutsideFile = Annotated[File, BeforeValidator(_outside_file), WithJsonSchema({"type": "string", "format": "uri"})]

_WINDOW = "Only for people who wrote in the last 24 hours. Anyone else needs whatsapp_send_template."


def _to() -> Any:
    return Field(
        ...,
        description="Phone number with + and country code, e.g. +16505551234, or the user id WhatsApp gives instead, "
        "e.g. US.13491208655302741918.",
    )


def _reply_to() -> Any:
    return Field(None, min_length=1, description="Id (wamid...) of the message to quote.")


def _file(what: str) -> Any:
    most = _MAX_BYTES[what] // _MB
    kinds = {"image": "JPEG, PNG or WebP", "video": "MP4 or 3GP (H.264 and AAC)"}
    kinds |= {"audio": "OGG with Opus, MP3, M4A, AAC or AMR", "document": "Any type"}
    return Field(None, description=f"https:// address or data URL of the {what}. {kinds[what]}, up to {most} MB.")


def _media_id() -> Any:
    return Field(None, description="Id of a file uploaded with whatsapp_upload_media, instead of the file.")


def _caption() -> Any:
    return Field(None, max_length=1024, description="Text under it.")


def _header_file() -> Any:
    return Field(None, description="https:// address or data URL of an image, video or document for the header.")


def _header_media_id() -> Any:
    return Field(None, description="Id of an uploaded file for the header, instead of header_file.")


def _header_media_type() -> Any:
    return Field(None, description="What the header is. Needed with header_media_id.")


def _limit() -> Any:
    return Field(25, ge=1, le=100, description="Results to return.")


def _cursor() -> Any:
    return Field(None, description="next_cursor of the previous page.")


class _WhatsAppTool(Tool):
    """Connection fields shared by every WhatsApp tool."""

    integration: Annotated[str, Integration("whatsapp")] | None = None
    access_token: SecretStr | None = None
    phone_number_id: str | None = None
    business_account_id: str | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config(
                {
                    "integration": self.integration,
                    "access_token": self.access_token,
                    "phone_number_id": self.phone_number_id,
                    "business_account_id": self.business_account_id,
                }
            ),
        }


class _WhatsAppReadTool(_WhatsAppTool):
    """A tool that only sends GET requests, and saves nothing."""

    read_only: bool = True


class WhatsAppSendText(_WhatsAppTool):
    name: str = "whatsapp_send_text"
    description: str | None = (
        f"Send a WhatsApp text message. {_WINDOW} WhatsApp shows *bold*, _italic_, ~strikethrough~ and ```code```, "
        "not Markdown headings, links or tables."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_text(
            to: str = _to(),
            text: str = Field(..., min_length=1, max_length=4096, description="Text, up to 4096 characters."),
            preview_url: bool = Field(False, description="Show a preview of the first link of the text."),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            content = {"type": "text", "text": {"preview_url": preview_url, "body": text}}
            return await _send(self, to, content, reply_to=reply_to_message_id)

        super().__init__(handler=_send_text, **kwargs)


class WhatsAppSendImage(_WhatsAppTool):
    name: str = "whatsapp_send_image"
    description: str | None = f"Send an image by WhatsApp. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_image(
            to: str = _to(),
            image: _OutsideFile | None = _file("image"),
            media_id: str | None = _media_id(),
            caption: str | None = _caption(),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            asset = await _asset("image", image, media_id, caption=caption)
            content = {"type": "image", "image": asset.object}
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_image, **kwargs)


class WhatsAppSendDocument(_WhatsAppTool):
    name: str = "whatsapp_send_document"
    description: str | None = f"Send a document by WhatsApp, such as a PDF or a spreadsheet. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_document(
            to: str = _to(),
            document: _OutsideFile | None = _file("document"),
            media_id: str | None = _media_id(),
            filename: str | None = Field(None, description="Name the person sees, with its extension."),
            caption: str | None = _caption(),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            asset = await _asset("document", document, media_id, caption=caption, filename=filename)
            content = {"type": "document", "document": asset.object}
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_document, **kwargs)


class WhatsAppSendAudio(_WhatsAppTool):
    name: str = "whatsapp_send_audio"
    description: str | None = f"Send an audio by WhatsApp, as a file to play or as a voice message. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_audio(
            to: str = _to(),
            audio: _OutsideFile | None = _file("audio"),
            media_id: str | None = _media_id(),
            voice: bool = Field(False, description="Show it as a voice message. It has to be OGG with Opus, in mono."),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            if voice and audio is not None and _mime(audio) not in ("audio/ogg", _UNKNOWN_TYPE):
                raise ValueError(f"A voice message has to be OGG with Opus, not {_mime(audio)}. Leave voice out.")
            asset = await _asset("audio", audio, media_id)
            content = {"type": "audio", "audio": asset.object}
            if voice:
                asset.object["voice"] = True
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_audio, **kwargs)


class WhatsAppSendVideo(_WhatsAppTool):
    name: str = "whatsapp_send_video"
    description: str | None = f"Send a video by WhatsApp. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_video(
            to: str = _to(),
            video: _OutsideFile | None = _file("video"),
            media_id: str | None = _media_id(),
            caption: str | None = _caption(),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            asset = await _asset("video", video, media_id, caption=caption)
            content = {"type": "video", "video": asset.object}
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_video, **kwargs)


class WhatsAppSendLocation(_WhatsAppTool):
    name: str = "whatsapp_send_location"
    description: str | None = f"Send a place on the map by WhatsApp. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_location(
            to: str = _to(),
            location: WhatsAppLocation = Field(..., description="The place."),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            content = {"type": "location", "location": _place(location)}
            return await _send(self, to, content, reply_to=reply_to_message_id)

        super().__init__(handler=_send_location, **kwargs)


class WhatsAppSendContacts(_WhatsAppTool):
    name: str = "whatsapp_send_contacts"
    description: str | None = f"Send one or more contact cards by WhatsApp, which the person can save. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_contacts(
            to: str = _to(),
            contacts: list[WhatsAppContact] = Field(..., min_length=1, max_length=20, description="The cards."),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            content = {"type": "contacts", "contacts": [_card(contact) for contact in contacts]}
            return await _send(self, to, content, reply_to=reply_to_message_id)

        super().__init__(handler=_send_contacts, **kwargs)


class WhatsAppSendReaction(_WhatsAppTool):
    name: str = "whatsapp_send_reaction"
    description: str | None = "React with an emoji to a WhatsApp message received in the last 30 days."

    def __init__(self, **kwargs: Any) -> None:
        async def _send_reaction(
            to: str = _to(),
            message_id: str = Field(..., min_length=1, description="Id (wamid...) of the message."),
            emoji: str = Field(..., min_length=1, max_length=16, description="One emoji, e.g. 👍."),
        ) -> Any:
            if emoji.isascii():
                raise ValueError(f"{emoji!r} is not an emoji.")
            return await _send(self, to, {"type": "reaction", "reaction": {"message_id": message_id, "emoji": emoji}})

        super().__init__(handler=_send_reaction, **kwargs)


class WhatsAppSendButtons(_WhatsAppTool):
    name: str = "whatsapp_send_buttons"
    description: str | None = f"Send a WhatsApp message with up to 3 buttons to answer with. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_buttons(
            to: str = _to(),
            body: str = Field(..., min_length=1, max_length=1024, description="Text of the message."),
            buttons: list[WhatsAppButton] = Field(..., min_length=1, max_length=3),
            header_text: str | None = Field(None, max_length=60),
            header_file: _OutsideFile | None = _header_file(),
            header_media_id: str | None = _header_media_id(),
            header_media_type: _HeaderKind | None = _header_media_type(),
            footer: str | None = Field(None, max_length=60),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            _distinct([button.title for button in buttons], "buttons")
            _distinct([button.id or button.title for button in buttons], "button ids")
            header, asset = await _message_header(header_text, header_file, header_media_id, header_media_type)
            replies = [{"id": button.id or button.title, "title": button.title} for button in buttons]
            interactive = {
                "type": "button",
                **header,
                "body": {"text": body},
                **({"footer": {"text": footer}} if footer else {}),
                "action": {"buttons": [{"type": "reply", "reply": reply} for reply in replies]},
            }
            content = {"type": "interactive", "interactive": interactive}
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_buttons, **kwargs)


class WhatsAppSendList(_WhatsAppTool):
    name: str = "whatsapp_send_list"
    description: str | None = f"Send a WhatsApp message with a menu of up to 10 options to choose one. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_list(
            to: str = _to(),
            body: str = Field(..., min_length=1, max_length=4096, description="Text of the message."),
            button: str = Field(..., min_length=1, max_length=20, description="Label of the button that opens it."),
            sections: list[WhatsAppListSection] = Field(
                ..., min_length=1, max_length=10, description="The options, 10 at most among all the sections."
            ),
            header_text: str | None = Field(None, max_length=60),
            footer: str | None = Field(None, max_length=60),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            rows = [row for section in sections for row in section.rows]
            if len(rows) > 10:
                raise ValueError(f"The list has {len(rows)} options, and WhatsApp takes 10 among all the sections.")
            if len(sections) > 1 and not all(section.title for section in sections):
                raise ValueError("With several sections, each one needs a title.")
            _distinct([row.id or row.title for row in rows], "option ids")
            interactive = {
                "type": "list",
                **({"header": {"type": "text", "text": header_text}} if header_text else {}),
                "body": {"text": body},
                **({"footer": {"text": footer}} if footer else {}),
                "action": {
                    "button": button,
                    "sections": [
                        {
                            **({"title": section.title} if section.title else {}),
                            "rows": [
                                {"id": row.id or row.title, "title": row.title}
                                | ({"description": row.description} if row.description else {})
                                for row in section.rows
                            ],
                        }
                        for section in sections
                    ],
                },
            }
            content = {"type": "interactive", "interactive": interactive}
            return await _send(self, to, content, reply_to=reply_to_message_id)

        super().__init__(handler=_send_list, **kwargs)


class WhatsAppSendLinkButton(_WhatsAppTool):
    name: str = "whatsapp_send_link_button"
    description: str | None = f"Send a WhatsApp message with a button that opens a web page. {_WINDOW}"

    def __init__(self, **kwargs: Any) -> None:
        async def _send_link_button(
            to: str = _to(),
            body: str = Field(..., min_length=1, max_length=1024, description="Text of the message."),
            button: str = Field(..., min_length=1, max_length=20, description="Label of the button."),
            url: str = Field(..., pattern=r"^https?://\S+$", description="Address it opens."),
            header_text: str | None = Field(None, max_length=60),
            header_file: _OutsideFile | None = _header_file(),
            header_media_id: str | None = _header_media_id(),
            header_media_type: _HeaderKind | None = _header_media_type(),
            footer: str | None = Field(None, max_length=60),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            header, asset = await _message_header(header_text, header_file, header_media_id, header_media_type)
            interactive = {
                "type": "cta_url",
                **header,
                "body": {"text": body},
                **({"footer": {"text": footer}} if footer else {}),
                "action": {"name": "cta_url", "parameters": {"display_text": button, "url": url}},
            }
            content = {"type": "interactive", "interactive": interactive}
            return await _send(self, to, content, asset=asset, reply_to=reply_to_message_id)

        super().__init__(handler=_send_link_button, **kwargs)


class WhatsAppRequestInfo(_WhatsAppTool):
    name: str = "whatsapp_request_info"
    description: str | None = (
        "Ask a person on WhatsApp for their location or their phone number, with a button that shares it. The phone "
        f"number is for people who write with a username and only show a user id. {_WINDOW}"
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _request_info(
            to: str = _to(),
            info: Literal["location", "phone_number"] = Field(..., description="What to ask for."),
            body: str = Field(..., min_length=1, max_length=1024, description="Text of the message."),
            reply_to_message_id: str | None = _reply_to(),
        ) -> Any:
            kind, action = {
                "location": ("location_request_message", "send_location"),
                "phone_number": ("request_contact_info", "request_contact_info"),
            }[info]
            interactive = {"type": kind, "body": {"text": body}, "action": {"name": action}}
            content = {"type": "interactive", "interactive": interactive}
            return await _send(self, to, content, reply_to=reply_to_message_id)

        super().__init__(handler=_request_info, **kwargs)


class WhatsAppSendTemplate(_WhatsAppTool):
    name: str = "whatsapp_send_template"
    description: str | None = (
        "Send an approved WhatsApp template. It is the only message that reaches people who have not written in the "
        "last 24 hours. Look at its variables with whatsapp_list_templates and give a value for each one. An "
        "authentication template takes its code twice: in body_values and in button 0, of type url."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_template(
            to: str = _to(),
            template: str = Field(..., min_length=1, max_length=512, description="Name of the template."),
            language: str = Field(..., min_length=2, description="Its exact language, e.g. en_US or es."),
            body_values: list[str] | dict[str, str] | None = Field(
                None,
                description="Values of the variables of the body: a list in order for {{1}}, {{2}}, or an object by "
                "name for {{customer}}.",
            ),
            header_values: list[str] | dict[str, str] | None = Field(
                None, description="Value of the variable of a text header, given like body_values."
            ),
            header_file: _OutsideFile | None = _header_file(),
            header_media_id: str | None = _header_media_id(),
            header_media_type: _HeaderKind | None = _header_media_type(),
            header_filename: str | None = Field(None, description="Name of a document in the header."),
            header_location: WhatsAppLocation | None = Field(None, description="Place of a location header."),
            buttons: list[WhatsAppTemplateButtonValue] | None = Field(
                None, max_length=10, description="Values of the buttons that take one."
            ),
        ) -> Any:
            has_file = header_file is not None or header_media_id is not None
            if sum((bool(header_values), has_file, header_location is not None)) > 1:
                raise ValueError("A template has one header: a text, a file or a location.")
            if len(header_values or ()) > 1:
                raise ValueError("The header of a template has one variable at most.")
            asset = None
            header = _parameters(header_values, "header")
            if has_file:
                asset = await _header_asset(header_file, header_media_id, header_media_type, header_filename)
                header = [{"type": asset.kind, asset.kind: asset.object}]
            elif header_location is not None:
                header = [{"type": "location", "location": _place(header_location)}]
            components: list[dict[str, Any]] = [{"type": "header", "parameters": header}] if header else []
            if body := _parameters(body_values, "body"):
                components.append({"type": "body", "parameters": body})
            _distinct([str(button.index) for button in buttons or []], "button positions")
            components += [
                {
                    "type": "button",
                    "sub_type": button.type,
                    "index": str(button.index),
                    "parameters": [_button_parameter(button)],
                }
                for button in buttons or []
            ]
            sent = {"name": template, "language": {"code": language.replace("-", "_")}}
            if components:
                sent["components"] = components
            return await _send(self, to, {"type": "template", "template": sent}, asset=asset)

        super().__init__(handler=_send_template, **kwargs)


class WhatsAppMarkAsRead(_WhatsAppTool):
    name: str = "whatsapp_mark_as_read"
    description: str | None = (
        "Mark a received WhatsApp message, and the ones before it, as read. It can also show the person that an "
        "answer is being written."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _mark_as_read(
            message_id: str = Field(..., min_length=1, description="Id (wamid...) of the received message."),
            typing: bool = Field(
                False, description="Show 'typing...' until the answer arrives, for 25 seconds at most."
            ),
        ) -> Any:
            connection = await _connect(self, "phone_number_id")
            body: dict[str, Any] = {"messaging_product": "whatsapp", "status": "read", "message_id": message_id}
            if typing:
                body["typing_indicator"] = {"type": "text"}
            await _change(connection, "POST", f"{connection.phone_number_id}/messages", "the message", json=body)
            return {"message_id": message_id, "read": True}

        super().__init__(handler=_mark_as_read, **kwargs)


class WhatsAppUploadMedia(_WhatsAppTool):
    name: str = "whatsapp_upload_media"
    description: str | None = (
        "Upload a file to WhatsApp to send it several times. It sends nothing. The id it returns lasts 30 days."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _upload_media(
            file: _OutsideFile = Field(..., description="Data URL of the file, or the address of one of your files."),
        ) -> Any:
            if _is_link(file):
                raise ValueError("WhatsApp fetches links itself: give this address to the tool that sends the message.")
            content = await _content(file, _kind_of(_mime(file)))
            connection = await _connect(self, "phone_number_id")
            media_id = await _upload(connection, content, "It may have been uploaded, but nobody received it.")
            return {"media_id": media_id, "mime_type": content[1], "size_bytes": len(content[0])}

        super().__init__(handler=_upload_media, **kwargs)


async def _media(connection: _Connection, media_id: str) -> dict[str, Any]:
    """What WhatsApp knows about a file of this number, its temporary address included."""
    params = {"phone_number_id": connection.phone_number_id} if connection.phone_number_id else {}
    return await _request(connection, "GET", media_id, "the file", params=params)


def _described(media: dict[str, Any], media_id: str) -> dict[str, Any]:
    size = _number(media.get("file_size"))
    return {"media_id": media_id, "mime_type": media.get("mime_type"), "size_bytes": size}


async def _downloaded(connection: _Connection, media: dict[str, Any]) -> bytes:
    """The content of a file. Its address comes in an answer, so the token only goes if it is WhatsApp's."""
    import httpx

    url = provider_url(str(media.get("url") or ""), _MEDIA_HOST, provider=_PROVIDER)
    most = _MAX_BYTES["document"]
    data = bytearray()
    try:
        async with (
            _client() as client,
            client.stream("GET", url, headers={"Authorization": f"Bearer {connection.token}"}) as response,
        ):
            if response.status_code != 200:
                # Meta answers 404 when the address, of 5 minutes, has expired. The next attempt asks for another.
                raise WhatsAppError(
                    f"WhatsApp did not give the file (HTTP {response.status_code}). Files of received messages are "
                    "kept for 7 days, and uploaded ones for 30.",
                    status=response.status_code,
                    temporary=response.status_code == 404 or response.status_code >= 500,
                )
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > most:
                    raise WhatsAppError(f"The file has more than {most // _MB} MB, the most WhatsApp allows.")
    except httpx.RequestError as exc:
        raise _cut(connection, exc, "the file", None) from None
    return bytes(data)


class WhatsAppGetMedia(_WhatsAppReadTool):
    name: str = "whatsapp_get_media"
    description: str | None = "Get the type and size of a WhatsApp file by its id, without downloading it."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_media(
            media_id: str = Field(..., description="Id of the file, from an incoming message or an upload."),
        ) -> Any:
            media_id = _node(media_id, "media file")
            connection = await _connect(self)
            return _described(await _repeated(lambda: _media(connection, media_id)), media_id)

        super().__init__(handler=_get_media, **kwargs)


class WhatsAppDownloadMedia(_WhatsAppTool):
    # Not read_only: what a model cannot be shown is saved, on disk or in the platform.
    name: str = "whatsapp_download_media"
    description: str | None = (
        "Download a file a person sent by WhatsApp. Images, PDF, Word, Excel and text files are shown to you. For "
        "audio, video and the rest you get the address of a copy, to give to another tool."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _download_media(
            media_id: str = Field(..., description="Id of the file, from the incoming message."),
            filename: str | None = Field(None, description="Name of the document, if the message gave one."),
        ) -> Any:
            media_id = _node(media_id, "media file")
            connection = await _connect(self)

            async def _attempt() -> tuple[dict[str, Any], bytes]:
                media = await _media(connection, media_id)
                return media, await _downloaded(connection, media)

            media, data = await _repeated(_attempt)
            mime = str(media.get("mime_type") or _UNKNOWN_TYPE).partition(";")[0].strip().lower()
            extension = _EXTENSIONS.get(mime) or mimetypes.guess_extension(mime) or ""
            file = File(data, extension=extension, name=filename or f"{media_id}{extension}")
            details = {**_described(media, media_id), "size_bytes": len(data)}
            if mime in _READABLE_TYPES and len(data) <= _MAX_READABLE_BYTES:
                return [details, file]
            return [{**details, "file": await file.persist()}]

        super().__init__(handler=_download_media, **kwargs)


class WhatsAppDeleteMedia(_WhatsAppTool):
    name: str = "whatsapp_delete_media"
    description: str | None = "Delete a file from WhatsApp's servers. Messages already sent keep it."

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_media(media_id: str = Field(..., description="Id of the uploaded file.")) -> Any:
            media_id = _node(media_id, "media file")
            # With the number, WhatsApp only deletes a file of that number. Without it, the id could be of anything
            # the token can delete.
            connection = await _connect(self, "phone_number_id")
            params = {"phone_number_id": connection.phone_number_id}
            await _change(connection, "DELETE", media_id, "the file", params=params)
            return {"media_id": media_id, "deleted": True}

        super().__init__(handler=_delete_media, **kwargs)


def _without_examples(template: dict[str, Any]) -> dict[str, Any]:
    """A template of a list: the examples are long, and only matter to who reviews it."""
    components = [
        {name: value for name, value in component.items() if name != "example"}
        for component in template.get("components") or []
        if isinstance(component, dict)
    ]
    return {**template, "components": components}


class WhatsAppListTemplates(_WhatsAppReadTool):
    name: str = "whatsapp_list_templates"
    description: str | None = (
        "List the WhatsApp templates of the account with their texts, variables and buttons. Only those with status "
        "APPROVED can be sent."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_templates(
            search: str | None = Field(None, description="Text in the name or in the content."),
            status: Literal[
                "APPROVED",
                "PENDING",
                "REJECTED",
                "PAUSED",
                "DISABLED",
                "IN_APPEAL",
                "PENDING_DELETION",
                "DELETED",
                "LIMIT_EXCEEDED",
                "ARCHIVED",
            ]
            | None = Field(None, description="Only templates with this status."),
            category: Literal["MARKETING", "UTILITY", "AUTHENTICATION"] | None = None,
            language: str | None = Field(None, description="Only templates in this language, e.g. en_US."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            connection = await _connect(self, "business_account_id")
            page = await _page(
                connection,
                f"{connection.business_account_id}/message_templates",
                "templates",
                limit=limit,
                cursor=cursor,
                fields=_TEMPLATE_FIELDS,
                name_or_content=search,
                status=status,
                category=category,
                language=language.replace("-", "_") if language else None,
            )
            return {**page, "items": [_without_examples(item) for item in page["items"]]}

        super().__init__(handler=_list_templates, **kwargs)


class WhatsAppGetTemplate(_WhatsAppReadTool):
    name: str = "whatsapp_get_template"
    description: str | None = (
        "Get a WhatsApp template by its id, with its examples, its quality and why it was rejected."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_template(
            template_id: str = Field(..., description="Id of the template, from whatsapp_list_templates."),
        ) -> Any:
            template_id = _node(template_id, "template")
            connection = await _connect(self)
            return await _get(connection, template_id, "the template", fields=_TEMPLATE_DETAILS)

        super().__init__(handler=_get_template, **kwargs)


def _new_body(required: bool) -> Any:
    return Field(
        ... if required else None,
        min_length=1,
        max_length=1024,
        description="Text, with variables as {{1}}, {{2}} or as {{customer_name}}. It cannot start or end with one.",
    )


def _new_examples() -> Any:
    return Field(
        None, description="An example of each variable of the body: a list in order, or an object by name. Made up."
    )


def _new_header() -> Any:
    return Field(None, max_length=60, description="Text over the body, in bold, with one variable at most.")


def _new_header_example() -> Any:
    return Field(None, description="An example of the variable of the header.")


def _new_footer() -> Any:
    return Field(None, max_length=60, description="Small text under the body, without variables.")


def _new_buttons() -> Any:
    return Field(None, max_length=10, description="Buttons, with the QUICK_REPLY ones together.")


class WhatsAppCreateTemplate(_WhatsAppTool):
    name: str = "whatsapp_create_template"
    description: str | None = (
        "Write a WhatsApp template and send it to Meta for review. It cannot be sent until its status is APPROVED. "
        "Use UTILITY for something the person asked for or is waiting for, such as an order, and MARKETING for the rest."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_template(
            template: str = Field(
                ..., pattern=r"^[a-z0-9_]{1,512}$", description="Name: lowercase letters, numbers and _."
            ),
            language: str = Field(..., min_length=2, description="Language of the text, e.g. en_US or es."),
            category: Literal["MARKETING", "UTILITY"] = Field(...),
            body: str = _new_body(required=True),
            body_examples: list[str] | dict[str, str] | None = _new_examples(),
            header: str | None = _new_header(),
            header_example: str | None = _new_header_example(),
            footer: str | None = _new_footer(),
            buttons: list[WhatsAppTemplateNewButton] | None = _new_buttons(),
        ) -> Any:
            variables, components = _components(body, body_examples, header, header_example, footer, buttons)
            connection = await _connect(self, "business_account_id")
            answer = await _request(
                connection,
                "POST",
                f"{connection.business_account_id}/message_templates",
                "the template",
                _MAY_BE_DONE,
                json={
                    "name": template,
                    "language": language.replace("-", "_"),
                    "category": category,
                    **({"parameter_format": variables} if variables else {}),
                    "components": components,
                },
            )
            if not answer.get("id"):
                raise WhatsAppError(f"WhatsApp answered without the id of the template. {_MAY_BE_DONE}")
            return {
                "template_id": answer["id"],
                "status": answer.get("status"),
                # Meta can file it under another one, with another price.
                "category": answer.get("category"),
            }

        super().__init__(handler=_create_template, **kwargs)


class WhatsAppUpdateTemplate(_WhatsAppTool):
    name: str = "whatsapp_update_template"
    description: str | None = (
        "Change a WhatsApp template that is approved, rejected or paused, and send it to review again. The new content "
        "replaces the whole template: header, footer and buttons left out are removed. An approved one takes one "
        "change a day and 10 a month, and cannot change its category."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_template(
            template_id: str = Field(..., description="Id of the template, from whatsapp_list_templates."),
            body: str | None = _new_body(required=False),
            body_examples: list[str] | dict[str, str] | None = _new_examples(),
            header: str | None = _new_header(),
            header_example: str | None = _new_header_example(),
            footer: str | None = _new_footer(),
            buttons: list[WhatsAppTemplateNewButton] | None = _new_buttons(),
            category: Literal["MARKETING", "UTILITY"] | None = Field(None, description="New category."),
        ) -> Any:
            template_id = _node(template_id, "template")
            changes: dict[str, Any] = {"category": category} if category else {}
            if body:
                _, changes["components"] = _components(body, body_examples, header, header_example, footer, buttons)
            elif body_examples or header or header_example or footer or buttons:
                raise ValueError("The new content replaces the whole template, so it needs the body too.")
            if not changes:
                raise ValueError("There is nothing to change: give a body or a category.")
            connection = await _connect(self)
            await _change(connection, "POST", template_id, "the template", json=changes)
            return {"template_id": template_id, "updated": True, "note": "It has to be approved again to be sent."}

        super().__init__(handler=_update_template, **kwargs)


class WhatsAppDeleteTemplate(_WhatsAppTool):
    name: str = "whatsapp_delete_template"
    description: str | None = (
        "Delete a WhatsApp template in one language, by its name and id, or in all of them. It cannot be undone, and "
        "the name of an approved one cannot be used again for 30 days."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_template(
            template: str = Field(..., pattern=r"^[a-z0-9_]{1,512}$", description="Name of the template."),
            template_id: str | None = Field(None, description="Id of the one to delete, which is in one language."),
            all_languages: bool = Field(False, description="Delete every template with that name."),
        ) -> Any:
            if (template_id is None) != all_languages:
                raise ValueError(
                    "Give template_id to delete one language, or all_languages to delete every template with that "
                    "name, and not both."
                )
            params = {"name": template}
            if template_id is not None:
                params["hsm_id"] = _node(template_id, "template")
            connection = await _connect(self, "business_account_id")
            path = f"{connection.business_account_id}/message_templates"
            await _change(connection, "DELETE", path, "the template", params=params)
            return {"template": template, "template_id": template_id, "deleted": True}

        super().__init__(handler=_delete_template, **kwargs)


class WhatsAppListPhoneNumbers(_WhatsAppReadTool):
    name: str = "whatsapp_list_phone_numbers"
    description: str | None = "List the phone numbers of the WhatsApp account, with their status and quality."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_phone_numbers(limit: int = _limit(), cursor: str | None = _cursor()) -> Any:
            connection = await _connect(self, "business_account_id")
            path = f"{connection.business_account_id}/phone_numbers"
            return await _page(connection, path, "phone numbers", limit=limit, cursor=cursor, fields=_NUMBER_FIELDS)

        super().__init__(handler=_list_phone_numbers, **kwargs)


class WhatsAppGetPhoneNumber(_WhatsAppReadTool):
    name: str = "whatsapp_get_phone_number"
    description: str | None = (
        "Get the WhatsApp number these tools write from: its name, quality, how many people it can write to in 24 "
        "hours, and whether something keeps it from sending. Also checks that the connection works."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_phone_number() -> Any:
            connection = await _connect(self, "phone_number_id")
            return await _get(connection, connection.phone_number_id, "the phone number", fields=_NUMBER_DETAILS)

        super().__init__(handler=_get_phone_number, **kwargs)


class WhatsAppGetBusinessProfile(_WhatsAppReadTool):
    name: str = "whatsapp_get_business_profile"
    description: str | None = "Get the profile people see of the business on WhatsApp."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_business_profile() -> Any:
            connection = await _connect(self, "phone_number_id")
            path = f"{connection.phone_number_id}/whatsapp_business_profile"
            answer = await _get(connection, path, "the business profile", fields=_PROFILE_FIELDS)
            profiles = answer.get("data")
            if not isinstance(profiles, list) or not profiles or not isinstance(profiles[0], dict):
                raise WhatsAppError("WhatsApp answered without the business profile.")
            return {name: value for name, value in profiles[0].items() if name != "messaging_product"}

        super().__init__(handler=_get_business_profile, **kwargs)


class WhatsAppUpdateBusinessProfile(_WhatsAppTool):
    name: str = "whatsapp_update_business_profile"
    description: str | None = (
        "Change the profile people see of the business on WhatsApp. What is left out stays as it is."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_business_profile(
            about: str | None = Field(None, min_length=1, description="Short text under the name."),
            description: str | None = Field(None, description="What the business does."),
            address: str | None = Field(None, max_length=256),
            email: str | None = Field(None),
            websites: list[str] | None = Field(
                None, description="Addresses with http:// or https://. They replace the current ones."
            ),
            vertical: Literal[
                "ALCOHOL",
                "APPAREL",
                "AUTO",
                "BEAUTY",
                "EDU",
                "ENTERTAIN",
                "EVENT_PLAN",
                "FINANCE",
                "GOVT",
                "GROCERY",
                "HEALTH",
                "HOTEL",
                "NONPROFIT",
                "ONLINE_GAMBLING",
                "OTC_DRUGS",
                "OTHER",
                "PHYSICAL_GAMBLING",
                "PROF_SERVICES",
                "RESTAURANT",
                "RETAIL",
                "TRAVEL",
            ]
            | None = Field(None, description="Industry of the business."),
        ) -> Any:
            given = {
                "about": about,
                "description": description,
                "address": address,
                "email": email,
                "websites": websites,
                "vertical": vertical,
            }
            changes = {name: value for name, value in given.items() if value is not None}
            if not changes:
                raise ValueError("There is nothing to change.")
            if any(not re.match(r"https?://\S+$", website) for website in websites or []):
                raise ValueError("The websites need http:// or https:// in front.")
            connection = await _connect(self, "phone_number_id")
            path = f"{connection.phone_number_id}/whatsapp_business_profile"
            await _change(
                connection, "POST", path, "the business profile", json={"messaging_product": "whatsapp", **changes}
            )
            return {"updated": sorted(changes)}

        super().__init__(handler=_update_business_profile, **kwargs)
