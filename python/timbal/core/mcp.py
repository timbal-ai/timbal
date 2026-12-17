import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import hmac
import inspect
import itertools
import json
import os
import re
import secrets
import string
import threading
import time
import types
import unicodedata
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any, Literal, Self, TypeVar
from urllib.parse import urlsplit

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

import anyio
import httpx
import structlog
from mcp import ClientSession, StdioServerParameters
from mcp import types as mcp_types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.shared.message import SessionMessage
from pydantic import BaseModel, Field, PrivateAttr, computed_field, model_validator

from ..errors import RunCancelled
from ..state import _answered_unbound, _call_bindings, _suspension_id_for, get_call_id, get_run_context, suspend
from ..state.background import current_background_task_id
from ..types.approval import Cancel
from ..types.content import FileContent, TextContent
from ..types.file import File
from ..types.message import Message
from .runnable import InterruptionMode, Runnable
from .tool import Tool
from .tool_set import ToolSet

logger = structlog.get_logger("timbal.core.mcp")


ELICITATION_KIND = "mcp_elicitation"
"""``InteractionEvent.kind`` used when an MCP server elicits input mid tool call."""

# ``tools/call`` ``_meta`` keys naming the calling run and the tool's span (``MCPServer.provenance``).
PROVENANCE_RUN_KEY = "timbal.ai/run_id"
PROVENANCE_CALL_KEY = "timbal.ai/call_id"
PROVENANCE_PARENT_KEY = "timbal.ai/parent_run_id"
PROVENANCE_SESSION_KEY = "timbal.ai/session_id"
# The platform's server only: the app and revision the run belongs to, and the calling tool span's path.
PROVENANCE_APP_KEY = "timbal.ai/app_id"
PROVENANCE_REV_KEY = "timbal.ai/rev"
PROVENANCE_PATH_KEY = "timbal.ai/path"

# What the platform's ``_meta`` reader takes (monolith ``src/mcp/meta.rs``). It refuses the whole tool call (a
# 400) for a claim it cannot read and for any value shaped like a credential, so a value that would not pass is
# left out here instead: a call never fails because of its provenance, it goes through unlinked.
_CLAIM_ID_MAX = 128
_CLAIM_ID_CHARS = frozenset(string.ascii_letters + string.digits + "-_.:")
_CLAIM_REV_MAX = 255
_CLAIM_PATH_MAX = 512
_CLAIM_APP_ID_MAX = 2**63 - 1  # the platform reads it as an i64
_API_KEY_PREFIX = re.compile(r"t\+?[0-9]+_")
_JWT_CHARS = frozenset(string.ascii_letters + string.digits + "-_=")

_ELICIT_ACTIONS = frozenset({"accept", "decline", "cancel"})

# The SDK's streamable HTTP client turns a 404 on a request (server no longer knows our
# Mcp-Session-Id — restarted, or the session expired) into this JSON-RPC error. Not a
# standard code: mcp.types.INVALID_REQUEST is -32600, this is the positive twin.
_SESSION_TERMINATED_CODE = 32600

DEFAULT_TIMEOUT_SECONDS = 600.0
"""Default per-request bound (``tools/list``, ``tools/call``). Ten minutes is past any tool
that legitimately runs long (a full test run, a document ingest) while still turning a
server that accepted a request and will never answer into an error instead of a run that
sits open until someone restarts the process. ``timeout=None`` opts out explicitly."""

T = TypeVar("T")

_USE_SERVER_TIMEOUT: Any = object()
"""Sentinel for ``_request(timeout=...)``: fall back to ``MCPServer.timeout``."""

_AMBIGUOUS_ELICITATION_NOTE = (
    "[timbal] While this call was in flight, the MCP server asked for user input that could not be "
    "attributed to one of the {n} tool calls running in parallel on this server, so the question was "
    "answered with `cancel` on the tool's behalf. If this result reflects a declined or cancelled action, "
    "call this tool on its own (not in parallel with other tools) and try again."
)

# MCP log levels (RFC 5424) -> structlog method names.
_MCP_LOG_LEVELS = {
    "debug": "debug",
    "info": "info",
    "notice": "info",
    "warning": "warning",
    "error": "error",
    "critical": "error",
    "alert": "error",
    "emergency": "error",
}

_JSON_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
}


def _looks_like_a_credential(value: str) -> bool:
    """A value the platform takes for a credential in ``_meta``: an ``Authorization`` value (``Bearer`` /
    ``Basic``), a Timbal API key (``t<n>_`` with a random tail of 32 or more letters and digits) or a JWT."""
    value = value.strip()
    if value[:7].lower() == "bearer " or value[:6].lower() == "basic ":
        return True
    tail = value.rsplit("_", 1)[-1]
    if len(tail) >= 32 and tail.isascii() and tail.isalnum() and _API_KEY_PREFIX.match(value):
        return True
    parts = value.split(".")
    return len(parts) == 3 and value.startswith("eyJ") and all(part and set(part) <= _JWT_CHARS for part in parts)


def _claim_id(value: Any) -> str | None:
    """``value`` if the platform reads it as an id (1 to 128 letters, digits, ``-``, ``_``, ``.``, ``:``)."""
    if (
        isinstance(value, str)
        and 0 < len(value) <= _CLAIM_ID_MAX
        and set(value) <= _CLAIM_ID_CHARS
        and not _looks_like_a_credential(value)
    ):
        return value
    return None


def _claim_text(value: Any, limit: int) -> str | None:
    """``value`` if the platform reads it as free text (``rev``, ``path``): not blank, at most ``limit``
    characters, no control character. Spaces and any other Unicode are fine: agent names are free text. Not a
    lone surrogate (a ``str`` can hold one, read with ``surrogateescape``): no UTF-8 request can carry it."""
    if (
        isinstance(value, str)
        and value.strip()
        and len(value) <= limit
        and not any(unicodedata.category(c) in ("Cc", "Cs") for c in value)
        and not _looks_like_a_credential(value)
    ):
        return value
    return None


def _claim_app_id(value: Any) -> int | None:
    """``value`` as the positive integer the platform reads for ``app_id`` (sent as a JSON number)."""
    if isinstance(value, str):
        digits = value.lstrip("0")
        if not (value.isascii() and value.isdigit()) or len(digits) > 19:
            return None  # (and int() parses no more than 4,300 digits from text)
        value = int(digits or "0")
    if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= _CLAIM_APP_ID_MAX:
        return value
    return None


def _deployed_rev(subject: Any) -> Any:
    """The revision a run's code is: the subject's, else ``TIMBAL_PROJECT_REV``, which the platform's runtime sets
    (the config loader reads ``TIMBAL_REV`` only), for a run of the app this process was deployed for alone
    (``TIMBAL_APP_ID``): another app's run is not this deployment's code. Both ids are read as the ``app_id``
    claim reads them (``_claim_app_id``: ``"001829"`` is app 1829), and neither may be one the claim would leave
    out."""
    rev = getattr(subject, "rev", None)
    if rev:
        return rev
    app = _claim_app_id(getattr(subject, "app_id", None))
    if app is not None and app == _claim_app_id(os.getenv("TIMBAL_APP_ID")):
        return os.getenv("TIMBAL_PROJECT_REV")
    return None


def _platform_claims(run_context: Any, call_id: str | None) -> dict[str, Any]:
    """The ``_meta`` claims for the platform's server only: the app and revision the run belongs to
    (``platform_config.subject``), and the calling tool span's path (the agent that made the call is the
    path without its last segment). Each is None when the platform would refuse its value."""
    subject = getattr(run_context.platform_config, "subject", None)
    span = run_context._trace.get(call_id) if call_id else None
    return {
        PROVENANCE_APP_KEY: _claim_app_id(getattr(subject, "app_id", None)),
        PROVENANCE_REV_KEY: _claim_text(_deployed_rev(subject), _CLAIM_REV_MAX),
        PROVENANCE_PATH_KEY: _claim_text(getattr(span, "path", None), _CLAIM_PATH_MAX),
    }


def _convert_call_tool_result(tool_name: str, result: mcp_types.CallToolResult) -> Any:
    """Convert an MCP CallToolResult into a value Timbal can feed back to the LLM.

    Text-only results collapse to a plain string, structured results return the
    structured payload, and binary content (images, audio, blob resources) is
    wrapped in Timbal Files inside a Message so the agent forwards them as
    FileContent tool results.
    """
    texts: list[str] = []
    files: list[File] = []
    for block in result.content:
        if isinstance(block, mcp_types.TextContent):
            texts.append(block.text)
        elif isinstance(block, mcp_types.ImageContent | mcp_types.AudioContent):
            files.append(File(f"data:{block.mimeType};base64,{block.data}"))
        elif isinstance(block, mcp_types.EmbeddedResource):
            resource = block.resource
            if isinstance(resource, mcp_types.TextResourceContents):
                texts.append(resource.text)
            else:
                mime_type = resource.mimeType or "application/octet-stream"
                files.append(File(f"data:{mime_type};base64,{resource.blob}"))
        elif isinstance(block, mcp_types.ResourceLink):
            texts.append(str(block.uri))

    if result.isError:
        raise RuntimeError("\n".join(texts) or f"MCP tool '{tool_name}' call failed.")

    if files:
        content: list[Any] = [TextContent(text=text) for text in texts]
        content.extend(FileContent(file=file) for file in files)
        return Message(role="assistant", content=content)
    # Per the MCP spec, text blocks carry the canonical serialized result even when
    # structuredContent is present (e.g. FastMCP wraps returns as {"result": ...}),
    # so prefer text and only fall back to the structured payload.
    if len(texts) == 1:
        return texts[0]
    if texts:
        return texts
    return result.structuredContent


def _with_ambiguity_note(converted: Any, inflight: int) -> Any:
    """Append the auto-cancelled-elicitation note to a text result; leave other shapes alone."""
    note = _AMBIGUOUS_ELICITATION_NOTE.format(n=inflight)
    if isinstance(converted, str):
        return f"{converted}\n\n{note}"
    if isinstance(converted, list) and all(isinstance(item, str) for item in converted):
        return [*converted, note]
    return converted


def _describe_error(error: BaseException) -> str:
    """``str(error)`` that looks through anyio's ExceptionGroups to the real causes."""
    if isinstance(error, BaseExceptionGroup):
        leaves: list[str] = []
        for sub in error.exceptions:
            leaves.append(_describe_error(sub))
        return "; ".join(leaves) or str(error)
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _is_session_terminated(error: BaseException) -> bool:
    return (
        isinstance(error, McpError)
        and error.error is not None
        and (error.error.code == _SESSION_TERMINATED_CODE or error.error.message == "Session terminated")
    )


_STREAM_ENDED = "timbal: the response stream ended without an answer"


def _stream_ended(error: BaseException) -> bool:
    """The error ``_fail_unanswered`` sends for a request whose response ended unanswered."""
    return (
        isinstance(error, McpError)
        and error.error is not None
        and error.error.code == mcp_types.CONNECTION_CLOSED
        and error.error.message == _STREAM_ENDED
    )


_HTTP_STATUS_KEY = "timbal_http_status"
_RETRY_AFTER_KEY = "timbal_retry_after"

_PING_TIMEOUT_S = 10.0
"""How long ``MCPServer._session_gone`` waits for the ping it sends a session one of whose requests got an error
status (at most the request's own ``timeout``)."""


_RESET_DELETE_TIMEOUT_S = 1.0
"""Maximum grace for HTTP teardown when replacing an unusable session."""

_SCHEMA_LOOKUP_TIMEOUT_S = 10.0
"""How long the ``tools/list`` sent after a tool's answer, to validate it (``_keep_tool_results``), may take before the
answer is returned unvalidated (#371)."""

_SCHEMA_LOOKUP_LIFETIME_S = 60.0
"""How long that lookup may stay out before the next call that needs it asks again (``_keep_tool_results``): a listing
that never answers is not waited on for the session's whole life."""

_MAX_TOOL_PAGES = 1000
"""How many ``tools/list`` pages a listing follows at most (``_tool_pages``)."""


def _status_error(response: httpx.Response, about: str = "") -> mcp_types.ErrorData:
    """The error ``_fail_unanswered`` sends a request whose POST got an error status, or whose stream carried a server's
    request our answer to which got one (``about`` says so): the status is its code, as the SDK's own ``408`` for a
    request that timed out."""
    status = response.status_code
    message = f"{about}HTTP {status} {response.reason_phrase}".rstrip()
    data: dict[str, Any] = {_HTTP_STATUS_KEY: status}
    if "retry-after" in response.headers:
        data[_RETRY_AFTER_KEY] = response.headers["retry-after"]
    return mcp_types.ErrorData(code=status, message=message, data=data)


def _http_status(error: BaseException) -> int | None:
    """The status of the error ``_fail_unanswered`` sent for a request whose POST got one (``_status_error``)."""
    if not isinstance(error, McpError) or error.error is None:
        return None
    data = error.error.data
    if isinstance(data, dict) and data.get(_HTTP_STATUS_KEY) == error.error.code:
        return error.error.code
    return None


def _try_later(error: McpError) -> bool:
    """Whether an error status says to try again later: ``429``, or a ``503`` with ``Retry-After`` (a rate limit, a
    server shedding load): no sign the session is gone, and a request asked again at once would get it again."""
    status = _http_status(error)
    if status is None:
        return False
    data = error.error.data if isinstance(error.error.data, dict) else {}
    return status == 429 or (status == 503 and _RETRY_AFTER_KEY in data)


class _MessageNotSent(BaseException):
    """A notification, or our answer to a server's request, whose POST failed other than by a status (#344). The SDK
    sends those in its writer's own task, which catches ``Exception``: the writer ended quietly and the session stayed
    up unable to send anything, every later request failing with ``ClosedResourceError`` until ``close()``. Raised past
    that catch, it ends the transport instead, as a request's own error does, and the next request reconnects. The
    owner task ends with it (in exception groups), and reads it as any failure (``_is_failure``)."""

    def __init__(self, what: str, error: BaseException) -> None:
        super().__init__(f"{what} could not be sent: {_describe_error(error)}")


def _normalized_id(request_id: Any) -> Any:
    """A JSON-RPC id as the SDK matches a response to its request (``BaseSession._normalize_request_id``): a string
    that is an integer is that integer (the client sends integer ids)."""
    if isinstance(request_id, str):
        with contextlib.suppress(ValueError):
            return int(request_id)
    return request_id


@dataclass(frozen=True)
class _SessionCheck:
    """One check shared by requests about to reuse this HTTP session."""

    lock: asyncio.Lock
    must_reset: bool


@dataclass
class _RequestState:
    """Diagnostics for one attempt, shared by the SDK caller and its HTTP request handler."""

    reply_error: mcp_types.ErrorData | None = None
    schema_error: BaseException | None = None
    # Kept once a tool answers so its deadline can validate with the available schema without waiting again.
    answer: tuple[str, Any, Callable[[str, Any], Awaitable[bool]]] | None = None


_REQUEST_STATE: contextvars.ContextVar[_RequestState | None] = contextvars.ContextVar(
    "timbal_mcp_request", default=None
)


class _Answered:
    """A request's read-stream writer, as the SDK's handling of its POST sends through it: notes whether the request's
    answer (a response or an error with its id, matched as the SDK matches it) went through, whether a response body
    was read for it at all (``read``: a JSON answer, an event stream or a body of another type was handled, or failed
    while being read), and which HTTP request received successful response headers for this POST."""

    def __init__(self, writer: Any, request_id: Any, requests: "_Requests | None" = None) -> None:
        self._writer = writer
        self._request_id = _normalized_id(request_id)
        self._requests = requests  # notes the server's requests that come on this request's stream (``asked``)
        self.answered = False
        self.read = False
        self.successful_request: httpx.Request | None = None
        self.response: httpx.Response | None = None  # the latest response the POST's own request got
        self.stream: Any = None  # the body stream of the request built for the POST (``_note_posts``)
        self.scope: anyio.CancelScope | None = None  # the SDK's handling of the POST, cut when its caller leaves
        self.failure: mcp_types.ErrorData | None = None  # set by ``_Requests.refused``
        self.asked: list[Any] = []  # the ids of the server's requests noted in ``_Requests.asked``

    def answers(self, request_id: Any) -> bool:
        """Whether ``request_id`` is this request's, matched as the SDK matches it."""
        return _normalized_id(request_id) == self._request_id

    def owns_read_error(self, error: httpx.RequestError) -> bool:
        """Whether ``error`` was raised for the POST's own request that got a successful response: httpx attaches the
        request to every read error, so one from an identity provider (through the session's client or a separate one
        an auth flow keeps) is that provider's request, and keeps its cause (review on 5e22dc69)."""
        try:
            return error.request is self.successful_request
        except RuntimeError:  # Custom auth may raise a RequestError without an attached request.
            return False

    async def send(self, item: Any) -> None:
        root = getattr(getattr(item, "message", None), "root", None)
        if isinstance(root, mcp_types.JSONRPCResponse | mcp_types.JSONRPCError) and self.answers(root.id):
            self.answered = True
        elif isinstance(root, mcp_types.JSONRPCRequest) and root.method != "ping" and self._requests is not None:
            # Server-assigned IDs are echoed verbatim. The number 1 and the string "1" can both be in flight.
            self._requests.asked[root.id] = self
            self.asked.append(root.id)
        await self._writer.send(item)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._writer, name)


class _Requests:
    """The requests the SDK is handling on one HTTP transport (``handling``: request id → its ``_Answered``), and the
    session's callers waiting for an answer (``waiting``: its ``_Waiters``, once the session is set up). The SDK handles
    each request in a task of its own, which went on after its caller stopped waiting (#344): resuming an event stream
    that keeps ending cleanly for as long as the server lets it (the SDK's retry count starts again after each one),
    and holding a response nobody would read open for as long as the server does (the read timeout is unbounded)."""

    __slots__ = ("asked", "handling", "waiting")

    def __init__(self) -> None:
        self.handling: dict[Any, _Answered] = {}
        self.waiting: _Waiters | None = None
        self.asked: dict[Any, _Answered] = {}  # a server's request id → the request on whose stream it came

    def awaited(self, request_id: Any) -> bool:
        """Whether a caller still waits for the answer to ``request_id`` (always, before the session is set up)."""
        return self.waiting is None or _normalized_id(request_id) in self.waiting

    def left(self, request_id: Any) -> None:
        """The caller of ``request_id`` stopped waiting: the SDK's handling of it ends, unless its answer came."""
        answered = self.handling.get(_normalized_id(request_id))
        if answered is not None and not answered.answered and answered.scope is not None:
            answered.scope.cancel()

    def refused(self, server_request_id: Any, response: httpx.Response) -> bool:
        """Remember a refused callback reply in case the parent stream ends or times out without its own answer."""
        answered = self.asked.get(server_request_id)
        if answered is None or answered.answered:
            return False
        if answered.failure is None:
            answered.failure = _status_error(response, "our answer to a request the server made during it failed: ")
            if self.waiting is not None and (state := self.waiting.states.get(answered._request_id)) is not None:
                state.reply_error = answered.failure
        return True

    def done(self, answered: _Answered) -> None:
        """The SDK is done with ``answered``'s POST."""
        if self.handling.get(answered._request_id) is answered:
            del self.handling[answered._request_id]
        for key in answered.asked:
            if self.asked.get(key) is answered:
                del self.asked[key]


class _Waiters(dict):
    """A session's response streams (the SDK's ``BaseSession._response_streams``: request id → the stream its caller
    waits on), which tell the transport (``_Requests.left``) when a caller stops waiting: the SDK pops a request's
    stream once its answer came (in its receive loop, after ``_Answered`` saw it) and when its caller leaves (timed
    out, cancelled), and only then."""

    __slots__ = ("_requests", "states")

    def __init__(self, requests: _Requests) -> None:
        super().__init__()
        self._requests = requests
        self.states: dict[Any, _RequestState] = {}

    def __setitem__(self, key: Any, stream: Any) -> None:
        super().__setitem__(key, stream)
        if (state := _REQUEST_STATE.get()) is not None:
            # A tools/call may start a second request for its output schema after the tool has answered.
            state.reply_error = None
            self.states[key] = state

    def pop(self, key: Any, *default: Any) -> Any:
        self.states.pop(key, None)
        if key not in self:
            return super().pop(key, *default)
        value = super().pop(key)
        self._requests.left(key)
        return value


def _end_with_callers(session: ClientSession, requests: _Requests | None) -> None:
    """The SDK's handling of each request on ``session`` ends when its caller stops waiting (``_Requests``): installed on
    the new session, before its first request. A session whose SDK keeps its response streams otherwise, or a
    transport ``_fail_unanswered`` left as it is, is left as it is."""
    streams = getattr(session, "_response_streams", None)
    if requests is None or type(streams) is not dict or streams:
        return
    requests.waiting = session._response_streams = _Waiters(requests)


def _next_cursor(page: Any, seen: set[str]) -> str | None:
    """The cursor of the ``tools/list`` page after ``page``, ``None`` at the last (#370): a server with more tools than
    fit a page lists the rest on later pages, which a single request never saw. A cursor sent again ends the listing
    (the server would be listed forever), as do ``_MAX_TOOL_PAGES`` pages, with a warning; ``seen`` holds the cursors
    followed so far."""
    cursor = getattr(page, "nextCursor", None)
    if not isinstance(cursor, str):
        return None
    if cursor in seen:
        logger.warning("MCP tools/list sent a cursor again", cursor=cursor, pages=len(seen) + 1)
        return None
    if len(seen) + 1 >= _MAX_TOOL_PAGES:
        logger.warning("MCP tools/list has more pages than are followed", pages=len(seen) + 1)
        return None
    seen.add(cursor)
    return cursor


class _ToolListSessionChanged(Exception):
    """A page request would send a cursor on a different session than the one that issued it."""


_TOOL_LISTING_IDS = itertools.count(1)


_SCHEMA_RETRY_MIN_S = 1.0
_SCHEMA_RETRY_MAX_S = 60.0
"""How long after an incomplete listing a provisional schema may be looked up again (``_ToolSchemas``): the first
retry at once, then twice as long after each incomplete one, from ``_SCHEMA_RETRY_MIN_S`` up to this."""


@dataclass(frozen=True, slots=True)
class _PublishedToolSchema:
    listing_id: int
    schema: dict[str, Any] | None
    status: Literal["confirmed", "stale", "provisional"]
    seen: tuple[dict[str, Any] | None, ...] = ()  # every definition of the tool its listing saw, in order


def _json_equal(left: Any, right: Any) -> bool:
    """Compare schema values using JSON equality, where booleans are distinct from numbers."""
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right, strict=True))
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _schema_change(
    previous: Sequence[dict[str, Any] | None], seen: Sequence[dict[str, Any] | None]
) -> Literal["unchanged", "changed_prefix", "replacement"]:
    """Compare occurrences of one tool in page order. Only its last occurrence supplies the output schema."""
    if _json_equal(previous[: len(seen)], seen):
        return "unchanged"
    return "changed_prefix" if len(seen) < len(previous) else "replacement"


def _publish_tool_schemas(
    published: dict[str, _PublishedToolSchema],
    listing_id: int,
    definitions: Mapping[str, Sequence[dict[str, Any] | None]],
    *,
    complete: bool,
    changed_at: int = 0,
) -> None:
    """Keep the newest listing per tool (an older one finishing later changes nothing). ``definitions``: every
    definition of each tool the listing saw, in order; the last is the one that applies. A complete listing confirms
    it, unless it began before the last ``tools/list_changed``: then stale (confirmed, its calls failed validation
    against the old definition for the rest of the run; review of #373). An incomplete one keeps the published
    definition when it has seen fewer occurrences of a duplicate. A change to an earlier occurrence makes the
    retained definition stale so a later lookup can confirm the final occurrence. An unchanged prefix preserves
    the previous status unless the server has since reported a change. Once the listing reaches the last known
    occurrence, a changed definition can be used provisionally."""
    for name, seen_now in definitions.items():
        seen = tuple(seen_now)
        if not seen:
            continue
        previous = published.get(name)
        if previous is not None and listing_id < previous.listing_id:
            continue
        if complete:  # begun before the last change, its pages may predate it: stale, looked up again
            status = "stale" if listing_id < changed_at else "confirmed"
            published[name] = _PublishedToolSchema(listing_id, seen[-1], status, seen)
            continue
        if previous is not None:
            change = _schema_change(previous.seen, seen)
            if change != "replacement":
                changed = previous.listing_id < changed_at or change == "changed_prefix"
                status = "stale" if changed and previous.status == "confirmed" else previous.status
                published[name] = dataclasses.replace(previous, listing_id=listing_id, status=status)
                continue
        published[name] = _PublishedToolSchema(listing_id, seen[-1], "provisional", seen)


class _ToolSchemas:
    """A session's published tool output schemas (``entries``, ``_publish_tool_schemas``), and when a provisional one
    may be looked up again: an incomplete listing is retried by the next call that needs it, at once the first time,
    then after ``_SCHEMA_RETRY_MIN_S``, twice as long after each incomplete one, up to ``_SCHEMA_RETRY_MAX_S``; a
    complete listing ends the back-off. Retried by every call, a listing that never completes was listed again, all
    its pages, for each of them (review of #373)."""

    __slots__ = ("changed_at", "entries", "retry_at", "retry_delay", "retry_listing_id")

    def __init__(self, entries: dict[str, _PublishedToolSchema]) -> None:
        self.entries = entries
        self.retry_at = 0.0
        self.retry_delay = 0.0
        self.retry_listing_id = 0
        self.changed_at = 0  # the listing id the last tools/list_changed came at

    def publish(
        self, listing_id: int, definitions: Mapping[str, Sequence[dict[str, Any] | None]], *, complete: bool
    ) -> None:
        _publish_tool_schemas(self.entries, listing_id, definitions, complete=complete, changed_at=self.changed_at)
        if listing_id <= self.retry_listing_id:
            return  # the older listing may fill in missing schemas, but a newer event owns the retry schedule
        self.retry_listing_id = listing_id
        now = time.monotonic()
        if complete:
            self.retry_at, self.retry_delay = now, 0.0
        else:
            self.retry_at = now + self.retry_delay
            self.retry_delay = min(max(self.retry_delay * 2, _SCHEMA_RETRY_MIN_S), _SCHEMA_RETRY_MAX_S)

    def retry_due(self) -> bool:
        return time.monotonic() >= self.retry_at

    def changed(self) -> None:
        """The server said its tools changed (``tools/list_changed``). Calls go on validating with what the listings
        published until a newer one finishes; an incomplete one cannot confirm again what listings that began before
        now confirmed (``_publish_tool_schemas``). A retry is due at once: a provisional definition backing off was
        otherwise used against the changed tool until its back-off ran out, failing calls whose tool had run (review of
        #373)."""
        self.changed_at = next(_TOOL_LISTING_IDS)
        self.retry_listing_id = self.changed_at
        self.retry_at, self.retry_delay = 0.0, 0.0


def _last_tool_page(page: Any) -> bool:
    return not isinstance(getattr(page, "nextCursor", None), str)


def _list_tool_page(session: ClientSession, cursor: str | None) -> Awaitable[mcp_types.ListToolsResult]:
    if cursor is None:
        return session.list_tools()
    return session.list_tools(params=mcp_types.PaginatedRequestParams(cursor=cursor))


async def _tool_pages(session: ClientSession) -> AsyncIterator[Any]:
    """Each page of the server's ``tools/list`` on ``session``, to the last (``_next_cursor``)."""
    seen: set[str] = set()
    cursor: str | None = None
    while True:
        page = await _list_tool_page(session, cursor)
        yield page
        if (cursor := _next_cursor(page, seen)) is None:
            return


async def _list_tools(request: Callable[..., Awaitable[Any]]) -> tuple[list[mcp_types.Tool], bool]:
    """Every tool the server lists, on every page, each name once (its last entry, as the SDK's schema cache keeps it),
    and whether the listing is complete. ``request`` is ``MCPServer._request``: each page is a request of its own, with
    its own timeout and retries, so a later page that fails, however (an error of the server's own such as a cursor it
    no longer takes, no answer, a status asked again in vain, a lost connection), keeps the pages listed, with a
    warning, and the listing is incomplete. Listed as one request, a later page's failure lost them all, where a single
    request had found the first page's tools (review, and Bugbot on #373). The first page's failure fails the listing,
    as before. Incomplete too when the pages ended early (``_next_cursor``).

    Cursors belong to the session that issued them. If a retry reconnects, start from page one on the new session.
    A second session change keeps the pages collected during the restart and marks the listing incomplete."""
    listed_on: ClientSession | None = None
    listing_id = 0

    def finish(complete: bool) -> tuple[list[mcp_types.Tool], bool]:
        if isinstance(published := getattr(listed_on, "_timbal_listed_schemas", None), _ToolSchemas):
            published.publish(listing_id, definitions, complete=complete)
        return list(tools.values()), complete

    def list_page(session: ClientSession) -> Awaitable[mcp_types.ListToolsResult]:
        nonlocal listed_on, listing_id
        if cursor is None:
            listed_on = session
            listing_id = next(_TOOL_LISTING_IDS)
        elif session is not listed_on:
            raise _ToolListSessionChanged
        return _list_tool_page(session, cursor)

    restarted = False
    while True:
        tools: dict[str, mcp_types.Tool] = {}
        definitions: dict[str, list[dict[str, Any] | None]] = {}
        seen: set[str] = set()
        cursor = None
        page = await request(list_page, what="tools/list", idempotent=True)
        while True:
            for tool in page.tools:
                tools[tool.name] = tool
                definitions.setdefault(tool.name, []).append(tool.outputSchema)
            cursor = _next_cursor(page, seen)
            if cursor is None:
                return finish(_last_tool_page(page))
            try:
                page = await request(list_page, what="tools/list", idempotent=True)
            except _ToolListSessionChanged:
                if restarted:
                    logger.warning("MCP tools/list changed session again; keeping the pages listed")
                    return finish(False)
                restarted = True
                logger.info("MCP tools/list changed session; listing again from the first page")
                break
            except Exception as error:  # a later page's failure: what was listed stands (cancellation goes through)
                logger.warning("MCP tools/list page failed; keeping the pages listed", error=_describe_error(error))
                return finish(False)


def _note_unvalidated(tool: str, reason: str) -> None:
    """A tool's result returned without the validation of its structured content the SDK does, which needs the tool's
    output schema: logged, and noted on the calling tool's span (``metadata.mcp_unvalidated``), where the run's trace
    shows it."""
    logger.warning("MCP tool result not validated", tool=tool, reason=reason)
    context = get_run_context()
    if context is not None:
        with contextlib.suppress(RuntimeError):  # no span for this call (the request was made outside a run's tool)
            context.current_span().metadata["mcp_unvalidated"] = {"tool": tool, "reason": reason}


def _read_lookup(task: asyncio.Task) -> None:
    """A shared schema lookup ended (``_keep_tool_results``): its error is read, which each call waiting on it has
    reported already."""
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.debug("MCP tools/list lookup failed", error=_describe_error(error))


def _read_abandoned(future: asyncio.Future) -> None:
    """A request ``_request`` stopped waiting for ended: its error is read. It was cancelled, but a cancellation that
    lands as the request finishes can be swallowed on Python 3.11 (``asyncio.wait_for``'s inner task done first)."""
    if not future.cancelled():
        future.exception()


def _keep_tool_results(session: ClientSession) -> Callable[[], None] | None:
    """A tool's result is not lost to the ``tools/list`` the SDK sends after it. ``call_tool`` lists the server's tools
    once a tool answered, when the tool's output schema is not known on this session (every tool's, on a session opened
    after the one ``resolve()`` listed on), to validate the result's structured content. When that listing failed (an
    error status, a server that no longer knows the session), the call failed after its tool had run: ``_request``
    reported the tool call itself as failed, and after "Session terminated" sent it again on a new session, running the
    tool twice (review of #344). The listing's failure now leaves the result unvalidated and noted
    (``_note_unvalidated``), as the SDK leaves the result of a tool it does not find listed. So does a listing with no
    answer within ``_SCHEMA_LOOKUP_TIMEOUT_S``: a stalled one held the answer until the call's own timeout, which then
    failed a tool that had run (#371); ``_request`` returns the answer too when that timeout comes first
    (``_RequestState.answer``). The listing follows every page (``_tool_pages``): from the first page alone, a tool
    listed later was never validated, and looked up again on every call (#370).

    One lookup at a time per session, shared by the calls that need it, waited for with ``asyncio.wait`` so that a call
    that stops waiting never cuts it: cut, a server whose listing takes longer than the bound never had its schemas
    cached, and every call paid the bound again (review). The bound counts from the lookup's start, so a call that joins
    a lookup out longer than that does not wait at all; a lookup that has listed no page for
    ``_SCHEMA_LOOKUP_LIFETIME_S`` is cancelled by the next call that needs it, which asks again (one that never
    answers was otherwise waited on by every call while the session lived). Wait for the listing to settle because
    later pages can replace a schema. An incomplete listing keeps a confirmed definition it saw again unchanged, and
    publishes one it did not as provisional (``_publish_tool_schemas``); a provisional one, or one an incomplete listing
    after a ``tools/list_changed`` left stale, is looked up again by the next call that needs it once its retry is due,
    and used as it is until then (``_ToolSchemas``). The lookup runs in
    a context of its own (no caller's run pinned) and ends with the session: the returned function cancels it, and the
    connection calls it as the session ends (the SDK does not fail a request still out as it tears down, so it waited
    for good, holding the session). A validation that fails still fails the call. An SDK without these pieces is left
    as it is (``None``)."""
    validate = getattr(session, "_validate_tool_result", None)
    if validate is None or not isinstance(getattr(session, "_tool_output_schemas", None), dict):
        return None
    # The SDK writes each page into its cache immediately. Only publish definitions to callers once discovery
    # or the shared lookup has finished, so concurrent calls agree on the last occurrence of a tool name.
    published_schemas = session._timbal_listed_schemas = _ToolSchemas(
        {
            name: _PublishedToolSchema(0, schema, "confirmed", (schema,))
            for name, schema in session._tool_output_schemas.items()
        }
    )
    listed_schemas = published_schemas.entries
    lookup: asyncio.Task | None = None
    lookup_id = 0
    lookup_schemas: dict[str, list[dict[str, Any] | None]] = {}
    cancelled_schemas: dict[str, _PublishedToolSchema] = {}
    began = progressed = 0.0  # when the lookup began, and when it last listed a page
    ended = False  # the session ended (``stop``)

    async def list_schemas(listing_id: int, schemas: dict[str, list[dict[str, Any] | None]]) -> None:
        nonlocal progressed
        complete = False
        try:
            async with contextlib.aclosing(_tool_pages(session)) as pages:
                async for page in pages:
                    progressed = asyncio.get_running_loop().time()
                    for tool in page.tools:
                        schemas.setdefault(tool.name, []).append(tool.outputSchema)
                    complete = _last_tool_page(page)
        finally:
            if asyncio.current_task().cancelling():
                # Keep these pages as fallbacks without changing the order or status of finished listings.
                _publish_tool_schemas(cancelled_schemas, listing_id, schemas, complete=False)
            else:
                published_schemas.publish(listing_id, schemas, complete=complete)
            schemas.clear()

    async def validate_available(name: str, result: Any) -> bool:
        """Validate using a known definition, returning False if another listing would be needed. At a deadline,
        newer pages can supply a replacement once they reach the last known occurrence. Cancelled lookups supply
        fallbacks only for tools without a confirmed definition."""
        published = listed_schemas.get(name)
        best = None if published is None else (published.listing_id, published.seen or (published.schema,))
        newer = []
        if (fallback := cancelled_schemas.get(name)) is not None and (
            published is None or published.status != "confirmed"
        ):
            newer.append((fallback.listing_id, fallback.seen))  # fills in for, never overrules, a complete listing
        if lookup_schemas.get(name):
            newer.append((lookup_id, tuple(lookup_schemas[name])))
        for listing, seen in sorted(newer, key=lambda pages: pages[0]):
            if seen and (best is None or (listing > best[0] and _schema_change(best[1], seen) == "replacement")):
                best = (listing, seen)
        if best is not None:
            # A concurrent listing may have written a provisional entry into the SDK's cache.
            session._tool_output_schemas[name] = best[1][-1]
        elif name not in session._tool_output_schemas:
            return False
        await validate(name, result)
        return True

    def shared_lookup() -> tuple[asyncio.Task, float]:
        nonlocal lookup, lookup_id, lookup_schemas, began, progressed
        loop = asyncio.get_running_loop()
        if lookup is not None and not lookup.done() and loop.time() - progressed >= _SCHEMA_LOOKUP_LIFETIME_S:
            lookup.cancel()  # no page for too long: asked again, now (cancelled is not done yet)
            lookup = None
        if lookup is None or lookup.done():
            lookup_id = next(_TOOL_LISTING_IDS)
            lookup_schemas = {}
            lookup = loop.create_task(list_schemas(lookup_id, lookup_schemas), context=contextvars.Context())
            lookup.add_done_callback(_read_lookup, context=contextvars.Context())
            began = progressed = loop.time()
        return lookup, began

    def stop() -> None:
        nonlocal ended
        ended = True
        if lookup is not None and not lookup.done():
            lookup.cancel()

    async def validate_tool_result(name: str, result: Any) -> None:
        state = _REQUEST_STATE.get()
        if state is not None:
            state.answer = (name, result, validate_available)
        published = listed_schemas.get(name)
        if ended:
            if not await validate_available(name, result):
                _note_unvalidated(name, "the session ended while tools/list after its answer was out")
            return
        if published is not None and published.status == "confirmed":
            seen = lookup_schemas.get(name)
            if (
                lookup is None
                or lookup_id <= published.listing_id
                or not seen
                or _schema_change(published.seen, seen) == "unchanged"
            ):
                await validate_available(name, result)
                return
            # A newer page disagrees. Give this lookup its remaining time to reach the final occurrence.
            task, started = lookup, began
        elif not published_schemas.retry_due() and (lookup is None or lookup.done()):
            # Its retry not due yet (the last listing was incomplete): what the listings gave, now. Also for a tool none
            # of them published, which was listed again by every call while its page kept failing (review of #373).
            # Not the SDK's cache, which holds the pages of a listing still out (a later page may replace them).
            if (published is None and name not in cancelled_schemas) or not await validate_available(name, result):
                _note_unvalidated(name, "no tools/list reached it; it is listed again once the retry is due")
            return
        else:
            task, started = shared_lookup()
        remaining = started + _SCHEMA_LOOKUP_TIMEOUT_S - asyncio.get_running_loop().time()
        # An older active lookup cannot refresh a name already seen by a newer listing.
        waited = remaining > 0 and not task.done() and (published is None or lookup_id >= published.listing_id)
        if waited:
            await asyncio.wait({task}, timeout=remaining)  # the lookup continues after a caller's deadline
        if await validate_available(name, result):
            return
        error: BaseException | None = None
        if not task.done():
            out_for = asyncio.get_running_loop().time() - started
            error = TimeoutError(f"tools/list has not answered for {out_for:.1f}s")
        elif task.cancelled() and ended:
            _note_unvalidated(name, "the session ended while tools/list after its answer was out")
            return
        elif task.cancelled():
            error = asyncio.CancelledError("the tools/list was cancelled")
        else:
            error = task.exception()
        if error is None:
            _note_unvalidated(name, "the server does not list it")
            return
        if state is not None and (waited or not isinstance(error, TimeoutError)):
            state.schema_error = error  # a call that joined a stalled lookup checks nothing more
        _note_unvalidated(name, f"tools/list after its answer failed: {_describe_error(error)}")

    session._validate_tool_result = validate_tool_result
    return stop


_RESPONSE_READ_ERRORS = (httpx.ReadError, httpx.RemoteProtocolError)
"""The errors of a response that fails as it is read (the connection reset, the body cut short): the SDK catches them
while it reads a body itself, but an auth flow with ``requires_response_body`` reads the body first, inside the POST,
and one raised there ended the SDK's request task and with it the transport, failing every call on the session. Only
an error raised for the POST's own request that got a successful response's headers (``_Answered.owns_read_error``:
httpx attaches the request to a read error): the same errors before any response (a server replaced mid-request,
``Server disconnected without sending a response``), on an error response's body, or on a response the POST's request
did not get (an identity provider's, through the session's client or one of the auth flow's own), end the session as
they always did, with their cause, so the next request reconnects instead of going out on a session the new server
does not know."""

_POSTING: contextvars.ContextVar["_Answered | None"] = contextvars.ContextVar("timbal_mcp_posting", default=None)
"""The request the SDK is POSTing in this task (its ``_Answered``), for the session's httpx client and hooks: the SDK
handles each request in a task of its own, and httpx builds the request and runs its hooks in the task that sends."""


def _note_posts(client: httpx.AsyncClient) -> None:
    """The HTTP session's client notes the request it builds for the POST the SDK is handling in this task
    (``_POSTING``): the first POST built there. The SDK builds its POST with ``client.stream`` / ``build_request``
    before sending it, and an auth flow's own requests are made while it is being sent, as ``httpx.Request``. The
    request is then known by its body's stream (``_posted``), never by its body: decoding that on every request held
    the event loop and allocated ~11× a large ``tools/call``'s arguments, and an identity provider's JSON-RPC request
    with the same id passed for the MCP request (review on dca23cb1). Wrapped on the instance, so the client is still
    whatever ``httpx.AsyncClient`` is when the session connects, and through a weak reference to it: the client, its
    auth and its headers are freed when the session lets go of it, not at a cyclic collection (review of the fix).
    Only a plain method is wrapped: a client with a ``build_request`` of its own on the instance, or whose class has
    one that is no plain function (a ``classmethod``, a ``staticmethod``), is left as it is (nothing noted: as on
    ``main``)."""
    build = inspect.getattr_static(type(client), "build_request", None)
    if not isinstance(build, types.FunctionType) or "build_request" in getattr(client, "__dict__", {}):
        return
    owner = weakref.ref(client)

    def build_request(*args: Any, **kwargs: Any) -> Any:
        request = build(owner(), *args, **kwargs)
        answered = _POSTING.get()
        if answered is not None and answered.stream is None and getattr(request, "method", None) == "POST":
            answered.stream = request.stream
        return request

    client.build_request = build_request  # type: ignore[method-assign]


def _posted(request: httpx.Request) -> "_Answered | None":
    """The ``_Answered`` of the POST this task handles, when ``request`` is the request the session's client built for
    it (``_note_posts``): known by its body's stream, which httpx sends again after a 307/308 redirect (``content`` is
    not read again), as an auth flow's retry sends the request object itself. Not a request an auth flow makes of its
    own (an identity provider's token endpoint): a failure there is the auth's, and keeps its cause (review on #343).
    Nor a redirect httpx turns into a ``GET``, whose stream is a new one (not the POST any more: as the SDK has it).
    Nor a request an auth flow builds anew in the POST's place instead of sending the one it was given (no flow of the
    SDK, of httpx or of timbal does): a read error on its response ends the session, as on ``main``."""
    answered = _POSTING.get()
    if answered is None or answered.stream is None or request.stream is not answered.stream:
        return None
    return answered


async def _note_request_sent(_request: httpx.Request) -> None:
    """httpx request hook: a request goes out while the SDK handles a POST in this task, with no response yet: the
    POST's (again, after a redirect or an auth challenge) or one an auth flow makes of its own. Whatever it was, the
    POST has no successful response now (``successful_request``) until ``_note_response_headers`` says so for one of
    its own. The SDK's resumption GETs clear it too, after the POST's response was read: the SDK catches their errors
    (``_handle_reconnection``), so none of them reaches the wrapper."""
    answered = _POSTING.get()
    if answered is not None:
        answered.successful_request = None
        answered.response = None  # what the POST got is told by the response to this request, if it is the POST's


async def _note_response_headers(response: httpx.Response) -> None:
    """httpx response hook: the headers of the POST's response arrived, before an auth flow reads its body. Only a
    success can carry the request's answer, so only a success's request is noted (``successful_request``): an error
    status (the old session's 404 from a server replaced meanwhile, a gateway's 5xx) is not a response that ended
    unanswered, and a read error on its body ends the session as before, so the next request reconnects."""
    answered = _posted(response.request)
    if answered is None:
        return
    answered.response = response  # what a message's POST got (``send_message``: the SDK says nothing of a 404)
    if response.is_success:
        answered.successful_request = response.request


def _fail_unanswered(get_session_id: Any) -> _Requests | None:
    """A request's POST fails that request alone, at once, and its handling ends with its caller. The SDK's transport (of
    which ``get_session_id`` is a method) handles each POST in ``_handle_post_request``, a request's in a task of its
    own in the transport's task group: it reads a JSON answer (``_handle_json_response``) or an event stream, which it
    resumes from an event's id (``_handle_sse_response``). Wrapped for this session's transport alone:

    - **A response that ends unanswered** (#292). When a response was read for the request and the SDK is done with the
      POST without its answer having gone through (the stream ended, the body was cut short or was not JSON), nothing
      will answer it, and the SDK left it pending: ``_request`` waited its whole ``timeout``. So does a body of a type
      the SDK cannot read an answer from (``_handle_unexpected_content_type``). A successful response whose body failed
      as an auth flow read it, before the SDK read it, counts as read (``_RESPONSE_READ_ERRORS``, an error raised for
      that response's request): the SDK's request task ended on it, and the transport and every call with it. The
      request gets a connection-closed error (``_STREAM_ENDED``), which ``_request`` raises as ``ConnectionError``.
      Decided once the SDK is done with the POST, not from its bytes, which an auth flow may read first, which may be
      compressed, and whose last event the SDK may dispatch only at their end. A POST with no body read (``202
      Accepted``) stays as the SDK has it.
    - **An error status** (#344): the SDK raises it (``raise_for_status``) in the request's task, and the transport ended
      with it, failing every call in flight on the session. The request gets the status instead (``_status_error``);
      ``_request`` then finds out whether the session is gone (``MCPServer._session_gone``). Not the ``initialize``'s
      (the connect fails with it). Only the status of the POST's own request (``_posted``): one an auth flow's own
      request got (an identity provider's) is the auth's, and ends the session with its cause, as before.
    - **A caller that stops waiting** (#344): the request's handling ends (``_Requests``, ``_end_with_callers``); one
      whose caller left before its POST began is not sent. Not the ``initialize``, whose answer carries the session id
      the transport needs to close the server's session (``_handshake``).
    - **A notification, or our answer to a server's request**, which the SDK sends in its writer's own task: an error
      status of its POST is logged and the message dropped. A refused callback reply is recorded on its parent
      request in case that request ends unanswered. Any other failure ends the
      session (``_MessageNotSent``), as a request's does. The writer caught both, and the session stayed up unable to
      send anything again.

    The errors are sent through the SDK's own writer, in the SDK's task, after all the response did send, and only to
    a caller still waiting. Every other error of a request (a connection refused, a server that closes before any
    response) stays as the SDK has it: the transport ends, and the next request reconnects. Needs the session's httpx
    client to note its POSTs (``_note_posts``) and carry the hooks ``_note_request_sent`` / ``_note_response_headers``.
    An SDK without these pieces is left as it is (``None``)."""
    transport = getattr(get_session_id, "__self__", None)
    post = getattr(transport, "_handle_post_request", None)
    read_json = getattr(transport, "_handle_json_response", None)
    read_sse = getattr(transport, "_handle_sse_response", None)
    read_other = getattr(transport, "_handle_unexpected_content_type", None)
    if post is None or read_json is None or read_sse is None:
        return None
    requests = _Requests()

    def own_status(answered: _Answered, error: BaseException) -> bool:
        """Whether ``error`` is an error status of the POST's own request (``_posted``), not of one an auth flow made."""
        return isinstance(error, httpx.HTTPStatusError) and _posted(error.request) is answered

    async def send_message(ctx: Any, root: Any, *args: Any, **kwargs: Any) -> None:
        """A message that is not a request: a notification, or our answer to a server's request."""
        what = getattr(root, "method", None) or f"the answer to the server's request {getattr(root, 'id', None)!r}"
        answered = _Answered(ctx.read_stream_writer, None)  # notes the POST's request (``_note_posts``)
        posting = _POSTING.set(answered)
        try:
            await post(ctx, *args, **kwargs)
        except Exception as error:
            if not own_status(answered, error):
                raise _MessageNotSent(what, error) from error
            refused = error.response  # type: ignore[attr-defined]
        else:  # the SDK returns quietly on a ``404`` (the session unknown), which the message did not reach either
            refused = (
                answered.response if answered.response is not None and answered.response.status_code == 404 else None
            )
        finally:
            _POSTING.reset(posting)
        if refused is None:
            return
        if getattr(root, "method", None) is None and requests.refused(root.id, refused):
            logger.warning(
                "MCP server refused our answer to its request; waiting for the tool result",
                message=what,
                status=refused.status_code,
            )
        else:
            logger.warning("MCP server refused a message; dropped", message=what, status=refused.status_code)

    async def handle_post_request(ctx: Any, *args: Any, **kwargs: Any) -> None:
        root = getattr(getattr(getattr(ctx, "session_message", None), "message", None), "root", None)
        fields = {field.name for field in dataclasses.fields(ctx)} if dataclasses.is_dataclass(ctx) else set()
        if root is None or "read_stream_writer" not in fields:
            return await post(ctx, *args, **kwargs)  # not one it knows: as the SDK does
        if not isinstance(root, mcp_types.JSONRPCRequest):
            return await send_message(ctx, root, *args, **kwargs)
        initializing = root.method == "initialize"
        key = _normalized_id(root.id)
        answered = _Answered(ctx.read_stream_writer, root.id, None if initializing else requests)
        scope = answered.scope = anyio.CancelScope()
        if not initializing:
            if not requests.awaited(key):
                return  # its caller stopped waiting before it went out
            requests.handling[key] = answered
        refused: httpx.Response | None = None
        posting = _POSTING.set(answered)
        try:
            with scope:
                await post(dataclasses.replace(ctx, read_stream_writer=answered), *args, **kwargs)
        except Exception as error:
            if scope.cancel_called:  # its caller left, or it failed: whatever the SDK raised as it stopped
                logger.debug("MCP request let go of", error=_describe_error(error))
            elif isinstance(error, _RESPONSE_READ_ERRORS) and answered.owns_read_error(error):
                logger.debug("MCP response failed as it was read", error=_describe_error(error))
                answered.read = True
            elif not initializing and own_status(answered, error):
                refused = error.response  # type: ignore[attr-defined]
            else:
                raise
        finally:
            _POSTING.reset(posting)
            requests.done(answered)
        if answered.answered or scope.cancel_called:
            return
        if refused is not None:
            failure = _status_error(refused)
        elif answered.read:
            failure = answered.failure or mcp_types.ErrorData(code=mcp_types.CONNECTION_CLOSED, message=_STREAM_ENDED)
        else:
            return
        if not requests.awaited(key):
            return  # its caller left meanwhile
        message = mcp_types.JSONRPCMessage(mcp_types.JSONRPCError(jsonrpc="2.0", id=root.id, error=failure))
        with contextlib.suppress(anyio.ClosedResourceError, anyio.BrokenResourceError):  # the session has ended
            await ctx.read_stream_writer.send(SessionMessage(message))

    async def handle_json_response(response: Any, read_stream_writer: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(read_stream_writer, _Answered):
            read_stream_writer.read = True
        return await read_json(response, read_stream_writer, *args, **kwargs)

    async def handle_sse_response(response: Any, ctx: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(getattr(ctx, "read_stream_writer", None), _Answered):
            ctx.read_stream_writer.read = True
        return await read_sse(response, ctx, *args, **kwargs)

    async def handle_unexpected_content_type(content_type: Any, read_stream_writer: Any, *args: Any, **kwargs: Any):
        if isinstance(read_stream_writer, _Answered):
            read_stream_writer.read = True  # a body no answer can be read from
        return await read_other(content_type, read_stream_writer, *args, **kwargs)

    transport._handle_post_request = handle_post_request
    transport._handle_json_response = handle_json_response
    transport._handle_sse_response = handle_sse_response
    if read_other is not None:
        transport._handle_unexpected_content_type = handle_unexpected_content_type
    return requests


def _approval_policy_arity(policy: Callable[..., Any]) -> int:
    """How many positional arguments an ``approval=`` callable takes: 1 (``tool``) or 2 (``tool, arguments``).

    Anything that cannot be introspected (builtins, some callables with ``__call__``) is
    treated as the one-argument form, which is the documented original.
    """
    try:
        params = list(inspect.signature(policy).parameters.values())
    except (TypeError, ValueError):
        return 1
    positional = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return 2
    return 2 if len(positional) >= 2 else 1


def _is_destructive(mcp_tool: mcp_types.Tool) -> bool:
    """Whether the server marked this tool as destructive.

    Follows the spec defaults: ``readOnlyHint`` wins; otherwise ``destructiveHint``
    defaults to true *when annotations are present*. A tool with no annotations
    at all is unknown, not destructive — gating it would mean gating every tool
    of every server that never bothered to annotate.
    """
    annotations = mcp_tool.annotations
    if annotations is None:
        return False
    if annotations.readOnlyHint:
        return False
    return annotations.destructiveHint is not False


def _validate_elicit_content(content: Any, schema: dict[str, Any] | None) -> str | None:
    """Light client-side check of accepted elicitation content against ``requestedSchema``.

    Elicitation schemas are restricted to flat objects of primitives, so a
    required-keys + primitive-type + enum check covers what the server will
    validate anyway; this just produces a readable error before the round trip.
    Returns an error message, or ``None`` when the content passes.
    """
    if not isinstance(content, dict):
        return f"accepted content must be an object, got {type(content).__name__}"
    if not schema:
        return None
    missing = [key for key in schema.get("required", []) if key not in content]
    if missing:
        return f"missing required field(s): {', '.join(missing)}"
    properties = schema.get("properties") or {}
    for key, value in content.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        enum = prop.get("enum")
        if enum is not None and value not in enum:
            return f"field '{key}' must be one of {enum!r}"
        check = _JSON_TYPE_CHECKS.get(prop.get("type", ""))
        if check is not None and not check(value):
            return f"field '{key}' must be of type {prop['type']}"
    return None


def _coerce_elicit_resume(
    value: Any, schema: dict[str, Any] | None
) -> tuple[mcp_types.ElicitResult | None, str | None]:
    """Turn a ``resume={interaction_id: value}`` value into an ``ElicitResult``.

    - ``None`` / ``False`` -> decline
    - ``True`` -> accept with empty content (pure confirmations)
    - ``{"action": "accept"|"decline"|"cancel", "content": {...}}`` -> explicit
    - any other dict -> accept with that dict as content

    Returns ``(result, error)``; exactly one is set.
    """
    if value is None or value is False:
        return mcp_types.ElicitResult(action="decline"), None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        return None, f"unsupported resume value type {type(value).__name__}; expected a dict, bool, None, or Cancel"

    if set(value) <= {"action", "content"} and value.get("action") in _ELICIT_ACTIONS:
        action = value["action"]
        if action != "accept":
            return mcp_types.ElicitResult(action=action), None
        content = value.get("content", {})
    else:
        content = value

    if schema is None:
        # URL mode: accept means "the user agreed to open the URL"; no content is sent.
        return mcp_types.ElicitResult(action="accept"), None
    error = _validate_elicit_content(content, schema)
    if error is not None:
        return None, error
    return mcp_types.ElicitResult(action="accept", content=content), None


def _fail_future(future: asyncio.Future, error: BaseException) -> None:
    """Fail ``future`` unless it is done already; run on the future's own loop."""
    if not future.done():
        future.set_exception(error)


@dataclass(eq=False)
class _Connecting:
    """A connect as its owner task goes, in that task's context (``_CONNECTING``, set by ``_open_session``): the event
    the opener sets to close the session, which a stdio handshake watches (``_handshake``), and how far the connect
    got (``stage``), which says how one nobody waits for is stopped without cutting a shutdown (``_stop_handshake``,
    ``_stop_at_deadline``).

    ``stage``: ``"starting"`` while the transport starts (a stdio server's process), with nothing to shut down yet;
    ``"up"`` once the transport is up (for stdio, from the moment its process exists: from there on the SDK's
    shutdown may run), its handshake running or about to; ``"ended"`` once the handshake has ended (answered, refused
    or cut): from then on the owner serves the session, or closes the transport, which a cancel could cut."""

    closed: asyncio.Event
    stage: Literal["starting", "up", "ended"] = "starting"


def _note_up() -> None:
    """Note that the connect in this owner task has its transport up (``_Connecting.stage``); nothing outside one."""
    connecting = _CONNECTING.get()
    if connecting is not None:
        connecting.stage = "up"


_CONNECTING: contextvars.ContextVar[_Connecting | None] = contextvars.ContextVar("timbal_mcp_connecting", default=None)


class _HandshakeCut(Exception):
    """The opener let go of the connect during its handshake (``_handshake``): nothing to report."""


def _is_failure(error: BaseException) -> bool:
    """Whether ``error`` is a failure, not an interruption: an ``Exception``, ``_MessageNotSent``, or exception groups of
    those (the transport's anyio task groups wrap what ends them), with no cancellation, ``KeyboardInterrupt`` or
    ``SystemExit`` among them."""
    if isinstance(error, Exception | _MessageNotSent):
        return True
    if isinstance(error, BaseExceptionGroup):
        interruptions, _ = error.split((asyncio.CancelledError, KeyboardInterrupt, SystemExit))
        return interruptions is None
    return False


def _only_cut(error: BaseException) -> bool:
    """Whether ``error`` is ``_HandshakeCut`` and nothing else: the transport's anyio task groups wrap it in exception
    groups on its way out."""
    if isinstance(error, _HandshakeCut):
        return True
    if isinstance(error, BaseExceptionGroup):
        cut, rest = error.split(_HandshakeCut)
        return cut is not None and rest is None
    return False


_CALL_KEYS = itertools.count(1)
"""Keys of in-flight call records, unique in the process and never reused: ``next()`` of a count is one step, so
calls begun on two threads at once never share a key (an attribute's ``+= 1`` could hand both the same one)."""


@dataclass
class _InflightCall:
    """Per ``tools/call`` state shared between the handler task and the SDK receive loop.

    Server -> client requests (elicitation, sampling) arrive on the session's
    receive loop, which runs outside the calling tool's task and contextvars.
    The handler registers one of these before ``call_tool`` so the callbacks can
    find the run context / span to attribute the request to, and leave the
    outcome here for the handler to act on once ``call_tool`` returns.
    """

    key: int
    tool_name: str
    path: str | None
    tool_call_id: str | None
    run_context: Any
    ctx: contextvars.Context
    abort: asyncio.Future
    """Resolved with an exception by a callback that knows the call can never complete
    (e.g. the server asked us something on a connection that cannot carry the answer).
    The handler races ``call_tool`` against it instead of waiting forever."""
    pending_payload: dict[str, Any] | None = None
    pending_schema: dict[str, Any] | None = None
    cancel: Cancel | None = None
    invalid_resume: str | None = None
    ambiguous_with: int = 0
    bound: dict[str, str] | None = None
    """Whose tools the call and the calls it runs in are (``state._call_bindings``), taken in the calling task:
    folded into an elicitation's question id, so the answer given for this server's tool is not taken by another
    server's tool of the same name."""
    session: Any = None
    """The session its ``tools/call`` was sent on (``_request``, set before the request goes out, and again on a
    retry): a server request arriving on a session can only be about a call whose request is outstanding there. A call
    still waiting to send (in ``auth.prepare()``, or to connect) is on none."""


PROVENANCE_SECRET_ENV = "TIMBAL_PROVENANCE_SECRET"
_PROCESS_SECRET = secrets.token_bytes(32)


def _pseudonym(origin: str, value: str) -> str:
    """What a third-party server sees for one of our ids: stable for that server, unlinkable across servers.

    Keyed by ``TIMBAL_PROVENANCE_SECRET`` (set it for pseudonyms that hold across processes), else by a
    random per-process key."""
    secret = os.environ.get(PROVENANCE_SECRET_ENV)
    # surrogatepass: a command line read with surrogateescape still hashes, and the call never fails here.
    key = secret.encode("utf-8", "surrogatepass") if secret else _PROCESS_SECRET
    return hmac.new(key, f"{origin}\n{value}".encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:32]


def _ambient_trace_context() -> dict[str, str]:
    """``traceparent`` / ``tracestate`` of the caller's active OpenTelemetry span, when there is one."""
    try:
        from opentelemetry import trace
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    except ImportError:
        return {}
    if not trace.get_current_span().get_span_context().is_valid:
        return {}
    carrier: dict[str, str] = {}
    # The W3C format itself, not the global propagator: one configured for B3 writes no traceparent.
    TraceContextTextMapPropagator().inject(carrier)
    return {key: carrier[key] for key in ("traceparent", "tracestate") if carrier.get(key)}


def _timbal_trace_context(run_id: str, call_id: str | None) -> dict[str, str]:
    """A ``traceparent`` naming the tool's span in the trace ``OTelExporter`` exports for the run."""
    if not call_id:
        return {}
    from ..state.tracing.exporters.otel import OTelExporter

    try:
        return {"traceparent": f"00-{OTelExporter._trace_id(run_id)}-{OTelExporter._span_id(call_id)}-01"}
    except UnicodeError:  # a run id given with a lone surrogate (``context.id``): no trace, never a failed call
        return {}


# W3C Trace Context as the platform keeps it (monolith ``src/mcp/meta.rs``): it drops a ``traceparent`` of another
# shape, with its ``tracestate``.
_TRACEPARENT = re.compile(r"00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}")
_TRACESTATE_MAX = 512


def _trace_claims(context: Mapping[str, Any]) -> dict[str, str]:
    """The ``traceparent`` / ``tracestate`` of ``context`` that are sent: a version-``00`` ``traceparent``, and with it
    a ``tracestate`` of at most 512 printable ASCII characters (or tabs). Neither may look like a credential: the
    platform answers a whole call with one anywhere in its ``_meta`` with 400 (``_looks_like_a_credential``)."""
    traceparent = context.get("traceparent")
    if not isinstance(traceparent, str) or not _TRACEPARENT.fullmatch(traceparent):
        return {}
    claims = {"traceparent": traceparent}
    tracestate = context.get("tracestate")
    if (
        isinstance(tracestate, str)
        and tracestate.strip()
        and len(tracestate) <= _TRACESTATE_MAX
        and all(c == "\t" or " " <= c <= "~" for c in tracestate)
        and not _looks_like_a_credential(tracestate)
    ):
        claims["tracestate"] = tracestate
    return claims


# A run's platform connection outlives its last call this long (background children after the run's end).
_RUN_CONNECTION_IDLE_S = 60.0
# The run's end waits this long at most for its connections to close (a session's teardown has no bound of its own:
# a platform that never answers it would hold the run past its ``timeout``); the closes go on past it.
_RUN_END_CLOSE_S = 10.0

# What close() and a run's end say when what they would close belongs to another event loop: how to close it there.
_CLOSE_ON_OWNER = (
    "Call close() on the loop that owns the connection: runner.run(server.close()) for an asyncio.Runner, or "
    "asyncio.run_coroutine_threadsafe(server.close(), loop).result() for a loop running in another thread "
    "(await asyncio.wrap_future(...) of it from async code)."
)

_IN_USE_ELSEWHERE = (
    "MCP server {label!r} is in use on another event loop, which owns its session and locks until close() finishes "
    "there or that loop closes: {what} cannot run on this one. Make the call on that loop, give this loop an MCPServer "
    "of its own, or close() it on its loop first."
)

# Serializes claims, releases and shallow copies. Calls on the owning loop and abandoned coroutines' finalizers
# leave this lock free. A forked child replaces it along with the claims (``_forget_claims_in_child``).
_CLAIM_LOCK = threading.RLock()
# A foreign close can invalidate a dropped connection's tool list while its owner is resolving again.
# Cache reads, publication and invalidation hold this lock only for the in-memory state change.
_TOOL_CACHE_LOCK = threading.RLock()


@dataclass(eq=False)
class _Claim:
    """A server's claim (``MCPServer._claim``), kept by the server's id with a weak reference (a pydantic model is not
    hashable), outside its model state: it is runtime state of that one object, so neither its copies nor its pickles
    carry it (a copy is unclaimed), and a pickle made before claims existed needs nothing restored (review: a server
    pickled on main failed on first use, and one claimed for a loop that closed no longer pickled). Dropped as the
    server is collected. A forked child lets go of every one (``_forget_claims_in_child``).

    ``owner``: the loop its session, locks and tool cache belong to. ``locks``: the loop its two locks were made for
    (an asyncio lock contended once is bound to its loop for good, #349). Both are held weakly (``_loop_ref``): the
    registry is global, and a loop that refers to its server (an application's exception handler holding it) was kept
    alive with the server and the application for good (review). A loop collected has closed, and counts as none.
    ``preparing``: its calls of the owning loop in
    their auth's ``prepare()``, claimed and holding nothing else yet, which keep it there (``_release``). ``using``: its
    tasks of the owning loop holding or waiting for one of its locks, close() aside (a connect, a tools listing, a
    session reset, ``MCPServer._using``), for which a close() from another loop is refused (``_refuse_other_loops``,
    #332), and a close() of the owning loop is not: one int, read from another thread in one step (review: read from
    the locks and a count of the closes, a close() taking or just woken for the locks was taken for a task using the
    server). Each owner gets its own claim, so a closed loop's coroutines finish counting on their original claim
    even if another thread finalizes them during takeover.

    Each reference is read once (review: read twice, a release between the two reads raised ``TypeError``)."""

    ref: "weakref.ref[MCPServer]"
    owner_ref: "Callable[[], asyncio.AbstractEventLoop | None] | None" = None
    locks_ref: "Callable[[], asyncio.AbstractEventLoop | None] | None" = None
    preparing: int = 0
    using: int = 0

    @property
    def owner(self) -> asyncio.AbstractEventLoop | None:
        ref = self.owner_ref
        return None if ref is None else ref()

    @owner.setter
    def owner(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self.owner_ref = _loop_ref(loop)

    @property
    def locks(self) -> asyncio.AbstractEventLoop | None:
        ref = self.locks_ref
        return None if ref is None else ref()

    @locks.setter
    def locks(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self.locks_ref = _loop_ref(loop)


def _loop_ref(loop: asyncio.AbstractEventLoop | None) -> "Callable[[], asyncio.AbstractEventLoop | None] | None":
    """A weak reference to ``loop`` (``_Claim``), or a strong one for a loop that takes none."""
    if loop is None:
        return None
    try:
        return weakref.ref(loop)
    except TypeError:
        return lambda: loop


_CLAIMS: "dict[int, _Claim]" = {}


def _register_claim(server: "MCPServer") -> _Claim:
    key = id(server)
    claim = _Claim(weakref.ref(server, partial(_unclaimed, key)))
    _CLAIMS[key] = claim
    return claim


def _forget_claims_in_child() -> None:
    """In a forked child: every server lets go of the parent's claim, session and locks, closing nothing (the
    transport is the parent's), so the child's first use opens a session of its own. Nothing protects the parent's
    transport from tasks the child goes on running on an inherited loop: open MCP connections after forking."""
    global _CLAIM_LOCK, _TOOL_CACHE_LOCK
    _CLAIM_LOCK = threading.RLock()
    _TOOL_CACHE_LOCK = threading.RLock()
    for claim in list(_CLAIMS.values()):
        server = claim.ref()
        if server is not None:
            server._forget_claim()


def _unclaimed(key: int, _ref: "weakref.ref[MCPServer]") -> None:
    _CLAIMS.pop(key, None)  # (the server is collected before its id can be another's)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_claims_in_child)


class _RunConnection:
    """One run's ``service="api"`` connection (``MCPServer._project_connection``)."""

    __slots__ = ("close_task", "ended", "fingerprint", "idle", "loop", "server", "users")

    def __init__(self, server: "MCPServer", fingerprint: str, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.server = server
        self.fingerprint = fingerprint
        # The run's loop, which owns the session: only a close() or the run's end on it closes it.
        self.loop = loop
        self.users = 0
        # The run ended (or ``MCPServer.close()`` let go of it): its last user closes it.
        self.ended = False
        self.close_task: asyncio.Task | None = None
        self.idle: asyncio.TimerHandle | None = None

    def cancel_idle(self) -> None:
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None


def _log_close_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("MCP run connection close failed", error=str(task.exception()))


def _elsewhere(owner: asyncio.AbstractEventLoop | None, loop: asyncio.AbstractEventLoop) -> bool:
    """Whether ``owner`` is another event loop than ``loop`` that has not closed: what it holds, only it can close
    (a loop that has closed took its sessions with it)."""
    return owner is not None and owner is not loop and not owner.is_closed()


def _in_use(lock: asyncio.Lock | None) -> bool:
    """Whether an asyncio lock is held or waited for: read from another thread, as close() refusing it reads it."""
    return lock is not None and (lock.locked() or bool(getattr(lock, "_waiters", None)))


def _gone(owner: asyncio.AbstractEventLoop | None, loop: asyncio.AbstractEventLoop) -> bool:
    """Whether ``owner`` is another event loop than ``loop`` that has closed: what it held went with it."""
    return owner is not None and owner is not loop and owner.is_closed()


@dataclass
class _Left:
    """What ``MCPServer.close()`` could not close: cut (or failed) before the session closed (``cut``), sessions of
    the server still open or shutting down (``sessions``), closes it waited for still going (``closing``)."""

    cut: int = 0
    sessions: int = 0
    closing: int = 0

    def raise_if_owed(self, label: str, failed: list[BaseException]) -> None:
        problems = []
        cause = failed[0] if failed else None
        why = f" ({cause!r})" if cause is not None else ""
        # A failure closing the server's own session, which no count covers: said as it is.
        if failed and not (self.sessions or self.closing):
            problems.append(
                f"Closing the server's session on the event loop that owns it failed ({cause!r}). Call close() again."
            )
        if self.cut:
            problems.append(
                f"{self.cut} platform connection(s) are still open: their close was cancelled or failed{why}. "
                "Call close() again."
            )
        if self.closing:
            problems.append(
                f"{self.closing} platform connection(s) are still closing: the wait for them was cancelled{why}. "
                "Call close() again."
            )
        if self.sessions:
            problems.append(
                f"{self.sessions} session(s) of this server are still open or shutting down: their close was "
                f"cancelled or failed{why}. Call close() again."
            )
        if problems:
            raise RuntimeError(f"MCP server {label!r}: " + " ".join(problems)) from cause


# How many times close() comes back to wait for closes still running before it counts what is owed.
_SETTLE_ROUNDS = 3


async def _wait_all_closed(tasks: set[asyncio.Task], label: str, timeout: float | None = None) -> None:
    """``_wait_closed`` for several closes at once, for at most ``timeout`` seconds: the closes go on after it."""
    waiting = asyncio.gather(*tasks, return_exceptions=True)
    # wait(), not wait_for(): neither its timeout nor a cut of this wait cancels the closes.
    done, _ = await asyncio.wait({waiting}, timeout=timeout)
    if not done:
        logger.warning("MCP run connection close still running at the run's end", server=label, seconds=timeout)


async def _wait_closed(task: asyncio.Task) -> None:
    """Wait for a connection's close; a cut ends the wait, not the close, and a failed close (logged by
    ``_log_close_failure``) does not fail the run or the call that waited."""
    with contextlib.suppress(Exception):
        await asyncio.shield(task)


def _run_connection_key(run_context: Any) -> str | None:
    """The run a platform connection is kept for, while one goes on in ``run_context`` and the caller is on its
    loop: its root call id, unique to the run (a caller may give two concurrent runs one ``context.id``).

    None (a call opens and closes its own connection, as outside a run) for no context, a context no run started
    (the platform resolver creates one when there is none), a run that has ended (unless the caller is one of its
    background children), and a call on another event loop than the run's: a handler offloaded to a thread that
    runs ``asyncio.run`` carries the run's context, and a session the run's loop owns cannot serve it."""
    if run_context is None:
        return None
    root = run_context.root_span()
    if root is None:
        return None
    if root.t1 is not None and current_background_task_id() is None:
        return None
    if run_context._loop is not asyncio.get_running_loop():
        return None
    return root.call_id


class MCPTool(Tool):
    """A Tool whose parameter schema comes from an MCP server instead of handler introspection.

    The handler is a ``**kwargs`` passthrough that forwards the arguments to the
    MCP session, so ``params_model`` accepts anything; the schema the LLM sees is
    the server-declared JSON schema.
    """

    input_schema: dict[str, Any] = Field(default_factory=dict)
    """The JSON schema declared by the MCP server for this tool's arguments."""

    title: str | None = None
    """Human-readable title declared by the server (``Tool.title`` or ``annotations.title``)."""

    tool_annotations: dict[str, Any] | None = None
    """Server-declared ``ToolAnnotations`` (readOnlyHint, destructiveHint, ...) as a plain dict."""

    _project_service: bool = PrivateAttr(default=False)
    _on_select: Callable[["MCPTool"], None] | None = PrivateAttr(default=None)

    @override
    async def _resolve_input_params(self, input: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._on_select is not None:
            self._on_select(self)
        if self._project_service:
            # Capture the route before defaults, guardrails and approval. The caller's credential may
            # have changed since discovery. Only the fingerprint is kept on the span.
            span = get_run_context().current_span()
            _, _, fingerprint = MCPServer._project_target()
            span._binding = f"{getattr(span, '_binding', 'tool')}|project@{fingerprint}"
        return await super()._resolve_input_params(input)

    @override
    @computed_field
    @cached_property
    def params_model_schema(self) -> dict[str, Any]:
        """See base class."""
        schema = dict(self.input_schema)
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return schema


# How far _auth_identity looks into what an auth keeps, how many values it takes from there, and the largest set
# it reads (a set has no order every process agrees on: it is read whole, sorted, or not at all).
_AUTH_DEPTH = 4
_AUTH_VALUES = 64
_AUTH_SET = 256
# How many entries of a list it reads at most (in their order), and the largest mapping it reads (sorted).
_AUTH_SCAN = 4096
_PRIMITIVE_KEYS = (str, int, float, bool, bytes)


# Each auth object's identity, taken the first time it is seen (by id, with a weak reference that removes the
# entry when the auth goes): an auth keeps what it does as it runs (a digest's last challenge, an OAuth provider's
# tokens), which is not who it is. A new auth object is another identity.
_AUTH_IDENTITIES: dict[int, tuple[Any, tuple]] = {}


def _seen_auth_identity(auth: Any) -> tuple | None:
    """:func:`_auth_identity`, taken the first time this auth object is seen and kept for it."""
    if auth is None:
        return None
    entry = _AUTH_IDENTITIES.get(id(auth))
    if entry is not None and entry[0]() is auth:
        return entry[1]
    identity = _auth_identity(auth)
    try:
        ref = weakref.ref(auth, partial(_forget_auth_identity, id(auth)))
    except TypeError:  # not weakly referable: read each time
        return identity
    _AUTH_IDENTITIES[id(auth)] = (ref, identity)
    return identity


def _forget_auth_identity(auth_id: int, _ref: Any) -> None:
    _AUTH_IDENTITIES.pop(auth_id, None)


def _auth_identity(auth: Any) -> tuple | None:
    """Who an ``httpx.Auth`` reaches a server as (see ``MCPServer._provider_identity``).

    An auth that says so itself (a ``_provider_identity()`` of its own, as ``SnowflakeAuth`` has: what it was
    configured with, not what it resolved as it ran) is taken at its word. Any other: its class and the text it
    holds (a header, a token, a user and a password, a secret's value), also inside what it keeps (an object of
    its own, a dict, a list), at most ``_AUTH_DEPTH`` deep and ``_AUTH_VALUES`` values, in an order every process
    agrees on. Not its numbers: those are what it does as it runs (a digest's nonce count), not who it is. What
    cannot be read is left out (a proxy outside its context, a property that raises), and objects that answer
    attribute lookups themselves (proxies, lazy objects) are not looked into: a look would run their code.
    """
    if auth is None:
        return None
    own = _safe_get(type(auth), "_provider_identity")
    if callable(own):
        try:
            return (type(auth).__module__, type(auth).__qualname__, own(auth))
        except Exception:
            pass
    held: list[tuple[str, str]] = []
    _held_text(auth, "", 0, held, set())
    return (type(auth).__module__, type(auth).__qualname__, held)


def _safe_get(value: Any, name: str) -> Any:
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def _looked_into(value: Any) -> bool:
    """Whether the walk may read an object's attributes: not one that answers lookups itself (its own class chain
    defines ``__getattr__`` or another ``__getattribute__``; a metaclass's lookups are the class's, not its
    instances'). A pydantic model is read by its fields (:func:`_attributes`)."""
    if isinstance(value, BaseModel):
        return True
    mro = type(value).__mro__
    return not any(
        "__getattr__" in cls.__dict__ or ("__getattribute__" in cls.__dict__ and cls is not object) for cls in mro
    )


def _held_text(value: Any, path: str, depth: int, held: list[tuple[str, str]], seen: set[int]) -> None:
    if len(held) >= _AUTH_VALUES:
        return
    if isinstance(value, str):
        held.append((path, value))
        return
    if isinstance(value, bytes | bytearray):
        held.append((path, bytes(value).hex()))
        return
    if (
        depth >= _AUTH_DEPTH
        or value is None
        or isinstance(value, int | float | complex)
        or isinstance(
            value, type | types.ModuleType | types.FunctionType | types.MethodType | types.BuiltinFunctionType
        )
        or id(value) in seen
    ):
        return
    seen.add(id(value))
    try:
        if isinstance(value, Mapping):
            # Keys that are plain values name their entry (an object's key would name it by its address), in
            # sorted order: two equal mappings built in another order are one identity. A mapping too large to
            # sort cheaply is left out whole, which every process agrees on.
            if len(value) > _AUTH_SCAN:
                return
            items = sorted(
                ((f"{key!r}", item) for key, item in value.items() if isinstance(key, _PRIMITIVE_KEYS)),
                key=lambda entry: entry[0],
            )
        elif isinstance(value, list | tuple):
            items = ((str(index), item) for index, item in enumerate(itertools.islice(value, _AUTH_SCAN)))
        elif isinstance(value, set | frozenset):
            if len(value) > _AUTH_SET:
                return
            texts = sorted(
                item if isinstance(item, str) else bytes(item).hex()
                for item in value
                if isinstance(item, str | bytes | bytearray)
            )
            items = (("*", text) for text in texts)
        elif _looked_into(value):
            items = _attributes(value)
        else:
            return
        for name, item in items:
            if len(held) >= _AUTH_VALUES:
                return
            _held_text(item, f"{path}.{name}", depth + 1, held, seen)
    except Exception:
        return  # what cannot be read is left out


def _attributes(value: Any) -> list[tuple[str, Any]]:
    """An object's own attributes: its ``__dict__`` and its slots (a base class's too), each read on its own. A
    pydantic model's: its fields and extras only (its private attributes are what it does as it runs, and may be
    made per instance)."""
    if isinstance(value, BaseModel):
        try:
            fields = [(name, getattr(value, name)) for name in type(value).model_fields]
            return sorted(fields + list((value.__pydantic_extra__ or {}).items()), key=lambda entry: entry[0])
        except Exception:
            return []
    items = []
    try:
        own = vars(value)
    except Exception:
        own = {}
    items.extend(own.items())
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if not isinstance(slot, str) or slot in ("__dict__", "__weakref__") or slot in own:
                continue
            try:
                items.append((slot, getattr(value, slot)))
            except Exception:
                continue
    # By name: two equal objects whose attributes were set in another order are one identity.
    return sorted(items, key=lambda entry: entry[0])


class MCPServer(ToolSet):
    """A single MCP server connection that resolves its tools at runtime.

    Each MCPServer instance represents one MCP server. Configure the
    transport type and its required parameters:

        MCPServer(transport="stdio", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."])
        MCPServer(transport="http", url="https://api.timbal.ai/mcp")

    Protocol features wired into the run:

    - **Elicitation** (``elicitation=True``): a server calling ``elicit()`` mid
      tool call pauses the run exactly like :func:`timbal.state.suspend` — the
      run ends ``input_required`` with an ``InteractionEvent`` of kind
      ``"mcp_elicitation"``; resume with ``{interaction_id: value}`` and the tool
      is re-invoked with the answer. The server's tool must be idempotent up to
      the elicit point and its message deterministic for identical input.
    - **Approval** (``approval=``): gate tools through Timbal's approval flow
      based on the server's ``ToolAnnotations`` — client-side policy a server
      cannot skip.
    - **tools/list_changed**: marks the cached tool list stale; it is refreshed
      on the *next run*, never mid-run (a mid-run swap would bust the prompt cache).
    - **Logging**: server ``notifications/message`` land in structlog.
    - **Sampling** (``sampling_model=``): ``sampling/createMessage`` requests are
      served with the given Timbal model string.
    """

    name: str | None = None
    """Optional identifier for this server.

    When set, each resolved tool is exposed to the agent as
    ``{name}__{tool}`` so two servers that declare the same bare tool name
    don't collide in the agent's flat registry. The bare name is still used
    for ``session.call_tool``. Also used by codegen (``remove-tool --name``).
    """

    transport: Literal["stdio", "http"]

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    service: Literal["api"] | None = None
    """Resolve the project's API MCP endpoint with the current run's identity.

    ``MCPServer(transport="http", service="api")`` uses the same service routing
    as platform requests: local API port or deployed origin + /api/mcp. Each run
    gets its own connection, opened on its first call, reused by its other calls
    (and ``tools/list``), closed when the run ends; credentials and connections
    are never shared across runs. ``url`` and custom headers are not used in this
    mode. External MCP servers continue to use an explicit ``url``.
    """

    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    follow_redirects: bool = True

    auth: httpx.Auth | None = Field(default=None, exclude=True)
    """``httpx.Auth`` applied to every HTTP request, for credentials that rotate during a
    session (``headers`` are fixed at connect). E.g. ``SnowflakeAuth`` re-mints its
    key-pair JWT before the one-hour expiry and retries once on 401.

    The auth flow runs in the transport's owner task, which has an empty context (no
    ``RunContext``). If the object defines ``async prepare()``, it is awaited in the
    caller's context before every request; resolve anything identity-bound there."""

    timeout: float | None = DEFAULT_TIMEOUT_SECONDS
    """Seconds to wait for the server to answer a request on an established session
    (``tools/list``, ``tools/call``). Defaults to ``DEFAULT_TIMEOUT_SECONDS`` (10 minutes);
    ``None`` waits forever. Per-tool overrides go in ``tool_timeouts``. A dead transport, and
    an HTTP response stream that ends before its answer arrives, are detected independently
    of this and fail the call immediately. Does not cover connecting — see ``connect_timeout``."""

    tool_timeouts: dict[str, float | None] = Field(default_factory=dict)
    """Per-tool override of ``timeout`` for ``tools/call``, keyed by the server's bare tool
    name (``"codegen"``, not ``"timbal__codegen"``). ``None`` waits forever for that tool.
    One server usually mixes a few long-running tools with many that answer in
    milliseconds; this keeps the long bound on the tools that earn it."""

    connect_timeout: float | None = None
    """Seconds to wait for the transport to come up and ``initialize`` to complete. Kept
    separate from ``timeout`` because a stdio server's cold start (interpreter + imports)
    is routinely longer than a sensible per-request bound. ``None`` (default) waits forever."""

    elicitation: bool = True
    """Advertise the ``elicitation`` capability and bridge server ``elicit()`` calls to
    ``suspend()``. Set False to hide the capability (servers then must fail closed
    on tools that need confirmation)."""

    approval: Literal["destructive", "all"] | Callable[..., Any] | None = None
    """Route tools through the human-approval gate (``requires_approval``).

    - ``"destructive"``: tools whose annotations say destructive (``destructiveHint``
      not false and ``readOnlyHint`` not true). Unannotated tools are not gated.
    - ``"all"``: every tool.
    - callable ``(tool) -> bool``: receives the server's ``mcp.types.Tool`` once, at
      resolve time; return True to gate every call of that tool.
    - callable ``(tool, arguments) -> bool | dict | ApprovalPolicyDecision``: decided
      per call, with the LLM's arguments — for one tool that multiplexes subcommands
      (``codegen delete-workforce`` yes, ``codegen get-flow`` no). Same return contract
      as ``Runnable.requires_approval``; may be async.
    - ``None`` (default): no gating.
    """

    defer_loading: bool = False
    """Mark every tool of this server ``defer_loading``: the model finds them through tool
    search (``Agent.tool_search``) instead of carrying all their schemas on every call."""

    provenance: bool | None = None
    """Send the calling run's id and the tool span's call id in each ``tools/call``'s ``_meta``
    (``timbal.ai/run_id``, ``timbal.ai/call_id``), so the server can attribute what the call did
    to the exact span (monolith#565). Per-call ids cannot ride on HTTP headers: those are fixed
    per connection, which runs share. ``None`` (default): on for ``service="api"`` (the platform's
    own server) only, so third-party servers never see run ids.

    Also ``timbal.ai/parent_run_id`` and ``timbal.ai/session_id`` when known; for the platform's
    server only, ``timbal.ai/app_id`` (a JSON integer), ``timbal.ai/rev`` (``platform_config.subject``)
    and ``timbal.ai/path`` (the tool span's). A value the platform would refuse is left out, never
    sent, so a call never fails because of its provenance (see ``_claim_id``).

    Also W3C ``traceparent`` / ``tracestate``: the caller's active OpenTelemetry span when there is
    one; for the platform, otherwise the tool's span as ``OTelExporter`` exports it (see
    ``_trace_claims``). A third-party server that opts in (``True``) gets per-origin pseudonyms (HMAC,
    keyed by ``TIMBAL_PROVENANCE_SECRET`` or a per-process key) instead of our ids, and only an
    ambient trace context. It can correlate its own calls; our ids do not link them across servers
    (an ambient ``traceparent`` does, as any OpenTelemetry-instrumented request's headers would).
    Never any credential."""

    interruption_mode: InterruptionMode = "allow"
    """Barge-in policy copied onto every tool this server exposes.

    Same values as ``Tool.interruption_mode``. ``allow`` (default) leaves caller
    barge-in unchanged. A server that must finish a transfer or read back a
    confirmation sets ``disable_during_tool`` or ``disable_during_tool_and_turn``.
    """

    sampling_model: Any = None
    """Timbal model string (e.g. ``"anthropic/claude-haiku-4-5"``) or a ``TestModel`` used
    to answer the server's ``sampling/createMessage`` requests. ``None`` leaves sampling
    unsupported. Note the SDK answers server requests inline on the session's receive
    loop, so other traffic on this session waits while the LLM call runs."""

    _session: Any | None = PrivateAttr(default=None)
    # The per-run connection a ``service="api"`` server opens to the platform: it sends the platform's claims.
    _first_party: bool = PrivateAttr(default=False)
    _session_task: asyncio.Task | None = PrivateAttr(default=None)
    # The session's owner task, from the start of its handshake until the session is forgotten (a failed handshake,
    # close(), a reset, its owner ending): the one reference close() reads for it, closing it on its loop or refusing
    # when it is another's. Not one field for the handshake and another once published: a close() on another thread
    # could read the first before the publish and the second after the other was cleared, and close nothing.
    _owner_task: asyncio.Task | None = PrivateAttr(default=None)
    # Owner tasks a close() signalled to shut down and has not seen end (it was cut while waiting): the next close()
    # waits for them, its session refs being gone by then.
    _owners_closing: set[asyncio.Task] = PrivateAttr(default_factory=set)
    _session_closed: asyncio.Event | None = PrivateAttr(default=None)
    _http_transport_scope: anyio.CancelScope | None = PrivateAttr(default=None)
    _pending_session_check: _SessionCheck | None = PrivateAttr(default=None)
    _get_session_id: Callable[[], str | None] | None = PrivateAttr(default=None)
    _tools_cache: list[Runnable] | None = PrivateAttr(default=None)
    _tools_cache_run_id: str | None = PrivateAttr(default=None)
    _tools_stale: bool = PrivateAttr(default=False)
    _tools_changes: int = PrivateAttr(default=0)  # tools/list_changed notifications received
    _lock: asyncio.Lock | None = PrivateAttr(default=None)
    _tools_lock: asyncio.Lock | None = PrivateAttr(default=None)
    _inflight: dict[int, _InflightCall] = PrivateAttr(default_factory=dict)
    # service="api": a run's root call id -> that run's platform connection (see _project_connection).
    _run_connections: dict[str, "_RunConnection"] = PrivateAttr(default_factory=dict)
    # Closes of run connections still going (``close()`` waits for them), and those of each run's (its end waits).
    _close_tasks: set[asyncio.Task] = PrivateAttr(default_factory=set)
    _run_closes: dict[str, set[asyncio.Task]] = PrivateAttr(default_factory=dict)
    # Run connections whose close was cut or failed before the session had closed: out of the pool (no call reuses
    # them), closed again by the next close() on their loop, the end of their run, or once idle (_retry_unclosed).
    # By id(entry), taken with an atomic pop: close() on two threads may both forget those of a loop that closed.
    _unclosed: dict[int, tuple[str, "_RunConnection"]] = PrivateAttr(default_factory=dict)
    # Runs whose end hook is registered, with the run's loop: one hook per run, which finds the run's connection
    # when the run ends (a connection let go of earlier is not kept alive by it). The hook carries the loop itself.
    _run_hooked: dict[str, asyncio.AbstractEventLoop] = PrivateAttr(default_factory=dict)
    # Per run, its loop and its connections opened and not yet closed successfully: one more as a connection is pooled
    # (``_project_connection``), one less as its close returns (``_close_run_connection``), the key gone at none, and at
    # the run's own end, after which nothing reads it (``_end_run_here``). With the loop, a close() on any loop forgets
    # the count of a loop that has closed (``_take_run_connections``), as it does the rest of what that loop held: a
    # connection still in use when its loop closed is in no other record (review on #334). Written by the
    # run's loop alone (a closed loop's is forgotten from anywhere, ``_drop_run``). A run's end on another loop reads
    # it in one step (``_run_holds``): read collection by collection (the pool, the cut list, the close records), a
    # connection moving between two of them during the reads was found in neither (review on #334).
    _run_open: dict[str, tuple[asyncio.AbstractEventLoop, int]] = PrivateAttr(default_factory=dict)

    def _provider_identity(self) -> tuple:
        # Its name, where it is reached and who it is reached as (headers, env, auth: two tenants of one endpoint are
        # two backends). A server that keeps its name and moves to another endpoint is another backend, and a call
        # that paused on the first one is not run on the second on the answer given then. Kept as a digest (the
        # agent's _provider_key): the credentials among these are never stored. A rotated token changes it too, and
        # a call paused before is then decided on again.
        if self.service is not None:
            _, _, fingerprint = self._project_target()
            return ("mcp", self.name, self.transport, self.service, fingerprint)
        configured = self._configured_identity()
        principal = _safe_get(self.auth, "_prepared_principal")
        return (*configured, principal) if isinstance(principal, tuple) else configured

    def _previous_provider_identity(self) -> tuple | None:
        # Configuration alone cannot authorize a call against a newly identified route or account.
        if self.service is not None or isinstance(_safe_get(self.auth, "_prepared_principal"), tuple):
            return self._configured_identity()
        return None

    def _configured_identity(self) -> tuple:
        return (
            "mcp",
            self.name,
            self.transport,
            self.service,
            self.url,
            self.command,
            tuple(self.args),
            sorted(self.headers.items()),
            sorted(self.env.items()),
            # Who it reaches the server as: read the first time this auth object is seen (what an auth keeps as it
            # runs, a challenge or a token it refreshed, is not who it is); a new auth object is another identity.
            _seen_auth_identity(self.auth),
        )

    def __copy__(self) -> Self:
        with _CLAIM_LOCK:
            claim = _CLAIMS.get(id(self))
            copied = super().__copy__()
            if claim is not None:
                # Still unowned, but discoverable by the fork hook before its first use.
                _register_claim(copied).locks_ref = claim.locks_ref
            return copied

    @contextlib.contextmanager
    def _using(self) -> Iterator[None]:
        """Count a task of the owning loop that takes one of the server's locks, from before it waits for the lock to
        after it lets go of it (``_Claim.using``): a connect, a tools listing, a session reset; close() is not counted.
        Always finish on the original claim, including when another thread collects an abandoned coroutine."""
        loop = asyncio.get_running_loop()
        claim = _CLAIMS.get(id(self))
        counted = claim is not None and claim.owner is loop
        if counted:
            claim.using += 1
        try:
            yield
        finally:
            if counted:
                claim.using -= 1

    def _get_lock(self) -> asyncio.Lock:
        """Session lock: guards open/reset/close of the transport."""
        # Lazily create so model construction doesn't require a running loop.
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _get_tools_lock(self) -> asyncio.Lock:
        """Tool-cache lock: one ``tools/list`` per refresh. Always taken *before* the session lock."""
        if self._tools_lock is None:
            self._tools_lock = asyncio.Lock()
        return self._tools_lock

    @property
    def _owner_loop(self) -> asyncio.AbstractEventLoop | None:
        """The event loop the server's own session, locks and tool cache belong to (``_Claim.owner``), if any."""
        claim = _CLAIMS.get(id(self))
        return None if claim is None else claim.owner

    @property
    def _locks_loop(self) -> asyncio.AbstractEventLoop | None:
        claim = _CLAIMS.get(id(self))
        return None if claim is None else claim.locks

    @property
    def _preparing(self) -> int:
        claim = _CLAIMS.get(id(self))
        return 0 if claim is None else claim.preparing

    def _claim(self, what: str) -> None:
        """Claim the server's own session, locks and tool cache for the running event loop, before anything of them
        can suspend: they belong to one loop at a time, from its first use there until close() finishes there or that
        loop closes. On that loop this is one identity check. Another loop's use meanwhile is refused at once (#340):
        the session's owner task, its anyio streams and its locks are bound to its loop, and a call from another
        loop's thread worked only by luck. A loop that has closed is taken over, its session forgotten; the locks are
        made anew for a loop they were not made for (#349: an asyncio lock contended once is bound to its loop)."""
        loop = asyncio.get_running_loop()
        claim = _CLAIMS.get(id(self))  # (a dict read: a pydantic private attribute costs about 0.8 us, every call)
        if claim is not None and (owner := claim.owner_ref) is not None and owner() is loop:
            return
        ended = self._claim_here(loop, what)
        if ended is not None:
            self._read_owner_error(ended)  # (logged, so once no lock is held)

    def _claim_here(self, loop: asyncio.AbstractEventLoop, what: str) -> asyncio.Task | None:
        """``_claim``'s step under ``_CLAIM_LOCK``. Returns the owner of a loop that closed, when it has ended, for its
        error to be read once the lock is let go of."""
        ended = None
        with _CLAIM_LOCK:
            claim = _CLAIMS.get(id(self))
            if claim is None:  # (registered before it is set: a fork between the two finds it, to let go of it)
                claim = _register_claim(self)
            owner = claim.owner
            if owner is not loop:
                if owner is None and (stray := self._owner_task) is not None and stray.get_loop() is not loop:
                    # A session it holds unclaimed: a copy's, or one set by hand. Still running, it is that loop's; ended,
                    # nothing of it is live, and it is forgotten (review: a copy of a closed server stayed refused).
                    if stray.done() and not stray.get_loop().is_closed():
                        self._forget_session(stray)  # (its own loop reads its error, in its done callback)
                    else:
                        owner = stray.get_loop()  # (taken over when that loop has closed, its error read)
                if owner is not None and not owner.is_closed():
                    raise RuntimeError(_IN_USE_ELSEWHERE.format(label=self._label, what=what))
                if owner is not None:
                    ended = self._take_over(owner)
                if claim.owner_ref is not None:
                    # Includes an owner whose weak reference expired. Late finalizers keep the old counters.
                    claim = _CLAIMS[id(self)] = _Claim(claim.ref)
                claim.owner = loop
                if claim.locks is not loop:
                    # A shallow copy on this loop shares both locks, even before the first tool listing.
                    self._lock, self._tools_lock = asyncio.Lock(), asyncio.Lock()
                    claim.locks = loop
        return ended

    def _take_over(self, gone: asyncio.AbstractEventLoop) -> asyncio.Task | None:
        """What a loop that has closed held went with it (under ``_CLAIM_LOCK``): its session's references and its
        owners still shutting down are forgotten. Returns its owner when it has ended, for its error to be read."""
        task = self._owner_task
        ended = None
        if task is not None and task.get_loop() is gone:
            self._forget_session(task)
            ended = task if task.done() else None
        for closing in list(self._owners_closing):
            if closing.get_loop() is gone:
                self._owners_closing.discard(closing)
        return ended

    def _release(self, loop: asyncio.AbstractEventLoop) -> None:
        """At the end of a close() on the owning loop: another loop may claim the server once nothing of it is left
        here, no session nor owner shutting down (a call that reconnected during the close keeps it here), and no lock
        held or waited for (a call there would go on with the lock it waits for while the new owner made fresh ones,
        opening a session beside the other's: review). The loop and the locks are let go of with it: kept, a closed
        server no longer copied or pickled (review)."""
        claim = _CLAIMS.get(id(self))
        if claim is None or claim.owner is not loop:
            return
        closing = any(not task.done() and task.get_loop() is loop for task in list(self._owners_closing))
        in_use = claim.preparing > 0 or _in_use(self._lock) or _in_use(self._tools_lock)
        if self._owner_task is not None or closing or in_use:
            return
        with _CLAIM_LOCK:
            if claim.owner is loop:
                claim.owner = claim.locks = None
                self._lock = self._tools_lock = None

    def _forget_claim(self) -> None:
        """A forked child's copy lets go of the parent's claim, session and locks (``_forget_claims_in_child``)."""
        self._forget_session()
        self._owner_task = None
        self._owners_closing = set()
        self._lock = self._tools_lock = None
        claim = _CLAIMS[id(self)]
        _CLAIMS[id(self)] = _Claim(claim.ref)

    @property
    def _label(self) -> str:
        return self.name or self.url or self.command or self.transport

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> "MCPServer":
        if self.service is not None:
            if self.transport != "http" or self.url is not None or self.headers or self.auth is not None:
                raise ValueError("service='api' requires HTTP transport without url, headers or auth")
        if self.transport == "stdio":
            if not self.command:
                raise ValueError("'command' is required for stdio transport")
        elif self.transport == "http":
            if not self.url and self.service is None:
                raise ValueError("'url' is required for http transport unless service='api'")
        return self

    @staticmethod
    def _project_target() -> tuple[str, dict[str, str], str]:
        from ..platform.utils import _resolve_url_and_headers

        url, headers = _resolve_url_and_headers("api", "mcp", {})
        fingerprint = hashlib.sha256(json.dumps([url, sorted(headers.items())]).encode()).hexdigest()
        return url, headers, fingerprint

    def _new_project_server(self, url: str, headers: dict[str, str]) -> "MCPServer":
        server = MCPServer(
            name=self.name,
            transport="http",
            url=url,
            headers=headers,
            follow_redirects=self.follow_redirects,
            timeout=self.timeout,
            tool_timeouts=self.tool_timeouts,
            connect_timeout=self.connect_timeout,
            elicitation=self.elicitation,
            sampling_model=self.sampling_model,
            provenance=self._sends_provenance(),
        )
        server._first_party = True
        return server

    @asynccontextmanager
    async def _project_connection(self, *, handler: Any = None):
        """The platform connection of the calling run: opened on its first call, reused by the rest, closed when
        the run ends, or ``_RUN_CONNECTION_IDLE_S`` after a call when no other follows (between two calls of a run,
        or for background children that outlive it). Never shared across runs: the platform takes each call's
        principal and party from this connection's credential (monolith#565), so another run on it would act as
        the wrong caller. A run whose credential changes (a refreshed token) gets a new connection. A call outside
        a run that goes on, or on another loop than the run's (``_run_connection_key``), opens and closes its own."""
        # Read before resolving: the resolver creates and sets a run context when there is none.
        run_context = get_run_context()
        key = _run_connection_key(run_context)
        # Resolve BEFORE opening the transport's fresh-context owner task. It
        # must inherit the caller's identity, never a process service secret.
        url, headers, fingerprint = self._project_target()
        if handler is not None and run_context is not None:
            call_id = get_call_id()
            span = run_context._trace.get(call_id) if call_id else None
            if span is not None and getattr(span.runnable, "handler", None) is handler:
                # Direct handler calls route as their current caller. A runnable invocation has
                # already bound its gate to a route, which a pre-hook could have changed since.
                if not getattr(span, "_binding", "").endswith(f"|project@{fingerprint}"):
                    raise ValueError("The project MCP endpoint or caller changed during this tool call. Call it again.")
        if key is None:
            server = self._new_project_server(url, headers)
            try:
                yield server
            finally:
                await server.close()
            return
        entry = self._run_connections.get(key)
        if entry is not None and entry.fingerprint != fingerprint:
            self._retire_run_connection(key)
            entry = None
        if entry is None:
            entry = _RunConnection(self._new_project_server(url, headers), fingerprint, asyncio.get_running_loop())
            _, opened = self._run_open.get(key, (None, 0))
            self._run_open[key] = (entry.loop, opened + 1)  # before it is pooled, and before the hook
            self._run_connections[key] = entry
            if key not in self._run_hooked:
                # The hook carries the run's loop: another loop may end the run as soon as on_end has accepted it, so
                # nothing it needs may be written after. The record is made first for the same reason, and taken back
                # if on_end refuses (the run's root has ended, a background child's call: the idle close closes it).
                self._run_hooked[key] = entry.loop
                if not run_context.on_end(functools.partial(self._run_ended, key, entry.loop)):
                    self._run_hooked.pop(key, None)
        entry.users += 1
        entry.cancel_idle()
        try:
            yield entry.server
        finally:
            entry.users -= 1
            if entry.users == 0:
                if entry.ended or self._run_connections.get(key) is not entry:
                    # Its run ended, or it was replaced or let go of: closed now, as a call outside a run closes.
                    task = self._retire_run_connection(key, entry)
                    if task is not None:
                        await _wait_closed(task)
                else:
                    entry.idle = asyncio.get_running_loop().call_later(
                        _RUN_CONNECTION_IDLE_S, self._retire_run_connection, key, entry
                    )

    async def _wait_loop_closes(self) -> None:
        """Wait for every close of this loop still going. Shielded: a cut of this wait must not cut the closes, which
        would leave sessions open with nothing left to close them (one cut anyway is kept, ``_close_done``)."""
        loop = asyncio.get_running_loop()
        # A copy first: another loop's thread adds and drops its own closes (iterating the set itself can raise).
        closing = [task for task in list(self._close_tasks) if task.get_loop() is loop]
        if closing:
            await asyncio.shield(asyncio.gather(*closing, return_exceptions=True))

    def _run_ended(self, key: str, owner: asyncio.AbstractEventLoop) -> Awaitable[None] | None:
        """The run's end hook (one per run): its connection is let go of, and the run waits for every close of its
        connections still going, earlier ones included, so they are closed before the run returns (a loop that
        ends with the run, as under ``asyncio.run``, would cancel a close left to the background). One still in
        use is closed by its last user.

        Only on the run's loop, which owns the sessions. A run's loop that has closed took them with it: they are
        forgotten. Another loop (a stream closed from there) closes nothing: ``RuntimeError``, which the run logs
        (``run_end_hook_failed``); its connections are closed by their idle close (a cut one's too, ``_retry_unclosed``)
        or a ``close()`` on their loop. With nothing of the run's left to close (a ``close()`` on its loop closed it
        all), there is nothing to refuse: it returns (review on #334). ``owner``: the run's loop, bound when the hook
        was registered."""
        self._run_hooked.pop(key, None)  # the hook runs once, whatever it finds
        loop = asyncio.get_running_loop()
        if owner is loop:
            return self._end_run_here(key)
        if owner.is_closed():
            self._drop_run(key)
            return None
        if not self._run_holds(key):
            return None
        raise RuntimeError(
            f"MCP server {self._label!r}: the platform connection of a run that ended belongs to another event loop "
            "than the one ending the run, so it was not closed here. It closes on its own loop once idle "
            f"({_RUN_CONNECTION_IDLE_S:g} s after its last call or a close that failed). {_CLOSE_ON_OWNER}"
        )

    def _run_holds(self, key: str) -> bool:
        """Whether the run ``key`` has a connection still open: one opened and not closed successfully (``_run_open``),
        pooled, in use, cut, or with a close going or ended cut or failed before ``_close_done`` recorded it (its
        loop may be paused there). One read, from another loop's thread: nothing a step of the run's loop does can
        make it miss one. What that loop opens after the read (a background child calling once the run has ended)
        is closed by its idle close."""
        counted = self._run_open.get(key)
        return counted is not None and counted[1] > 0

    def _end_run_here(self, key: str) -> Awaitable[None] | None:
        self._run_open.pop(key, None)  # read only by the run's end, which runs once: none left behind
        entry = self._run_connections.get(key)
        if entry is not None:
            entry.ended = True
            self._retire_run_connection(key, entry)
        for ident, (kept_key, _) in list(self._unclosed.items()):
            if kept_key == key and (pair := self._unclosed.pop(ident, None)) is not None:
                self._retire_run_connection(*pair)
        closes = self._run_closes.pop(key, None)
        return _wait_all_closed(closes, self._label, _RUN_END_CLOSE_S) if closes else None

    def _retire_run_connection(self, key: str, entry: "_RunConnection | None" = None) -> asyncio.Task | None:
        """Forget a run's connection and, if nothing uses it, start closing it (``close()`` waits for the close;
        a caller that can wait gets the task). One still in use is closed by its last user."""
        if entry is None:
            entry = self._run_connections.get(key)
        if entry is None:
            return None
        self._unpool(key, entry)
        entry.cancel_idle()
        if entry.users:
            entry.ended = True
            return None
        if entry.close_task is None:
            entry.close_task = task = asyncio.get_running_loop().create_task(self._close_run_connection(key, entry))
            self._close_tasks.add(task)
            self._run_closes.setdefault(key, set()).add(task)
            task.add_done_callback(functools.partial(self._close_done, key, entry))
            task.add_done_callback(_log_close_failure)
        return entry.close_task

    # A run's connections and close records are written by the run's loop alone (a run is keyed to its loop,
    # ``_run_connection_key``), except those of a loop that has closed, which close() on any thread forgets: the
    # writes below are single dict operations that tolerate a second taker, no check-then-delete.

    def _unpool(self, key: str, entry: "_RunConnection") -> None:
        """Take ``entry`` out of the pool if it is still the one under ``key`` (a replacement is never removed)."""
        if self._run_connections.get(key) is entry:
            self._run_connections.pop(key, None)

    def _drop_run(self, key: str) -> None:
        """Forget everything of the run ``key`` (its loop closed, taking its sessions): its connection, its closes,
        and its cut connections, which hold their credential headers."""
        self._run_connections.pop(key, None)
        self._run_closes.pop(key, None)
        self._run_open.pop(key, None)
        for ident, (kept_key, _) in list(self._unclosed.items()):
            if kept_key == key:
                self._unclosed.pop(ident, None)

    def _forget_close(self, task: asyncio.Task) -> None:
        """Drop a close (its loop closed) from both collections, ``_close_done``'s callback never having run."""
        self._close_tasks.discard(task)
        for key in [key for key, closes in list(self._run_closes.items()) if task in closes]:
            self._discard_close(key, task)

    def _discard_close(self, key: str, task: asyncio.Task) -> None:
        """Take ``task`` off the run ``key``'s close records, and the record once empty."""
        closes = self._run_closes.get(key)
        if closes is None:
            return
        closes.discard(task)
        if not closes and self._run_closes.get(key) is closes:
            self._run_closes.pop(key, None)

    def _close_done(self, key: str, entry: "_RunConnection", task: asyncio.Task) -> None:
        self._close_tasks.discard(task)
        self._discard_close(key, task)
        if (task.cancelled() or task.exception() is not None) and not task.get_loop().is_closed():
            # Cut, or failed (the server's close() raised: what it could not close is still open), before the session
            # had closed: it may still be open. Kept out of the pool (a later call of the run must not reuse it and
            # open a second session on its server) for the next close() or end of the run, and closed again once
            # idle, as a pooled one is: a run's end on another loop is refused and closes nothing of it.
            entry.close_task = None
            entry.ended = True
            self._unclosed[id(entry)] = (key, entry)
            entry.cancel_idle()
            entry.idle = task.get_loop().call_later(_RUN_CONNECTION_IDLE_S, self._retry_unclosed, key, entry)

    async def _close_run_connection(self, key: str, entry: "_RunConnection") -> None:
        """A run connection's close: counted closed (``_run_open``) in the step its close returns, before the task
        ends. Counted in ``_close_done`` instead, a run's end read on another loop while the run's loop paused before
        that callback took a closed connection for an open one (review on #334). A cut or failed close is not
        counted: the session may still be open."""
        await entry.server.close()
        self._closed_one(key)

    def _closed_one(self, key: str) -> None:
        """One of the run ``key``'s connections closed (``_run_open``)."""
        counted = self._run_open.get(key)
        if counted is None:
            return  # dropped at the run's end, or with its loop
        loop, opened = counted
        if opened > 1:
            self._run_open[key] = (loop, opened - 1)
        else:
            self._run_open.pop(key, None)

    def _retry_unclosed(self, key: str, entry: "_RunConnection") -> None:
        """A cut connection's idle close, on its loop: closed again unless a close() or its run's end took it first
        (they cancel this when they do)."""
        entry.idle = None
        if self._unclosed.pop(id(entry), None) is not None:
            self._retire_run_connection(key, entry)

    # ------------------------------------------------------------------ session

    def _client_session(self, read: Any, write: Any) -> ClientSession:
        return ClientSession(
            read,
            write,
            elicitation_callback=self._on_elicitation if self.elicitation else None,
            sampling_callback=self._on_sampling if self.sampling_model else None,
            logging_callback=self._on_log,
            message_handler=self._on_message,
        )

    async def _handshake(self, session: ClientSession) -> None:
        """The server's ``initialize``, its end noted on the connect (``_Connecting.stage``: the owner then closes the
        transport, or is about to, which the deadline of a cut HTTP connect leaves uncut; ``_stop_at_deadline``).

        stdio: cut when the opener lets go of the connect (its caller cut: ``closed`` set). A handshake looked at
        nothing else, and the opener only sets ``closed``, so a connect cut in its handshake waited for the server's
        answer, and one cut twice left the owner and its subprocess running for close() to wait on (#331). Cut here,
        the request alone is cancelled (in a task of its own) and ``_HandshakeCut`` leaves the transport's ``async
        with`` the usual way: its shutdown runs uncut (stdin closed, the process given 2 s, then terminated). A cancel
        of the owner task would not leave it uncut once its teardown has begun (a failed handshake, a
        ``connect_timeout``): anyio's process close then waits for the server to exit, which one that ignores stdin
        closing never does (review of the fix for #331).

        HTTP: not cut. The answer carries the session id, which the transport needs to close the server's session on
        its way out (``DELETE``); cut before it came, that session stayed open on the server (review on #345). A cut
        HTTP connect waits for the answer for what is left of ``connect_timeout`` (``_open_session``), and without one
        for as long as it takes, as before."""
        connecting = _CONNECTING.get()
        if connecting is None:
            await session.initialize()
            return
        try:
            if self.transport != "stdio":
                await session.initialize()
                return
            initializing = asyncio.ensure_future(session.initialize())
            closed = asyncio.ensure_future(connecting.closed.wait())
            try:
                await asyncio.wait({initializing, closed}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                closed.cancel()
                if not initializing.done():
                    initializing.cancel()
                    await asyncio.wait({initializing})
            if initializing.cancelled():
                raise _HandshakeCut
            initializing.result()  # the handshake's own error, if any
        finally:
            connecting.stage = "ended"

    @asynccontextmanager
    async def _connect_stdio(self):
        assert self.command is not None
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env if self.env else None,
        )
        async with stdio_client(server_params) as (read, write):
            # Before any await: in the SDK's stdio_client nothing awaits between the process start and here, so a
            # connect still noted "starting" is in that start, with no shutdown of the process to cut.
            _note_up()
            async with self._client_session(read, write) as session:
                stop_lookup = _keep_tool_results(session)
                try:
                    await self._handshake(session)
                    logger.info("Connected to MCP server via stdio", command=self.command)
                    yield session
                finally:
                    if stop_lookup is not None:
                        stop_lookup()

    def _http_timeout(self) -> httpx.Timeout:
        """httpx timeouts for the streamable HTTP transport.

        A bare ``httpx.AsyncClient()`` applies its 5-second default to *reads*, and a
        ``tools/call`` answer arrives as the first bytes of a POST's SSE stream — so any
        tool that ran longer than 5s tripped ``ReadTimeout`` inside the SDK's SSE reader,
        which logs it at debug and returns without failing the pending request. The
        transport stayed up, the owner task stayed alive, and the call hung forever
        (Composer bootstrap on ``codegen test``, 2026-09-07). Reads are unbounded here:
        the wall-clock bound on a request is ``timeout`` in ``_request``, and the
        standalone GET stream for server notifications idles by design. Connect stays
        bounded so a black-holed host does not wedge the handshake even with
        ``connect_timeout=None``.
        """
        connect = self.connect_timeout if self.connect_timeout is not None else 30.0
        return httpx.Timeout(connect=connect, read=None, write=30.0, pool=30.0)

    @asynccontextmanager
    async def _connect_http(self):
        assert self.url is not None
        async with httpx.AsyncClient(
            headers=self.headers if self.headers else None,
            auth=self.auth,
            timeout=self._http_timeout(),
            follow_redirects=self.follow_redirects,
            event_hooks={"request": [_note_request_sent], "response": [_note_response_headers]},  # _fail_unanswered
        ) as http_client:
            _note_posts(http_client)  # _fail_unanswered
            with anyio.CancelScope() as transport_scope:
                async with streamable_http_client(self.url, http_client=http_client) as (read, write, get_session_id):
                    _note_up()
                    requests = _fail_unanswered(get_session_id)  # before any request goes out
                    async with self._client_session(read, write) as session:
                        _end_with_callers(session, requests)
                        stop_lookup = _keep_tool_results(session)
                        await self._handshake(session)  # not cut: its answer carries the session id
                        self._get_session_id = get_session_id
                        logger.info("Connected to MCP server via http", url=self.url)
                        if self._stateless_http() and (self.elicitation or self.sampling_model):
                            logger.warning(
                                "MCP server is stateless (no Mcp-Session-Id): it cannot receive answers to "
                                "server-initiated requests (elicitation, sampling) on this protocol version. "
                                "Tools that use them will fail fast instead of hanging; use approval= for "
                                "confirmations or wait for MRTR (2026-07-28).",
                                server=self.name,
                                url=self.url,
                            )
                        self._http_transport_scope = transport_scope
                        try:
                            yield session
                        finally:
                            if stop_lookup is not None:
                                stop_lookup()
                            if self._http_transport_scope is transport_scope:
                                self._http_transport_scope = None

    def _stateless_http(self) -> bool:
        """An HTTP server that issued no ``Mcp-Session-Id`` treats every POST as independent,
        so our reply to a server-initiated request lands on a transport that has no idea
        who asked. The server's ``elicit()`` / ``create_message()`` then waits forever."""
        return self.transport == "http" and self._get_session_id is not None and self._get_session_id() is None

    def _calls_on(self, session: Any) -> list["_InflightCall"]:
        """The calls a server request arriving on ``session`` can be about: those whose request went out there and
        that have not ended (``_InflightCall.session``; one whose answer came back counts until ``_end_call``, as on
        ``main``). Not a call still waiting to send, which may have outlived a ``close()``
        (``_drop_caches`` keeps its record), nor one on another session; counted, either would make the call that
        asked look ambiguous, its question answered ``cancel`` (review on #334). A call on any loop counts, as long
        as its request went out on this session."""
        return [call for call in list(self._inflight.values()) if call.session is session]

    def _abort_inflight_for_stateless(self, calls: list["_InflightCall"], kind: str) -> None:
        """Fail every in-flight call fast: the server is blocked on an answer it can never get. Each call's ``abort``
        future is completed on the call's own loop: this runs on the session's receive loop, a call sent on the
        session may be on another one, and a future is not thread-safe (completed from here, asyncio's debug check
        refused it, and a loop not in debug could miss the wake-up, the call waiting for its timeout; Bugbot on #334).
        A call whose loop has closed died with it."""
        here = asyncio.get_running_loop()
        for call in calls:
            error = RuntimeError(
                f"MCP server '{self._label}' asked the client for {kind} during '{call.tool_name}', "
                "but the server is stateless (no Mcp-Session-Id) so the answer cannot be delivered "
                "and the call would never complete. Use approval= for confirmations, or a "
                "sessionful server."
            )
            owner = call.abort.get_loop()
            if owner is here:
                _fail_future(call.abort, error)
            elif not owner.is_closed():
                with contextlib.suppress(RuntimeError):  # it closed meanwhile: the call went with it
                    owner.call_soon_threadsafe(_fail_future, call.abort, error)

    async def _run_session(self, ready: asyncio.Future, closed: asyncio.Event) -> None:
        """Own the transport for its whole life.

        The SDK transports and ``ClientSession`` are anyio task groups / cancel
        scopes, which must be entered and exited by the *same* task, in LIFO
        order. Splitting ``__aenter__``/``__aexit__`` across whatever tasks happen
        to call ``_connect()``/``close()`` breaks as soon as two servers are opened
        in one task and closed in the other order, or closed from another task.
        Running the whole ``async with`` here makes ``close()`` order-independent.
        """
        connect = self._connect_stdio() if self.transport == "stdio" else self._connect_http()
        try:
            async with connect as session:
                if not ready.done():
                    ready.set_result(session)
                await closed.wait()
        except BaseException as e:
            if _only_cut(e):  # the opener let go of it: its transport is closed, nothing to report
                if not ready.done():
                    ready.cancel()
                return
            if not ready.done():
                # Connect failed: hand the error to the opener and end quietly.
                if isinstance(e, asyncio.CancelledError):
                    ready.cancel()
                else:
                    # The raw failure is an anyio ExceptionGroup whose str() is
                    # "unhandled errors in a TaskGroup" — useless to the LLM and to logs.
                    wrapped = ConnectionError(f"MCP server '{self._label}' failed to connect: {_describe_error(e)}")
                    wrapped.__cause__ = e
                    ready.set_exception(wrapped)
                return
            if ready.cancelled() and _is_failure(e):
                # The connect failed after its opener let go of it (a refused handshake, then a cut): nobody waits for
                # this error, which asyncio would otherwise log as never retrieved.
                logger.debug(
                    "MCP connect failed after its caller let go of it", server=self.name, error=_describe_error(e)
                )
                return
            raise

    def _forget_session(self, owner: asyncio.Task | None = None) -> None:
        """Drop references to the current session without closing anything (the owner is already done, or its
        shutdown is the caller's, which recorded it in ``_owners_closing`` first). ``owner``: the owner task let go
        of, when it is not the published session's (a handshake on a loop that closed). The owner reference goes
        only if it is that one: a handshake started since keeps its own."""
        owner = owner or self._session_task
        self._session = None
        self._session_task = None
        self._session_closed = None
        self._http_transport_scope = None
        self._pending_session_check = None
        self._get_session_id = None
        if owner is not None and self._owner_task is owner:
            self._owner_task = None

    def _on_session_task_done(self, task: asyncio.Task) -> None:
        """Forget a session whose owner task ended on its own (transport died).

        Retrieves the exception so asyncio does not log it as never-retrieved,
        and resets ``_session`` so the next ``_connect()`` reopens the transport.
        The tool cache stays valid: tool handlers reconnect through ``self``.
        """
        if task is not self._session_task:
            return
        error = None if task.cancelled() else task.exception()
        if self._session_closed is not None and self._session_closed.is_set():
            return  # close() / _reset_session() drive the state reset on that path
        logger.warning(
            "MCP session ended unexpectedly; reconnecting on next use",
            server=self.name,
            error=_describe_error(error) if error else None,
        )
        self._forget_session()

    async def _shutdown_owner(self, task: asyncio.Task, closed: asyncio.Event) -> None:
        closed.set()
        # wait() rather than await: the owner task's own cancellation must not
        # surface here as if the caller itself had been cancelled.
        await asyncio.wait({task})
        self._read_owner_error(task)

    def _read_owner_error(self, task: asyncio.Task) -> None:
        """Read a finished owner task's error, which close() reports (and asyncio would otherwise log as never
        retrieved)."""
        error = None if task.cancelled() else task.exception()
        if error is not None:
            logger.error("Error closing MCP connection", server=self.name, error=_describe_error(error))

    def _bound_http_teardown(self, timeout: float | None) -> None:
        # httpx closes outside this scope even if the SDK's DELETE reaches its deadline.
        if self._http_transport_scope is not None:
            grace = _RESET_DELETE_TIMEOUT_S if timeout is None else min(timeout, _RESET_DELETE_TIMEOUT_S)
            self._http_transport_scope.deadline = anyio.current_time() + grace

    async def _reset_session(self, task: asyncio.Task | None, timeout: float | None = None) -> None:
        """Tear down the session owned by ``task`` (if it is still current) so the next ``_connect()`` reopens.

        A close already in progress owns the old transport and may be waiting for its DELETE.
        """
        if task is None or self._session_task is not task:
            return
        with self._using():
            async with self._get_lock():
                if self._session_task is not task:
                    return  # somebody else already replaced or dropped it
                closed = self._session_closed
                self._bound_http_teardown(timeout)
                self._owners_closing.add(task)  # before the refs go, as in close()
                task.add_done_callback(self._owners_closing.discard)
                self._forget_session()
                if closed is not None:
                    await self._shutdown_owner(task, closed)

    async def _open_session(self) -> ClientSession:
        """Open the transport in its own owner task. Caller must hold ``_get_lock()`` and check ``_session`` first."""
        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        closed = asyncio.Event()
        # A fresh context: the owner task (and the SDK receive loop inside it) must not
        # pin the opener's RunContext for the life of the connection. Callbacks find
        # the current run through ``_inflight``, not contextvars. It carries the connect
        # alone (``_Connecting``: ``closed``, which a stdio handshake watches, and how far
        # the connect got).
        connecting = _Connecting(closed)
        context = contextvars.Context()
        context.run(_CONNECTING.set, connecting)
        task = loop.create_task(
            self._run_session(ready, closed),
            name=f"mcp-session:{self.name or self.transport}",
            context=context,
        )
        self._owner_task = task
        deadline = None if self.connect_timeout is None else loop.time() + self.connect_timeout
        try:
            if self.connect_timeout is not None:
                done, _ = await asyncio.wait({ready}, timeout=self.connect_timeout)
                if not done:
                    # The owner is still starting the transport, in its handshake, or closing a transport whose
                    # handshake failed; only stopping it ends that (_stop_handshake).
                    self._stop_handshake(task, connecting)
                    await asyncio.wait({task})
                    raise ConnectionError(
                        f"MCP server '{self._label}' failed to connect: timed out after {self.connect_timeout}s"
                    )
            session = await ready
        except BaseException as raised:
            closed.set()
            if not (ready.done() and not ready.cancelled() and ready.exception() is raised):
                # Unless it is the error this opener raised: read what the owner sets on ready, now or later (a cut of
                # the connect_timeout wait leaves ready to the owner), also when the wait below is cut too (review on
                # #345).
                ready.add_done_callback(self._read_after_caller_left)
            if deadline is not None and self.transport != "stdio" and not task.done():
                # HTTP's handshake is not cut (_handshake): the caller let go of it, but the owner waits for the
                # answer no longer than connect_timeout would have (_stop_at_deadline). Armed on the loop, so a second
                # cut of the wait below cannot skip it, and disarmed when the owner ends (review on #345).
                stop = loop.call_at(deadline, self._stop_at_deadline, task, connecting)
                task.add_done_callback(lambda _task: stop.cancel())
            try:
                await asyncio.wait({task})
            finally:  # also when this wait is cut too (a connect cancelled twice)
                if not task.done():  # signalled and still shutting down: the next close() waits for it
                    self._owners_closing.add(task)
                    task.add_done_callback(self._owners_closing.discard)
                if self._owner_task is task:
                    self._owner_task = None
            raise
        # The owner reference stays as it was: the same task from the handshake on.
        self._session = session
        self._session_task = task
        self._session_closed = closed
        task.add_done_callback(self._on_session_task_done)
        return session

    def _stop_handshake(self, task: asyncio.Task, connecting: _Connecting) -> None:
        """Stop a connect at its ``connect_timeout``. stdio: while its process starts (``_Connecting.stage``), the owner
        is cancelled, as before: there is no shutdown to cut yet. From then on ``closed`` alone, which cuts the
        handshake (``_handshake``) and leaves the SDK's shutdown to run uncut. Cancelling the owner there landed in
        that shutdown when it had begun (a refused handshake, or a transport that failed before its handshake), and
        anyio's process close then waited for a server that ignores stdin closing (review on #345). HTTP: the owner is
        cancelled, as before, also when it is closing a transport whose handshake failed: that teardown, the server's
        session included (``DELETE``, which has no read timeout), has no bound of its own. The cancel then cuts that
        ``DELETE`` and leaves the server's session open, as on ``main``, where a cut connect's deadline
        (``_stop_at_deadline``) leaves it uncut."""
        connecting.closed.set()
        if self.transport != "stdio" or connecting.stage == "starting":
            task.cancel()

    def _stop_at_deadline(self, task: asyncio.Task, connecting: _Connecting) -> None:
        """The ``connect_timeout`` deadline of an HTTP connect whose caller was cut (``closed`` set): while the
        transport starts or its handshake runs, the owner is cancelled, as the timeout does. Once the handshake has
        ended, the owner is closing the transport, the server's session included (``DELETE``), which a cancel would
        cut (Bugbot on #345): that teardown runs as long as it takes, as on ``main``, where a cut connect had no
        deadline at all."""
        if connecting.stage != "ended":
            task.cancel()

    def _read_after_caller_left(self, ready: asyncio.Future) -> None:
        """``ready``'s outcome once its opener has left: a connect error nobody waits for, which asyncio would log as
        never retrieved."""
        if not ready.cancelled() and (error := ready.exception()) is not None:
            logger.debug("MCP connect failed after its caller let go of it", server=self.name, error=str(error))

    def _session_alive(self) -> bool:
        return self._session is not None and self._session_task is not None and not self._session_task.done()

    async def _connect(self, what: str = "connect") -> ClientSession:
        """Establish connection and store session for reuse.

        Synchronized so parallel tool calls (agent multiplexing) don't each
        open a duplicate stdio subprocess / HTTP session and orphan the first.
        A session whose owner task has already finished (transport died, done
        callback not yet run) counts as absent and is reopened. On the loop that owns the server only (``_claim``),
        checked as every connect begins, the fast path included: a call that paused before it (in its auth's
        ``prepare()``) may find the server let go of and claimed by another loop since (review). No other loop can claim
        it while a connect waits for the lock (``_release``).
        """
        self._claim(what)
        if self._session_alive():
            return self._session  # type: ignore[return-value]

        with self._using():
            async with self._get_lock():
                if self._session_alive():
                    return self._session  # type: ignore[return-value]
                if self._session_task is not None and self._session_task.done():
                    self._forget_session()
                return await self._open_session()

    async def _session_gone(
        self, session: ClientSession, owner: asyncio.Task | None, timeout: float | None
    ) -> bool | None:
        """Whether ``session``, one of whose requests just got an error status, is gone (#344): asked for a ``ping``, it
        gets an error status too (a server, or a gateway whose backend for this session id went away, that answers a
        session it does not know with something other than ``404``: the TypeScript SDK's example answers ``400``, a load
        balancer ``502``), or the server says it no longer knows it (``Session terminated``). Gone too when the session
        ended or was replaced meanwhile (another call's reset, ``close()``): the ping is raced against its owner task,
        as ``_request`` races a request, since a transport torn down under it leaves it unanswered. A ping it answers,
        with an error of the server's own included, keeps it, as does one told to try later (``_try_later``: a rate
        limit is no sign the session is gone, and a reset would fail every call in flight on it). No answer within
        ``_PING_TIMEOUT_S`` (or the request's shorter ``timeout``) gives ``None``. Kept when dead,
        every later request failed with its status until ``close()``; reset when alive, every call in flight on it
        failed with it."""
        if owner is None or self._session_task is not owner or owner.done():
            return True
        bound = _PING_TIMEOUT_S if timeout is None else min(timeout, _PING_TIMEOUT_S)
        ping: asyncio.Future = asyncio.ensure_future(session.send_ping())
        try:
            done, _ = await asyncio.wait({ping, owner}, timeout=bound, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not ping.done():
                ping.cancel()
        refused = None
        if ping in done:
            try:
                ping.result()
                refused = False
            except McpError as error:
                refused = not _try_later(error) and (_http_status(error) is not None or _is_session_terminated(error))
            except Exception as error:
                # A failed send (e.g. a closed writer) is conclusive even if other tools are still waiting.
                refused = True
                logger.debug("MCP ping after an error status failed", server=self.name, error=_describe_error(error))
        if owner.done() or self._session_task is not owner:
            return True
        return refused

    def _note_schema_failure(self, owner: asyncio.Task | None, error: BaseException) -> None:
        """Return the finished tool's result immediately. Check this session before dispatching another request: reset
        it for a writer gone or "Session terminated"; ping it first for an error status (not one to try later) or a
        lookup that got no answer in time (#371). Any other failure of the lookup says nothing of the session."""
        if owner is None or self._session_task is not owner:
            return
        if isinstance(error, TimeoutError) and self.transport != "http":
            return  # a pipe drops nothing: a slow listing says nothing of the session (a ping it cannot answer while
            # it lists, on a server that takes one request at a time, would restart its process)
        must_reset = isinstance(error, anyio.BrokenResourceError | anyio.ClosedResourceError) or (
            isinstance(error, McpError) and _is_session_terminated(error)
        )
        ambiguous = isinstance(error, TimeoutError) or (
            isinstance(error, McpError) and _http_status(error) is not None and not _try_later(error)
        )
        if not must_reset and not ambiguous:
            return
        pending = self._pending_session_check
        if pending is None or not pending.must_reset:
            # A ping started before this failure cannot clear it. Keep concurrent probes on the same lock.
            self._pending_session_check = _SessionCheck(pending.lock if pending else asyncio.Lock(), must_reset)

    async def _check_before_reuse(
        self, check: _SessionCheck, session: ClientSession, owner: asyncio.Task | None, timeout: float | None
    ) -> None:
        try:
            async with asyncio.timeout(timeout):
                await check.lock.acquire()
        except TimeoutError:
            raise TimeoutError(f"MCP server '{self._label}': timed out waiting for the session check") from None
        try:
            if self._pending_session_check is not check:
                return  # another caller checked this session, or it was closed
            if not check.must_reset:
                gone = await self._session_gone(session, owner, timeout)
                if self._pending_session_check is not check:
                    return
                if gone is False:
                    self._pending_session_check = None
                    return
                if gone is None and self._calls_on(session):
                    # An unanswered probe cannot justify interrupting a tool already executing on this session.
                    raise TimeoutError(f"MCP server '{self._label}': could not verify the session before reuse")
            await self._reset_session(owner, timeout)
        finally:
            check.lock.release()

    async def _request(
        self,
        send: Callable[[ClientSession], Awaitable[T]],
        *,
        what: str,
        idempotent: bool = False,
        call: "_InflightCall | None" = None,
        timeout: float | None = _USE_SERVER_TIMEOUT,
    ) -> T:
        """Run one request against the live session, with the failure modes the SDK leaves to us.

        - **Dead transport mid-request**: the SDK never fails the pending future when the
          receive loop dies, so the request is raced against the owner task and turned
          into a ``ConnectionError`` instead of hanging forever.
        - **Stale session** (``Session terminated``: the server 404s our ``Mcp-Session-Id``
          after a restart or expiry): the session is reset and the request retried once.
          Safe for any request — a 404 means the server never saw it.
        - **No answer within** ``timeout`` (server alive, never replies): ``TimeoutError``.
          The session stays up; the server may still be running the tool. Defaults to
          ``self.timeout``; ``tools/call`` passes the tool's ``tool_timeouts`` entry. The SDK's handling of the
          request (its POST, a resumed stream) ends with the wait, as when the caller is cancelled (#344).
        - **An error status** on the request's POST (a ``500``, a gateway's ``503``): ``McpError`` whose code is the
          status, for this request alone (#344). The session stays up unless a ping finds it gone
          (``_session_gone``): then it is reset, and the next request reconnects. ``idempotent=True`` asks once more
          first, when that can help: after a reset, a ``5xx`` or a ``408``. A status that says to try later
          (``_try_later``: ``429``, ``503`` with ``Retry-After``) is raised as it is: no ping, no retry.
        - **A session that stopped taking requests** (its writer ended; the request never went out): reset, so the
          next request reconnects; ``ConnectionError``, after one more try when ``idempotent=True``.
        - ``call``: the ``tools/call``'s in-flight record. The session the request goes out on is noted on it, so
          the server's requests on that session find it (``_calls_on``); its ``abort`` future, which a callback may
          fail when it learns the call can never complete (stateless server asked us something), is raised here
          instead of waiting.
        - ``idempotent=True`` also retries once after a mid-request connection loss
          (``tools/list``); ``tools/call`` never does, the tool may have run.
        - Only on the loop that owns the server (``_claim``), checked by each connect, and before the auth's
          ``prepare()`` when there is one: from another loop the call is refused at once, nothing of it run.
        """
        if timeout is _USE_SERVER_TIMEOUT:
            timeout = self.timeout
        prepare = getattr(self.auth, "prepare", None)
        if prepare is not None:
            self._claim(what)
            claim = _CLAIMS[id(self)]
            claim.preparing += 1  # (a call under way here, holding nothing yet: the server stays this loop's)
            try:
                await prepare()
            finally:
                claim.preparing -= 1
        # Two retries, each at most once: one after a lost answer (an idempotent request only: a tools/call may have
        # run), and one reset for a session the server no longer knows (it never saw that request). A retry after a
        # lost answer can be what finds the session gone (a server replaced after it sent a response's headers), so
        # the reset still has its turn then (review on #343).
        asked_again = reset = False
        while True:
            session = await self._connect(what)
            owner = self._session_task
            if (check := self._pending_session_check) is not None:
                await self._check_before_reuse(check, session, owner, timeout)
                continue  # reacquire the checked session or its replacement before sending
            abort = call.abort if call is not None else None
            if call is not None:
                call.session = session  # before the request can reach the server
            state = _RequestState()
            token = _REQUEST_STATE.set(state)
            try:
                request: asyncio.Future = asyncio.ensure_future(send(session))
            finally:
                _REQUEST_STATE.reset(token)
            try:
                waiting: set[asyncio.Future] = {request}
                if owner is not None:
                    waiting.add(owner)
                if abort is not None:
                    waiting.add(abort)
                done, _ = await asyncio.wait(waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not request.done():
                    request.cancel()
                    request.add_done_callback(_read_abandoned)
            if request not in done:
                if state.answer is not None:  # the tool answered; only the lookup to validate it was still out (#371)
                    tool, answer, validate_available = state.answer
                    if abort is not None and abort.done() and not abort.cancelled():
                        abort.exception()  # read: the answer came, whatever the server asked meanwhile
                    if await validate_available(tool, answer):
                        return answer
                    if owner is not None and owner in done:
                        _note_unvalidated(tool, "the session ended while tools/list after its answer was out")
                    elif done:
                        _note_unvalidated(tool, "the call was aborted while tools/list after its answer was out")
                    else:
                        _note_unvalidated(tool, "tools/list after its answer did not answer before the call's timeout")
                        self._note_schema_failure(owner, TimeoutError())
                    return answer
                if abort is not None and abort in done:
                    raise abort.exception()  # type: ignore[misc]
                if not done:
                    if state.reply_error is not None:
                        raise self._request_error(what, state.reply_error)
                    raise TimeoutError(f"MCP server '{self._label}': {what} timed out after {timeout}s")
                if idempotent and not asked_again:
                    asked_again = True
                    logger.warning("MCP connection lost; retrying", server=self.name, what=what)
                    continue
                raise ConnectionError(f"MCP server '{self._label}': connection lost during {what}")
            try:
                result = request.result()
            except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                # The session's writer stopped taking requests (a message it could not send ended its transport,
                # ``_MessageNotSent``; on ``main`` any error there left the session unable to send until close()). Reset
                # so the next request reconnects. Only an idempotent request is asked again: ``call_tool`` may list the
                # tools after its answer came, and fail here once the tool has run.
                await self._reset_session(owner, timeout)
                if idempotent and not asked_again:
                    asked_again = True
                    logger.warning("MCP session stopped taking requests; retrying", server=self.name, what=what)
                    continue
                raise ConnectionError(f"MCP server '{self._label}': connection lost during {what}") from None
            except McpError as e:
                status = _http_status(e)
                if status is not None:  # its POST got an error status (#344): the request's own failure
                    later = _try_later(e)  # nothing to find out, and nothing to ask again now
                    gone = not later and await self._session_gone(session, owner, timeout)
                    if gone:
                        await self._reset_session(owner, timeout)
                    if idempotent and not asked_again and not later and (gone or status >= 500 or status == 408):
                        asked_again = True
                        logger.warning("MCP request got an error status; retrying", server=self.name, what=what)
                        continue
                    raise self._request_error(what, e.error) from None
                if _stream_ended(e):  # its response ended unanswered (#292): as a lost connection
                    if idempotent and not asked_again:
                        asked_again = True
                        logger.warning(
                            "MCP response stream ended without an answer; retrying", server=self.name, what=what
                        )
                        continue
                    raise ConnectionError(
                        f"MCP server '{self._label}': connection lost during {what} (its response ended without an "
                        "answer)"
                    ) from None
                if not reset and _is_session_terminated(e):
                    reset = True
                    logger.warning(
                        "MCP server no longer knows our session; reconnecting",
                        server=self.name,
                        what=what,
                    )
                    await self._reset_session(owner, timeout)
                    continue
                raise
            if state.schema_error is not None:
                self._note_schema_failure(owner, state.schema_error)
            return result

    def _request_error(self, what: str, error: mcp_types.ErrorData) -> McpError:
        return McpError(
            mcp_types.ErrorData(code=error.code, message=f"MCP server '{self._label}': {what} failed: {error.message}")
        )

    # ---------------------------------------------------------- server callbacks

    async def _on_message(
        self,
        message: Any,
    ) -> None:
        if isinstance(message, Exception):
            if isinstance(message, RuntimeError) and (
                _STREAM_ENDED in str(message) or f"'{_HTTP_STATUS_KEY}': " in str(message)
            ):
                return  # an error _fail_unanswered sent as its request's caller stopped waiting (cancelled, timed out)
            logger.warning("MCP session error", server=self.name, error=str(message))
            return
        if isinstance(message, mcp_types.ServerNotification) and isinstance(
            message.root, mcp_types.ToolListChangedNotification
        ):
            # Never swap tools mid-run: resolve() only refetches once the run id changes.
            with _TOOL_CACHE_LOCK:
                self._tools_stale = True
                self._tools_changes += 1
            if isinstance(schemas := getattr(self._session, "_timbal_listed_schemas", None), _ToolSchemas):
                schemas.changed()
            logger.info(
                "MCP server reported tools/list_changed; tool list refreshes on the next run",
                server=self.name,
            )

    async def _on_log(self, params: mcp_types.LoggingMessageNotificationParams) -> None:
        method = getattr(logger, _MCP_LOG_LEVELS.get(params.level, "info"))
        method("MCP server log", server=self.name, level=params.level, logger=params.logger, data=params.data)

    def _elicitation_payload(
        self, call: _InflightCall, params: mcp_types.ElicitRequestParams
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Build the ``InteractionEvent`` payload (and ``response_schema``) for an elicitation.

        The payload doubles as the suspension-id input, so it must be plain JSON and
        contain only what the server sent plus stable identifiers.
        """
        dumped = params.model_dump(mode="json", by_alias=True, exclude_none=True)
        payload: dict[str, Any] = {
            "server": self.name,
            "tool": call.tool_name,
            "mode": dumped.get("mode") or "form",
            "message": dumped.get("message", ""),
        }
        if isinstance(params, mcp_types.ElicitRequestURLParams):
            payload["url"] = dumped.get("url")
            payload["elicitation_id"] = dumped.get("elicitationId")
            return payload, None
        requested_schema = dumped.get("requestedSchema") or {}
        payload["requested_schema"] = requested_schema
        return payload, requested_schema

    async def _on_elicitation(
        self,
        context: Any,
        params: mcp_types.ElicitRequestParams,
    ) -> mcp_types.ElicitResult | mcp_types.ErrorData:
        """Answer a server ``elicitation/create`` from resume values, or arrange a suspend.

        Runs on the session's receive loop, so it cannot raise ``Suspend`` itself:
        it records the request on the in-flight call and returns ``cancel`` so the
        server unwinds; the handler then raises ``Suspend`` once ``call_tool`` returns.
        """
        calls = self._calls_on(context.session)
        if self._stateless_http():
            # Whatever we answer cannot reach the handler that asked; don't let it hang.
            self._abort_inflight_for_stateless(calls, "elicitation")
            return mcp_types.ErrorData(
                code=mcp_types.INVALID_REQUEST,
                message="Client cannot answer server-initiated requests on a stateless connection",
            )
        if len(calls) != 1:
            # Elicitation requests carry nothing that ties them to a tools/call, so with
            # several calls in flight on one session we cannot know which one asked.
            for call in calls:
                call.ambiguous_with = len(calls)
            logger.warning(
                "MCP elicitation could not be attributed to a single tool call",
                server=self.name,
                inflight=len(calls),
            )
            return mcp_types.ElicitResult(action="cancel")

        call = calls[0]
        payload, response_schema = self._elicitation_payload(call, params)
        if call.run_context is None or call.path is None:
            logger.warning("MCP elicitation outside of a run context; declining", server=self.name, tool=call.tool_name)
            return mcp_types.ElicitResult(action="decline")

        suspension_id = _suspension_id_for(call.path, payload, call.tool_call_id, call.bound)
        resume_values = call.run_context._resume_values
        if suspension_id in resume_values:
            call.run_context._used_resume_ids.add(suspension_id)
            value = resume_values[suspension_id]
            if isinstance(value, Cancel):
                call.cancel = value
                return mcp_types.ElicitResult(action="cancel")
            result, error = _coerce_elicit_resume(value, response_schema)
            if error is not None:
                call.invalid_resume = error
                return mcp_types.ElicitResult(action="cancel")
            assert result is not None
            return result
        if call.bound and resume_values:
            _answered_unbound(
                resume_values, _suspension_id_for(call.path, payload, call.tool_call_id), suspension_id, call.path
            )

        call.pending_payload = payload
        call.pending_schema = response_schema
        return mcp_types.ElicitResult(action="cancel")

    async def _on_sampling(
        self,
        context: Any,
        params: mcp_types.CreateMessageRequestParams,
    ) -> mcp_types.CreateMessageResult | mcp_types.ErrorData:
        """Serve ``sampling/createMessage`` with ``sampling_model`` via the LLM router.

        When exactly one tool call is in flight the LLM call runs inside that
        call's contextvars, so its span and usage land under the MCP tool in the trace.
        """
        if not self.sampling_model:
            return mcp_types.ErrorData(code=mcp_types.INVALID_REQUEST, message="Sampling not supported")
        calls = self._calls_on(context.session)
        if self._stateless_http():
            self._abort_inflight_for_stateless(calls, "sampling")
            return mcp_types.ErrorData(
                code=mcp_types.INVALID_REQUEST,
                message="Client cannot answer server-initiated requests on a stateless connection",
            )
        ctx = calls[0].ctx if len(calls) == 1 else None
        try:
            coro = self._sample(params)
            if ctx is not None:
                text = await asyncio.create_task(coro, context=ctx)
            else:
                text = await coro
        except Exception as e:  # noqa: BLE001 — the server must get a JSON-RPC error, not a dropped request
            logger.warning("MCP sampling request failed", server=self.name, error=str(e))
            return mcp_types.ErrorData(code=mcp_types.INTERNAL_ERROR, message=str(e))
        return mcp_types.CreateMessageResult(
            role="assistant",
            content=mcp_types.TextContent(type="text", text=text),
            model=self.sampling_model if isinstance(self.sampling_model, str) else type(self.sampling_model).__name__,
            stopReason="endTurn",
        )

    async def _sample(self, params: mcp_types.CreateMessageRequestParams) -> str:
        from .llm import _llm_router

        messages: list[Message] = []
        for sampling_message in params.messages:
            blocks = sampling_message.content
            if not isinstance(blocks, list):
                blocks = [blocks]
            content: list[Any] = []
            for block in blocks:
                if isinstance(block, mcp_types.TextContent):
                    content.append(TextContent(text=block.text))
                elif isinstance(block, mcp_types.ImageContent | mcp_types.AudioContent):
                    content.append(FileContent(file=File(f"data:{block.mimeType};base64,{block.data}")))
            if content:
                messages.append(Message(role=sampling_message.role, content=content))

        llm = Tool(
            name="mcp_sampling",
            handler=_llm_router,
            record_default_request_usage=False,
            metadata={"type": "LLM"},
        )
        result = await llm(
            model=self.sampling_model,
            system_prompt=params.systemPrompt,
            messages=messages,
            max_tokens=params.maxTokens,
            temperature=params.temperature,
        ).collect()
        if result.status.code != "success":
            message = (result.error or {}).get("message") if isinstance(result.error, dict) else None
            raise RuntimeError(message or f"sampling with {self.sampling_model} failed")
        output = result.output
        return output.collect_text() if isinstance(output, Message) else str(output)

    # -------------------------------------------------------------------- tools

    def _begin_call(self, tool_name: str) -> _InflightCall:
        run_context = get_run_context()
        path: str | None = None
        tool_call_id: str | None = None
        bound: dict[str, str] | None = None
        if run_context is not None:
            try:
                span = run_context.current_span()
                path = span.path
                tool_call_id = (span.metadata or {}).get("tool_call_id")
                bound = _call_bindings(span, run_context._trace)
            except RuntimeError:
                pass
        call = _InflightCall(
            key=next(_CALL_KEYS),
            tool_name=tool_name,
            path=path,
            tool_call_id=tool_call_id,
            bound=bound,
            run_context=run_context,
            ctx=contextvars.copy_context(),
            abort=asyncio.get_running_loop().create_future(),
        )
        self._inflight[call.key] = call
        return call

    def _end_call(self, call: _InflightCall) -> None:
        self._inflight.pop(call.key, None)

    def _qualified_tool_name(self, tool_name: str) -> str:
        """Name exposed to the agent/LLM for an MCP tool.

        Prefix with ``{server}__`` when this server has a ``name``, so multiple
        MCPServer instances can coexist without their tools clobbering each
        other in the agent's flat registry. Without a server name the bare
        MCP tool name is kept (fine for a single unnamed server).
        """
        if self.name:
            return f"{self.name}__{tool_name}"
        return tool_name

    def _tool_timeout(self, bare_name: str) -> float | None:
        if bare_name in self.tool_timeouts:
            return self.tool_timeouts[bare_name]
        return self.timeout

    def _approval_policy(self, mcp_tool: mcp_types.Tool) -> bool | Callable[..., Any]:
        """The ``requires_approval`` value for one tool: a static bool, or a per-call policy.

        The two-argument form of ``approval`` is wrapped into a ``**arguments`` callable so
        ``Runnable._execute_approval_callable`` hands it the whole validated input; its
        return (bool / dict / ``ApprovalPolicyDecision``) flows through unchanged.
        """
        if self.approval is None:
            return False
        if self.approval == "all":
            return True
        if self.approval == "destructive":
            return _is_destructive(mcp_tool)
        policy = self.approval
        if _approval_policy_arity(policy) == 1:
            return bool(policy(mcp_tool))

        if inspect.iscoroutinefunction(policy):

            async def _per_call_async(**arguments: Any) -> Any:
                return await policy(mcp_tool, arguments)

            return _per_call_async

        def _per_call(**arguments: Any) -> Any:
            return policy(mcp_tool, arguments)

        return _per_call

    def _sends_provenance(self) -> bool:
        return self.provenance if self.provenance is not None else self.service == "api"

    def _provenance_meta(self) -> dict[str, Any] | None:
        """``tools/call`` ``_meta`` naming the calling run and the tool's span, when enabled (see ``provenance``).

        Also the parent run (when chained: the server derives the thread from it before the run is stored) and
        the session (a hint, see ``ChatSession.root_run_id``); for the platform's server, the app, revision and
        tool span path. Claims for linking only: identity is the request's own credential, never anything in
        ``_meta``. A value the platform would refuse is left out (see ``_claim_id``), never sent.
        """
        if not self._sends_provenance():
            return None
        run_context = get_run_context()
        if run_context is None:
            return None
        call_id = get_call_id()
        ids = {
            PROVENANCE_RUN_KEY: run_context.id,
            PROVENANCE_CALL_KEY: call_id,
            PROVENANCE_PARENT_KEY: run_context.parent_id,
            PROVENANCE_SESSION_KEY: getattr(run_context, "_session_id", None),
        }
        if self._first_party or self.service == "api":
            claims = {key: _claim_id(value) for key, value in ids.items()}
            claims.update(_platform_claims(run_context, call_id))
            # The caller's span when it is one the platform keeps, else the tool's own.
            claims.update(
                _trace_claims(_ambient_trace_context()) or _trace_claims(_timbal_trace_context(run_context.id, call_id))
            )
        else:
            # A third party that opted in: ids it can correlate among its own calls, but not across servers.
            origin = self._origin()
            # Only ids the claims would carry (``_claim_id``), as for the platform: the same keys either way.
            claims = {key: _pseudonym(origin, value) for key, value in ids.items() if _claim_id(value) is not None}
            claims.update(_trace_claims(_ambient_trace_context()))
        return {key: value for key, value in claims.items() if value is not None} or None

    def _origin(self) -> str:
        """What a pseudonym is keyed to: ``scheme://host:port`` (default port filled in, credentials in the URL
        left out, so one server gets one set of pseudonyms however its URL is written), or for stdio the command,
        its arguments and its environment, encoded exactly."""
        if self.transport == "http" and self.url:
            parts = urlsplit(self.url)
            scheme = parts.scheme.lower()
            try:
                port = parts.port
            except ValueError:
                port = None
            port = port or {"http": 80, "https": 443}.get(scheme)
            host = parts.hostname or ""
            host = f"[{host}]" if ":" in host else host
            return f"{scheme}://{host}:{port}" if port else f"{scheme}://{host}"
        # Exact (an argument with a space is not two), and with the environment: one command reaching two
        # upstreams through env is two servers. Never sent: only ever hashed with the key (_pseudonym).
        return "stdio:" + json.dumps([self.command or "", list(self.args), sorted((self.env or {}).items())])

    def _make_tool(self, mcp_tool: mcp_types.Tool) -> MCPTool:
        # Bare name for the wire call; qualified name for the agent registry.
        bare_name = mcp_tool.name
        exposed_name = self._qualified_tool_name(bare_name)
        description = mcp_tool.description or ""
        if self.name and description:
            description = f"[{self.name}] {description}"
        elif self.name:
            description = f"[{self.name}] {bare_name}"

        annotations = mcp_tool.annotations.model_dump(exclude_none=True) if mcp_tool.annotations else None
        title = mcp_tool.title or (annotations or {}).get("title")

        async def _handler(**kwargs: Any) -> Any:
            if self.service is not None:
                async with self._project_connection(handler=_handler) as server:
                    # Approval lives on this public tool; invoke the bound
                    # handler directly so it is not requested a second time.
                    return await server._make_tool(mcp_tool).handler(**kwargs)
            # Taken here, in the calling task: the session's owner task does not see the caller's context.
            meta = self._provenance_meta()
            call = self._begin_call(bare_name)
            try:
                result = await self._request(
                    lambda session: session.call_tool(bare_name, arguments=kwargs, meta=meta),
                    what=f"tools/call {bare_name}",
                    call=call,
                    timeout=self._tool_timeout(bare_name),
                )
            finally:
                self._end_call(call)

            if call.cancel is not None:
                raise RunCancelled(call.cancel.reason or "Run cancelled by user.")
            if call.invalid_resume is not None:
                raise ValueError(f"Invalid resume value for MCP elicitation on '{exposed_name}': {call.invalid_resume}")
            if call.pending_payload is not None:
                # Raises Suspend: the callback already checked the same id against the resume values.
                suspend(call.pending_payload, kind=ELICITATION_KIND, response_schema=call.pending_schema)
            if call.ambiguous_with and result.isError:
                raise RuntimeError(
                    f"MCP tool '{exposed_name}' asked for user input, but {call.ambiguous_with} tool calls were in "
                    f"flight on this server so the request could not be attributed to one of them. "
                    "Call this tool on its own (not in parallel with other tools) and try again."
                )
            converted = _convert_call_tool_result(bare_name, result)
            if call.ambiguous_with:
                # The server's question was answered `cancel` for it, and a server that treats
                # a cancelled confirmation as a normal answer ("not swapped") returns a result
                # that looks fine but is not what the user chose. Raising here would also
                # discard the innocent sibling's result, so the LLM is told instead. Which of
                # the in-flight calls asked is unknowable, so every one of them carries the note.
                converted = _with_ambiguity_note(converted, call.ambiguous_with)
                if not isinstance(converted, str | list):
                    logger.warning(
                        "MCP tool result may reflect an auto-cancelled elicitation",
                        server=self.name,
                        tool=bare_name,
                        inflight=call.ambiguous_with,
                    )
            return converted

        approval_policy = self._approval_policy(mcp_tool)
        requires_approval = bool(approval_policy)
        tool = MCPTool(
            name=exposed_name,
            description=description,
            handler=_handler,
            input_schema=mcp_tool.inputSchema or {},
            title=title,
            tool_annotations=annotations,
            read_only=bool(annotations and annotations.get("readOnlyHint") is True),
            defer_loading=self.defer_loading,
            search_group=self.name,
            interruption_mode=self.interruption_mode,
            requires_approval=approval_policy,
            # Destructive tools are marked. Speculative generation holds every
            # tool until EndOfTurn, not only this flag. The flag does nothing
            # when speculation is off.
            defer_until_eot=_is_destructive(mcp_tool),
            approval_prompt=f"Run {title or exposed_name}?" if requires_approval else None,
            approval_description=(mcp_tool.description or None) if requires_approval else None,
            approval_kind="mcp_tool" if requires_approval else None,
            approval_ui=(
                {"server": self.name, "tool": bare_name, "title": title, "annotations": annotations}
                if requires_approval
                else None
            ),
        )
        tool._project_service = self.service is not None
        return tool

    def _cached_tools(self, run_id: str | None) -> list[Runnable] | None:
        """Reuse the list within a run, even after tools/list_changed. A foreign close may clear it concurrently."""
        with _TOOL_CACHE_LOCK:
            tools = self._tools_cache
            if tools is None or (self._tools_stale and (run_id is None or run_id != self._tools_cache_run_id)):
                return None
            if run_id is not None:
                self._tools_cache_run_id = run_id
            return tools

    async def resolve(self) -> list[Runnable]:
        """See base class.

        Lists the server's tools once, every page of them (``_list_tools``), and caches them until ``close()``. A
        ``tools/list_changed`` notification marks the cache stale, but the refetch
        waits for the next run (different run id) so the tool set stays fixed for
        the whole run (prompt-cache friendly, no mid-run surprises). Tools are
        sorted by name so a server that lists in nondeterministic order does not
        churn the LLM's tools prefix.
        """
        if self.service is not None:
            async with self._project_connection() as server:
                listed, _complete = await _list_tools(server._request)
            return [self._make_tool(tool) for tool in sorted(listed, key=lambda tool: tool.name)]

        self._claim("resolve()")  # (before the cache: another loop's resolve() is refused, as its calls would be)
        run_context = get_run_context()
        run_id = run_context.id if run_context is not None else None
        if (cached := self._cached_tools(run_id)) is not None:
            return cached

        with self._using():
            async with self._get_tools_lock():
                if (cached := self._cached_tools(run_id)) is not None:
                    return cached

                with _TOOL_CACHE_LOCK:
                    changes = self._tools_changes
                listed, complete = await _list_tools(self._request)
                mcp_tools = sorted(listed, key=lambda t: t.name)
                tools: list[Runnable] = [self._make_tool(mcp_tool) for mcp_tool in mcp_tools]
                logger.info("Resolved MCP tools", server=self.name, tools=[t.name for t in tools])
                with _TOOL_CACHE_LOCK:
                    self._tools_cache = tools
                    self._tools_cache_run_id = run_id
                    # Listed again at the next run when the listing was incomplete, or a tools/list_changed came
                    # while it was out (its pages may be older than the change): marked fresh, the change was lost.
                    self._tools_stale = not complete or self._tools_changes != changes
                return tools

    async def close(self) -> None:
        """Close the MCP server connection. Safe from any task of the loop that owns it, in any order.

        Acts only on what this event loop owns. The server's own session (a standalone server's) can only be closed
        on its loop: from another loop that has not closed, ``RuntimeError`` is raised before anything is touched
        (call close() on the loop that owns the connection). A ``service="api"`` server's run connections belong to
        their runs: this loop's are closed now when idle, one a call still uses is closed by that call's end (a call
        in flight is not cut), and another loop's are left to their run's end or idle close there. What a loop that
        has closed held went with it, and is forgotten. Then close() waits for every close still going on this loop,
        earlier ones included, and for the owner tasks an earlier close() signalled and was cut waiting for.

        Raises RuntimeError once it has done what it can when something it set out to close is still open: a close
        was cancelled or failed (call close() again)."""
        loop = asyncio.get_running_loop()
        self._refuse_other_loops(loop)
        # The server's session's owner task, at whichever stage it is (handshake or published): one read.
        session = self._owner_task
        failed: list[BaseException] = []
        # The closes this close() waits for: those of this loop going when it began, and those it starts. One still
        # going after its waits is owed; one a call starts later is that call's.
        ledger = {task for task in list(self._close_tasks) if not task.done() and task.get_loop() is loop}
        # The entries themselves, not only their ids: one freed meanwhile could leave its id to a new connection.
        entries = self._take_run_connections(loop)
        taken = {id(entry): entry for _, entry in entries}
        # Let go of before any wait, so a close() running beside this one waits for their closes too.
        for key, entry in entries:
            task = self._retire_run_connection(key, entry)
            if task is not None:
                ledger.add(task)
        # Shielded: a close() that is cancelled stops waiting, the closes go on (gather would cancel them).
        waits = asyncio.gather(self._wait_loop_closes(), self._close_own_session(loop), return_exceptions=True)
        for result in await asyncio.shield(waits):
            if isinstance(result, BaseException):
                failed.append(result)  # its cause is said; what it left is counted below, once
        await self._settle_closes(loop)
        await self._wait_owners_closing(loop)
        # Let go of last, once everything here is waited for, by a close() that got this far: a cut one has not done
        # what it set out to (as on main, call close() again, which waits for what it left and then lets go). Let go
        # of later, from a callback, it took the server from under a loop using it again (review).
        self._release(loop)
        self._owed(loop, taken, session, ledger).raise_if_owed(self._label, failed)

    def _refuse_other_loops(self, loop: asyncio.AbstractEventLoop) -> None:
        """Raise, before close() touches anything, when the server's own session belongs to another event loop that
        has not closed (open, in its handshake, or still shutting down after a close() that was cut): its owner task,
        locks and transport are bound to that loop. The count of tasks using it there is read first, then the owner
        reference, then the owners shutting down, then the count again: a connect counts from before it publishes its
        owner task until after, and a close there moves the owner to ``_owners_closing`` before it lets go of the
        reference, so a server in use there all along is found by one of the reads when it changed hands once in
        between (review: the count read last, a listing that connected and ended in between went unseen; read only
        first, a call that began waiting to reconnect while the session shut down went unseen once that ended). Known
        gap: a close() that stalls across two such changes can miss both (a version the owning loop bumps would be
        needed), and then returns, leaving the server to that loop. An owner task
        that has ended is not refused: nothing of its session is live. Its loop may not have run the task's done
        callback yet (paused, or busy in a callback); that callback forgets it (``_close_own_session``). A task holding
        or waiting for a lock on the loop that owns the server is refused too (``_Claim.using``): it is using the server
        there, with no session yet (a tools listing in its auth's ``prepare()``, a session being reset), and close()
        would wait for that lock from this loop's thread for good (#332). That loop's own close()s are not counted:
        they are left to close it."""
        claim = _CLAIMS.get(id(self))
        # A task there holding or waiting for a lock, its own close()s aside: those are left to close it (#348, review).
        held = claim is not None and claim.using > 0 and _elsewhere(claim.owner, loop)
        owner = self._owner_task
        owners = [owner] if owner is not None and not owner.done() else []
        owners += [task for task in list(self._owners_closing) if not task.done()]
        claim = _CLAIMS.get(id(self))  # takeover may have installed a new owner's counters
        held = held or (claim is not None and claim.using > 0 and _elsewhere(claim.owner, loop))
        if held or any(_elsewhere(task.get_loop(), loop) for task in owners):
            raise RuntimeError(
                f"MCP server {self._label!r}: close() was called on another event loop than the one that owns its "
                f"session, which alone can close it. {_CLOSE_ON_OWNER}"
            )

    async def _settle_closes(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wait for every close still going on this loop (shielded, ``_wait_loop_closes``), again while some run: one
        may have started during a wait."""
        for _ in range(_SETTLE_ROUNDS):
            if not any(task.get_loop() is loop and not task.done() for task in list(self._close_tasks)):
                return
            await self._wait_loop_closes()

    def _owed(
        self,
        loop: asyncio.AbstractEventLoop,
        taken: "dict[int, _RunConnection]",
        session: asyncio.Task | None,
        ledger: set[asyncio.Task],
    ) -> "_Left":
        """What is still owed once close() has done what it could, from the state it ends in: each connection,
        close or session once, whichever step left it. ``taken``: the connections this close() set out to close;
        ``session``: the server's own session when it began (not one a call opened since). Only this loop's."""
        left = _Left()
        for entry in list(self._run_connections.values()):
            if taken.get(id(entry)) is entry:
                left.cut += 1  # set out to close it, and it is still there
        for _, entry in list(self._unclosed.values()):
            if (entry.loop or loop) is loop:
                left.cut += 1
        # Any other close still running is not owed: one a call started since (a connection in use is left to its
        # call) or another close()'s.
        left.closing = sum(1 for task in ledger if not task.done())
        # The session close() began with, while it is still the server's (its close, or handshake, did not happen),
        # and the owners a close() signalled that are still shutting down (the wait for them was cut). The owner
        # reference is read first, as in _refuse_other_loops; each counted once. A handshake started since is a new
        # connection (a call reconnecting after this close() let go of the old one), not this close()'s to report.
        still = {session} if session is not None and session is self._owner_task else set()
        still.update(list(self._owners_closing))
        left.sessions = sum(1 for owner in still if not owner.done() and owner.get_loop() is loop)
        return left

    async def _close_own_session(self, loop: asyncio.AbstractEventLoop) -> None:
        """The server's own session (a standalone server's), closed on this loop, which owns it and its locks, or
        claims them (``_claim``); close() lets another loop claim them once it is done (``_release``). One of a loop that
        has closed went with it: only the references are dropped, its error read, and the tool list and the records
        of the calls that died with it cleared (``_drop_caches``: a call on a loop that has not closed keeps its
        record).
        One of another loop that still runs, its owner task ended (refused otherwise, ``_refuse_other_loops``), is
        left to that loop: its done callback forgets it and reads its error, and the server stays that loop's. Nothing
        of a running loop's is written here: it may publish a new session at any moment, with calls of its own in
        ``_inflight``, and no check made here can stay true until a write after it. Two loops closing it at once (a
        ``service="api"`` server shared by both, #348, where one waited for a lock the other held from its own thread):
        the second finds the first closing it and leaves it to that one (``_refuse_other_loops``, ``_Claim.using``)."""
        if _elsewhere(self._owner_loop, loop):
            if self._owner_task is None:  # its transport dropped there, nothing of its session left: the caches
                self._drop_caches()
            return
        task = self._owner_task  # (a handshake under way, or the published session: one read)
        if task is None:
            # Its refs gone (an earlier close() forgot them and is still shutting it down, holding the locks): the
            # owner it signalled.
            closing = [owner for owner in list(self._owners_closing) if not owner.done()]
            task = closing[0] if closing else None
        if task is not None and _elsewhere(task.get_loop(), loop):
            return  # a running loop's (ended, or opened since close() began): that loop's to forget
        # This loop's, or a closed loop's taken over (``_take_over``: its references forgotten, its error read) under
        # the claim lock, which a handshake on another thread is claimed under first: a check and a write here could
        # forget the owner reference of a handshake started in between (#340). Nothing open nor opening is closed
        # here too, which clears the caches.
        ended = None
        with _CLAIM_LOCK:  # (the check and the claim in one step: another loop's close() may be claiming it now)
            claimed = not _elsewhere(self._owner_loop, loop)
            if claimed:
                ended = self._claim_here(loop, "close()")  # (re-entrant, and not refused: no live loop owns it)
        if ended is not None:
            self._read_owner_error(ended)
        if not claimed:  # another loop claimed it since the checks above, and closes it there (review)
            if self._owner_task is None:
                self._drop_caches()
            return
        await self._close_session_here()  # (close() lets go of the server once it has waited for everything here)

    async def _close_session_here(self) -> None:
        async with self._get_tools_lock(), self._get_lock():
            task, closed = self._session_task, self._session_closed
            if self._pending_session_check is not None:
                self._bound_http_teardown(self.timeout)
            if task is not None:
                # Recorded before the refs go: a close() on another thread sees the session or its owner, never
                # neither (it would take the locks on its own loop instead of refusing).
                self._owners_closing.add(task)
                task.add_done_callback(self._owners_closing.discard)
            self._forget_session()
            if task is not None and closed is not None:
                await self._shutdown_owner(task, closed)
            self._drop_caches()

    def _drop_caches(self) -> None:
        """What every close() clears with the session: the tool list, and the records of the calls whose loop has
        closed (they can never end). A record lives as long as its call, which removes it as it ends (``_end_call``,
        cancelled too), so a call on a loop that has not closed keeps it, this loop's included: cleared, an
        elicitation during it (a call waiting to connect while close() shut the session down, which then reconnects;
        a call on another thread's loop) found no call to ask for, and the tool completed without the question
        (Bugbot on #334). A stopped loop never closed keeps its calls' records for good, holding memory (and the
        session each was sent on); the callbacks count only the calls whose request went out on their session
        (``_calls_on``). One by one, never ``clear()``: another loop may begin a call meanwhile (keys are never
        reused, ``_CALL_KEYS``)."""
        with _TOOL_CACHE_LOCK:
            # A foreign close may have observed a dropped transport before the owner reconnected.
            if self._owner_task is None:
                self._tools_cache = None
                self._tools_cache_run_id = None
                self._tools_stale = False
        for key, call in list(self._inflight.items()):
            if call.abort.get_loop().is_closed():
                self._inflight.pop(key, None)

    def _take_run_connections(self, loop: asyncio.AbstractEventLoop) -> list[tuple[str, "_RunConnection"]]:
        """This loop's run connections, pooled or cut (those cut are taken out at once). What a loop that has closed
        held went with it and is forgotten (its cut connections hold their credential headers); another loop's is
        left to that loop."""
        taken: list[tuple[str, _RunConnection]] = []
        for key, entry in list(self._run_connections.items()):
            owner = entry.loop or loop
            if owner is loop:
                taken.append((key, entry))
            elif owner.is_closed():
                self._unpool(key, entry)  # (another close() on another thread may be forgetting it too)
        for ident, (key, entry) in list(self._unclosed.items()):
            owner = entry.loop or loop
            if owner is loop:
                if self._unclosed.pop(ident, None) is not None:
                    taken.append((key, entry))
            elif owner.is_closed():
                self._unclosed.pop(ident, None)
        for key, counted in list(self._run_open.items()):
            if counted[0] is not None and counted[0].is_closed() and self._run_open.get(key) is counted:
                self._run_open.pop(key, None)  # its connections went with its loop
        for task in list(self._close_tasks):
            if _gone(task.get_loop(), loop):
                self._forget_close(task)
        return taken

    async def _wait_owners_closing(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wait for the session owner tasks an earlier close() on this loop signalled and was cut waiting for (their
        refs are gone). Those of a loop that has closed went with it."""
        here = []
        for owner in [owner for owner in list(self._owners_closing) if not owner.done()]:
            if owner.get_loop() is loop:
                here.append(owner)
            elif owner.get_loop().is_closed():
                self._owners_closing.discard(owner)
        if here:
            await asyncio.wait(here)

    def __del__(self):
        session = getattr(self, "_session", None)
        if session:
            logger.warning("MCPServer deleted without calling close()")
