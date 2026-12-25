"""MCP request ownership and HTTP response tracking.

Each attempt owns its response stream. Keep transport-specific SDK hooks here so a lost response,
a caller that stops waiting and a completed tool waiting on its output schema remain distinct.
"""

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import types
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anyio
import httpx
import structlog
from mcp import ClientSession
from mcp import types as mcp_types
from mcp.shared.exceptions import McpError
from mcp.shared.message import SessionMessage

logger = structlog.get_logger("timbal.core.mcp")


def _describe_error(error: BaseException) -> str:
    """``str(error)`` that looks through anyio's ExceptionGroups to the real causes."""
    if isinstance(error, BaseExceptionGroup):
        leaves: list[str] = []
        for sub in error.exceptions:
            leaves.append(_describe_error(sub))
        return "; ".join(leaves) or str(error)
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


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


# Only applies to the single read after a completed SSE answer. A split
# terminator may arrive on a later loop turn under load.
_SSE_EOF_TIMEOUT_S = 0.05


class _EventStreamBody(httpx.AsyncByteStream):
    """Give HTTPX a chance to see the end of a completed SSE POST before the SDK closes it.

    MCP 1.x closes the response as soon as the JSON-RPC answer arrives. HTTP/1.1 can only
    reuse the socket once the body iterator has observed the end of the HTTP message.
    The answer has already gone to the caller. Probe for EOF once, with a short deadline
    in case the server keeps streaming. Extra data or a late read failure just costs reuse.
    """

    def __init__(self, stream: httpx.AsyncByteStream, writer: _Answered) -> None:
        self.stream = stream
        self.writer = writer
        self.chunks = aiter(stream)

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.chunks

    async def aclose(self) -> None:
        try:
            if self.writer.answered:
                try:
                    async with asyncio.timeout(_SSE_EOF_TIMEOUT_S):
                        await anext(self.chunks, None)
                except (TimeoutError, httpx.TransportError):
                    pass
        finally:
            await self.stream.aclose()


class _Requests:
    """The requests the SDK is handling on one HTTP transport (``handling``: request id → its ``_Answered``), and the
    session's callers waiting for an answer (``waiting``: its ``_Waiters``, once the session is set up). The SDK handles
    each request in a task of its own, which went on after its caller stopped waiting (#344): resuming an event stream
    that keeps ending cleanly for as long as the server lets it (the SDK's retry count starts again after each one),
    and holding a response nobody would read open for as long as the server does (the read timeout is unbounded)."""

    __slots__ = ("asked", "handling", "headers_only", "waiting")

    def __init__(self) -> None:
        self.handling: dict[Any, _Answered] = {}
        self.headers_only = False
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
    """End each SDK request when its caller stops waiting (``_Requests``). Install this on
    the new session, before its first request. A session whose SDK keeps its response streams otherwise, or a
    transport ``_fail_unanswered`` left as it is, is left as it is."""
    streams = getattr(session, "_response_streams", None)
    if requests is None or type(streams) is not dict or streams:
        return
    requests.waiting = session._response_streams = _Waiters(requests)


def _read_abandoned(future: asyncio.Future) -> None:
    """A request ``_request`` stopped waiting for ended: its error is read. It was cancelled, but a cancellation that
    lands as the request finishes can be swallowed on Python 3.11 (``asyncio.wait_for``'s inner task done first)."""
    if not future.cancelled():
        future.exception()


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
        # The SDK returns immediately on 202. Consume an explicitly empty HTTP/1.1
        # acknowledgement so the next POST can reuse the connection.
        if (
            response.status_code == 202
            and not response.is_stream_consumed
            and response.http_version == "HTTP/1.1"
            and response.headers.get("content-length") == "0"
            and "transfer-encoding" not in response.headers
            and "content-encoding" not in response.headers
        ):
            await response.aread()


def _iterate_reconnections(transport: Any) -> None:
    """MCP 1.x calls itself before leaving the previous SSE stream (#372). Let each attempt unwind first."""
    reconnect = getattr(transport, "_handle_reconnection", None)
    if reconnect is None:
        return

    pending: dict[int, tuple[tuple, dict] | None] = {}

    async def resume(ctx: Any, *args: Any, **kwargs: Any) -> None:
        key = id(ctx)  # Concurrent requests on this transport have separate SDK contexts.
        if key in pending:
            pending[key] = args, kwargs  # The SDK chose the next event ID, delay and retry count.
            return
        try:
            while True:
                pending[key] = None
                await reconnect(ctx, *args, **kwargs)
                again = pending[key]
                if again is None:
                    return
                args, kwargs = again
        finally:
            del pending[key]

    transport._handle_reconnection = resume


def _fail_unanswered(get_session_id: Any) -> _Requests | None:
    """A failed POST ends only its own request. Handling ends when its caller leaves. The SDK's transport (of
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
    - **An error status** (#344): the SDK raises it (``raise_for_status``) in the request's task, ending the transport
      and failing every call in flight on the session. The request gets the status instead (``_status_error``);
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
    _iterate_reconnections(transport)
    requests = _Requests()

    def own_status(answered: _Answered, error: BaseException) -> bool:
        """Whether ``error`` is the error status of the POST (``_posted``), not of one an auth flow made."""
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
            if requests.headers_only:  # The SDK has the ID. End the abandoned initialize as unanswered.
                return
        return await read_json(response, read_stream_writer, *args, **kwargs)

    async def handle_sse_response(response: Any, ctx: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(getattr(ctx, "read_stream_writer", None), _Answered):
            ctx.read_stream_writer.read = True
            if requests.headers_only:
                return
            if (
                isinstance(response, httpx.Response)
                and not response.is_stream_consumed
                and response.http_version == "HTTP/1.1"
                and response.headers.get("connection", "").lower() != "close"
                and isinstance(response.stream, httpx.AsyncByteStream)
            ):
                original = response.stream
                response.stream = _EventStreamBody(original, ctx.read_stream_writer)
                try:
                    return await read_sse(response, ctx, *args, **kwargs)
                finally:
                    response.stream = original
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
