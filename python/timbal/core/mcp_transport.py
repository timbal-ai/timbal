"""Stdio and HTTP transport lifetimes for the MCP session owner task.

A cancelled opener must let stdio reap its process. HTTP needs the initialize reply's session ID
to send DELETE. Both transports enter and exit the ClientSession in the same task.
"""

import asyncio
import contextvars
import os
import ssl
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import anyio
import httpx
import structlog
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from .mcp_requests import (
    _end_with_callers,
    _fail_unanswered,
    _note_posts,
    _note_request_sent,
    _note_response_headers,
    _read_abandoned,
    _Requests,
)
from .mcp_schemas import _keep_tool_results

if TYPE_CHECKING:
    from .mcp import MCPServer

logger = structlog.get_logger("timbal.core.mcp")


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
    # A timed HTTP handshake can finish collecting its session ID within the teardown budget.
    pending_http: tuple[anyio.CancelScope, Callable[[], str | None], _Requests | None] | None = None
    # A refused HTTP connect still covered by the opener's timeout until that caller leaves.
    teardown: anyio.CancelScope | None = None


def _note_up() -> None:
    """Note that the connect in this owner task has its transport up (``_Connecting.stage``); nothing outside one."""
    connecting = _CONNECTING.get()
    if connecting is not None:
        connecting.stage = "up"


_CONNECTING: contextvars.ContextVar[_Connecting | None] = contextvars.ContextVar("timbal_mcp_connecting", default=None)


class _HandshakeCut(Exception):
    """The opener let go of the connect during its handshake (``_handshake``): nothing to report."""


def _only_cut(error: BaseException) -> bool:
    """Whether ``error`` is ``_HandshakeCut`` and nothing else: the transport's anyio task groups wrap it in exception
    groups on its way out."""
    if isinstance(error, _HandshakeCut):
        return True
    if isinstance(error, BaseExceptionGroup):
        cut, rest = error.split(_HandshakeCut)
        return cut is not None and rest is None
    return False


async def initialize(transport: str, session: ClientSession) -> None:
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

    HTTP needs the session ID to send DELETE. After caller cancellation, a timed handshake can use the
    cleanup budget to learn the ID (``_stop_at_deadline``). Without a deadline it waits for the answer."""
    connecting = _CONNECTING.get()
    if connecting is None:
        await session.initialize()
        return
    try:
        if transport != "stdio":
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
async def _initialized_session(
    server: "MCPServer", read: Any, write: Any, requests: _Requests | None = None
) -> AsyncIterator[ClientSession]:
    """One session owns response tracking and schema lookup from handshake through teardown."""
    async with server._client_session(read, write) as session:
        _end_with_callers(session, requests)
        stop_lookup = _keep_tool_results(session)
        try:
            await server._handshake(session)
            yield session
        finally:
            if stop_lookup is not None:
                stop_lookup()


@asynccontextmanager
async def connect_stdio(server: "MCPServer") -> AsyncIterator[ClientSession]:
    assert server.command is not None
    params = StdioServerParameters(command=server.command, args=server.args, env=server.env or None)
    async with stdio_client(params) as (read, write):
        # Mark the process live before any await so a cancelled opener lets its shutdown finish.
        _note_up()
        async with _initialized_session(server, read, write) as session:
            logger.info("Connected to MCP server via stdio", command=server.command)
            yield session


def _http_timeout(server: "MCPServer") -> httpx.Timeout:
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
    connect = server.connect_timeout if server.connect_timeout is not None else 30.0
    return httpx.Timeout(connect=connect, read=None, write=30.0, pool=30.0)


_DELETE_TIMEOUT_S = 1.0


def bound_teardown(scope: anyio.CancelScope | None, timeout: float | None = None) -> None:
    """Give HTTP shutdown its own deadline, preserving a shorter reset or request deadline."""
    if scope is not None:
        grace = _DELETE_TIMEOUT_S if timeout is None else min(timeout, _DELETE_TIMEOUT_S)
        # A connection deadline can fire in a loop callback, outside an AnyIO task.
        scope.deadline = min(scope.deadline, asyncio.get_running_loop().time() + grace)


# Loading a CA bundle blocks the loop, and parsing it simultaneously in many
# threads is slower still. Share only overlapping loads with the same trust
# settings. No client credentials, cookies or HTTP connections are shared.
_TRUST_LOADS: weakref.WeakValueDictionary[tuple, asyncio.Future[ssl.SSLContext]] = weakref.WeakValueDictionary()


async def _load_trust() -> ssl.SSLContext:
    loop = asyncio.get_running_loop()
    key = (weakref.ref(loop), os.getenv("SSL_CERT_FILE"), os.getenv("SSL_CERT_DIR"))
    pending = _TRUST_LOADS.get(key)
    if pending is None or pending.done():
        pending = loop.run_in_executor(None, httpx.create_ssl_context)
        _TRUST_LOADS[key] = pending
        pending.add_done_callback(_read_abandoned)  # all openers may leave before a load fails
    return await asyncio.shield(pending)


@asynccontextmanager
async def connect_http(server: "MCPServer") -> AsyncIterator[ClientSession]:
    assert server.url is not None
    verify = await _load_trust()
    async with httpx.AsyncClient(
        verify=verify,
        headers=server.headers if server.headers else None,
        auth=server.auth,
        timeout=_http_timeout(server),
        follow_redirects=server.follow_redirects,
        event_hooks={"request": [_note_request_sent], "response": [_note_response_headers]},  # _fail_unanswered
    ) as http_client:
        _note_posts(http_client)  # _fail_unanswered
        failure = None
        with anyio.CancelScope() as transport_scope:
            async with streamable_http_client(server.url, http_client=http_client) as (read, write, get_session_id):
                _note_up()
                requests = _fail_unanswered(get_session_id)  # before any request goes out
                # A timed opener owns a refused handshake until it leaves or initialization succeeds.
                opener = _CONNECTING.get() if server.connect_timeout is not None else None
                if opener is not None:
                    opener.pending_http = (transport_scope, get_session_id, requests)
                try:
                    async with _initialized_session(server, read, write, requests) as session:
                        if opener is not None:
                            opener.pending_http = None
                            if opener.closed.is_set():
                                raise _HandshakeCut  # A retry may already own the server.
                        opener = None
                        server._get_session_id = get_session_id
                        logger.info("Connected to MCP server via http", url=server.url)
                        if server._stateless_http() and (server.elicitation or server.sampling_model):
                            logger.warning(
                                "MCP server is stateless (no Mcp-Session-Id): it cannot receive answers to "
                                "server-initiated requests (elicitation, sampling) on this protocol version. "
                                "Tools that use them will fail fast instead of hanging; use approval= for "
                                "confirmations or wait for MRTR (2026-07-28).",
                                server=server.name,
                                url=server.url,
                            )
                        server._http_transport_scope = transport_scope
                        yield session
                except BaseException as exc:
                    failure = exc
                    raise
                finally:
                    if server._http_transport_scope is transport_scope:
                        server._http_transport_scope = None
                    # Even a failed initialize can receive a session ID in the response headers.
                    if opener is not None and not opener.closed.is_set():
                        opener.teardown = transport_scope
                    else:
                        bound_teardown(transport_scope)
        # A timed-out DELETE can replace the handshake failure with a cancellation caught by the scope.
        if transport_scope.cancelled_caught and failure is not None:
            raise failure
