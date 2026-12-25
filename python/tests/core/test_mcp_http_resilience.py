"""Streamable HTTP failure modes the SDK leaves to the client: dead transport mid-call,
stale session after a server restart, unreachable server, request timeout.

Runs a real FastMCP streamable-http server in a subprocess so the transport code path
(POST/SSE, Mcp-Session-Id, 404 -> "Session terminated") is the SDK's, not a mock.
"""

import asyncio
import contextlib
import dataclasses
import gc
import gzip
import json
import select
import socket
import subprocess
import sys
import threading
import time
import types
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import anyio
import httpx
import pytest
import structlog
from timbal.core import mcp_schemas, mcp_transport
from timbal.core.mcp import MCPServer
from timbal.core.mcp_requests import _note_posts
from timbal.core.test_model import TestModel

try:
    from mcp import types as mcp_types
    from mcp.shared.exceptions import McpError
except ImportError:  # pragma: no cover
    mcp_types = McpError = None

pytestmark = [
    pytest.mark.skipif(mcp_types is None, reason="mcp package not installed"),
    pytest.mark.usefixtures("fresh_mcp_logger"),
]


SERVER_SCRIPT = '''
import asyncio
import sys

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import SamplingMessage, TextContent
from pydantic import BaseModel

stateless = len(sys.argv) > 2 and sys.argv[2] == "stateless"
mcp = FastMCP("http-server", host="127.0.0.1", port=int(sys.argv[1]), stateless_http=stateless)


@mcp.tool()
def ping() -> str:
    """Ping."""
    return "pong"


@mcp.tool()
async def slow(seconds: float) -> str:
    """Sleep, then answer."""
    await asyncio.sleep(seconds)
    return f"slept {seconds}"


class Confirm(BaseModel):
    confirm: bool


@mcp.tool()
async def swap_kb(kb_id: int, ctx: Context) -> str:
    """Swap the KB (elicits)."""
    result = await ctx.elicit(message=f"Swap KB to {kb_id}?", schema=Confirm)
    return "swapped" if result.action == "accept" else "not swapped"


@mcp.tool()
async def ask_llm(question: str, ctx: Context) -> str:
    """Sample from the client's LLM."""
    # related_request_id routes the request onto this tools/call's own SSE stream, which is
    # the only stream a stateless server has. Without it the server SDK tries the standalone
    # GET stream, which does not exist in stateless mode, and drops the request before it
    # ever leaves the server (ClosedResourceError) -- nothing a client can detect.
    result = await ctx.session.create_message(
        messages=[SamplingMessage(role="user", content=TextContent(type="text", text=question))],
        max_tokens=50,
        related_request_id=ctx.request_id,
    )
    return result.content.text


mcp.run(transport="streamable-http")
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class HttpServerProcess:
    def __init__(self, script: str, port: int, mode: str = "") -> None:
        self.script = script
        self.port = port
        self.mode = mode
        self.url = f"http://127.0.0.1:{port}/mcp"
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, self.script, str(self.port), self.mode],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            with contextlib.suppress(Exception):
                httpx.get(self.url, timeout=0.2)  # any HTTP answer means uvicorn is up
                return
            time.sleep(0.05)
        raise RuntimeError("streamable-http test server did not start")

    def kill(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def restart(self) -> None:
        self.kill()
        self.start()


@pytest.fixture
def http_server(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    server = HttpServerProcess(str(script), _free_port())
    server.start()
    yield server
    server.kill()


@pytest.fixture
def stateless_http_server(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    server = HttpServerProcess(str(script), _free_port(), mode="stateless")
    server.start()
    yield server
    server.kill()


async def _ping(client: MCPServer):
    tools = {t.name: t for t in await client.resolve()}
    return await tools["ping"]().collect()


class TestHttpResilience:
    async def test_only_overlapping_trust_loads_share_work(self, monkeypatch):
        create_context = httpx.create_ssl_context
        release = threading.Event()
        calls = []

        def load():
            calls.append(threading.get_ident())
            assert release.wait(5)
            return create_context()

        monkeypatch.setattr(httpx, "create_ssl_context", load)
        first = asyncio.create_task(mcp_transport._load_trust())
        second = asyncio.create_task(mcp_transport._load_trust())
        try:
            await asyncio.sleep(0)  # both openers have joined the pending load
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        finally:
            release.set()
        shared = await second
        assert len(calls) == 1
        assert shared.verify_mode and shared.check_hostname
        assert await mcp_transport._load_trust() is not shared
        assert len(calls) == 2

    async def test_cancel_during_trust_store_load_then_connect(self, monkeypatch, http_server):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        create_context = httpx.create_ssl_context
        owner = threading.get_ident()

        def slow_context():
            assert threading.get_ident() != owner
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return create_context()

        client = MCPServer(transport="http", url=http_server.url)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(httpx, "create_ssl_context", slow_context)
                opening = asyncio.create_task(client.resolve())
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    opening.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(opening, 2)
                    assert client._owner_task is None and client._session is None
                finally:
                    release.set()
                    await asyncio.gather(opening, return_exceptions=True)
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_http_client_respects_trust_store_override(self, monkeypatch, http_server, tmp_path):
        client = MCPServer(transport="http", url=http_server.url)
        try:
            with monkeypatch.context() as patch:
                patch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
                with pytest.raises(ConnectionError, match="FileNotFoundError"):
                    await client.resolve()
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_dead_server_mid_call_fails_fast_then_reconnects(self, http_server):
        client = MCPServer(transport="http", url=http_server.url)
        try:
            assert (await _ping(client)).output == "pong"

            http_server.kill()
            t0 = time.monotonic()
            result = await _ping(client)
            elapsed = time.monotonic() - t0
            # Previously this hung forever: the owner task died but the pending
            # call_tool future was never failed.
            assert result.status.code == "error", result
            assert elapsed < 5, elapsed
            assert "TaskGroup" not in result.error["message"]

            http_server.restart()
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_stale_session_after_idle_restart_is_transparent(self, http_server):
        """Server restarts while we are idle: the SDK swallows the GET-stream error, keeps the
        old Mcp-Session-Id, and every request 404s ("Session terminated") forever. We must
        reset and retry once."""
        client = MCPServer(transport="http", url=http_server.url)
        try:
            assert (await _ping(client)).output == "pong"
            first_owner = client._session_task

            http_server.restart()
            assert client._session_task is first_owner  # nothing noticed yet

            result = await _ping(client)
            assert result.status.code == "success", result.error
            assert result.output == "pong"
            assert client._session_task is not first_owner
            assert first_owner.done()

            # And it stays healthy.
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_sessionful_server_elicitation_round_trips(self, http_server):
        """Control for the stateless tests: over a sessionful HTTP connection the server's
        elicit() reaches us and our answer reaches it."""
        client = MCPServer(transport="http", url=http_server.url)
        try:
            swap = {t.name: t for t in await client.resolve()}["swap_kb"]
            assert client._get_session_id() is not None
            first = await swap(kb_id=5).collect()
            assert first.status.reason == "input_required"
            sid = first.output["suspension_id"]
            resumed = await swap(kb_id=5, parent_id=first.run_id, resume={sid: {"confirm": True}}).collect()
            assert resumed.output == "swapped"
        finally:
            await client.close()

    async def test_tool_slower_than_httpx_default_read_timeout_completes(self, http_server):
        """A ``tools/call`` answer is the first bytes of the POST's SSE stream. With httpx's
        5s default read timeout the SDK's SSE reader hit ``ReadTimeout``, logged it at debug
        and returned without failing the request: transport up, owner task alive, call hung
        forever (Composer bootstrap on ``codegen test``, 2026-09-07). A parallel fast call on
        the same session, as the agent multiplexer issues them, must not change that."""
        client = MCPServer(transport="http", url=http_server.url)
        try:
            tools = {t.name: t for t in await client.resolve()}
            t0 = time.monotonic()
            ping, slow = await asyncio.wait_for(
                asyncio.gather(tools["ping"]().collect(), tools["slow"](seconds=6).collect()),
                timeout=30,
            )
            elapsed = time.monotonic() - t0
            assert ping.output == "pong"
            assert slow.status.code == "success", slow.error
            assert slow.output == "slept 6.0"
            # Windows time.monotonic() has ~15.6ms tick granularity (GetTickCount64),
            # so a 6.0s sleep can measure ~5.984s.
            assert 5.8 <= elapsed < 15, elapsed
            # The session is still the same one and still serves.
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_timeout_bounds_a_slow_http_tool(self, http_server):
        client = MCPServer(transport="http", url=http_server.url, timeout=1)
        try:
            slow = {t.name: t for t in await client.resolve()}["slow"]
            t0 = time.monotonic()
            result = await slow(seconds=30).collect()
            assert time.monotonic() - t0 < 5
            assert result.status.code == "error"
            assert result.error["type"] == "TimeoutError"
            assert "tools/call slow" in result.error["message"]
            # The session survives the timeout; the next call works.
            assert (await _ping(client)).output == "pong"
        finally:
            await client.close()

    async def test_unreachable_server_gives_readable_error(self):
        client = MCPServer(name="ghost", transport="http", url=f"http://127.0.0.1:{_free_port()}/mcp")
        with pytest.raises(ConnectionError) as info:
            await client.resolve()
        message = str(info.value)
        assert "ghost" in message
        assert "failed to connect" in message
        assert "TaskGroup" not in message
        assert client._session is None and client._session_task is None


class TestStatelessHttp:
    """A 2025-era stateless server (no Mcp-Session-Id) treats every POST as independent, so
    our reply to a server-initiated request lands on a transport that has no idea who asked
    and the server's elicit()/create_message() waits forever. Plain tool calls are fine."""

    async def test_plain_calls_work_and_survive_idle_restart(self, stateless_http_server):
        client = MCPServer(transport="http", url=stateless_http_server.url)
        try:
            assert (await _ping(client)).output == "pong"
            assert client._get_session_id() is None
            stateless_http_server.restart()
            assert (await _ping(client)).output == "pong"  # nothing to go stale
        finally:
            await client.close()

    async def test_elicitation_fails_fast_instead_of_hanging(self, stateless_http_server):
        client = MCPServer(name="sl", transport="http", url=stateless_http_server.url)
        try:
            with structlog.testing.capture_logs() as logs:
                tools = {t.name: t for t in await client.resolve()}
            assert any("stateless" in entry.get("event", "") for entry in logs), logs

            t0 = time.monotonic()
            result = await tools["sl__swap_kb"](kb_id=5).collect()
            assert time.monotonic() - t0 < 5
            assert result.status.code == "error"
            assert "stateless" in result.error["message"]
            assert "swap_kb" in result.error["message"]
            assert result.status.reason != "input_required"

            # The connection is still fine for tools that don't call back.
            assert (await tools["sl__ping"]().collect()).output == "pong"
        finally:
            await client.close()

    async def test_sampling_fails_fast_instead_of_hanging(self, stateless_http_server):
        client = MCPServer(transport="http", url=stateless_http_server.url, sampling_model=TestModel(responses=["x"]))
        try:
            ask = {t.name: t for t in await client.resolve()}["ask_llm"]
            t0 = time.monotonic()
            result = await ask(question="?").collect()
            assert time.monotonic() - t0 < 5
            assert result.status.code == "error"
            assert "sampling" in result.error["message"] and "stateless" in result.error["message"]
        finally:
            await client.close()


class _CutStreamHandler(BaseHTTPRequestHandler):
    """An MCP server whose answer to a request is an event stream (#292). ``server.mode`` decides what the stream holds:

    - ``eof`` / ``reset``: a comment, then the body ends cleanly / is cut short, with no answer (a gateway cutting the
      stream of a server that died);
    - ``event id``: an event that carries an id (and ``retry: 10``), then the end: the SDK resumes from it, and this
      server refuses the resumption (405);
    - ``resumed``: the same, and the resumption (GET with ``Last-Event-ID``) sends the answer;
    - ``resume cut``: the same, and the resumption answers ``200`` and cuts its body;
    - ``cut in an event``: the stream ends inside an event, after its ``id`` line: no event was dispatched;
    - ``answer``, ``gzip answer``, ``bare cr answer``: the answer, as the last bytes of the stream (gzip-encoded, or
      with bare CR line endings, which the SDK's parser dispatches only at the end of the stream);
    - ``keepalive``, ``stalled end``, ``broken end``, ``extra event``: an answer on a persistent connection with a
      complete or missing terminator, malformed framing or more data;
    - ``string id answer``: the answer, its id echoed as a string (``"1"`` for ``1``), which the SDK matches;
    - ``json reset`` / ``json garbage``: a JSON answer cut short (fewer bytes than its ``Content-Length``) / not JSON;
    - ``html``: a ``200`` whose body is ``text/html``, no answer the SDK can read;
    - ``restarted``: sessions have ids (``s1``, ``s2``, …); the first ``tools/list`` is dropped before any response is
      sent, as a server replaced mid-request does, and the old session is then unknown (404);
    - ``restarted, 404 cut``: the same, but the first ``tools/list`` gets that 404 at once, with its body cut short;
    - ``restarted, 200 cut``: the same, but the first ``tools/list`` gets ``200`` event-stream headers, and the server
      goes away before its body ends.

    ``POST /token`` answers ``200`` with a JSON body cut short: an identity provider an auth flow asks for a token.
    ``/redirect`` answers every request with ``307`` to ``/mcp`` (the trailing-slash redirect of a web framework).

    A ``tools/call`` of the tool ``healthy`` is answered, as an event stream, only once a cut call's response has
    ended (``server.cut_done``). ``server.cut`` names the methods answered by ``mode`` (others get a JSON answer);
    ``server.calls`` counts them, ``server.names`` the tools called, ``server.inits`` the sessions initialized."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def handle(self):
        super().handle()
        # Slow to close a connection it is done with, as a busy CI runner is, so a response that ends its connection
        # without saying so (``Connection: close``) fails every time instead of now and then: the client keeps that
        # connection for its next request (the SDK's ``tools/list`` after a ``tools/call``'s answer, a test's second
        # call), which this close then fails ("Server disconnected without sending a response"), ending the session.
        time.sleep(0.1)

    def _empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _json(self, payload):
        out = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        if getattr(self, "session_header", None):
            self.send_header("Mcp-Session-Id", self.session_header)
        self.end_headers()
        self.wfile.write(out)

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _stream(self, gzip_body=False):
        """Event-stream headers for a response that ends the connection (``Connection: close``, which also sets
        ``close_connection``): every stream here is the last response on its connection."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if gzip_body:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

    @staticmethod
    def _answer(request_id, eol=b"\n"):
        result = {"content": [{"type": "text", "text": "answered"}], "isError": False}
        data = json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}).encode()
        return b"event: message" + eol + b"data: " + data + eol + eol

    def _redirected(self):
        if not self.path.startswith("/redirect"):
            return False
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(307)
        self.send_header("Location", "/mcp")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def do_GET(self):
        if self._redirected():
            return
        if self.server.mode == "resumed" and self.headers.get("Last-Event-ID") == "1":
            self.server.calls.append("resume")
            self._stream()
            self._chunk(self._answer(self.server.request_id))
            self._chunk(b"")
            self.close_connection = True
            return
        if self.server.mode == "resume cut" and self.headers.get("Last-Event-ID") == "1":
            self._stream()  # the resumption's 200, its body cut short
            self._chunk(b": working\n\n")
            return
        self._empty(405)  # no standalone stream, and no resumption

    def do_DELETE(self):
        if self._redirected():
            return
        self._empty(204)

    def do_POST(self):
        if self._redirected():
            return
        if self.path == "/token":  # an identity provider whose answer is cut short
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.server.calls.append("token")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "64")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b'{"access_token": "')
            self.wfile.flush()
            self.close_connection = True
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        method, server = body.get("method"), self.server
        if method == "notifications/initialized":
            server.notification_port = self.client_address[1]
        elif method == "tools/list":
            server.list_port = self.client_address[1]
        if method == "initialize":
            server.inits += 1
            self.session_header = f"s{server.inits}" if server.mode.startswith("restarted") else None
            return self._json(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": body["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "cut", "version": "0"},
                    },
                }
            )
        if method not in ("tools/call", "tools/list"):  # notifications, our answers to the server
            return self._empty(202)
        server.calls.append(method)
        if server.mode.startswith("restarted"):
            session = self.headers.get("Mcp-Session-Id")
            if session == "s1" and server.mode == "restarted, 200 cut" and not server.cut_done.is_set():
                server.cut_done.set()
                self._stream()
                self._chunk(b": working\n\n")
                self.close_connection = True
                return  # replaced after its headers: the body never ends
            if session == "s1" and server.mode == "restarted, 404 cut":
                self.send_response(404)  # the old session, unknown: its body cut short
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "64")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'{"error": "unknown ')
                self.wfile.flush()
                self.close_connection = True
                return
            if session == "s1" and not server.cut_done.is_set():
                server.cut_done.set()
                self.close_connection = True
                return  # replaced before it answered: no response at all
            if session == "s1":
                return self._empty(404)  # the new server does not know the old session
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": {"tools": []}})
        name = (body.get("params") or {}).get("name")
        server.names.append(name)
        if name == "healthy":  # answered once the cut call's response has ended
            server.cut_done.wait(10)
            time.sleep(0.3)
            self._stream()
            self._chunk(self._answer(body["id"]))
            self._chunk(b"")
            self.close_connection = True
            return
        if method not in server.cut or (method == "tools/list" and server.calls.count("tools/list") > 1):
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": {"tools": []}})
        server.request_id, mode = body["id"], server.mode
        if mode in ("keepalive", "stalled end", "broken end", "extra event"):
            server.ports.append(self.client_address[1])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            payload = self._answer(body["id"])
            end = {
                "keepalive": b"0\r\n\r\n",
                "broken end": b"bad-chunk\r\n",
                "stalled end": b"",
                "extra event": b"4\r\n: \n\n\r\n",
            }[mode]
            self.wfile.write(b"%x\r\n%s\r\n" % (len(payload), payload) + end)
            if mode != "keepalive":
                self.close_connection = True
                self.connection.settimeout(5)
                try:
                    if not self.connection.recv(1):
                        server.cut_done.set()
                except ConnectionResetError:
                    server.cut_done.set()
            return
        if mode == "html":
            page = b"<html>gateway error</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            server.cut_done.set()
            return
        if mode in ("json reset", "json garbage"):
            data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"content": []}}).encode()
            data = data[: len(data) // 2] if mode == "json reset" else b"{not json"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data) + (40 if mode == "json reset" else 0)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            self.close_connection = True
            server.cut_done.set()
            return
        if mode in ("answer", "gzip answer", "bare cr answer", "string id answer"):
            answer_id = str(body["id"]) if mode == "string id answer" else body["id"]
            payload = self._answer(answer_id, b"\r" if mode == "bare cr answer" else b"\n")
            self._stream(gzip_body=mode == "gzip answer")
            self._chunk(gzip.compress(payload) if mode == "gzip answer" else payload)
            self._chunk(b"")
            self.close_connection = True
            return
        self._stream()
        if mode in ("event id", "resumed", "resume cut"):
            note = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x"}}
            self._chunk(b"id: 1\nretry: 10\ndata: %s\n\n" % json.dumps(note).encode())
        elif mode == "cut in an event":  # the body ends right after: the event never completes
            self._chunk(b'id: 7\ndata: {"jsonrpc": "2.0", ')
            self._chunk(b"")
            self.close_connection = True
            return
        self._chunk(b": working\n\n")
        time.sleep(0.2)
        if mode != "reset":
            self._chunk(b"")  # the chunked body's end: a clean end of the stream
        self.close_connection = True
        server.cut_done.set()


@contextlib.contextmanager
def _cut_stream_server(mode, cut=("tools/call",)):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CutStreamHandler)
    server.mode, server.cut, server.calls, server.request_id = mode, cut, [], None
    server.names, server.inits, server.cut_done = [], 0, threading.Event()
    server.ports = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


class _ReadsBodies(httpx.Auth):
    """An auth whose flow reads every response body before the client sees it (httpx's ``requires_response_body``,
    as a refresh-token flow does)."""

    requires_response_body = True

    def auth_flow(self, request):
        yield request


async def until(condition, timeout):
    """Wait for ``condition()``, failing after ``timeout`` seconds."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


async def _call(client):
    return await asyncio.wait_for(client._request(lambda s: s.call_tool("anything", {}), what="tools/call"), 10)


class TestResponseStreamEnds:
    """A request whose response stream ends before its answer arrives fails at once as a lost connection, instead
    of waiting its whole ``timeout`` (600 s by default) for an answer nothing will send (#292). The SDK's own client
    waits too: it reads the stream, finds no answer, and returns without failing the request. Decided once the SDK
    is done with the stream (and with resuming it), so a request whose answer did come is never failed."""

    @pytest.mark.parametrize("answered", [False, True])
    async def test_cancellation_during_eof_probe_still_closes_the_body(self, monkeypatch, answered):
        from timbal.core import mcp_requests

        reading = asyncio.Event()
        closed = asyncio.Event()

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"event"
                reading.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        monkeypatch.setattr(mcp_requests, "_SSE_EOF_TIMEOUT_S", 30)
        writer = mcp_requests._Answered(None, 1)
        stream = mcp_requests._EventStreamBody(Body(), writer)
        assert await anext(aiter(stream)) == b"event"
        writer.answered = answered
        if answered:
            closing = asyncio.create_task(stream.aclose())
            await asyncio.wait_for(reading.wait(), 2)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
        else:
            await asyncio.wait_for(stream.aclose(), 2)
            assert not reading.is_set()
        assert closed.is_set()

    async def test_complete_sse_posts_reuse_the_http_connection(self):
        with _cut_stream_server("keepalive") as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await client.resolve()
                # Even the empty 202 acknowledgement should leave its socket usable.
                assert server.notification_port == server.list_port
                for _ in range(4):
                    assert (await _call(client)).content[0].text == "answered"
                assert len(server.ports) == 4 and len(set(server.ports)) == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("mode", ["stalled end", "broken end", "extra event"])
    async def test_unfinished_body_after_an_answer_discards_only_its_socket(self, mode):
        with _cut_stream_server(mode) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await client.resolve()
                session = client._session
                assert (await _call(client)).content[0].text == "answered"
                await until(server.cut_done.is_set, 2)
                server.mode = "keepalive"
                assert (await _call(client)).content[0].text == "answered"
                assert client._session is session
                assert len(server.ports) == 2 and server.ports[0] != server.ports[1]
            finally:
                await client.close()

    @pytest.mark.parametrize(
        "mode", ["eof", "reset", "cut in an event", "event id", "resume cut", "json reset", "json garbage", "html"]
    )
    @pytest.mark.parametrize("auth", [None, "reads bodies"])
    async def test_a_tool_call_whose_stream_ends_unanswered_fails_at_once(self, mode, auth):
        """Also when the stream is cut inside an event after its ``id`` (no event was dispatched, so the SDK has
        nothing to resume from), when the SDK resumes and the resumption fails (it gives up after two tries), and when
        a JSON answer is cut short or is not JSON (the SDK passes the session the error instead of an answer). Also when
        the resumption's own body is cut while an auth flow reads it: the SDK catches that error itself, so the session
        stays up (Bugbot on 5e22dc69). The
        session stays up: nothing reconnects (review on #343), also with an auth flow that reads every body before
        the SDK does, whose read error the SDK did not catch."""
        with _cut_stream_server(mode) as (server, url):
            client = MCPServer(name="cut", transport="http", url=url, timeout=60, auth=_ReadsBodies() if auth else None)
            try:
                t0 = time.monotonic()
                with pytest.raises(ConnectionError, match="connection lost during tools/call"):
                    await _call(client)
                assert time.monotonic() - t0 < 5
                assert server.calls == ["tools/call"]  # not sent again: the tool may have run
                with pytest.raises(ConnectionError):  # the session is still up: the next call is its own
                    await _call(client)
                assert server.calls == ["tools/call", "tools/call"]
                assert server.inits == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("redirected", [False, True])
    @pytest.mark.parametrize("auth", [None, "reads bodies"])
    async def test_a_cut_stream_fails_its_own_call_alone(self, auth, redirected):
        """Another call in flight on the session gets its answer, on the same session. With an auth flow that reads
        every body, the cut one's read error came out of the SDK's request task and tore the session down, failing
        both calls (review on #343). Also when every request is redirected (307): the redirected request carries the
        same body, which httpx does not read again, so it is known by that body's stream (review of the fix)."""
        with _cut_stream_server("reset") as (server, url):
            if redirected:
                url = url.rsplit("/", 1)[0] + "/redirect"
            client = MCPServer(name="cut", transport="http", url=url, timeout=60, auth=_ReadsBodies() if auth else None)
            try:
                healthy = asyncio.ensure_future(
                    asyncio.wait_for(client._request(lambda s: s.call_tool("healthy", {}), what="tools/call"), 20)
                )
                await until(lambda: "healthy" in server.names, 10)
                with pytest.raises(ConnectionError, match="connection lost during tools/call"):
                    await _call(client)
                result = await healthy
                assert result.content[0].text == "answered" and not result.isError
                assert server.inits == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("mode", ["answer", "gzip answer", "bare cr answer", "string id answer", "resumed"])
    @pytest.mark.parametrize("auth", [None, "reads bodies"])
    async def test_a_tool_call_whose_answer_comes_gets_it(self, mode, auth):
        """An answer that comes is never taken for a missing one: as the stream's last bytes, compressed, with bare
        CR line endings (dispatched only at the stream's end), read first by an auth flow, or on a resumed stream
        (review of the fix for #292: deciding from the stream's bytes failed each of these)."""
        with _cut_stream_server(mode) as (server, url):
            client = MCPServer(name="cut", transport="http", url=url, timeout=60, auth=_ReadsBodies() if auth else None)
            try:
                result = await _call(client)
                assert result.content[0].text == "answered" and not result.isError
                assert server.calls.count("tools/call") == 1
                assert ("resume" in server.calls) == (mode == "resumed")
            finally:
                await client.close()

    @pytest.mark.parametrize("mode", ["restarted", "restarted, 404 cut", "restarted, 200 cut"])
    @pytest.mark.parametrize("auth", [None, "reads bodies"])
    async def test_a_server_replaced_before_it_answers_still_ends_the_session(self, auth, mode):
        """A server that closes the connection before any response (replaced mid-request), or whose error response
        (the old session's 404) is cut short while an auth flow reads it, did not answer with a response that then
        ended: the session ends as before, and ``tools/list``, asked again, reconnects and gets its answer. Kept as a
        failure of the request alone, the retry went out on the old session, unknown to the new server, and failed
        (``Session terminated``; reviews of the fix for #343's review). A server replaced after it sent ``200``
        headers: the request fails alone, its retry finds the old session gone (404), and the session is reset once
        more for it, as for a first attempt: it reconnects and gets its answer (review on 265cab73)."""
        with _cut_stream_server(mode, cut=("tools/list",)) as (server, url):
            client = MCPServer(name="cut", transport="http", url=url, timeout=60, auth=_ReadsBodies() if auth else None)
            try:
                assert await asyncio.wait_for(client.resolve(), 10) == []
                assert server.inits == 2
            finally:
                await client.close()

    @pytest.mark.parametrize("token_request", ["form", "json-rpc login", "after the answer"])
    async def test_a_token_request_cut_short_keeps_its_cause(self, token_request):
        """An auth flow that asks an identity provider for a token before the request, which answers ``200`` and cuts
        its body: that response is not the MCP request's, so its read error is not taken for an answer that ended. The
        connection fails with the error itself, as on ``main`` (review on 265cab73: it read "the response ended
        without an answer" though the MCP server received nothing). Also when the token request is a JSON-RPC request
        whose id is the pending ``initialize``'s (0): known by its body, it was taken for the MCP request (review on
        dca23cb1). And when the flow asks for its token after the MCP request's own ``200``: the headers that response
        got were still counted for the token request's cut body (review of the fix)."""

        class TokenFirst(httpx.Auth):
            requires_response_body = True

            def __init__(self, token_url):
                self.token_url = token_url

            def auth_flow(self, request):
                if token_request == "after the answer":
                    yield request
                    yield httpx.Request("POST", self.token_url, data={"grant_type": "client_credentials"})
                    return
                if token_request == "form":
                    yield httpx.Request("POST", self.token_url, data={"grant_type": "client_credentials"})
                else:
                    yield httpx.Request("POST", self.token_url, json={"jsonrpc": "2.0", "method": "login", "id": 0})
                yield request

        with _cut_stream_server("eof") as (server, url):
            token_url = url.rsplit("/", 1)[0] + "/token"
            client = MCPServer(name="cut", transport="http", url=url, timeout=60, auth=TokenFirst(token_url))
            try:
                with pytest.raises(ConnectionError) as failed:
                    await asyncio.wait_for(client.resolve(), 10)
                assert "RemoteProtocolError" in str(failed.value), failed.value
                assert "ended without an answer" not in str(failed.value)
                assert server.inits == (token_request == "after the answer") and server.calls[0] == "token"
            finally:
                await client.close()

    async def test_auth_using_a_separate_client_preserves_its_read_error(self):
        with _cut_stream_server("eof") as (server, url), _cut_stream_server("eof") as (identity_server, identity_url):
            async with httpx.AsyncClient() as verifier:

                class VerifyResponse(httpx.Auth):
                    async def async_auth_flow(self, request):
                        response = yield request
                        response.raise_for_status()
                        await verifier.post(identity_url.rsplit("/", 1)[0] + "/token")

                client = MCPServer(transport="http", url=url, auth=VerifyResponse())
                try:
                    with pytest.raises(ConnectionError, match="RemoteProtocolError"):
                        await asyncio.wait_for(client.resolve(), 10)
                    assert server.inits == 1
                    assert identity_server.calls == ["token"]
                finally:
                    await client.close()

    async def test_a_requests_body_is_not_decoded_again(self, monkeypatch):
        """The session knows the POST's own request by the stream its client built it with, not by decoding its body:
        a ``tools/call``'s arguments are not parsed a second time on the event loop, on every request, auth or not
        (review on dca23cb1: 42.7 MiB of extra allocations for a 3.9 MiB call)."""
        marker = "rows-" + "x" * 64

        class Decodes:
            """``json`` as ``timbal.core.mcp`` sees it, noting what it decodes."""

            def __init__(self):
                self.texts = []

            def loads(self, text, *args, **kwargs):
                self.texts.append(text if isinstance(text, str) else bytes(text).decode(errors="replace"))
                return json.loads(text, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(json, name)

        decodes = Decodes()
        monkeypatch.setattr(sys.modules[MCPServer.__module__], "json", decodes)
        with _cut_stream_server("answer") as (_server, url):
            client = MCPServer(name="cut", transport="http", url=url, timeout=60)
            try:
                result = await asyncio.wait_for(
                    client._request(lambda s: s.call_tool("anything", {"rows": marker}), what="tools/call"), 10
                )
                assert result.content[0].text == "answered"
                assert not [text for text in decodes.texts if marker in text]
            finally:
                await client.close()

    def test_noting_posts_leaves_the_client_to_its_reference_count(self):
        """The client that notes its POSTs holds no reference to itself: a session's client, with its auth and its
        headers, is freed when the session lets go of it, not at the next cyclic collection (review of the fix)."""
        client = httpx.AsyncClient(headers={"Authorization": "Bearer secret"})
        _note_posts(client)
        assert client.build_request("POST", "http://127.0.0.1/mcp", json={}).method == "POST"
        freed = weakref.ref(client)
        collecting = gc.isenabled()
        gc.disable()
        try:
            del client
            assert freed() is None
        finally:
            if collecting:
                gc.enable()

    def test_a_client_whose_build_request_is_not_a_method_is_left_as_it_is(self):
        """A client class whose ``build_request`` is no plain method (a ``classmethod``, a ``staticmethod``: what
        ``httpx.AsyncClient`` may be patched to) is not wrapped, and builds its requests as before: called with the
        client as an extra argument it raised ``TypeError`` (review of the fix)."""

        class Built(httpx.AsyncClient):
            @classmethod
            def build_request(cls, method, url, **kwargs):
                return httpx.Request(method, url, **kwargs)

        client = Built()
        _note_posts(client)
        assert client.build_request("POST", "http://127.0.0.1/mcp", json={}).method == "POST"

    async def test_a_tools_list_whose_stream_ends_is_asked_again(self):
        """``tools/list`` changes nothing, so a lost answer is asked for again, as after a lost connection."""
        with _cut_stream_server("eof", cut=("tools/list",)) as (server, url):
            client = MCPServer(name="cut", transport="http", url=url, timeout=60)
            try:
                assert await asyncio.wait_for(client.resolve(), 10) == []
                assert server.calls == ["tools/list", "tools/list"]
            finally:
                await client.close()

    async def test_a_call_that_stopped_waiting_gets_nothing_sent_after_it(self, monkeypatch):
        """A request that timed out before its stream ended: the SDK's handling of it ended with the wait (#344), so
        no error for it reaches the session afterwards, nor a warning about one. Before, the stream's end sent one,
        which the session found no request waiting for."""
        seen, on_message = [], MCPServer._on_message

        async def recording(self, message):
            seen.append(message)
            return await on_message(self, message)

        monkeypatch.setattr(MCPServer, "_on_message", recording)
        with _cut_stream_server("eof") as (_server, url), structlog.testing.capture_logs() as logs:
            client = MCPServer(name="cut", transport="http", url=url, timeout=0.05)
            try:
                with pytest.raises(TimeoutError):
                    await _call(client)
                await asyncio.sleep(0.5)  # past the stream's end (0.2 s): it sent the error then
                assert not [m for m in seen if "timbal: the response stream ended" in str(m)], seen
                assert not [entry for entry in logs if entry.get("event") == "MCP session error"], logs
            finally:
                await client.close()


class TestAnsweredWriter:
    """What ``_fail_unanswered`` takes for a request's answer, without a server."""

    async def test_an_answer_whose_id_is_a_string_is_its_answer(self):
        """The SDK matches a response to its request after turning a string id into an int (``"1"`` for ``1``):
        so does the check. Compared as they came, the answer was taken for none, and a connection-closed error
        followed the caller's result into the session (review on #343)."""
        from mcp.shared.message import SessionMessage
        from timbal.core.mcp_requests import _Answered

        sent = []

        class Writer:
            async def send(self, item):
                sent.append(item)

        answered = _Answered(Writer(), 1)
        answer = mcp_types.JSONRPCResponse(jsonrpc="2.0", id="1", result={})
        await answered.send(SessionMessage(mcp_types.JSONRPCMessage(answer)))
        assert answered.answered and len(sent) == 1

    async def test_server_request_ids_keep_their_json_types(self):
        from mcp.shared.message import SessionMessage
        from timbal.core.mcp_requests import _Answered, _Requests

        class Writer:
            async def send(self, item):
                pass

        requests = _Requests()
        first = _Answered(Writer(), 10, requests)
        second = _Answered(Writer(), 11, requests)
        for call, callback_id in ((first, 1), (second, "1")):
            call.scope = anyio.CancelScope()
            question = mcp_types.JSONRPCRequest(jsonrpc="2.0", id=callback_id, method="roots/list")
            await call.send(SessionMessage(mcp_types.JSONRPCMessage(question)))

        assert requests.refused(1, httpx.Response(404))
        assert first.failure is not None and second.failure is None
        requests.done(first)
        assert requests.refused("1", httpx.Response(502))
        assert second.failure is not None and second.failure.code == 502


_STATUS_TOOLS = ("fail", "healthy", "ok", "long", "resume", "hold", "silent", "pings", "asks", "late")


class _StatusHandler(BaseHTTPRequestHandler):
    """A sessionful MCP server for #344: a status error on one request, and a request whose handling outlives its
    caller. Sessions have ids ``s1``, ``s2``, …; ``server.known.clear()`` makes those issued so far unknown, which it
    answers with ``server.unknown_status`` and a JSON-RPC error with ``id: null`` (``400``: what the TypeScript SDK's
    example server answers a session id it does not know). ``initialize`` answers ``server.init_status`` when set.
    ``tools/list`` answers ``server.list_status`` to its first ``server.failing_lists`` requests, the tools after.
    ``/redirect`` answers every request with ``307`` to ``/mcp``. ``POST /token`` answers ``500``.

    ``tools/call``, by tool name:

    - ``fail``: answers ``server.status`` (``server.failed`` is set once it did);
    - ``healthy``: answered once ``fail`` was; ``ok``: answered at once;
    - ``resume``: an event stream holding an event with an id (and ``retry: 10``), then a clean end. A resumption
      (``GET`` with ``Last-Event-ID``, noted in ``server.gets``) gets a comment and a clean end, which the SDK resumes
      again; the one after ``server.answer_after`` of them gets the answer instead (``None``: never);
    - ``hold``: an event stream that sends a comment every 20 ms until the client closes it;
    - ``silent``: no response at all, until the client closes the connection;
    - ``pings``: an event stream in which the server pings the client (request id ``"p1"``), then answers the call once
      the client's answer to the ping arrived (``server.pinged``), which it answers ``server.answer_status``;
    - ``asks``: the same with a ``roots/list`` request (``"r1"``), whose answer the tool waits for: when it answered our
      answer with an error status, the stream stays open (``hold``) instead.

    ``server.dropped`` is set once the client closed a ``hold`` / ``silent`` / refused ``asks`` request's connection.
    ``server.note_failure`` fails the first ``notifications/initialized``: ``"status"`` answers ``500``, ``"connection"``
    closes the connection without a response once ``server.release_note`` is set (``server.notes`` records it).
    ``tools/list`` serves the tools in ``server.tool_pages`` pages (``nextCursor`` ``page-2``, …; ``server.cursor_loop``
    sends ``page-2`` again after the last), noting each request's cursor in ``server.cursors``; the first
    ``server.stalled_lists`` listings are never answered, and the first one answered takes ``server.first_list_delay``
    seconds; ``server.restart_at_cursor`` (session ids) makes such a session unknown when it is asked for a later page
    after it served the first (answered ``server.unknown_status``), and sessions after ``s1`` list the tools renamed
    by ``server.renamed``;
    ``server.cursor_failure`` fails every request with a cursor: ``"error"`` with a JSON-RPC error, ``"stall"``
    with no answer, a status with that status. ``late`` is answered at
    once (the last tool listed).
    ``initialize`` sets ``server.init_started`` and takes ``server.init_delay`` seconds. A ``ping`` on a known session is
    answered (``server.pings`` counts them)."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def _send(self, status, body=b"", content_type="text/plain", session=None, headers=None):
        self.send_response(status)
        for header, value in (headers or {}).items():
            self.send_header(header, value)
        if body:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if session:
            self.send_header("Mcp-Session-Id", session)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, session=None):
        self._send(200, json.dumps(payload).encode(), "application/json", session)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _until_dropped(self, heartbeat):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not self.server.stopping.is_set():
            try:
                if heartbeat:
                    self._chunk(b": working\n\n")
                    time.sleep(0.02)
                    continue
                readable, _, _ = select.select([self.connection], [], [], 0.02)
                if readable and not self.connection.recv(1, socket.MSG_PEEK):
                    break
            except OSError:
                break
        else:
            return
        self.server.dropped.set()

    def _redirected(self):
        if not self.path.startswith("/redirect"):
            return False
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(307)
        self.send_header("Location", "/mcp")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def do_GET(self):
        server = self.server
        if self._redirected():
            return
        if self.headers.get("Last-Event-ID") is None:
            return self._send(405)  # no standalone stream
        server.gets.append(time.monotonic())
        self._stream()
        if server.answer_after is not None and len(server.gets) > server.answer_after:
            self._chunk(_CutStreamHandler._answer(server.request_id))
        else:
            self._chunk(b": still working\n\n")
        self._chunk(b"")

    def do_DELETE(self):
        if self._redirected():
            return
        if self.headers.get("Mcp-Session-Id") == self.server.stalled_delete:
            self.server.delete_started.set()
            self.server.release_delete.wait(10)
        self._send(204)

    def do_POST(self):
        server = self.server
        if self._redirected():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/token":
            server.calls.append("token")
            return self._send(500, b"identity provider down")
        method, session = body.get("method"), self.headers.get("Mcp-Session-Id")
        if method == "ping":
            server.ping_started.set()
            if server.pings == 0 and server.release_first_ping is not None:
                server.release_first_ping.wait(10)
            delays = server.ping_delays
            deadline = time.monotonic() + (delays[server.pings] if server.pings < len(delays) else 0)
            server.pings += 1
            while time.monotonic() < deadline and not server.stopping.is_set():
                time.sleep(0.01)
        if method == "initialize":
            server.init_started.set()
            if server.release_init is not None:
                server.release_init.wait(10)
            time.sleep(server.init_delay)
            if server.init_status:
                return self._send(server.init_status, b"unavailable")
            server.inits += 1
            session = f"s{server.inits}"
            server.known.add(session)
            result = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "status", "version": "0"},
            }
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": result}, session=session)
        if session not in server.known:
            server.unknown_methods.append(method)
            error = {"code": -32000, "message": "Bad Request: No valid session ID provided"}
            out = json.dumps({"jsonrpc": "2.0", "error": error, "id": None}).encode()
            return self._send(server.unknown_status, out, "application/json")
        if method == "notifications/initialized" and server.note_failure and not server.notes:
            server.notes.append(server.note_failure)
            if server.note_failure == "status":
                return self._send(500, b"refused")
            server.release_note.wait(10)
            self.close_connection = True
            return
        if body.get("id") in ("p1", "r1") and method is None:  # our answer to the server's ping / roots/list
            server.pinged.set()
            return self._send(server.answer_status)
        if method == "ping":
            if server.ping_status:
                self.send_response(server.ping_status)
                for header, value in server.ping_headers.items():
                    self.send_header(header, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": {}})
        if method not in ("tools/call", "tools/list"):
            return self._send(202)  # notifications
        if method == "tools/list":
            server.calls.append("tools/list")
            cursor = (body.get("params") or {}).get("cursor")
            server.cursors.append(cursor)
            if server.calls.count("tools/list") <= server.stalled_lists:
                return self._until_dropped(heartbeat=False)  # never answered
            if server.calls.count("tools/list") == 1:
                time.sleep(server.first_list_delay)
            if cursor is not None and session in server.restart_at_cursor and session in server.page_one_on:
                server.known.discard(session)  # the server restarts as it is asked for a later page
                return self._send(server.unknown_status, b"unknown session")
            if cursor is None:
                server.page_one_on.add(session)
            if cursor is not None and (session not in server.page_one_on or server.cursor_failure == "error"):
                error = {"code": -32602, "message": "Invalid cursor"}
                return self._json({"jsonrpc": "2.0", "id": body["id"], "error": error})
            if cursor is not None and server.cursor_failure == "stall":
                return self._until_dropped(heartbeat=False)
            if cursor is not None and server.release_cursor is not None:
                server.cursor_waiting.set()
                server.release_cursor.wait(10)
            if cursor is not None and isinstance(server.cursor_failure, int):
                return self._send(server.cursor_failure, b"page unavailable")
            if server.calls.count("tools/list") <= server.failing_lists:
                return self._send(server.list_status, b"try again", headers=server.status_headers)
            schema = {"type": "object", "properties": {}}
            size = -(-len(server.tool_names) // server.tool_pages)
            page = 0 if cursor is None else int((cursor or "page-2").removeprefix("page-")) - 1
            names = server.tool_names[page * size : (page + 1) * size]
            if session != "s1":  # the restarted server's version names some tools anew
                names = tuple(server.renamed.get(name, name) for name in names)
            result = {"tools": [{"name": name, "inputSchema": schema} for name in names]}
            for tool in result["tools"]:
                if tool["name"] in server.output_schemas:
                    tool["outputSchema"] = server.output_schemas[tool["name"]]
            if cursor is not None:
                result["tools"].extend(server.extra_cursor_tools)
            if page + 1 < server.tool_pages:
                result["nextCursor"] = server.second_cursor if page == 0 else f"page-{page + 2}"
            elif server.cursor_loop and server.tool_pages > 1:
                result["nextCursor"] = server.second_cursor  # a server that sends a cursor it already sent
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": result})
        name = body["params"]["name"]
        server.calls.append(name)
        answer = {"content": [{"type": "text", "text": "answered"}], "isError": False}
        if server.structured_result is not None:
            answer["structuredContent"] = server.structured_result
        if name == "fail":
            self._send(server.status, b"it failed", headers=server.status_headers)
            server.failed.set()
            return
        if name in ("healthy", "ok", "long", "late"):
            if name == "healthy":
                server.failed.wait(10)
            if name == "long":  # answered once a ping came, and after any reset it led to
                server.ping_started.wait(10)
                time.sleep(0.3)
            if server.expire_after_tool and session == "s1":
                server.known.discard(session)
            return self._json({"jsonrpc": "2.0", "id": body["id"], "result": answer})
        server.request_id = body["id"]
        if name == "resume":
            self._stream()
            note = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x"}}
            self._chunk(b"id: 1\nretry: 10\ndata: %s\n\n" % json.dumps(note).encode())
            self._chunk(b"")
            return
        if name == "asks":
            self._stream()
            ask = json.dumps({"jsonrpc": "2.0", "id": "r1", "method": "roots/list"}).encode()
            self._chunk(b"event: message\ndata: %s\n\n" % ask)
            server.pinged.wait(10)
            if server.optional_roots:
                time.sleep(0.1)  # the refusal arrives before the tool finishes independently
            elif server.answer_status >= 400:
                return self._until_dropped(heartbeat=True)
            self._chunk(_CutStreamHandler._answer(body["id"]))
            self._chunk(b"")
            return
        if name == "pings":
            self._stream()
            self._chunk(
                b"event: message\ndata: %s\n\n" % json.dumps({"jsonrpc": "2.0", "id": "p1", "method": "ping"}).encode()
            )
            server.pinged.wait(10)
            self._chunk(_CutStreamHandler._answer(body["id"]))
            self._chunk(b"")
            return
        if name == "hold":
            self._stream()
        self._until_dropped(heartbeat=name == "hold")


@contextlib.contextmanager
def _status_server(**settings):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StatusHandler)
    server.status, server.list_status, server.failing_lists = 500, 503, 0
    server.unknown_status, server.init_status, server.answer_after = 400, None, None
    server.inits, server.calls, server.gets, server.known, server.request_id = 0, [], [], set(), None
    server.failed, server.dropped, server.stopping = threading.Event(), threading.Event(), threading.Event()
    server.note_failure, server.notes, server.pinged, server.answer_status = None, [], threading.Event(), 202
    server.release_note, server.init_started, server.init_delay, server.pings = (
        threading.Event(),
        threading.Event(),
        0,
        0,
    )
    server.ping_started, server.ping_delays, server.ping_status, server.ping_headers = threading.Event(), [], None, {}
    server.status_headers = {}
    server.tool_pages, server.cursor_loop, server.cursors, server.stalled_lists = 1, False, [], 0
    server.second_cursor = "page-2"
    server.tool_names = _STATUS_TOOLS
    server.first_list_delay, server.cursor_failure = 0, None
    server.restart_at_cursor, server.renamed, server.page_one_on = set(), {}, set()
    server.output_schemas = {}
    server.release_cursor, server.extra_cursor_tools, server.structured_result = None, [], None
    server.cursor_waiting = threading.Event()
    server.release_first_ping = None
    server.unknown_methods = []
    server.expire_after_tool = server.optional_roots = False
    server.release_init = None
    server.stalled_delete = None
    server.delete_started = threading.Event()
    server.release_delete = threading.Event()
    for key, value in settings.items():
        setattr(server, key, value)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join(10)


async def _tool(client, name, timeout=10):
    return await asyncio.wait_for(client._request(lambda s: s.call_tool(name, {}), what="tools/call"), timeout)


class TestStatusErrors:
    """A status error on one request fails that request alone (#344). The SDK raises it (``raise_for_status``) in the
    task that handles the request's POST, which runs in the transport's task group: the transport ended with it, every
    call in flight on the session failed as "connection lost", and the next one opened a new session."""

    @pytest.mark.parametrize("status", [500, 503, 429, 401, 413])
    @pytest.mark.parametrize("auth", [None, "reads bodies"])
    async def test_a_status_error_fails_its_own_call_alone(self, status, auth):
        """The failing call gets the status; another call in flight on the session gets its answer, and so does the
        next one, on the same session. Also with an auth flow that reads every body before the SDK does."""
        with _status_server(status=status) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60, auth=_ReadsBodies() if auth else None)
            try:
                healthy = asyncio.ensure_future(_tool(client, "healthy", 20))
                await until(lambda: "healthy" in server.calls, 10)
                with pytest.raises(McpError, match=rf"MCP server 'st': tools/call failed: HTTP {status} ") as failed:
                    await _tool(client, "fail")
                assert failed.value.error.code == status
                assert (await healthy).content[0].text == "answered"
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls.count("fail") == 1  # not sent again: the tool may have run
                assert server.inits == 1  # kept: the session answered its ping (a 429 is not even pinged)
                assert server.pings == (0 if status == 429 else 1)
            finally:
                await client.close()

    async def test_redirect_opt_out_stops_before_initializing_the_target(self):
        with _status_server() as (server, url):
            redirect = url.rsplit("/", 1)[0] + "/redirect"
            client = MCPServer(name="st", transport="http", url=redirect, follow_redirects=False)
            try:
                with pytest.raises(ConnectionError, match="307"):
                    await asyncio.wait_for(client.resolve(), 10)
                assert not server.init_started.is_set()
            finally:
                await client.close()

    async def test_redirect_opt_out_still_allows_auth_retries(self):
        # HTTPX counts auth retries against max_redirects, even when follow_redirects is false.
        class Refresh(httpx.Auth):
            def auth_flow(self, request):
                response = yield request
                if response.status_code == 401:
                    server.init_status = None
                    yield request

        with _status_server(init_status=401) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, follow_redirects=False, auth=Refresh())
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
            finally:
                await client.close()

    async def test_a_status_error_after_a_redirect_is_the_requests_own(self):
        """A POST redirected (``307``) before its status: the request that got it carries the POST's body."""
        with _status_server() as (server, url):
            client = MCPServer(name="st", transport="http", url=url.rsplit("/", 1)[0] + "/redirect", timeout=60)
            try:
                with pytest.raises(McpError, match="tools/call failed: HTTP 500 "):
                    await _tool(client, "fail")
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
            finally:
                await client.close()

    async def test_the_model_sees_the_status(self):
        with _status_server() as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tools = {tool.name: tool for tool in await asyncio.wait_for(client.resolve(), 10)}
                result = await asyncio.wait_for(tools["st__fail"]().collect(), 10)
                assert result.status.code == "error"
                assert "HTTP 500 Internal Server Error" in result.error["message"], result.error
            finally:
                await client.close()

    async def test_a_tools_list_that_got_a_status_error_is_asked_again_on_its_session(self):
        """``tools/list`` changes nothing, so it is asked once more, as after a lost connection; on the same session."""
        with _status_server(failing_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert len(await asyncio.wait_for(client.resolve(), 10)) == len(_STATUS_TOOLS)
                assert server.calls == ["tools/list", "tools/list"]
                assert server.inits == 1
            finally:
                await client.close()

    async def test_a_tools_list_that_keeps_getting_a_status_error_fails_with_it(self):
        with _status_server(failing_lists=5) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                with pytest.raises(McpError, match="tools/list failed: HTTP 503 Service Unavailable"):
                    await asyncio.wait_for(client.resolve(), 10)
                assert server.calls == ["tools/list", "tools/list"]
                assert server.inits == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("status", [400, 401, 403, 410, 502, 503])
    @pytest.mark.parametrize("what", ["tools/list", "tools/call"])
    async def test_a_session_the_server_no_longer_knows_is_opened_again(self, status, what):
        """A server (or a gateway whose backend for the session id went away) that answers a session it no longer knows
        with a status other than ``404``: the TypeScript SDK's example answers ``400``, a load balancer ``502``. The ping
        after the failure gets the status too, so the session is reset: ``tools/list`` is asked again on a new one, and
        the ``tools/call`` fails with its status, the next one going out on a new session. Kept, every later request
        failed with the status until ``close()`` (review of #344); on ``main`` any status ended the session."""
        with _status_server(unknown_status=status) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                server.known.clear()  # the server restarted
                if what == "tools/list":
                    listed = await asyncio.wait_for(
                        client._request(lambda s: s.list_tools(), what="tools/list", idempotent=True), 10
                    )
                    assert len(listed.tools) == len(_STATUS_TOOLS)
                else:
                    with pytest.raises(McpError, match=rf"tools/call failed: HTTP {status} "):
                        await _tool(client, "ok")
                    assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 2
            finally:
                await client.close()

    @pytest.mark.parametrize("status", [429, 404, 503])
    async def test_a_tool_call_keeps_its_result_when_the_tools_list_after_it_fails(self, status):
        """On a session that has not listed the tools, ``call_tool`` lists them after the tool's answer, to validate it.
        That listing failing lost the result: the call was reported failed with the listing's status, and after a
        ``404`` ("Session terminated") sent again on a new session, running the tool twice (review of #344)."""
        with _status_server(failing_lists=1, list_status=status) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls == ["ok", "tools/list"]  # the tool ran once
            finally:
                await client.close()

    @pytest.mark.parametrize(("unknown_status", "ping_delay"), [(400, 1.2), (404, 0), (502, 0), (503, 0), (408, 0)])
    async def test_expired_session_during_validation_preserves_both_tool_results(self, unknown_status, ping_delay):
        with _status_server(expire_after_tool=True, unknown_status=unknown_status, ping_delays=[ping_delay]) as (
            server,
            url,
        ):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls == ["ok", "ok", "tools/list"]
                assert "tools/call" not in server.unknown_methods
                assert server.inits == 2
            finally:
                await client.close()

    @pytest.mark.parametrize(
        ("status", "headers", "expected_pings"),
        [(500, {}, 1), (503, {}, 1), (408, {}, 1), (429, {}, 0), (503, {"Retry-After": "1"}, 0)],
    )
    async def test_concurrent_calls_share_the_check_after_a_validation_failure(self, status, headers, expected_pings):
        with _status_server(failing_lists=1, list_status=status, status_headers=headers, ping_delays=[0.2]) as (
            server,
            url,
        ):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.pings == 0
                results = await asyncio.gather(_tool(client, "ok"), _tool(client, "ok"))
                assert [r.content[0].text for r in results] == ["answered", "answered"]
                assert server.pings == expected_pings and server.inits == 1
            finally:
                await client.close()

    async def test_completed_result_is_returned_before_a_slow_probe_and_stalled_delete(self):
        with _status_server(expire_after_tool=True, unknown_status=400, ping_delays=[0.75], stalled_delete="s1") as (
            server,
            url,
        ):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert not server.ping_started.is_set() and not server.delete_started.is_set()
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.delete_started.is_set() and server.inits == 2
                assert "tools/call" not in server.unknown_methods
            finally:
                server.release_delete.set()
                await client.close()

    async def test_cancelled_session_check_is_retried_before_dispatch(self):
        with _status_server(expire_after_tool=True, unknown_status=502, ping_delays=[2]) as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                checking = asyncio.create_task(_tool(client, "ok"))
                await until(server.ping_started.is_set, 5)
                with pytest.raises(TimeoutError, match="timed out waiting for the session check"):
                    await client._request(lambda s: s.call_tool("ok", {}), what="tools/call", timeout=0.1)
                checking.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await checking
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls.count("ok") == 2 and "tools/call" not in server.unknown_methods
            finally:
                await client.close()

    async def test_a_ping_cannot_clear_a_validation_failure_that_happened_after_it_started(self):
        release_ping = threading.Event()
        with _status_server(failing_lists=2, list_status=502, release_first_ping=release_ping) as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            other = asyncio.create_task(_tool(client, "healthy"))
            tasks = [other]
            try:
                await until(lambda: "healthy" in server.calls, 5)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                checking = asyncio.create_task(_tool(client, "ok"))
                tasks.append(checking)
                await until(server.ping_started.is_set, 5)
                server.failed.set()  # let the other tool answer and its validation listing fail
                assert (await other).content[0].text == "answered"
                release_ping.set()
                assert (await checking).content[0].text == "answered"
                assert server.pings == 2 and server.inits == 1
            finally:
                release_ping.set()
                server.failed.set()
                await asyncio.gather(*tasks, return_exceptions=True)
                await client.close()

    async def test_close_before_reuse_bounds_teardown_without_probing(self):
        with _status_server(expire_after_tool=True, unknown_status=400, stalled_delete="s1") as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                await asyncio.wait_for(client.close(), 3)
                assert server.delete_started.is_set() and server.pings == 0
            finally:
                server.release_delete.set()
                await client.close()

    async def test_unanswered_probe_preserves_an_executing_tool(self):
        with _status_server(failing_lists=1, list_status=502, ping_delays=[2]) as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            healthy = client._make_tool(mcp_types.Tool(name="healthy", inputSchema={}))
            executing = asyncio.create_task(healthy.handler())
            try:
                await until(lambda: "healthy" in server.calls, 5)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                with pytest.raises(TimeoutError, match="could not verify the session before reuse"):
                    await client._request(lambda s: s.call_tool("ok", {}), what="tools/call", timeout=0.2)
                server.failed.set()
                assert await executing == "answered"
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls.count("ok") == 2 and server.inits == 1
            finally:
                server.failed.set()
                await asyncio.gather(executing, return_exceptions=True)
                await client.close()

    @pytest.mark.parametrize("error", [anyio.ClosedResourceError, ConnectionError])
    async def test_failed_probe_reconnects_even_with_a_tool_on_the_old_session(self, monkeypatch, error):
        with _status_server(failing_lists=1, list_status=502) as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            healthy = client._make_tool(mcp_types.Tool(name="healthy", inputSchema={}))
            executing = asyncio.create_task(healthy.handler())
            try:
                await until(lambda: "healthy" in server.calls, 5)
                assert (await _tool(client, "ok")).content[0].text == "answered"

                async def failed_ping():
                    raise error()

                monkeypatch.setattr(client._session, "send_ping", failed_ping)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 2 and server.calls.count("ok") == 2
            finally:
                server.failed.set()
                await asyncio.gather(executing, return_exceptions=True)
                await client.close()

    async def test_unanswered_probe_replaces_an_idle_suspect_session(self):
        with _status_server(expire_after_tool=True, unknown_status=502, ping_delays=[2]) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=0.5)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 2 and "tools/call" not in server.unknown_methods
            finally:
                await client.close()

    @pytest.mark.parametrize("cancel_setup", [False, True])
    async def test_stalled_delete_cannot_hold_close_or_cancelled_setup(self, cancel_setup):
        release = threading.Event() if cancel_setup else None
        with _status_server(stalled_delete="s1", release_init=release) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=None)
            try:
                if release is not None:
                    pending = asyncio.create_task(client.resolve())
                    assert await asyncio.to_thread(server.init_started.wait, 10)
                    owner = client._owner_task
                    pending.cancel()
                    release.set()  # The cancelled opener still gets the session ID and can send DELETE.
                else:
                    await client.resolve()
                    owner = client._session_task
                    pending = asyncio.create_task(client.close())
                assert await asyncio.to_thread(server.delete_started.wait, 10)
                done, _ = await asyncio.wait({pending}, timeout=3)
                assert done, "shutdown waited for the server to answer DELETE"
                if cancel_setup:
                    assert pending.cancelled()
                else:
                    pending.result()
                assert owner.done() and client._owner_task is None
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 2
            finally:
                if release is not None:
                    release.set()
                server.release_delete.set()
                await client.close()

    async def test_stale_session_reset_can_reconnect_while_delete_is_unanswered(self):
        with _status_server(stalled_delete="s1") as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=1)
            try:
                await client.resolve()
                server.known.clear()
                with pytest.raises(McpError, match="HTTP 400"):
                    await _tool(client, "ok", timeout=3)
                assert server.delete_started.is_set()
                assert (await _tool(client, "ok", timeout=3)).content[0].text == "answered"
                assert server.inits == 2
            finally:
                server.release_delete.set()
                await client.close()

    async def test_a_status_error_on_the_handshake_fails_the_connect_with_it(self):
        with _status_server(init_status=503) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                with pytest.raises(ConnectionError, match="503 Service Unavailable"):
                    await asyncio.wait_for(client.resolve(), 10)
            finally:
                await client.close()

    async def test_a_status_error_of_an_auth_flows_own_request_is_not_the_servers(self):
        """An auth flow that asks an identity provider for a token before each request on the session, and raises for
        the provider's ``500``: that status is not the MCP server's answer, and ends the session as on ``main``."""

        class TokenFirst(httpx.Auth):
            def __init__(self, token_url):
                self.token_url = token_url

            async def async_auth_flow(self, request):
                if b'"tools/call"' in request.content:
                    response = yield httpx.Request("POST", self.token_url, json={})
                    response.raise_for_status()
                yield request

        with _status_server() as (server, url):
            token_url = url.rsplit("/", 1)[0] + "/token"
            client = MCPServer(name="st", transport="http", url=url, timeout=60, auth=TokenFirst(token_url))
            try:
                with pytest.raises(ConnectionError, match="connection lost during tools/call"):
                    await _tool(client, "ok")
                assert server.calls == ["token"] and server.inits == 1
                listed = await client._request(lambda s: s.list_tools(), what="tools/list", idempotent=True)
                assert len(listed.tools) == len(_STATUS_TOOLS) and server.inits == 2
            finally:
                await client.close()


class TestHandlingEndsWithItsCaller:
    """The SDK handles each request in a task of its own, which went on after ``_request`` stopped waiting for the
    answer (#344): it resumed an event stream that kept ending cleanly for as long as the server let it (its retry
    count starts again after each one), and held a response nobody would read open for as long as the server did
    (the read timeout is unbounded). It now ends when its caller stops waiting; a caller still waiting gets a late
    answer."""

    @pytest.mark.parametrize("stop", ["timeout", "cancelled"])
    async def test_a_resumption_stops_once_its_caller_stops_waiting(self, stop):
        with _status_server() as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=1.0 if stop == "timeout" else 60)
            try:
                call = asyncio.ensure_future(_tool(client, "resume"))
                await until(lambda: len(server.gets) >= 2, 10)  # resumed, and resumed again
                if stop == "cancelled":
                    call.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await call
                else:
                    with pytest.raises(TimeoutError):
                        await call
                seen = len(server.gets)
                await asyncio.sleep(0.3)  # 30 retry intervals: it resumed all along
                assert len(server.gets) <= seen + 1  # one already on its way
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
            finally:
                await client.close()

    async def test_a_caller_still_waiting_gets_the_answer_of_a_later_resumption(self):
        import traceback

        depths = []

        class TrackResumptions(httpx.Auth):
            def auth_flow(self, request):
                if "Last-Event-ID" in request.headers:
                    depths.append(sum(1 for _ in traceback.walk_stack(None)))
                yield request

        with _status_server(answer_after=3) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=10, auth=TrackResumptions())
            try:
                assert (await _tool(client, "resume")).content[0].text == "answered"
                assert server.calls.count("resume") == 1
                assert len(server.gets) == len(depths) == 4
                assert len(set(depths)) == 1, depths  # Each clean ending used to add another SDK frame (#372).
            finally:
                await client.close()

    @pytest.mark.parametrize("tool", ["hold", "silent"])
    @pytest.mark.parametrize("stop", ["timeout", "cancelled"])
    async def test_a_response_nobody_waits_for_is_let_go(self, tool, stop):
        """An event stream the server keeps open, and a response that never comes: their connection is closed."""
        with _status_server() as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=0.3 if stop == "timeout" else 60)
            try:
                call = asyncio.ensure_future(_tool(client, tool))
                await until(lambda: tool in server.calls, 10)
                if stop == "cancelled":
                    call.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await call
                else:
                    with pytest.raises(TimeoutError):
                        await call
                await until(server.dropped.is_set, 5)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
            finally:
                await client.close()


class TestMessagesAlone:
    """The SDK sends a notification, or our answer to a server's request, in its writer's own task, which caught any
    error of its POST and ended: the session stayed up unable to send anything, every later request failing with
    ``ClosedResourceError`` until ``close()`` (#344). An error status now drops that message alone; any other failure
    ends the session, and the next request reconnects."""

    async def test_a_notification_refused_with_a_status_is_dropped(self):
        with _status_server(note_failure="status") as (server, url), structlog.testing.capture_logs() as logs:
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert len(await asyncio.wait_for(client.resolve(), 10)) == len(_STATUS_TOOLS)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.notes == ["status"] and server.inits == 1
                dropped = [entry for entry in logs if entry.get("event") == "MCP server refused a message; dropped"]
                assert [(e["message"], e["status"]) for e in dropped] == [("notifications/initialized", 500)]
            finally:
                await client.close()

    async def test_our_answer_to_a_ping_refused_with_a_status_is_dropped(self):
        """Our answer to the server's ping gets a ``500``: the call the server answers next still gets its answer."""
        with _status_server(answer_status=500) as (server, url), structlog.testing.capture_logs() as logs:
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "pings")).content[0].text == "answered"
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
                dropped = [entry for entry in logs if entry.get("event") == "MCP server refused a message; dropped"]
                assert [e["message"] for e in dropped] == ["the answer to the server's request 'p1'"]
            finally:
                await client.close()

    async def test_tool_can_answer_after_its_optional_callback_was_refused(self):
        with _status_server(answer_status=404, optional_roots=True) as (server, url):
            client = MCPServer(name="st", transport="http", url=url)
            try:
                assert (await _tool(client, "asks")).content[0].text == "answered"
                assert server.calls.count("asks") == 1 and server.pings == 0
            finally:
                await client.close()

    @pytest.mark.parametrize("answer_status", [502, 404, 202])
    async def test_an_unanswered_tool_reports_its_callback_refusal_at_its_deadline(self, answer_status):
        """A required roots/list reply was refused. Its tool stays pending until its deadline, then reports the status."""
        with _status_server(answer_status=answer_status) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=1)
            try:
                if answer_status == 202:
                    assert (await _tool(client, "asks")).content[0].text == "answered"
                else:
                    message = f"tools/call failed: our answer to a request the server made during it failed: HTTP {answer_status} "
                    with pytest.raises(McpError, match=message):
                        await _tool(client, "asks")
                    await until(server.dropped.is_set, 5)
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.inits == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("what", ["tools/list", "tools/call"])
    async def test_a_notification_that_could_not_be_sent_ends_the_session(self, what):
        """The connection closes before any response to ``notifications/initialized``, while the first request waits
        to go out behind it: that request never went out. ``tools/list`` is asked again, on a new session;
        ``tools/call`` fails as a lost connection (``call_tool`` may list the tools after the tool ran, so it is not
        sent again), and the next one goes out on a new session."""
        with _status_server(note_failure="connection") as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)

            def queued():  # the first request waits to go out behind the notification
                session = client._session
                return session is not None and session._write_stream.statistics().tasks_waiting_send > 0

            try:
                if what == "tools/list":
                    first = asyncio.ensure_future(asyncio.wait_for(client.resolve(), 10))
                else:
                    first = asyncio.ensure_future(_tool(client, "ok"))
                await until(queued, 10)
                server.release_note.set()
                if what == "tools/list":
                    assert len(await first) == len(_STATUS_TOOLS)
                else:
                    with pytest.raises(ConnectionError, match="connection lost during tools/call"):
                        await first
                    assert (await _tool(client, "ok")).content[0].text == "answered"
                    assert server.calls.count("ok") == 1  # the first never went out
                assert server.notes == ["connection"] and server.inits == 2
            finally:
                server.release_note.set()
                await client.close()

    async def test_a_session_that_could_not_send_after_its_opener_left_reports_its_error(self):
        """A connect whose caller is cut during ``initialize`` (HTTP handshakes go on), then a
        ``notifications/initialized`` that cannot be sent: the owner task ends with ``_MessageNotSent`` in an exception
        group, which it logs instead of leaving it for asyncio to report as never retrieved (review of #344)."""
        with _status_server(note_failure="connection", init_delay=0.4) as (server, url):
            server.release_note.set()
            client = MCPServer(name="st", transport="http", url=url, timeout=10)
            try:
                connect = asyncio.ensure_future(client._connect())
                await until(server.init_started.is_set, 5)
                owner = client._owner_task
                assert owner is not None
                connect.cancel()
                await asyncio.wait({connect}, timeout=10)
                await asyncio.wait({owner}, timeout=10)
                assert owner.done() and server.notes == ["connection"]
                assert not owner._log_traceback, owner.exception()  # asyncio would log it as never retrieved
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_request_its_caller_left_before_it_went_out_is_not_sent(self):
        """The SDK starts the task that POSTs a request once the session handed it over; a caller that stopped waiting
        before that task began leaves nothing to send."""
        from mcp.shared.message import SessionMessage
        from timbal.core.mcp_requests import _end_with_callers, _fail_unanswered

        posted = []

        class Transport:
            async def _handle_post_request(self, ctx):
                posted.append(ctx.session_message.message.root.id)

            async def _handle_json_response(self, *args):
                pass

            async def _handle_sse_response(self, *args):
                pass

            def get_session_id(self):
                return "s1"

        class Writer:
            async def send(self, item):
                pass

        @dataclasses.dataclass
        class Context:
            session_message: Any
            read_stream_writer: Any

        def context(request_id):
            request = mcp_types.JSONRPCRequest(jsonrpc="2.0", id=request_id, method="tools/list")
            return Context(SessionMessage(mcp_types.JSONRPCMessage(request)), Writer())

        transport = Transport()
        requests = _fail_unanswered(transport.get_session_id)
        session = types.SimpleNamespace(_response_streams={})
        _end_with_callers(session, requests)
        session._response_streams[1] = object()  # a caller waits for request 1, none for request 2
        await transport._handle_post_request(context(1))
        await transport._handle_post_request(context(2))
        assert posted == [1]


class TestThePingAfterAStatus:
    """After an error status, the session is pinged to find out whether it is gone (``MCPServer._session_gone``; review
    of #344)."""

    async def test_a_close_during_the_ping_does_not_hold_the_failed_call(self):
        """The ping was not raced against the session's owner: torn down under it, the failed call waited out the
        ping's bound (10 s) before it raised its status."""
        with _status_server(ping_delays=[30]) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                failing = asyncio.ensure_future(_tool(client, "fail", 30))
                await until(server.ping_started.is_set, 10)
                started = time.monotonic()
                await asyncio.wait_for(client.close(), 10)
                with pytest.raises(McpError, match="tools/call failed: HTTP 500 "):
                    await failing
                assert time.monotonic() - started < 2
            finally:
                await client.close()

    async def test_a_tools_list_whose_ping_another_reset_overtook_is_asked_again(self):
        """The server restarted (it answers ``400`` to the old session id). A ``tools/list`` gets the ``400``, and its
        ping is slow; a ``tools/call`` gets the ``400`` too, its ping finds the session gone, and resets it. The
        listing's ping, cut by that reset, waited out its bound, found nothing, and the listing failed with the
        ``400``: it is asked again on the new session instead."""
        with _status_server(ping_delays=[3, 0]) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                server.known.clear()  # the server restarted
                started = time.monotonic()
                listing = asyncio.ensure_future(
                    asyncio.wait_for(client._request(lambda s: s.list_tools(), what="tools/list", idempotent=True), 30)
                )
                await until(server.ping_started.is_set, 10)  # the listing's ping is out
                with pytest.raises(McpError, match="tools/call failed: HTTP 400 "):
                    await _tool(client, "ok")
                assert len((await listing).tools) == len(_STATUS_TOOLS)
                assert time.monotonic() - started < 2.5 and server.inits == 2
            finally:
                await client.close()

    @pytest.mark.parametrize("ping", ["429", "503 with Retry-After"])
    async def test_a_session_whose_ping_is_told_to_try_later_is_kept(self, ping):
        """A call gets a ``503``, and the ping after it a rate limit (or a server shedding load): no sign the session is
        gone, so a call in flight on it is not failed by a reset. ``503`` without ``Retry-After`` on the ping counts as
        gone (``test_a_session_the_server_no_longer_knows_is_opened_again``)."""
        status, headers = (429, {}) if ping == "429" else (503, {"Retry-After": "1"})
        with _status_server(status=503, ping_status=status, ping_headers=headers) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                long = asyncio.ensure_future(_tool(client, "long", 20))
                await until(lambda: "long" in server.calls, 10)
                with pytest.raises(McpError, match="tools/call failed: HTTP 503 "):
                    await _tool(client, "fail")
                assert (await long).content[0].text == "answered"
                assert server.pings == 1 and server.inits == 1
            finally:
                await client.close()

    @pytest.mark.parametrize("told", ["429", "503 with Retry-After"])
    async def test_a_request_told_to_try_later_is_neither_pinged_nor_asked_again(self, told):
        """A rate limit on the request itself: nothing to find out about the session, and a ``tools/list`` asked again
        at once would get the same answer (review of #344)."""
        status, headers = (429, {}) if told == "429" else (503, {"Retry-After": "1"})
        with _status_server(failing_lists=5, list_status=status, status_headers=headers) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                with pytest.raises(McpError, match=f"tools/list failed: HTTP {status} "):
                    await asyncio.wait_for(
                        client._request(lambda s: s.list_tools(), what="tools/list", idempotent=True), 10
                    )
                assert server.calls == ["tools/list"] and server.pings == 0 and server.inits == 1
            finally:
                await client.close()


class TestToolPages:
    """``tools/list`` is paginated: a server that has more tools than fit a page sends ``nextCursor``. ``resolve()``
    listed the first page alone, so the tools on later pages were never offered to the model (#370)."""

    @pytest.mark.parametrize("discover", [True, False], ids=["discovery", "validation"])
    @pytest.mark.parametrize("repeat", [False, True], ids=["complete", "repeated-cursor"])
    async def test_empty_cursor_reaches_the_next_page(self, discover, repeat):
        with _status_server(
            tool_names=("other", "ok"),
            tool_pages=2,
            second_cursor="",
            cursor_loop=repeat,
            output_schemas={"ok": {"type": "object"}},
        ) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                if discover:
                    assert [tool.name for tool in await client.resolve()] == ["ok", "other"]
                else:
                    with pytest.raises(RuntimeError, match="did not return structured content"):
                        await _tool(client, "ok")
                assert server.cursors == [None, ""]
                entry = client._session._timbal_listed_schemas.entries["ok"]
                assert entry.status == ("provisional" if repeat else "confirmed")
            finally:
                await client.close()

    async def test_resolve_lists_every_page(self):
        with _status_server(tool_pages=3) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tools = await asyncio.wait_for(client.resolve(), 10)
                assert [tool.name for tool in tools] == sorted(f"st__{name}" for name in _STATUS_TOOLS)
                assert server.cursors == [None, "page-2", "page-3"]
                await asyncio.wait_for(client.resolve(), 10)
                assert len(server.cursors) == 3  # complete: kept
            finally:
                await client.close()

    @pytest.mark.parametrize("failure", ["error", "stall", 503])
    async def test_a_later_page_that_fails_keeps_the_pages_listed(self, failure):
        """A later page refused with an error of the server's own (a cursor it no longer takes), one that never answers,
        or one that keeps getting a status: the pages listed are kept, and listed again at the next run. Listed as one
        request, a page that timed out or failed lost them all, where a single request had found the first page's tools
        (review, and Bugbot on #373). Each page is its own request, with its own timeout and retries."""
        with (
            _status_server(tool_pages=2, cursor_failure=failure) as (server, url),
            structlog.testing.capture_logs() as logs,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=0.5)
            try:
                tools = await asyncio.wait_for(client.resolve(), 10)
                first_page = _STATUS_TOOLS[: len(_STATUS_TOOLS) // 2]
                assert [tool.name for tool in tools] == sorted(f"st__{name}" for name in first_page)
                kept = [
                    entry
                    for entry in logs
                    if entry.get("event") == "MCP tools/list page failed; keeping the pages listed"
                ]
                assert len(kept) == 1, logs
                pages = server.cursors.count("page-2")
                assert pages == (2 if failure == 503 else 1)  # a 5xx is asked again once, the page alone
                await asyncio.wait_for(client.resolve(), 10)  # another run: incomplete, so listed again
                assert server.cursors.count(None) == 2
            finally:
                await client.close()

    @pytest.mark.parametrize("unknown_status", [404, 400])
    async def test_a_listing_whose_session_changes_starts_again(self, unknown_status):
        """The replacement server renames a tool and rejects cursors from the previous session.
        For either restart status, the first request on its new session must ask for page one."""
        renamed = {"fail": "fails"}
        with _status_server(tool_pages=2, restart_at_cursor={"s1"}, unknown_status=unknown_status, renamed=renamed) as (
            server,
            url,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tools = await asyncio.wait_for(client.resolve(), 10)
                names = [renamed.get(name, name) for name in _STATUS_TOOLS]
                assert [tool.name for tool in tools] == sorted(f"st__{name}" for name in names)
                assert server.inits == 2 and server.cursors == [None, "page-2", None, "page-2"]
            finally:
                await client.close()

    async def test_a_listing_whose_session_changes_again_keeps_one_sessions_pages(self):
        """The server restarts between pages again during the listing that started over: the pages listed on one
        session are kept, incomplete, so the next run lists again."""
        renamed = {"fail": "fails"}
        with (
            _status_server(tool_pages=2, restart_at_cursor={"s1", "s2"}, unknown_status=404, renamed=renamed) as (
                server,
                url,
            ),
            structlog.testing.capture_logs() as logs,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tools = await asyncio.wait_for(client.resolve(), 10)
                first_page = [renamed.get(name, name) for name in _STATUS_TOOLS[: len(_STATUS_TOOLS) // 2]]
                assert [tool.name for tool in tools] == sorted(f"st__{name}" for name in first_page)  # s2's own page
                assert [
                    entry
                    for entry in logs
                    if entry.get("event") == "MCP tools/list changed session again; keeping the pages listed"
                ]
                assert server.inits == 3
                await asyncio.wait_for(client.resolve(), 10)  # incomplete: listed again
                assert server.cursors.count(None) == 3
            finally:
                await client.close()

    async def test_a_first_page_that_fails_still_fails_resolve(self):
        with _status_server(failing_lists=5) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                with pytest.raises(McpError, match="tools/list failed: HTTP 503 "):
                    await asyncio.wait_for(client.resolve(), 10)
            finally:
                await client.close()

    async def test_a_tools_list_changed_during_a_listing_is_not_lost(self, monkeypatch):
        """The listing's pages may be older than the change: the next run lists again. Marked fresh, the change was
        lost until the next notification or ``close()``."""
        client = MCPServer(name="st", transport="http", url="http://127.0.0.1:9/mcp")
        changed = mcp_types.ServerNotification(
            mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
        )

        async def listing(_send, **_kwargs):
            await client._on_message(changed)  # arrives while the listing is out
            return mcp_types.ListToolsResult(tools=[mcp_types.Tool(name="ok", inputSchema={})])

        monkeypatch.setattr(client, "_request", listing)
        tools = await client.resolve()
        assert [tool.name for tool in tools] == ["st__ok"]
        assert client._tools_stale

    async def test_a_cursor_sent_again_ends_the_listing(self):
        """A server that sends a cursor it already sent would be listed forever: the listing ends there, with what it
        had, each tool once, and a warning."""
        with (
            _status_server(tool_pages=2, cursor_loop=True) as (server, url),
            structlog.testing.capture_logs() as logs,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tools = await asyncio.wait_for(client.resolve(), 10)
                assert [tool.name for tool in tools] == sorted(f"st__{name}" for name in _STATUS_TOOLS)
                assert server.cursors == [None, "page-2"]
                assert [entry for entry in logs if entry.get("event") == "MCP tools/list sent a cursor again"]
            finally:
                await client.close()


class TestTheListingAfterATool:
    """``call_tool`` lists the server's tools after a tool's answer when the tool's output schema is not known on the
    session (every tool's, on a session other than the one ``resolve()`` listed on), to validate the result. The tool
    has run by then: how that listing ends must not change the call's outcome (#371)."""

    @pytest.mark.parametrize("finish", ["complete", "deadline", "call-deadline", "cancelled", "page-error"])
    async def test_changed_first_duplicate_preserves_the_last_definition(self, monkeypatch, finish):
        if finish == "deadline":
            monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        duplicate = {"name": "ok", "inputSchema": {}, "outputSchema": {"type": "object", "required": ["count"]}}
        release = threading.Event()
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": {"type": "object"}},
            extra_cursor_tools=[duplicate],
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await client.resolve()
                if finish == "call-deadline":
                    client.timeout = 0.5
                server.output_schemas.clear()  # page one now accepts anything; the final occurrence still governs
                server.release_cursor = release
                if finish == "page-error":
                    server.cursor_failure = "error"
                    await _tool(client, "late")
                else:
                    lookup = asyncio.create_task(_tool(client, "late"))
                    await until(server.cursor_waiting.is_set, 5)

                entered = asyncio.Event()
                validate = client._session._validate_tool_result

                async def mark_validation(name, result):
                    entered.set()
                    await validate(name, result)

                monkeypatch.setattr(client._session, "_validate_tool_result", mark_validation)
                call = asyncio.create_task(_tool(client, "ok"))
                await asyncio.wait_for(entered.wait(), 5)
                if finish == "complete":
                    duplicate["outputSchema"]["required"] = ["updated"]
                    release.set()
                elif finish == "cancelled":
                    server.tool_names, server.tool_pages = ("late",), 1
                    monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 0)
                    await _tool(client, "late")
                required = "updated" if finish == "complete" else "count"
                with pytest.raises(RuntimeError, match=f"'{required}' is a required property"):
                    await call
                release.set()
                if finish != "page-error":
                    await lookup
            finally:
                release.set()
                await client.close()

    @pytest.mark.parametrize(("old", "new"), [(True, 1), (0, False)])
    @pytest.mark.parametrize("failure", ["error", "stall"])
    async def test_schema_comparison_distinguishes_booleans_from_numbers(self, monkeypatch, old, new, failure):
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)

        def schema(value):
            return {"type": "object", "properties": {"value": {"enum": [value]}}}

        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": schema(old)},
            structured_result={"value": new},
        ) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await client.resolve()
                server.output_schemas["ok"] = schema(new)
                server.cursor_failure = failure
                await _tool(client, "late")
                await _tool(client, "ok")
                server.structured_result = {"value": old}
                with pytest.raises(RuntimeError, match="Invalid structured content"):
                    await _tool(client, "ok")
            finally:
                await client.close()

    @pytest.mark.parametrize("newer", ["incomplete", "complete", "notification"])
    def test_older_listing_cannot_change_retry_schedule(self, newer):
        from timbal.core.mcp_schemas import _TOOL_LISTING_IDS, _ToolSchemas

        state = _ToolSchemas({})
        older_id = next(_TOOL_LISTING_IDS)
        state.publish(next(_TOOL_LISTING_IDS), {"ok": [None]}, complete=False)
        if newer == "notification":
            state.changed()
        else:
            state.publish(next(_TOOL_LISTING_IDS), {"ok": [None]}, complete=newer == "complete")
        schedule = state.retry_at, state.retry_delay
        state.publish(older_id, {"older-only": [None]}, complete=newer == "incomplete")
        assert (state.retry_at, state.retry_delay) == schedule
        assert "older-only" in state.entries

    @pytest.mark.parametrize("required_on_last_page", [True, False])
    @pytest.mark.parametrize("discovering", [False, True])
    async def test_duplicate_tool_uses_its_last_schema(self, required_on_last_page, discovering):
        schema = {"type": "object", "required": ["count"]}
        duplicate = {"name": "ok", "inputSchema": {}}
        if required_on_last_page:
            duplicate["outputSchema"] = schema
        release = threading.Event()
        with _status_server(
            tool_pages=2,
            output_schemas={} if required_on_last_page else {"ok": schema},
            extra_cursor_tools=[duplicate],
            release_cursor=release,
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url)

            async def check_call():
                if required_on_last_page:
                    with pytest.raises(RuntimeError, match="'count' is a required property"):
                        await _tool(client, "ok")
                else:
                    assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}

            try:
                discovery = asyncio.create_task(client.resolve()) if discovering else None
                if discovery is not None:
                    await until(lambda: "page-2" in server.cursors, 5)
                first = asyncio.create_task(check_call())
                await until(lambda: "page-2" in server.cursors and "ok" in server.calls, 5)
                concurrent = asyncio.create_task(check_call())
                await until(lambda: server.calls.count("ok") == 2, 5)
                release.set()
                if discovery is not None:
                    assert [tool.name for tool in await discovery].count("ok") == 1
                await asyncio.gather(first, concurrent)
                await check_call()  # the same payload and definition after the listing is cached
            finally:
                release.set()
                await client.close()

    @pytest.mark.parametrize("older_is_discovery", [False, True], ids=["lookup-first", "discovery-first"])
    @pytest.mark.parametrize("partial_refresh", [False, True], ids=["complete", "partial"])
    async def test_older_listing_cannot_replace_a_newer_schema(self, older_is_discovery, partial_refresh):
        release = threading.Event()
        with _status_server(tool_pages=2, release_cursor=release, structured_result={"wrong": 1}) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                older = asyncio.create_task(client.resolve() if older_is_discovery else _tool(client, "late"))
                try:
                    await until(server.cursor_waiting.is_set, 5)
                    # The older listing already saw ok without a schema. Only the refresh sees the new definition.
                    server.output_schemas["ok"] = {"type": "object", "required": ["count"]}
                    if partial_refresh:
                        server.cursor_failure = "error"
                    else:
                        server.tool_pages = 1
                    if older_is_discovery:
                        await _tool(client, "late")
                    else:
                        await client.resolve()
                    with pytest.raises(RuntimeError, match="'count' is a required property"):
                        await _tool(client, "ok")
                    schemas = client._session._timbal_listed_schemas
                    retry_schedule = schemas.retry_at, schemas.retry_delay
                finally:
                    release.set()
                    await older
                assert (schemas.retry_at, schemas.retry_delay) == retry_schedule
                with pytest.raises(RuntimeError, match="'count' is a required property"):
                    await _tool(client, "ok")
                # Even when the refresh missed late, the older listing can still publish its schema.
                listed = len(server.cursors)
                await _tool(client, "late")
                assert len(server.cursors) == listed
            finally:
                await client.close()

    @pytest.mark.parametrize("discover", [False, True], ids=["validation", "discovery"])
    @pytest.mark.parametrize("warm", [False, True], ids=["cold", "confirmed"])
    async def test_incomplete_listing_retries_duplicate_schema(self, discover, warm, monkeypatch):
        # Each call retries the incomplete listing at once: which definition wins is what this is about, not the
        # back-off between retries (``test_an_incomplete_listing_is_not_retried_on_every_call``).
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_RETRY_MIN_S", 0.0)
        duplicate = {"name": "ok", "inputSchema": {}, "outputSchema": {"type": "object", "required": ["count"]}}
        with _status_server(
            tool_names=("ok", "other"), tool_pages=2, extra_cursor_tools=[duplicate], structured_result={"wrong": 1}
        ) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                if warm:
                    await client.resolve()
                    await client._on_message(
                        mcp_types.ServerNotification(
                            mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                        )
                    )
                server.cursor_failure = "error"
                if discover:
                    await client.resolve()
                else:
                    await _tool(client, "late")  # callable but unlisted, so validation requests the catalog

                if warm:
                    with pytest.raises(RuntimeError, match="'count' is a required property"):
                        await _tool(client, "ok")  # keep the confirmed last definition while page two fails
                else:
                    assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}

                server.cursor_failure = None
                pages_before = len(server.cursors)
                if warm:
                    server.extra_cursor_tools = []  # the recovered catalog now permits the payload
                    assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
                else:
                    with pytest.raises(RuntimeError, match="'count' is a required property"):
                        await _tool(client, "ok")  # only page two requires count
                assert server.cursors[pages_before:] == [None, "page-2"]
            finally:
                await client.close()

    async def test_an_incomplete_listing_keeps_a_schema_it_confirms(self, monkeypatch):
        """A failed lookup (a call to a tool the server does not list, then a page error) sees ``ok`` exactly as the
        complete listing did: ``ok`` stays confirmed, so its calls neither list nor wait for a stalled later page.
        Demoted, each paid the lookup's bound again (review of #373)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 1.0)
        with _status_server(tool_names=("ok", "other", "x", "y"), tool_pages=2) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await asyncio.wait_for(client.resolve(), 10)  # complete: ok confirmed
                server.cursor_failure = "error"
                await _tool(client, "late")  # its lookup fails at page two, after listing ok again
                server.cursor_failure = "stall"
                listed = len(server.cursors)
                started = time.monotonic()
                await _tool(client, "ok")
                assert time.monotonic() - started < 0.5
                assert len(server.cursors) == listed
            finally:
                await asyncio.wait_for(client.close(), 10)

    @pytest.mark.parametrize("broken", ["error", "loop"])
    async def test_an_incomplete_listing_is_not_retried_on_every_call(self, broken):
        """A server whose listing never completes (a later page always fails, or a cursor repeats): a call retries
        it once, then the retries back off, and the calls between validate with what the listing gave. Every call
        listed every page again (review of #373)."""
        settings = {"tool_names": ("ok", "other", "x", "y"), "tool_pages": 2, "cursor_loop": broken == "loop"}
        with _status_server(**settings) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                server.cursor_failure = "error" if broken == "error" else None
                await asyncio.wait_for(client.resolve(), 10)
                listed = len(server.cursors)
                for _ in range(5):
                    assert (await _tool(client, "ok")).content[0].text == "answered"
                assert len(server.cursors) - listed <= 2  # one retry, of both pages, at most
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_definition_an_incomplete_listing_did_not_confirm_wins(self):
        """The server changes ``ok``'s schema, says so, and its page two starts failing: the refresh gets the new
        definition on page one, which wins over the confirmed one it replaces. Kept, every call failed validation
        after its tool had run, until a complete listing (review of #373)."""
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await asyncio.wait_for(client.resolve(), 10)
                server.output_schemas["ok"] = {"type": "object"}
                server.cursor_failure = "error"
                await client._on_message(
                    mcp_types.ServerNotification(
                        mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                    )
                )
                await asyncio.wait_for(client.resolve(), 10)  # incomplete: page one has the new definition
                assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_tools_list_changed_makes_a_backing_off_tool_due(self):
        """Page two always fails, so ``ok`` is provisional and its retries back off. The server changes ``ok``'s schema
        and says so: the next call looks it up again. It validated with the old definition until the back-off ran
        out, failing a call whose tool had run (review of #373)."""
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            cursor_failure="error",
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            structured_result={"count": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            try:
                await asyncio.wait_for(client.resolve(), 10)  # incomplete: ok provisional, a retry due at once
                await _tool(client, "ok")  # the retry: incomplete again, the next one backs off
                server.output_schemas["ok"] = {"type": "object", "required": ["n"]}
                server.structured_result = {"n": 1}
                await client._on_message(
                    mcp_types.ServerNotification(
                        mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                    )
                )
                assert (await _tool(client, "ok")).structuredContent == {"n": 1}
            finally:
                await asyncio.wait_for(client.close(), 10)

    @pytest.mark.parametrize("finish", ["deadline", "replaced"])
    async def test_a_stale_tool_takes_a_newer_definition(self, monkeypatch, finish):
        """``ok`` is confirmed, the server announces a change, and an incomplete listing sees ``ok`` unchanged: stale.
        The server then changes ``ok`` and page two stalls. The retry's page one has the new definition, which applies
        at the lookup's deadline, and after the stalled lookup is replaced: stale, the old one was kept there, failing
        every call while page two stalled (review of #373)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            try:
                await asyncio.wait_for(client.resolve(), 10)
                await client._on_message(
                    mcp_types.ServerNotification(
                        mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                    )
                )
                server.cursor_failure = "error"
                await asyncio.wait_for(client.resolve(), 10)  # incomplete, ok unchanged on page one: stale
                assert client._session._timbal_listed_schemas.entries["ok"].status == "stale"
                server.output_schemas["ok"] = {"type": "object"}  # the server changes ok
                server.cursor_failure = "stall"
                if finish == "replaced":
                    await _tool(client, "ok")  # its lookup stalls on page two
                    monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 0)
                assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_provisional_tool_keeps_what_a_fuller_listing_saw(self):
        """``ok`` is listed twice, strict on page one and loose on page two (the last applies). An incomplete listing
        that got both publishes the loose one; a retry that gets page one only does not replace it with the strict
        one, which failed the call (review of #373)."""
        loose = {"name": "ok", "inputSchema": {}, "outputSchema": {"type": "object"}}
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            cursor_loop=True,  # page two sends page-2 again: incomplete after both pages
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            extra_cursor_tools=[loose],
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            try:
                await asyncio.wait_for(client.resolve(), 10)
                server.cursor_loop, server.cursor_failure = False, "error"  # the retry gets page one only
                assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_tool_no_listing_reached_is_not_relisted_on_every_call(self):
        """``late`` is on page two, which always fails, on a session no listing has published it on: its calls back
        off like a provisional tool's, instead of listing every page each (review of #373)."""
        with _status_server(tool_names=("ok", "late"), tool_pages=2, cursor_failure="error") as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            try:
                await client._connect()
                for _ in range(5):
                    assert (await _tool(client, "late")).content[0].text == "answered"
                assert len(server.cursors) <= 4  # the first lookup and one retry, at most
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_a_tool_not_yet_published_is_not_validated_with_an_unfinished_listing(self):
        """``ok`` is listed twice, strict on page one and loose on page two (the last applies). Two lookups fail on
        page one, so the retry backs off and ``ok`` is unpublished; a ``resolve()`` is out with page two held, its
        page one in the SDK's cache. A call to ``ok`` during the back-off is not validated with that unfinished page,
        which failed it (review of #373)."""
        strict = {"type": "object", "required": ["count"]}
        loose = {"name": "ok", "inputSchema": {}, "outputSchema": {"type": "object"}}
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": strict},
            extra_cursor_tools=[loose],
            structured_result={"wrong": 1},
            failing_lists=2,
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            release = threading.Event()
            try:
                await _tool(client, "late")  # its lookup fails on page one: the retry is due at once
                await _tool(client, "late")  # fails again: the retry backs off
                server.release_cursor = release
                refresh = asyncio.create_task(client.resolve())
                await until(server.cursor_waiting.is_set, 5)
                assert client._session._tool_output_schemas.get("ok") == strict  # the unfinished page one
                assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
                release.set()
                await asyncio.wait_for(refresh, 10)
            finally:
                release.set()
                await asyncio.wait_for(client.close(), 10)

    async def test_a_listing_begun_before_a_change_does_not_confirm(self, monkeypatch):
        """``ok`` is provisional and a lookup is out, page two held. The server changes ``ok`` and says so, then page two
        is answered: the listing, begun before the change, does not confirm ``ok``'s old definition, so the next call
        looks ``ok`` up again. Confirmed, every later call failed validation after its tool had run (review of #373)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_RETRY_MIN_S", 0.0)  # every retry due at once
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            structured_result={"count": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            release = threading.Event()
            try:
                server.cursor_failure = "error"
                await asyncio.wait_for(client.resolve(), 10)  # incomplete: ok provisional
                server.cursor_failure, server.release_cursor = None, release
                assert (await _tool(client, "ok")).structuredContent == {"count": 1}  # its lookup holds on page two
                await until(server.cursor_waiting.is_set, 5)
                server.output_schemas["ok"] = {"type": "object", "required": ["n"]}
                server.structured_result = {"n": 1}
                await client._on_message(
                    mcp_types.ServerNotification(
                        mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                    )
                )
                release.set()
                entries = client._session._timbal_listed_schemas.entries
                await until(lambda: entries["ok"].status == "stale", 5)
                assert (await _tool(client, "ok")).structuredContent == {"n": 1}
                assert (await _tool(client, "ok")).structuredContent == {"n": 1}
            finally:
                release.set()
                await asyncio.wait_for(client.close(), 10)

    @pytest.mark.parametrize("page_two", ["error", "stall", "stall-replaced"])
    async def test_a_confirmed_tool_takes_a_newer_definition_a_lookup_saw(self, monkeypatch, page_two):
        """``ok`` is confirmed; the server changes it and page two starts failing; a lookup (a call to a tool the server
        does not list) gets the new ``ok`` on page one. It applies whether page two errors, stalls, or the stalled
        lookup is replaced: stalled, ``ok`` stayed confirmed with its old definition and every call failed validation
        after its tool had run (review of #373)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(
            tool_names=("ok", "other"),
            tool_pages=2,
            output_schemas={"ok": {"type": "object", "required": ["count"]}},
            structured_result={"wrong": 1},
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=5)
            try:
                await asyncio.wait_for(client.resolve(), 10)  # complete: ok confirmed
                server.output_schemas["ok"] = {"type": "object"}
                server.cursor_failure = "error" if page_two == "error" else "stall"
                await _tool(client, "late")  # its lookup sees the new ok on page one
                if page_two == "stall-replaced":
                    monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 0)
                    await _tool(client, "late")  # replaces the stalled lookup: its pages become a fallback
                    monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 60)
                assert (await _tool(client, "ok")).structuredContent == {"wrong": 1}
            finally:
                await asyncio.wait_for(client.close(), 10)

    async def test_retry_uses_the_newly_received_schema_at_its_deadline(self, monkeypatch):
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(tool_pages=2, cursor_failure="error", structured_result={"wrong": 1}) as (server, url):
            client = MCPServer(transport="http", url=url)
            try:
                await client.resolve()  # only a provisional entry for ok, with no schema
                server.output_schemas["ok"] = {"type": "object", "required": ["count"]}
                server.cursor_failure = "stall"
                with pytest.raises(RuntimeError, match="'count' is a required property"):
                    await _tool(client, "ok")  # the retry received the new page one before its deadline
            finally:
                await client.close()

    @pytest.mark.parametrize("overlap", [False, True], ids=["already-confirmed", "discovery-finishes-later"])
    async def test_cancelled_lookup_preserves_a_complete_listing(self, monkeypatch, overlap):
        release = threading.Event()
        with _status_server(tool_names=("ok", "other"), tool_pages=2, output_schemas={"ok": {"type": "object"}}) as (
            server,
            url,
        ):
            client = MCPServer(transport="http", url=url)
            try:
                server.release_cursor = release if overlap else None
                discovery = asyncio.create_task(client.resolve())
                if overlap:
                    await until(server.cursor_waiting.is_set, 5)
                else:
                    await discovery

                server.output_schemas.clear()
                server.cursor_failure = "stall"
                first = asyncio.create_task(_tool(client, "late"))
                await until(lambda: server.cursors.count("page-2") == 2, 5)
                monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 0)
                server.tool_names, server.tool_pages = ("late",), 1
                await _tool(client, "late")  # replaces the stalled lookup, whose first page saw ok without a schema
                await first

                server.tool_names, server.tool_pages = ("ok", "other"), 2
                server.cursor_failure = None
                release.set()
                await discovery
                pages_before = list(server.cursors)
                with pytest.raises(RuntimeError, match="did not return structured content"):
                    await _tool(client, "ok")
                assert server.cursors == pages_before  # use discovery's confirmed schema without another lookup
            finally:
                release.set()
                await client.close()

    @pytest.mark.parametrize("warm", [False, True], ids=["provisional", "last-confirmed"])
    async def test_failed_retry_uses_published_schema_after_sdk_cache_eviction(self, warm):
        with _status_server(tool_names=("ok", "other"), tool_pages=2, output_schemas={"ok": {"type": "object"}}) as (
            server,
            url,
        ):
            client = MCPServer(transport="http", url=url)
            try:
                session = await client._connect()
                if warm:
                    await client.resolve()
                    server.output_schemas.clear()  # page one now has no schema, but page two will fail
                server.cursor_failure = "error"
                await _tool(client, "late")  # the partial listing publishes ok as provisional or stale

                session._tool_output_schemas.pop("ok")
                server.tool_names = ("other", "ok")  # the retry fails before reaching ok
                pages_before = len(server.cursors)
                if warm:
                    # The partial listing's own definition of ok (no schema) is newer than the confirmed one and
                    # differs from it: it applies (review of #373), so the old schema does not fail the call.
                    assert (await _tool(client, "ok")).content[0].text == "answered"
                else:
                    with pytest.raises(RuntimeError, match="did not return structured content"):
                        await _tool(client, "ok")
                assert server.cursors[pages_before:] == [None, "page-2"]
            finally:
                await client.close()

    async def test_refresh_keeps_the_last_published_schema_until_the_listing_finishes(self):
        duplicate = {"name": "ok", "inputSchema": {}, "outputSchema": {"type": "object", "required": ["count"]}}
        with _status_server(tool_pages=2, extra_cursor_tools=[duplicate], structured_result={"wrong": 1}) as (
            server,
            url,
        ):
            client = MCPServer(transport="http", url=url)
            release = threading.Event()
            try:
                await client.resolve()
                await client._on_message(
                    mcp_types.ServerNotification(
                        mcp_types.ToolListChangedNotification(method="notifications/tools/list_changed")
                    )
                )
                server.release_cursor = release
                refresh = asyncio.create_task(client.resolve())
                try:
                    await until(lambda: server.cursors.count("page-2") == 2, 5)
                    # The SDK's first page overwrote the schema with None. The last completed listing still applies.
                    with pytest.raises(RuntimeError, match="'count' is a required property"):
                        await _tool(client, "ok", 5)
                    assert server.cursors == [None, "page-2", None, "page-2"]
                finally:
                    release.set()
                    await refresh
            finally:
                await client.close()

    async def test_a_listing_that_never_answers_does_not_turn_the_answer_into_a_timeout(self):
        """The call's own timeout passes while the listing is out: it returned ``TimeoutError`` for a tool that had
        run, which a caller may well run again."""
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=0.3)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.calls == ["ok", "tools/list"]
                assert (await _tool(client, "ok")).content[0].text == "answered"  # the stalled listing still out
                assert server.pings == 1 and server.calls.count("tools/list") == 1  # checked once, not listed again
            finally:
                await client.close()
            await until(server.dropped.is_set, 5)  # the listing still out is let go of with the session

    @pytest.mark.parametrize("finish", ["complete", "lookup_timeout", "call_timeout", "session_end", "lookup_replaced"])
    async def test_validation_uses_an_earlier_page_after_sdk_cache_eviction(self, monkeypatch, finish):
        if finish == "lookup_timeout":
            monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.5)
        with _status_server(
            tool_names=("ok", "other", "last"), tool_pages=3, output_schemas={"ok": {"type": "object"}}
        ) as (server, url):
            client = MCPServer(transport="http", url=url, timeout=1 if finish == "call_timeout" else 30)
            try:
                session = await client._connect()
                list_tools = session.list_tools

                async def list_with_page_cache(**kwargs):
                    page = await list_tools(**kwargs)
                    # Model an SDK cache that retains only the current page. Timbal still has page one's schema.
                    session._tool_output_schemas = {tool.name: tool.outputSchema for tool in page.tools}
                    if page.nextCursor == "page-3" and finish != "complete":
                        server.cursor_failure = "stall"
                    return page

                monkeypatch.setattr(session, "list_tools", list_with_page_cache)
                call = asyncio.create_task(_tool(client, "ok"))
                expected_cursors = [None, "page-2", "page-3"]
                if finish in ("session_end", "lookup_replaced"):
                    await until(lambda: "page-3" in server.cursors, 5)
                    if finish == "session_end":
                        client._session_task.cancel()
                    else:
                        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 0)
                        server.tool_names, server.tool_pages = ("late",), 1
                        await _tool(client, "late")
                        expected_cursors.append(None)
                with pytest.raises(RuntimeError, match="did not return structured content"):
                    await call
                assert server.cursors == expected_cursors
            finally:
                await client.close()

    async def test_lookup_timeout_validates_with_a_schema_from_an_earlier_page(self, monkeypatch):
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        schemas = {"ok": {"type": "object"}}
        with (
            _status_server(tool_pages=2, cursor_failure="stall", output_schemas=schemas) as (server, url),
            structlog.testing.capture_logs() as logs,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                with pytest.raises(RuntimeError, match="did not return structured content"):  # validated: text only
                    await _tool(client, "ok", 5)
                assert server.cursors == [None, "page-2"]
                assert not [entry for entry in logs if entry.get("event") == "MCP tool result not validated"]
            finally:
                await client.close()

    async def test_call_timeout_validates_with_a_schema_from_an_earlier_page(self):
        with _status_server(tool_pages=2, cursor_failure="stall", output_schemas={"ok": {"type": "object"}}) as (
            server,
            url,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=1)
            try:
                # The tool returns only text. Its schema arrives on page one before page two stalls.
                with pytest.raises(RuntimeError, match="did not return structured content"):
                    await _tool(client, "ok")
                await until(lambda: server.calls.count("tools/list") == 2, 5)  # the lookup goes on to page two
                assert server.calls == ["ok", "tools/list", "tools/list"]
            finally:
                await client.close()

    async def test_a_listing_that_never_answers_holds_the_answer_for_its_own_bound(self, monkeypatch):
        """With a long call timeout, the listing has a bound of its own (``_SCHEMA_LOOKUP_TIMEOUT_S``), so the result
        is not held until the call's timeout; the session is checked before the next request."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                started = time.monotonic()
                assert (await _tool(client, "ok", 30)).content[0].text == "answered"
                assert time.monotonic() - started < 5
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert server.pings == 1 and server.inits == 1  # pinged before it was used again, and kept
            finally:
                await client.close()

    async def test_an_unvalidated_result_is_noted_on_the_tool_span(self, monkeypatch):
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                tool = client._make_tool(mcp_types.Tool(name="ok", inputSchema={"type": "object", "properties": {}}))
                result = await asyncio.wait_for(tool().collect(), 10)
                assert result.status.code == "success" and result.output == "answered"
                noted = result.metadata["mcp_unvalidated"]
                assert noted["tool"] == "ok" and "tools/list" in noted["reason"], noted
            finally:
                await client.close()

    async def test_a_tool_on_a_later_page_is_found_once(self):
        """The listing follows the pages until it finds the tool, whose schema then stays known: listed from the first
        page alone, a tool on a later page was looked up again on every call, and never validated."""
        with _status_server(tool_pages=2) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "late")).content[0].text == "answered"
                assert (await _tool(client, "late")).content[0].text == "answered"
                assert server.calls == ["late", "tools/list", "tools/list", "late"]
                assert server.cursors == [None, "page-2"]
            finally:
                await client.close()

    async def test_one_lookup_lists_every_page_for_the_session(self):
        """The lookup lists every page, so another tool on a later page is not looked up again."""
        with _status_server(tool_pages=2) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert (await _tool(client, "late")).content[0].text == "answered"
                assert server.calls == ["ok", "tools/list", "tools/list", "late"]
                assert server.cursors == [None, "page-2"]
            finally:
                await client.close()

    async def test_a_slow_listing_is_kept_once_it_finishes(self, monkeypatch):
        """A listing slower than the lookup's bound goes on after the call stopped waiting for it, and its schemas are
        kept: cut, it was asked again by every call, each waiting out the bound, and never finished (review)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        with _status_server(first_list_delay=1.0) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=60)
            try:
                started = time.monotonic()
                assert (await _tool(client, "ok", 30)).content[0].text == "answered"
                assert time.monotonic() - started < 1  # not held for the listing
                await until(lambda: "late" in client._session._tool_output_schemas, 10)
                assert (await _tool(client, "late")).content[0].text == "answered"
                assert server.calls == ["ok", "tools/list", "late"] and server.inits == 1
            finally:
                await client.close()

    async def test_an_answer_returned_while_the_lookup_is_out_reads_an_abort(self):
        """A stateless server's question fails the call's ``abort`` while the lookup is out: the answer is returned,
        and the abort's error read, not left for asyncio to report as never retrieved (review)."""
        errors = []
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: errors.append(context))
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=30)
            try:
                await client._connect()
                call = client._begin_call("ok")
                calling = asyncio.ensure_future(
                    client._request(lambda s: s.call_tool("ok", {}), what="tools/call ok", call=call, timeout=20)
                )
                await until(lambda: "tools/list" in server.calls, 5)
                with structlog.testing.capture_logs() as logs:
                    client._abort_inflight_for_stateless([call], "elicitation")
                    assert (await asyncio.wait_for(calling, 10)).content[0].text == "answered"
                reasons = [entry["reason"] for entry in logs if entry.get("event") == "MCP tool result not validated"]
                assert reasons == ["the call was aborted while tools/list after its answer was out"], reasons
                client._end_call(call)
                del call
                gc.collect()
                assert not [context for context in errors if "never retrieved" in context.get("message", "")], errors
            finally:
                await client.close()
                loop.set_exception_handler(previous)

    async def test_an_answer_whose_session_ends_while_the_lookup_is_out_is_returned(self):
        with _status_server(stalled_lists=1) as (server, url), structlog.testing.capture_logs() as logs:
            client = MCPServer(name="st", transport="http", url=url, timeout=30)
            try:
                await client._connect()
                calling = asyncio.ensure_future(_tool(client, "ok", 20))
                await until(lambda: "tools/list" in server.calls, 5)
                client._session_task.cancel()
                assert (await asyncio.wait_for(calling, 10)).content[0].text == "answered"
                reasons = [entry["reason"] for entry in logs if entry.get("event") == "MCP tool result not validated"]
                assert reasons == ["the session ended while tools/list after its answer was out"], reasons
            finally:
                await client.close()


def _lookups():
    """The schema lookups still running (``_keep_tool_results``)."""
    return [task for task in asyncio.all_tasks() if "list_schemas" in repr(task.get_coro())]


class TestTheSharedLookup:
    """One schema lookup per session, shared by the calls that need it (review of #371)."""

    @pytest.mark.parametrize("end", ["close", "reset"])
    async def test_a_lookup_still_out_ends_with_its_session(self, monkeypatch, end):
        """The SDK does not fail a request still out as its session tears down: the lookup waited for good, holding
        the session, its server and the run of the call that began it."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.2)
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=30)
            try:
                answer = await _tool(client, "ok")
                assert answer.content[0].text == "answered"
                saved_answer = weakref.ref(answer)
                del answer
                await asyncio.sleep(0)
                gc.collect()
                assert len(_lookups()) == 1
                assert saved_answer() is None  # the running lookup released its caller's request state
                if end == "close":
                    await asyncio.wait_for(client.close(), 10)
                else:
                    await asyncio.wait_for(client._reset_session(client._session_task), 10)
                await until(lambda: not _lookups(), 5)
            finally:
                await client.close()

    async def test_a_stalled_lookup_is_waited_on_once_and_asked_again_later(self, monkeypatch):
        """A listing that never answers: the call that began the lookup waits its bound, a call that joins it later
        does not wait, and once it has been out ``_SCHEMA_LOOKUP_LIFETIME_S`` the next call asks again. Every call
        waited the bound on the same stalled listing for as long as the session lived (review)."""
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.3)
        monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_LIFETIME_S", 1.0)
        with _status_server(stalled_lists=1) as (server, url):
            client = MCPServer(name="st", transport="http", url=url, timeout=30)
            try:
                started = time.monotonic()
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert time.monotonic() - started >= 0.3  # began the lookup: waited its bound
                started = time.monotonic()
                assert (await _tool(client, "ok")).content[0].text == "answered"
                assert time.monotonic() - started < 0.3  # joined it: did not wait
                await asyncio.sleep(1.0)  # past the lookup's lifetime
                with structlog.testing.capture_logs() as logs:
                    assert (await _tool(client, "ok")).content[0].text == "answered"  # asks again: answered this time
                assert server.calls.count("tools/list") == 2
                assert not [entry for entry in logs if entry.get("event") == "MCP tool result not validated"], logs
                assert (await _tool(client, "ok")).content[0].text == "answered"  # validated, from the schemas kept
                assert server.calls.count("tools/list") == 2
            finally:
                await client.close()

    async def test_a_schema_a_page_listed_is_used_when_a_later_page_fails(self):
        with (
            _status_server(tool_pages=2, cursor_failure="error") as (server, url),
            structlog.testing.capture_logs() as logs,
        ):
            client = MCPServer(name="st", transport="http", url=url, timeout=30)
            try:
                assert (await _tool(client, "ok")).content[0].text == "answered"
                await until(lambda: server.cursors == [None, "page-2"], 5)  # the lookup goes on to page two
                assert not [entry for entry in logs if entry.get("event") == "MCP tool result not validated"]
            finally:
                await client.close()

    async def test_a_call_answered_as_its_session_ends_starts_no_lookup(self):
        """A call whose tool's answer is handled after its session's teardown began (``stop`` ran): no lookup is begun on
        the closing session, and the note says why."""
        from timbal.core.mcp_schemas import _keep_tool_results

        listed = []

        class Session:
            _tool_output_schemas: dict = {}

            async def list_tools(self, **_kwargs):
                listed.append(True)
                return mcp_types.ListToolsResult(tools=[])

            async def _validate_tool_result(self, name, result):
                pass

        session = Session()
        stop = _keep_tool_results(session)
        stop()
        with structlog.testing.capture_logs() as logs:
            await session._validate_tool_result("ok", object())
        assert not listed and not _lookups()
        reasons = [entry["reason"] for entry in logs if entry.get("event") == "MCP tool result not validated"]
        assert reasons == ["the session ended while tools/list after its answer was out"]

    def test_a_stdio_session_is_not_checked_for_a_slow_listing(self):
        """A pipe drops nothing, and a server that takes one request at a time cannot answer a ping while it lists:
        a reset would restart its process (review)."""
        client = MCPServer(name="st", transport="stdio", command="unused")
        owner = object()
        client._session_task = owner
        client._note_schema_failure(owner, TimeoutError())
        assert client._pending_session_check is None
