"""Real Streamable HTTP checks for project routing and per-call identities."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from timbal.core import MCPServer
from timbal.state import set_run_context
from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig
from timbal.state.context import RunContext

# A hang guard, not a timing check. Local discovery connects to `localhost`, and this server listens on 127.0.0.1
# only: on Windows `localhost` is ::1 first, where a refused connection is reported after about 2 s, so each new
# connection waits out Happy Eyeballs' 0.25 s before it tries 127.0.0.1, and this HTTP/1.0 server takes a new one
# per request. The handshake then took about 0.75 s of what was a 2 s budget, which a busy runner went past.
CONNECT_TIMEOUT = 30


def caller(token):
    set_run_context(
        RunContext(
            platform_config=PlatformConfig(
                host="unused.test",
                auth=PlatformAuth(type=PlatformAuthType.BEARER, token=token),
            ),
            tracing_provider=None,
        )
    )


def test_project_tool_binding_uses_the_effective_target(monkeypatch):
    from timbal.core.agent import _provider_key

    monkeypatch.setenv("TIMBAL_PROJECT_ENV_ID", "123")
    monkeypatch.setenv("TIMBAL_PROJECT_ENV_ORIGIN", "https://first.example")
    server = MCPServer(transport="http", service="api")
    try:
        caller("alice")
        first = _provider_key(server)
        caller("alice")
        assert _provider_key(MCPServer(transport="http", service="api")) == first
        caller("bob")
        assert _provider_key(server) != first
        caller("alice")
        monkeypatch.setenv("TIMBAL_PROJECT_ENV_ORIGIN", "https://second.example")
        assert _provider_key(server) != first
    finally:
        set_run_context(None)


@pytest.fixture
def endpoint(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, payload=None):
            data = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(405)

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["content-length"])))
            token = self.headers.get("Authorization")
            requests.append((self.path, token, msg["method"]))
            if self.path not in ("/mcp", "/api/mcp"):
                return self.reply(404)
            if token not in ("Bearer alice", "Bearer bob", "Bearer carol"):
                return self.reply(401)
            if "id" not in msg:
                return self.reply(202)
            if msg["method"] == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "project", "version": "1"},
                }
            elif msg["method"] == "tools/list" and token == "Bearer carol":  # two pages
                cursor = (msg.get("params") or {}).get("cursor")
                name = "who" if cursor is None else "when"
                result = {"tools": [{"name": name, "inputSchema": {"type": "object", "properties": {}}}]}
                if cursor is None:
                    result["nextCursor"] = "two"
            elif msg["method"] == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": "who",
                            "description": "Caller identity",
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                }
            else:
                result = {"content": [{"type": "text", "text": token.removeprefix("Bearer ")}]}
            self.reply(200, {"jsonrpc": "2.0", "id": msg["id"], "result": result})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.delenv("TIMBAL_PROJECT_ENV_ID", raising=False)
    monkeypatch.setenv("TIMBAL_START_API_PORT", str(server.server_port))
    yield server.server_port, requests
    server.shutdown()
    server.server_close()
    thread.join()
    set_run_context(None)


@pytest.mark.asyncio
async def test_local_discovery_and_invocation(endpoint):
    _, requests = endpoint
    caller("alice")
    server = MCPServer(name="crm", transport="http", service="api", connect_timeout=CONNECT_TIMEOUT)
    tools = await server.resolve()
    assert [t.name for t in tools] == ["crm__who"]
    assert await tools[0].handler() == "alice"
    assert {path for path, _, _ in requests} == {"/mcp"}
    assert server.url is None and not server.headers and server._session_task is None


@pytest.mark.asyncio
async def test_project_call_rechecks_its_target_after_hooks(endpoint, monkeypatch):
    _, requests = endpoint
    caller("alice")
    server = MCPServer(transport="http", service="api", connect_timeout=CONNECT_TIMEOUT)
    (tool,) = await server.resolve()
    tool.pre_hook = lambda: monkeypatch.setenv("TIMBAL_START_API_PORT", "1")
    try:
        output = await tool().collect()
        assert output.status.code == "error"
        assert "project MCP endpoint or caller changed" in output.error["message"]
        assert all(method != "tools/call" for _, _, method in requests)
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_gateway_route_and_concurrent_identity_isolation(endpoint, monkeypatch):
    port, requests = endpoint
    monkeypatch.setenv("TIMBAL_PROJECT_ENV_ID", "123")
    monkeypatch.setenv("TIMBAL_PROJECT_ENV_ORIGIN", f"http://127.0.0.1:{port}")
    caller("alice")
    server = MCPServer(transport="http", service="api", connect_timeout=CONNECT_TIMEOUT)
    tool = (await server.resolve())[0]

    async def invoke(token):
        caller(token)
        return await tool.handler()

    assert await asyncio.gather(invoke("alice"), invoke("bob")) == ["alice", "bob"]
    assert {path for path, _, _ in requests} == {"/api/mcp"}
    assert server._session_task is None and server._tools_cache is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("endpoint")
async def test_failed_discovery_does_not_poison_next_caller():
    caller("rejected")
    server = MCPServer(transport="http", service="api", connect_timeout=CONNECT_TIMEOUT)
    with pytest.raises(ConnectionError):
        await server.resolve()
    caller("bob")
    assert await (await server.resolve())[0].handler() == "bob"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"url": "https://outside.test/mcp"},
        {"headers": {"Authorization": "Bearer fake"}},
        {"transport": "stdio", "command": "unused"},
    ],
)
def test_service_mode_rejects_manual_transport_identity(kwargs):
    with pytest.raises(ValueError, match="service='api'"):
        MCPServer(**({"transport": "http", "service": "api"} | kwargs))


@pytest.mark.asyncio
async def test_discovery_lists_every_page(endpoint):
    """A project server whose ``tools/list`` is paginated: the tools of every page are offered (#370)."""
    _, requests = endpoint
    caller("carol")
    server = MCPServer(name="crm", transport="http", service="api", connect_timeout=CONNECT_TIMEOUT)
    tools = await server.resolve()
    assert [t.name for t in tools] == ["crm__when", "crm__who"]
    assert [method for _, _, method in requests].count("tools/list") == 2
