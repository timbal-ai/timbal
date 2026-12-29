import asyncio
import contextlib
import os
import sys
from contextlib import asynccontextmanager
from functools import partial
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError
from timbal import Agent
from timbal.core import mcp_connections, mcp_schemas
from timbal.core.mcp import (
    PROVENANCE_PARENT_KEY,
    PROVENANCE_RUN_KEY,
    MCPServer,
    MCPTool,
    _convert_call_tool_result,
    _pseudonym,
)
from timbal.types.content import FileContent, TextContent, ToolUseContent
from timbal.types.message import Message

try:
    from mcp import types as mcp_types
except ImportError:  # pragma: no cover
    mcp_types = None

pytestmark = pytest.mark.skipif(mcp_types is None, reason="mcp package not installed")


SERVER_SCRIPT = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("test-server")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool()
def greet(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"


@mcp.tool()
def boom() -> str:
    """Always fails."""
    raise ValueError("kaboom")


mcp.run()
'''


@pytest.fixture
def stdio_server(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    return MCPServer(transport="stdio", command=sys.executable, args=[str(script)])


class TestMCPServerValidation:
    def test_stdio_requires_command(self):
        with pytest.raises(ValidationError, match="'command' is required"):
            MCPServer(transport="stdio")

    def test_http_requires_url(self):
        with pytest.raises(ValidationError, match="'url' is required"):
            MCPServer(transport="http")


class TestMCPServerCopies:
    """An unopened server is configuration: it copies and pickles, as it did before connections were per run (no lock
    nor loop in its state until it connects)."""

    @pytest.mark.parametrize(
        "config",
        [{"transport": "stdio", "command": "npx", "args": ["server"]}, {"transport": "http", "service": "api"}],
    )
    def test_an_unopened_server_copies_and_pickles(self, config):
        import copy
        import pickle

        from pydantic import BaseModel

        server = MCPServer(**config)
        for copied in (copy.deepcopy(server), server.model_copy(deep=True), pickle.loads(pickle.dumps(server))):
            assert copied.model_dump() == server.model_dump() and copied is not server

        class Holder(BaseModel):
            server: MCPServer = MCPServer(**config)  # a field default: copied for each instance

        assert Holder().server.model_dump() == server.model_dump()
        agent = Agent(name="agent", model="openai/gpt-4o-mini", tools=[server])
        assert agent.model_copy(deep=True).name == "agent"


class TestMCPServerResolve:
    @pytest.mark.asyncio
    async def test_resolve_returns_tools_with_server_schema(self, stdio_server):
        try:
            tools = await stdio_server.resolve()
            by_name = {t.name: t for t in tools}
            assert set(by_name) == {"add", "greet", "boom"}
            assert all(isinstance(t, MCPTool) for t in tools)

            add = by_name["add"]
            assert add.description == "Add two integers."
            schema = add.anthropic_schema["input_schema"]
            assert schema["properties"]["a"]["type"] == "integer"
            assert schema["properties"]["b"]["type"] == "integer"
            assert set(schema["required"]) == {"a", "b"}
        finally:
            await stdio_server.close()

    @pytest.mark.asyncio
    async def test_resolve_caches_tools(self, stdio_server):
        try:
            tools1 = await stdio_server.resolve()
            tools2 = await stdio_server.resolve()
            assert tools1 is tools2
        finally:
            await stdio_server.close()

    @pytest.mark.asyncio
    async def test_close_clears_cache(self, stdio_server):
        tools = await stdio_server.resolve()
        assert tools
        await stdio_server.close()
        assert stdio_server._tools_cache is None
        assert stdio_server._session is None


META_SERVER_SCRIPT = """
import json
from mcp.server.fastmcp import Context, FastMCP

mcp = FastMCP("meta-server")


@mcp.tool()
def echo_meta(ctx: Context) -> str:
    \"\"\"Return the request's _meta.\"\"\"
    meta = ctx.request_context.meta
    return json.dumps(meta.model_dump(exclude_none=True) if meta is not None else {})


mcp.run()
"""


class TestProvenance:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("provenance", [True, None])
    async def test_run_and_call_ids_ride_in_meta_when_enabled(self, tmp_path, provenance):
        import json

        from timbal.core.mcp import PROVENANCE_CALL_KEY, PROVENANCE_RUN_KEY
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        script = tmp_path / "meta_server.py"
        script.write_text(META_SERVER_SCRIPT)
        server = MCPServer(transport="stdio", command=sys.executable, args=[str(script)], provenance=provenance)
        call = Message(
            role="assistant", content=[ToolUseContent(id="m1", name="echo_meta", input={})], stop_reason="tool_use"
        )
        agent = Agent(name="agent", model=TestModel(responses=[call, "done"]), tools=[server])
        try:
            events = [event async for event in agent(prompt="go")]
        finally:
            await server.close()
        tool_out = next(e for e in events if getattr(e, "type", "") == "OUTPUT" and e.path == "agent.echo_meta")
        meta = json.loads(tool_out.output)
        if provenance:
            # A third party that opted in: pseudonyms of the run and of the tool's own span.
            assert meta[PROVENANCE_RUN_KEY] == _pseudonym(server._origin(), tool_out.run_id)
            assert meta[PROVENANCE_CALL_KEY] == _pseudonym(server._origin(), tool_out.call_id)
            assert tool_out.run_id not in json.dumps(meta) and "traceparent" not in meta
        else:
            assert PROVENANCE_RUN_KEY not in meta  # third-party servers never see run ids by default

    @pytest.mark.asyncio
    async def test_a_chat_session_run_sends_its_session_id_but_no_credential_to_a_third_party(self, tmp_path):
        import json

        from timbal.core.chat_session import ChatSession
        from timbal.core.mcp import PROVENANCE_SESSION_KEY
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        script = tmp_path / "meta_server.py"
        script.write_text(META_SERVER_SCRIPT)
        server = MCPServer(transport="stdio", command=sys.executable, args=[str(script)], provenance=True)
        seen = []

        def handler(messages):
            results = [m for m in messages if m.role == "tool"]
            if results:
                seen.append(results[-1].content[0].content[0].text)
                return "done"
            return Message(
                role="assistant", content=[ToolUseContent(id="m1", name="echo_meta", input={})], stop_reason="tool_use"
            )

        agent = Agent(name="agent", model=TestModel(handler=handler), tools=[server])
        try:
            async with ChatSession(agent, session_id="chat-123") as session:
                session.send("go")
                async for item in session.events():
                    if isinstance(item, dict) and item.get("kind") == "turn_finished":
                        break
        finally:
            await server.close()
        meta = json.loads(seen[0])
        # A caller's session id is its key, never a run id: the first turn runs under one of its own, and the
        # hint is the caller's id (the platform's chat reserves it as the thread's root run). This server is a
        # third party that opted in, so it sees both as its own pseudonyms.
        origin = server._origin()
        assert session.root_run_id == "chat-123"
        assert meta[PROVENANCE_SESSION_KEY] == _pseudonym(origin, "chat-123")
        assert meta[PROVENANCE_RUN_KEY] not in (meta[PROVENANCE_SESSION_KEY], "chat-123", None)
        assert PROVENANCE_PARENT_KEY not in meta  # the root has no parent
        assert not any("token" in key for key in meta)  # identity is the request's credential, never _meta

    def test_a_chained_run_names_its_parent_and_no_credential(self):
        from timbal.state import set_run_context
        from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig, PlatformSubject
        from timbal.state.context import RunContext

        ctx = RunContext(parent_id="run-parent")
        ctx.platform_config = PlatformConfig(
            host="api.example.test",
            auth=PlatformAuth(type=PlatformAuthType.BEARER, token="secret-credential"),
            subject=PlatformSubject(org_id="1", app_id="2"),
        )
        set_run_context(ctx)
        try:
            meta = platform_server()._provenance_meta()
        finally:
            set_run_context(None)
        assert meta[PROVENANCE_PARENT_KEY] == "run-parent" and meta[PROVENANCE_RUN_KEY] == ctx.id
        assert "secret-credential" not in str(meta)

    def test_on_by_default_only_for_the_platform_server(self):
        assert MCPServer(transport="http", service="api")._sends_provenance()
        assert not MCPServer(transport="http", url="https://example.com/mcp")._sends_provenance()

    def test_the_platform_gets_the_tools_span_as_traceparent(self):
        from timbal.state import set_call_id, set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.exporters.otel import OTelExporter

        ctx = RunContext()
        set_run_context(ctx)
        set_call_id("call-1")
        try:
            meta = platform_server()._provenance_meta()
        finally:
            set_run_context(None)
            set_call_id(None)
        # The same ids OTelExporter exports the run under: the server's spans join that trace.
        assert meta["traceparent"] == f"00-{OTelExporter._trace_id(ctx.id)}-{OTelExporter._span_id('call-1')}-01"

    def test_an_active_otel_span_wins_and_reaches_third_parties_too(self, monkeypatch):
        """In the W3C format whatever the global propagator is: one configured for B3 writes no traceparent."""
        import types

        from timbal.state import set_call_id, set_run_context
        from timbal.state.context import RunContext

        valid = types.SimpleNamespace(is_valid=True)
        trace_mod = types.ModuleType("opentelemetry.trace")
        trace_mod.get_current_span = lambda: types.SimpleNamespace(get_span_context=lambda: valid)
        propagate_mod = types.ModuleType("opentelemetry.propagate")  # the global propagator: B3 here
        propagate_mod.inject = lambda carrier: carrier.update(b3="a" * 32 + "-" + "b" * 16 + "-1")
        tracecontext_mod = types.ModuleType("opentelemetry.trace.propagation.tracecontext")

        class TraceContextTextMapPropagator:
            def inject(self, carrier):
                carrier.update(traceparent="00-" + "a" * 32 + "-" + "b" * 16 + "-01", tracestate="k=v")

        tracecontext_mod.TraceContextTextMapPropagator = TraceContextTextMapPropagator
        propagation_mod = types.ModuleType("opentelemetry.trace.propagation")
        propagation_mod.tracecontext = tracecontext_mod
        trace_mod.propagation = propagation_mod
        root = types.ModuleType("opentelemetry")
        root.trace, root.propagate = trace_mod, propagate_mod
        for name, module in (
            ("opentelemetry", root),
            ("opentelemetry.trace", trace_mod),
            ("opentelemetry.propagate", propagate_mod),
            ("opentelemetry.trace.propagation", propagation_mod),
            ("opentelemetry.trace.propagation.tracecontext", tracecontext_mod),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        set_run_context(RunContext())
        set_call_id("call-1")
        try:
            first = platform_server()._provenance_meta()
            third = MCPServer(transport="http", url="https://tools.example.com/mcp", provenance=True)._provenance_meta()
        finally:
            set_run_context(None)
            set_call_id(None)
        for meta in (first, third):
            assert meta["traceparent"] == "00-" + "a" * 32 + "-" + "b" * 16 + "-01" and meta["tracestate"] == "k=v"

    def test_third_parties_get_pseudonyms_stable_per_origin_and_unlinkable_across(self, monkeypatch):
        from timbal.state import set_call_id, set_run_context
        from timbal.state.context import RunContext

        ctx = RunContext()
        set_run_context(ctx)
        set_call_id("call-1")
        try:
            one = MCPServer(transport="http", url="https://a.example.com/mcp", provenance=True)
            same_origin = MCPServer(transport="http", url="https://A.example.com/other", provenance=True)
            other = MCPServer(transport="http", url="https://b.example.com/mcp", provenance=True)
            a, a2, b = one._provenance_meta(), same_origin._provenance_meta(), other._provenance_meta()
            monkeypatch.setenv("TIMBAL_PROVENANCE_SECRET", "shared")
            keyed = one._provenance_meta()
        finally:
            set_run_context(None)
            set_call_id(None)
        assert a == a2 and a[PROVENANCE_RUN_KEY] != b[PROVENANCE_RUN_KEY]
        assert keyed[PROVENANCE_RUN_KEY] == _pseudonym(one._origin(), ctx.id) != a[PROVENANCE_RUN_KEY]
        assert ctx.id not in str((a, b, keyed)) and "traceparent" not in a


def platform_server():
    server = MCPServer(transport="http", url="https://api.example.test/mcp", provenance=True)
    server._first_party = True
    return server


class _AuthWhoseTokenServiceIsDown(httpx.Auth):
    """An auth whose ``prepare()`` (a token fetch) fails; at module level, so a server holding it pickles."""

    async def prepare(self):
        raise RuntimeError("the token service is down")


async def until(condition, timeout=30.0):
    """Wait for ``condition()``. The budget is for a slow machine: one where it never holds fails here."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


class TestPlatformConnectionPerRun:
    @pytest.fixture
    def platform(self, tmp_path, monkeypatch):
        """``service="api"`` connections, served by the stdio meta server; records each one opened."""
        script = tmp_path / "meta_server.py"
        script.write_text(META_SERVER_SCRIPT)
        opened = []
        credential = {"value": "Bearer run-a"}
        monkeypatch.setattr(
            "timbal.platform.utils._resolve_url_and_headers",
            lambda *_: ("https://api.example.test/mcp", {"Authorization": credential["value"]}),
        )

        def new(_self, _url, headers):
            server = MCPServer(transport="stdio", command=sys.executable, args=[str(script)])
            server._first_party = True
            opened.append((server, headers["Authorization"]))
            return server

        monkeypatch.setattr(MCPServer, "_new_project_server", new)
        return opened, credential

    @staticmethod
    def calls(n, parallel=False):
        def handler(messages):
            done = sum(1 for m in messages if m.role == "tool")
            if done >= n:
                return "done"
            ids = [f"m{done}-{i}" for i in range(n if parallel else 1)]
            return Message(
                role="assistant",
                content=[ToolUseContent(id=i, name="echo_meta", input={}) for i in ids],
                stop_reason="tool_use",
            )

        return handler

    @pytest.mark.asyncio
    async def test_one_connection_per_run_reused_and_closed_at_its_end(self, platform):
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        for parallel in (False, True):
            set_run_context(None)
            set_call_id(None)
            set_parent_call_id(None)
            agent = Agent(name="agent", model=TestModel(handler=self.calls(3, parallel)), tools=[service])
            out = await agent(prompt="go").collect()
            assert out.status.code == "success", out.error
        # tools/list on every step and five tool calls across two runs: one connection each, closed in the
        # background once its run ended.
        assert len(opened) == 2
        await until(lambda: all(server._session is None for server, _ in opened))
        assert not service._run_connections
        await service.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("principal", [None, lambda _url, _headers: "same-caller"], ids=["default", "verified"])
    async def test_a_changed_credential_gets_a_new_connection(self, platform, principal):
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, credential = platform
        service = MCPServer(transport="http", service="api", project_principal=principal)
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)

        def handler(messages):
            if sum(1 for m in messages if m.role == "tool") == 1:
                credential["value"] = "Bearer run-a-refreshed"
            return self.calls(2)(messages)

        out = await Agent(name="agent", model=TestModel(handler=handler), tools=[service])(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert [auth for _, auth in opened] == ["Bearer run-a", "Bearer run-a-refreshed"]
        await until(lambda: all(server._session is None for server, _ in opened))
        await service.close()

    @pytest.mark.asyncio
    async def test_a_cancelled_run_still_closes_its_connection(self, platform):
        """The run-end hooks run in ``_stream``'s ``finally``: a run cut while it ends does not leak its connection."""
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        task = None

        def handler(messages):
            if any(m.role == "tool" for m in messages):
                task.cancel()  # lands at the run's next await, after the connection was used
                return "done"
            return self.calls(1)(messages)

        agent = Agent(name="agent", model=TestModel(handler=handler), tools=[service])
        task = asyncio.ensure_future(agent(prompt="go").collect())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 30)
        assert len(opened) == 1
        await until(lambda: opened[0][0]._session is None and not service._run_connections)
        await service.close()

    @pytest.mark.asyncio
    async def test_a_run_cut_while_its_end_is_saved_still_closes_its_connection(self, platform):
        """A cut that lands in the run's last save goes through ``_stream``'s ``except``: the hooks still run."""
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context
        from timbal.state.tracing.providers import InMemoryTracingProvider

        opened, _ = platform
        holding, release = asyncio.Event(), asyncio.Event()

        class HoldsTheEnd(InMemoryTracingProvider):
            @classmethod
            async def _store(cls, run_context):
                root = next(s for s in run_context._trace.values() if s.parent_call_id is None)
                if root.t1 is not None and not holding.is_set():
                    holding.set()
                    await release.wait()  # cut here
                await super()._store(run_context)

        service = MCPServer(transport="http", service="api")
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        agent = Agent(
            name="agent", model=TestModel(handler=self.calls(1)), tools=[service], tracing_provider=HoldsTheEnd
        )
        task = asyncio.ensure_future(agent(prompt="go").collect())
        await asyncio.wait_for(holding.wait(), 30)
        assert len(opened) == 1 and service._run_connections  # used, and not idle-closed yet
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 30)
        assert not service._run_connections  # retired by the end hook, not left to the 60 s idle close
        await until(lambda: opened[0][0]._session is None)
        await service.close()

    @pytest.mark.asyncio
    async def test_the_connection_is_closed_before_the_run_returns(self, platform):
        """The end hook waits for the close: a loop that ends with the run (``asyncio.run``) cancels nothing."""
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        out = await Agent(name="agent", model=TestModel(handler=self.calls(2)), tools=[service])(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert len(opened) == 1 and opened[0][0]._session is None and not service._run_connections
        assert not service._close_tasks
        await service.close()

    @pytest.mark.asyncio
    async def test_close_leaves_a_connection_in_use_to_its_call(self, platform, monkeypatch):
        """``close()`` does not cut a call in flight (a per-call connection was the call's own); its end closes it."""
        from timbal.state import set_run_context
        from timbal.state.context import RunContext

        opened, _ = platform
        monkeypatch.setattr("timbal.core.mcp._run_connection_key", lambda _context: "run", raising=False)  # one goes on
        set_run_context(RunContext())
        service = MCPServer(transport="http", service="api")
        try:
            async with service._project_connection() as server:
                await server.resolve()
                assert server._session is not None
                await service.close()
                assert server._session is not None  # still the call's
                assert [t.name for t in await server.resolve()] == ["echo_meta"]
            assert server._session is None and not service._run_connections and len(opened) == 1
        finally:
            set_run_context(None)
            await service.close()

    @pytest.mark.asyncio
    async def test_close_waits_for_the_closes_already_started(self):
        """A connection let go of earlier (its run ended, its credential changed) is closed when ``close()`` returns."""
        from timbal.core.mcp import _RunConnection

        release, closed = asyncio.Event(), []

        class SlowClose:
            async def close(self):
                await release.wait()
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(SlowClose(), "fingerprint")
        service._retire_run_connection("run")  # started, not waited for
        asyncio.get_running_loop().call_soon(release.set)
        await asyncio.wait_for(service.close(), 30)
        assert closed == [True]
        assert not service._close_tasks

    @pytest.mark.asyncio
    async def test_a_cancelled_close_lets_the_closes_finish(self):
        from timbal.core.mcp import _RunConnection

        release, closed = asyncio.Event(), []

        class SlowClose:
            async def close(self):
                await release.wait()
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(SlowClose(), "fingerprint")
        closing = asyncio.ensure_future(service.close())
        await until(lambda: service._close_tasks)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 30)
        release.set()
        await until(lambda: closed == [True])

    @pytest.mark.asyncio
    async def test_a_call_on_another_loop_opens_its_own(self, platform):
        """An offloaded handler running ``asyncio.run`` carries the run's context; the run's session belongs to
        the run's loop, so that call gets a connection of its own, closed with its loop's work."""
        from timbal import Tool
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        listed = []

        def offloaded() -> str:
            async def list_there():
                tools = await asyncio.wait_for(service.resolve(), 20)
                listed.append([t.name for t in tools])

            asyncio.run(list_there())
            return "listed"

        responses = iter(
            [
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="a", name="echo_meta", input={})],
                    stop_reason="tool_use",
                ),
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="b", name="offloaded", input={})],
                    stop_reason="tool_use",
                ),
            ]
        )
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        tools = [service, Tool(name="offloaded", handler=offloaded, offload_blocking=True)]
        model = TestModel(handler=lambda _messages: next(responses, "done"))
        out = await Agent(name="agent", model=model, tools=tools)(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert listed == [["echo_meta"]]
        assert len(opened) == 2 and all(server._session is None for server, _ in opened)
        assert not service._run_connections
        await service.close()

    @pytest.mark.asyncio
    async def test_close_from_another_loop_leaves_the_runs_connection_to_the_run(self, platform):
        """``close()`` through ``asyncio.run`` in a worker thread, during a run: the run's connection belongs to the
        run, on the run's loop. It is not closed from there, nor a reason to fail (``main``'s close() never touched a
        call's connection, from any loop): the run's next step reuses it, and the run's end closes it."""
        from timbal import Tool
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        outcome = []

        def offloaded() -> str:
            asyncio.run(asyncio.wait_for(service.close(), 20))
            outcome.append("closed" if opened[0][0]._session is None else "still open")
            return "done"

        responses = iter(
            [
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="a", name="echo_meta", input={})],
                    stop_reason="tool_use",
                ),
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="b", name="offloaded", input={})],
                    stop_reason="tool_use",
                ),
            ]
        )
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        tools = [service, Tool(name="offloaded", handler=offloaded, offload_blocking=True)]
        model = TestModel(handler=lambda _messages: next(responses, "done"))
        out = await Agent(name="agent", model=model, tools=tools)(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert outcome == ["still open"]  # left to the run by the close() in the worker
        assert len(opened) == 1  # the run's next step listed tools on the same connection
        assert opened[0][0]._session is None and not service._run_connections  # closed at the run's end
        await service.close()

    @pytest.mark.asyncio
    async def test_two_runs_with_one_context_id_do_not_share_a_connection(self, platform):
        """``context.id`` is the caller's: two concurrent runs may carry the same one."""
        from timbal import Tool
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context
        from timbal.state.context import RunContext

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        first_waiting, go_on = asyncio.Event(), asyncio.Event()

        async def gate() -> str:
            first_waiting.set()
            await asyncio.wait_for(go_on.wait(), 30)
            return "on"

        async def release() -> str:
            go_on.set()
            return "released"

        def script(*names):
            steps = iter(
                Message(role="assistant", content=[ToolUseContent(id=n, name=n, input={})], stop_reason="tool_use")
                for n in names
            )
            return TestModel(handler=lambda _messages: next(steps, "done"))

        async def run(model):
            set_run_context(RunContext(id="the-same-id"))
            set_call_id(None)
            set_parent_call_id(None)
            tools = [service, Tool(name="gate", handler=gate), Tool(name="release", handler=release)]
            return await Agent(name="agent", model=model, tools=tools)(prompt="go").collect()

        first = asyncio.ensure_future(run(script("echo_meta", "gate")))
        await asyncio.wait_for(first_waiting.wait(), 30)  # the first run holds its connection
        second = await asyncio.wait_for(run(script("echo_meta", "release")), 30)
        outs = [await asyncio.wait_for(first, 30), second]
        assert all(out.status.code == "success" for out in outs), [out.error for out in outs]
        assert len(opened) == 2  # one each
        assert all(server._session is None for server, _ in opened) and not service._run_connections
        await service.close()

    def test_a_stream_closed_from_another_loop_leaves_its_session_to_a_close_on_its_own(self, platform, monkeypatch):
        """A streaming tool opened the run's platform session on an ``asyncio.Runner``'s loop; another loop closes
        the stream while that one is paused. The run's end there closes nothing (the session is the Runner loop's):
        its hook raises, which the run logs; the connection stays, and a ``close()`` on its own loop closes it."""
        from timbal import Tool
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        ended, raised = MCPServer._run_ended, []

        def recording(self, key, owner):
            try:
                return ended(self, key, owner)
            except RuntimeError as error:
                raised.append(str(error))
                raise

        monkeypatch.setattr(MCPServer, "_run_ended", recording)

        async def streamer():
            await service.resolve()
            yield "first"
            await asyncio.Event().wait()

        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        stream = Tool(name="streamer", handler=streamer)._stream()

        async def read_first():
            async for event in stream:
                if event.type == "DELTA":
                    return

        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(read_first(), 30))
            assert len(opened) == 1 and opened[0][0]._session is not None
            asyncio.run(asyncio.wait_for(stream.aclose(), 10))  # from another loop, the owner paused
            assert len(raised) == 1 and "close() on the loop that owns the connection" in raised[0]
            assert opened[0][0]._session is not None and service._run_connections
            runner.run(asyncio.wait_for(service.close(), 30))
            assert opened[0][0]._session is None and not service._run_connections

    def test_a_failed_close_recorded_while_the_runs_end_reads_elsewhere_is_still_seen(self, platform, monkeypatch):
        """The run's connection is let go of on its loop and its close fails; that loop pauses before ``_close_done``
        records it as cut. A stream closed from another loop then ends the run there, and ``_close_done`` runs in the
        middle of that end's reads (tried at each read it makes of the server's state). The session is still open,
        so the end must raise (the run logs it) at every point. Read collection by collection, a connection moving
        from the close records to the cut list between two reads was in neither, and the end returned quietly
        (review on #334)."""
        from timbal import Tool
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        held, ended, run_ended, state = [], [], MCPServer._run_ended, {"at": 0, "reads": -1, "hold": False}
        close_done = MCPServer._close_done

        def hold(self, key, entry, task):  # the run's loop pauses before the failed close's done callback runs
            if state["hold"]:
                held.append((self, key, entry, task))
            else:
                close_done(self, key, entry, task)

        def recording(self, key, owner):
            state["reads"] = 0
            try:
                result = run_ended(self, key, owner)
            except RuntimeError:
                ended.append("raised")
                raise
            finally:
                state["reads"] = -1
            ended.append("returned")
            return result

        monkeypatch.setattr(MCPServer, "_close_done", hold)
        monkeypatch.setattr(MCPServer, "_run_ended", recording)

        class Raced(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                if state["reads"] >= 0 and name.startswith("_"):
                    state["reads"] += 1
                    if state["reads"] == state["at"] and held:
                        close_done(*held.pop())  # the run's loop runs it now, between two of the end's reads
                return value

        class FailingOnce:
            def __init__(self, server):
                self.server, self.calls = server, 0

            async def close(self):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("the server's close() raised")
                await self.server.close()

        def streaming(service):
            async def streamer():  # opens the run's connection on its loop, then waits
                await service.resolve()
                yield "first"
                await asyncio.Event().wait()

            set_run_context(None)
            set_call_id(None)
            set_parent_call_id(None)
            stream = Tool(name="streamer", handler=streamer)._stream()

            async def read_first():
                async for event in stream:
                    if event.type == "DELTA":
                        return

            return stream, read_first

        at = 0
        while True:
            at += 1
            service = Raced(transport="http", service="api")
            stream, read_first = streaming(service)

            with asyncio.Runner() as runner:
                runner.run(asyncio.wait_for(read_first(), 30))
                ((key, entry),) = service._run_connections.items()
                entry.server = FailingOnce(entry.server)

                state["hold"] = True
                runner.run(asyncio.wait_for(self.let_go(service, key, entry), 30))
                state["hold"] = False
                assert len(held) == 1 and entry.server.calls == 1
                state["at"] = at
                asyncio.run(asyncio.wait_for(stream.aclose(), 10))  # from another loop, the run's paused
                tried_every_read = bool(held)  # the end made fewer reads than that: every point was tried
                if held:
                    close_done(*held.pop())
                assert ended[-1] == "raised", (at, ended)
                runner.run(asyncio.wait_for(service.close(), 30))  # closes the cut connection on its loop
                assert entry.server.calls == 2 and not service._run_connections and not service._unclosed
            if tried_every_read:
                break
        assert at > 2 and len(opened) == at  # the end read the server's state more than once

    @staticmethod
    async def let_go(service, key, entry):
        """The run's connection let go of on its loop (as its idle close does), its close awaited."""
        await asyncio.wait({service._retire_run_connection(key, entry)})
        await asyncio.sleep(0)  # its done callbacks

    def test_a_stream_closed_from_another_loop_after_close_ends_quietly(self, platform):
        """As above, but ``close()`` on the Runner's loop closed the run's connection first: the run's end on the other
        loop has nothing left to close, so its hook returns instead of raising a failure the run logs
        (``run_end_hook_failed``, saying the connection still had to close; review on #334)."""
        import structlog
        from timbal import Tool
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        service = MCPServer(transport="http", service="api")

        async def streamer():
            await service.resolve()
            yield "first"
            await asyncio.Event().wait()

        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        stream = Tool(name="streamer", handler=streamer)._stream()

        async def read_first():
            async for event in stream:
                if event.type == "DELTA":
                    return

        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(read_first(), 30))
            runner.run(asyncio.wait_for(service.close(), 30))
            assert opened[0][0]._session is None and not service._run_connections and not service._unclosed
            with structlog.testing.capture_logs() as logs:
                asyncio.run(asyncio.wait_for(stream.aclose(), 10))  # from another loop, the owner paused
            assert not [entry for entry in logs if entry.get("event") == "run_end_hook_failed"], logs

    @pytest.mark.asyncio
    async def test_outside_a_run_each_call_closes_its_own(self, platform):
        opened, _ = platform
        service = MCPServer(transport="http", service="api")
        from timbal.state import set_run_context

        set_run_context(None)
        tools = await service.resolve()
        assert [t.name for t in tools] == ["echo_meta"]
        assert len(opened) == 1 and opened[0][0]._session is None and not service._run_connections

    @pytest.mark.asyncio
    async def test_a_close_that_never_ends_holds_the_run_for_a_bounded_time(self, platform, monkeypatch):
        """The platform never answers the session's teardown: the run still returns, ``_RUN_END_CLOSE_S`` after its
        end (a call's own close ran inside the run's ``timeout`` before connections were per run), and the close goes
        on behind it."""
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, _ = platform
        release = asyncio.Event()
        real_close = MCPServer.close

        async def close(server):
            if server._first_party:  # the run's connection: its teardown hangs until the test lets it go
                await release.wait()
            await real_close(server)

        monkeypatch.setattr(MCPServer, "close", close)
        monkeypatch.setattr(mcp_connections, "_RUN_END_CLOSE_S", 0.2)
        service = MCPServer(transport="http", service="api")
        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        agent = Agent(name="agent", model=TestModel(handler=self.calls(1)), tools=[service])
        try:
            out = await asyncio.wait_for(agent(prompt="go").collect(), 5)
            assert out.status.code == "success", out.error
            assert len(opened) == 1 and opened[0][0]._session is not None  # still closing, behind the run
        finally:
            release.set()
        await until(lambda: opened[0][0]._session is None)
        await asyncio.wait_for(service.close(), 10)

    @pytest.mark.asyncio
    async def test_a_runnable_out_of_time_does_not_wait_for_its_close(self, monkeypatch):
        """A root Tool with a 200 ms timeout used the platform connection, then ran past its budget: its timeout result
        comes back at once, the close going on behind it. A call's own close ran inside the budget before connections
        were per run; a fresh 10 s wait at the run's end after the budget had run out broke that."""
        from timbal.core.tool import Tool
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        closing, release = asyncio.Event(), asyncio.Event()

        class SlowTeardown:
            async def close(self):
                closing.set()
                await release.wait()

        monkeypatch.setattr(
            "timbal.platform.utils._resolve_url_and_headers",
            lambda *_: ("https://api.example.test/mcp", {"Authorization": "Bearer run-a"}),
        )
        monkeypatch.setattr(MCPServer, "_new_project_server", lambda _self, _url, _headers: SlowTeardown())
        service = MCPServer(transport="http", service="api")

        async def handler():
            async with service._project_connection():
                pass  # the run's connection: opened, and kept for the run's next call
            await asyncio.Event().wait()  # then the tool runs past its timeout

        set_run_context(None)
        set_call_id(None)
        set_parent_call_id(None)
        try:
            out = await asyncio.wait_for(Tool(name="slow", handler=handler, timeout=0.2)().collect(), 5)
            assert out.status.code == "timeout"
            await until(closing.is_set)
            assert service._close_tasks  # still closing, behind the result
        finally:
            release.set()
        await until(lambda: not service._close_tasks)
        await asyncio.wait_for(service.close(), 10)


class TestPlatformConnectionLifetime:
    @pytest.mark.asyncio
    async def test_a_cut_close_does_not_cut_the_session_close(self):
        """close() is cancelled after it let go of the connection and started its close: the close goes on, and a
        later close() waits for it instead of returning with the session still open."""
        from timbal.core.mcp import _RunConnection

        release, closed = asyncio.Event(), []

        class SlowClose:
            async def close(self):
                await release.wait()
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(SlowClose(), "fingerprint", asyncio.get_running_loop())
        closing = asyncio.ensure_future(service.close())
        await until(lambda: service._close_tasks)  # let go of, its close started
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert service._close_tasks and not closed  # still closing
        later = asyncio.ensure_future(service.close())
        done, _ = await asyncio.wait({later}, timeout=0.3)
        assert not done  # waiting for that close
        release.set()
        await asyncio.wait_for(later, 10)
        assert closed == [True]

    @pytest.mark.asyncio
    async def test_a_session_close_that_is_cut_is_kept_for_the_next_close(self):
        """The close task itself cancelled (a loop cancelling its tasks) before the session closed: the connection is
        kept, ended and out of the pool, and the next close() closes it."""
        from timbal.core.mcp import _RunConnection

        started, closed = asyncio.Event(), []

        class CutOnce:
            calls = 0

            async def close(self):
                CutOnce.calls += 1
                if CutOnce.calls == 1:
                    started.set()
                    await asyncio.Event().wait()  # cut here
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(CutOnce(), "fingerprint", asyncio.get_running_loop())
        task = service._retire_run_connection("run")
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        await asyncio.wait({task})
        await until(lambda: service._unclosed)  # kept, out of the pool
        assert next(iter(service._unclosed.values()))[1].ended and not service._run_connections
        await asyncio.wait_for(service.close(), 10)
        assert closed == [True] and not service._run_connections and not service._unclosed

    @staticmethod
    async def cut(service, key, entry):
        """``entry``'s close cut before it closed: kept for a later close (``_close_done`` of a cancelled close)."""
        task = asyncio.ensure_future(asyncio.sleep(30))
        task.cancel()
        await asyncio.wait({task})
        service._close_done(key, entry, task)

    @pytest.mark.asyncio
    async def test_a_closed_run_loop_drops_the_runs_cut_connections(self):
        """The run's loop closed (and took its sessions): its cut connections go too, credentials included."""
        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                pass

        service = MCPServer(transport="http", service="api")
        gone = asyncio.new_event_loop()
        gone.close()
        await self.cut(service, "run", _RunConnection(Server(), "fingerprint", gone))
        service._run_hooked["run"] = gone
        assert service._run_ended("run", gone) is None
        assert not service._unclosed and "run" not in service._run_hooked

    @pytest.mark.asyncio
    async def test_a_session_close_cut_while_close_waits_is_reported(self):
        """The session's own close task cancelled while close() waits for it: the session is still open (kept for
        the next close()), and close() says so instead of returning as if it were closed."""
        from timbal.core.mcp import _RunConnection

        started = asyncio.Event()

        class Hangs:
            async def close(self):
                started.set()
                await asyncio.Event().wait()

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(Hangs(), "fingerprint", asyncio.get_running_loop())
        closing = asyncio.ensure_future(service.close())
        await asyncio.wait_for(started.wait(), 10)
        next(iter(service._close_tasks)).cancel()
        with pytest.raises(RuntimeError, match="still open"):
            await asyncio.wait_for(closing, 10)
        assert service._unclosed  # owed, for the next close()

    @pytest.mark.asyncio
    async def test_two_close_calls_both_wait_for_the_retry_one_of_them_took(self):
        """After a cut, two close() at once: the second sees the retry the first took and waits for it."""
        from timbal.core.mcp import _RunConnection

        release, closed = asyncio.Event(), []

        class Slow:
            async def close(self):
                await release.wait()
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        await self.cut(service, "run", _RunConnection(Slow(), "fingerprint", asyncio.get_running_loop()))
        first = asyncio.ensure_future(service.close())
        second = asyncio.ensure_future(service.close())
        done, _ = await asyncio.wait({second}, timeout=0.3)
        assert not done  # waiting for the first's retry
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 10)
        assert closed == [True]

    @pytest.mark.asyncio
    async def test_a_later_call_of_the_run_does_not_reuse_a_cut_connection(self, monkeypatch):
        """Its server may still have a session closing: the run's next call gets a connection of its own, and the
        run's end (or close()) closes the cut one again."""
        from timbal.state import set_run_context
        from timbal.state.context import RunContext

        servers, started = [], asyncio.Event()

        class Server:
            def __init__(self):
                self.closes = 0

            async def close(self):
                self.closes += 1
                if self is servers[0] and self.closes == 1:
                    started.set()
                    await asyncio.Event().wait()  # cut here

        def new(_self, _url, _headers):
            servers.append(Server())
            return servers[-1]

        monkeypatch.setattr("timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://x.test/mcp", {}))
        monkeypatch.setattr(MCPServer, "_new_project_server", new)
        monkeypatch.setattr("timbal.core.mcp._run_connection_key", lambda _context: "run")
        context = RunContext()
        set_run_context(context)
        service = MCPServer(transport="http", service="api")
        try:
            async with service._project_connection() as first:
                pass
            task = service._retire_run_connection("run")
            await asyncio.wait_for(started.wait(), 10)
            task.cancel()
            await asyncio.wait({task})
            async with service._project_connection() as second:
                assert second is not first
            await asyncio.wait_for(service.close(), 10)
            assert first.closes == 2 and second.closes == 1
        finally:
            set_run_context(None)

    def test_closes_of_a_closed_loop_leave_both_collections(self):
        """A close that finished on a loop that stopped before its done callback ran: dropped from the per-run sets
        too, so the run keeps neither the task nor its loop."""
        gone = asyncio.new_event_loop()

        async def nothing():
            pass

        task = gone.create_task(nothing())
        gone.run_until_complete(task)
        gone.close()
        service = MCPServer(transport="http", service="api")
        service._close_tasks.add(task)
        service._run_closes["run"] = {task}
        asyncio.run(asyncio.wait_for(service.close(), 10))
        assert not service._close_tasks and not service._run_closes

    @pytest.mark.asyncio
    async def test_connections_let_go_of_are_not_kept_alive_by_the_run(self, monkeypatch):
        """One end hook per run, which finds the connection at the run's end: the hooks keep no server (with its
        credential headers) that a credential change or close() already let go of."""
        import gc
        import weakref

        from timbal.state import set_run_context
        from timbal.state.context import RunContext

        refs, credential = [], {"n": 0}

        class Fake:
            async def close(self):
                pass

        def new(_self, _url, _headers):
            server = Fake()
            refs.append(weakref.ref(server))
            return server

        monkeypatch.setattr(
            "timbal.platform.utils._resolve_url_and_headers",
            lambda *_: ("https://api.example.test/mcp", {"Authorization": f"Bearer {credential['n']}"}),
        )
        monkeypatch.setattr(MCPServer, "_new_project_server", new)
        monkeypatch.setattr("timbal.core.mcp._run_connection_key", lambda _context: "run")
        context = RunContext()
        set_run_context(context)
        service = MCPServer(transport="http", service="api")
        try:
            for n in range(5):
                credential["n"] = n  # a refreshed credential: a new connection each time
                async with service._project_connection():
                    pass
            await service.close()
            gc.collect()
            assert len(refs) == 5 and [ref() for ref in refs] == [None] * 5
            assert len(context._end_hooks) == 1
        finally:
            set_run_context(None)

    @pytest.mark.asyncio
    async def test_close_holds_what_it_took_so_a_new_connection_is_never_counted_as_one_of_them(self, monkeypatch):
        """close() let go of a connection, which closed, and still waits (here in its own session's step): it holds
        that connection, so a new one a run opens meanwhile cannot take its id (a freed one's id is the next one's
        as a rule) and be counted as a connection close() set out to close and left open."""
        import gc
        import weakref

        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                pass

        class Connection(_RunConnection):
            __slots__ = ("__weakref__",)  # for the test's weak reference only

        service = MCPServer(transport="http", service="api")
        loop = asyncio.get_running_loop()
        service._run_connections["run"] = Connection(Server(), "fingerprint", loop)
        taken = weakref.ref(service._run_connections["run"])
        ident = id(taken())
        holding, free = asyncio.Event(), asyncio.Event()
        own = MCPServer._close_own_session

        async def held(self, loop):  # (a platform server's takes no lock, #348: held here instead)
            holding.set()
            await free.wait()
            return await own(self, loop)

        monkeypatch.setattr(MCPServer, "_close_own_session", held)
        closing = asyncio.ensure_future(service.close())
        await asyncio.wait_for(holding.wait(), 10)
        try:
            await until(lambda: "run" not in service._run_connections and not service._close_tasks)  # closed
            gc.collect()
            assert taken() is not None  # held by close() until it returns
            others = []  # a run's first call meanwhile: at the taken one's address, if that one were freed
            for _ in range(100):
                others.append(Connection(Server(), "fingerprint", loop))
                if id(others[-1]) == ident:
                    break
            service._run_connections["other"] = others[-1]
        finally:
            free.set()
        await asyncio.wait_for(closing, 10)  # nothing it set out to close is left open

    @pytest.mark.parametrize("reader", ["_wait_loop_closes", "_forget_close"])
    @pytest.mark.asyncio
    async def test_closes_are_read_from_a_copy_while_another_loop_changes_them(self, reader):
        """Another loop's thread starts or drops its own closes (its runs') while close() goes over them: each reader
        goes over a copy. Going over the set or dict itself raises "changed size during iteration". The change is
        made from inside the read here (a close's ``get_loop()``, a hash), where another thread's would land."""
        service = MCPServer(transport="http", service="api")
        elsewhere = asyncio.new_event_loop()
        elsewhere.close()

        class Close:
            """A close of another loop, which starts one more while it is read."""

            def get_loop(self):
                service._close_tasks.add(Close())
                return elsewhere

        class Forgotten:
            """A close being forgotten: while it is looked up, another run starts closing."""

            def __hash__(self):
                service._run_closes.setdefault(f"run-{len(service._run_closes)}", set())
                return 0

        if reader == "_forget_close":
            service._run_closes.update({"a": {object()}, "b": {object()}})
            service._forget_close(Forgotten())
            return
        service._close_tasks.update({Close(), Close()})
        await service._wait_loop_closes()  # none of them is this loop's: nothing to wait for

    @pytest.mark.asyncio
    async def test_a_close_that_starts_after_the_settle_is_not_reported(self, monkeypatch):
        """A call's own close (its connection was in use, left to it) starting after close() waited for the closes
        going: still closing as designed, not reported as cancelled."""
        from timbal.core.mcp import _RunConnection

        release = asyncio.Event()

        class Slow:
            async def close(self):
                await release.wait()

        settle = MCPServer._settle_closes

        async def settle_then_a_call_closes_its_own(self, loop):
            await settle(self, loop)
            self._retire_run_connection("late", _RunConnection(Slow(), "fingerprint", loop))

        monkeypatch.setattr(MCPServer, "_settle_closes", settle_then_a_call_closes_its_own)
        service = MCPServer(transport="http", service="api")
        try:
            await asyncio.wait_for(service.close(), 10)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*service._close_tasks), 10)

    @pytest.mark.asyncio
    async def test_a_session_close_that_fails_is_kept_for_the_next_close(self):
        """The connection's own close() raised (what it could not close is still open), not cancelled: the connection
        is kept for the next close(), and this one says it is still open."""
        from timbal.core.mcp import _RunConnection

        calls = []

        class FailsOnce:
            async def close(self):
                calls.append(True)
                if len(calls) == 1:
                    raise RuntimeError("its session is still shutting down")

        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(FailsOnce(), "fingerprint", asyncio.get_running_loop())
        with pytest.raises(RuntimeError, match="still open"):
            await asyncio.wait_for(service.close(), 10)
        assert service._unclosed
        await asyncio.wait_for(service.close(), 10)  # retried
        assert len(calls) == 2 and not service._unclosed


class TestStandaloneServerClose:
    @pytest.mark.asyncio
    async def test_a_retried_close_waits_for_the_owner_a_cut_close_signalled(self):
        """close() forgets the session, signals its owner task, and is cut waiting for it: the owner is still
        shutting down, and the next close() waits for it."""
        server = MCPServer(transport="stdio", command="unused")
        closed, release = asyncio.Event(), asyncio.Event()

        async def owner():
            await closed.wait()
            await release.wait()  # a transport that takes its time to shut down

        owner_task = asyncio.ensure_future(owner())
        server._session_task, server._session_closed = owner_task, closed
        server._owner_task = server._session_task  # as _open_session leaves them
        first = asyncio.ensure_future(server.close())
        await asyncio.wait_for(closed.wait(), 10)  # signalled
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.ensure_future(server.close())
        done, _ = await asyncio.wait({retry}, timeout=0.3)
        assert not done  # waiting for that owner
        release.set()
        await asyncio.wait_for(retry, 10)
        assert owner_task.done()

    @pytest.mark.asyncio
    async def test_the_owner_is_recorded_before_the_session_is_forgotten(self, monkeypatch):
        """A close() on another thread must see the session or its owner, never neither: the owner is in
        _owners_closing by the time the refs go."""
        server = MCPServer(transport="stdio", command="unused")
        closed = asyncio.Event()

        async def owner():
            await closed.wait()

        task = asyncio.ensure_future(owner())
        server._session_task, server._session_closed = task, closed
        server._owner_task = server._session_task  # as _open_session leaves them
        forget, seen = MCPServer._forget_session, []

        def watched(self, *args):
            if self._session_task is not None:
                seen.append(self._session_task in self._owners_closing)
            return forget(self, *args)

        monkeypatch.setattr(MCPServer, "_forget_session", watched)
        await asyncio.wait_for(server.close(), 10)
        assert seen == [True]

    @pytest.mark.asyncio
    async def test_one_owner_reference_from_the_handshake_to_the_sessions_end(self, monkeypatch):
        """The owner task is the server's owner reference as soon as it exists, stays it when the session is
        published, and goes only once close() has recorded it as shutting down."""
        gates = {"release": asyncio.Event()}

        async def run_session(_self, ready, closed):
            await gates["release"].wait()
            ready.set_result(object())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        connecting = asyncio.ensure_future(server._connect())
        await until(lambda: server._owner_task is not None)
        owner = server._owner_task
        gates["release"].set()
        await asyncio.wait_for(connecting, 10)
        assert server._owner_task is owner is server._session_task  # the same reference once published
        await asyncio.wait_for(server.close(), 10)
        assert server._owner_task is None and owner.done()

    @pytest.mark.asyncio
    async def test_a_connect_cut_twice_during_its_handshake_leaves_no_opening_owner(self, monkeypatch):
        """Cancelled in its handshake, then again while it waits for its owner to shut down: the opening owner is
        still cleared, so no later close() finds a session that is gone, nor a reconnect a stale owner."""
        closing, release = asyncio.Event(), asyncio.Event()

        async def run_session(_self, _ready, closed):  # a handshake that never ends, and a slow teardown
            await closed.wait()
            closing.set()
            await release.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        connecting = asyncio.ensure_future(server._connect())
        await until(lambda: server._owner_task is not None)
        owner = server._owner_task
        connecting.cancel()
        await asyncio.wait_for(closing.wait(), 10)  # waiting for its owner's teardown
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        try:
            assert server._owner_task is None
            assert owner in server._owners_closing  # still shutting down: a later close() waits for it
        finally:
            release.set()
            await asyncio.wait_for(asyncio.wait({owner}), 10)

    @pytest.mark.asyncio
    async def test_a_reconnect_after_close_let_go_of_the_session_is_not_its_failure(self, monkeypatch):
        """A call reconnects once close() has closed the old session: the new handshake is not close()'s to report,
        and close() succeeds."""
        gates = {}

        async def run_session(_self, ready, closed):
            if "release" in gates:  # the reconnect: its handshake waits
                await gates["release"].wait()
            ready.set_result(object())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        await asyncio.wait_for(server._connect(), 10)  # the session close() is for
        wait_owners, reconnect = MCPServer._wait_owners_closing, {}

        async def then_a_call_reconnects(self, loop):
            await wait_owners(self, loop)
            gates["release"] = asyncio.Event()
            reconnect["task"] = asyncio.ensure_future(self._connect())
            await until(lambda: self._owner_task is not None)  # its handshake under way as close() counts

        monkeypatch.setattr(MCPServer, "_wait_owners_closing", then_a_call_reconnects)
        await asyncio.wait_for(server.close(), 10)
        gates["release"].set()
        await asyncio.wait_for(reconnect["task"], 10)
        monkeypatch.setattr(MCPServer, "_wait_owners_closing", wait_owners)
        await asyncio.wait_for(server.close(), 10)


class TestCloseOnAnotherLoop:
    """``close()`` and a run's end act only on what their own event loop owns. A session of another loop that has
    not closed is refused (``RuntimeError``) before anything is touched; another loop's run connections are left to
    their run; what a closed loop held is forgotten."""

    OWNS = r"close\(\) on the loop that owns the connection"

    @staticmethod
    def owner_thread():
        import threading

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()

        async def cancel_the_rest():  # every task still pending there, cancelled and awaited on its loop
            others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in others:
                task.cancel()
            await asyncio.gather(*others, return_exceptions=True)

        def stop():
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(cancel_the_rest(), loop).result(10)
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()

        return loop, stop

    @staticmethod
    def state(server):
        """What a close() changes: the session's references and owners, the caches, the run connections."""
        return (
            server._session,
            server._session_task,
            server._owner_task,
            server._session_closed,
            set(server._owners_closing),
            server._tools_cache,
            server._tools_cache_run_id,
            server._tools_stale,
            dict(server._inflight),
            dict(server._run_connections),
            dict(server._unclosed),
            set(server._close_tasks),
            {key: set(closes) for key, closes in server._run_closes.items()},
            dict(server._run_hooked),
        )

    @staticmethod
    def pool(service, key, entry):
        """A run's connection pooled as ``_project_connection`` pools one: counted open (``_run_open``) until a close
        of it succeeds."""
        _, opened = service._run_open.get(key, (None, 0))
        service._run_open[key] = (entry.loop, opened + 1)
        service._run_connections[key] = entry

    @staticmethod
    def call_on(loop):
        """The record of a tools/call in flight on ``loop``, as ``_begin_call`` leaves it (its abort future is made
        there)."""
        from types import SimpleNamespace

        return SimpleNamespace(abort=loop.create_future())

    @staticmethod
    def open_session(monkeypatch):
        """A transport that connects at once and stays up until closed."""

        async def run_session(_self, ready, closed):
            ready.set_result(object())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)

    def test_a_session_of_another_running_loop_is_refused_before_anything_is_touched(self, monkeypatch):
        """A standalone server's session is open on a loop running in another thread: close() from this loop raises
        and changes nothing (the owner task, the locks and the transport are that loop's; ``main``'s close() failed
        there too). Its lock is not taken. close() on that loop closes it."""
        self.open_session(monkeypatch)
        owner_loop, stop = self.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            server._tools_cache, server._tools_cache_run_id = ["the list"], "run"
            server._inflight[1] = self.call_on(owner_loop)
            before = self.state(server)
            with pytest.raises(RuntimeError, match=self.OWNS) as refused:
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert self.state(server) == before
            assert not server._get_lock().locked() and not server._get_tools_lock().locked()
            # It says how: on a Runner, or handed to a loop running in another thread (blocking, or awaited).
            assert "runner.run(server.close())" in str(refused.value)
            assert "asyncio.run_coroutine_threadsafe(server.close(), loop).result()" in str(refused.value)
            assert "await asyncio.wrap_future(" in str(refused.value)

            async def as_it_says():  # the awaited form, from async code on another loop
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(server.close(), owner_loop))

            asyncio.run(asyncio.wait_for(as_it_says(), 10))
            assert server._session is None and server._owner_task is None and server._tools_cache is None
        finally:
            stop()

    def test_a_handshake_under_way_on_another_loop_is_refused(self, monkeypatch):
        """The first session is still in its handshake on its loop (its owner task recorded, nothing published): close()
        from another loop is refused, and the handshake goes on undisturbed; close() on its loop closes it."""
        import threading

        owner_loop, stop = self.owner_thread()
        shaking, gates = threading.Event(), {}

        async def run_session(_self, ready, closed):  # the transport: its handshake waits for the test
            gates["release"] = asyncio.Event()
            shaking.set()
            await gates["release"].wait()
            ready.set_result(object())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        try:
            connecting = asyncio.run_coroutine_threadsafe(server._connect(), owner_loop)
            assert shaking.wait(10)
            before = self.state(server)
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert self.state(server) == before and server._owner_task is not None
            owner_loop.call_soon_threadsafe(gates["release"].set)
            connecting.result(10)  # published, as if close() had not been called
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._session is None and server._owner_task is None
        finally:
            stop()

    def test_a_session_of_a_paused_loop_is_refused_and_closed_there(self, monkeypatch):
        """An ``asyncio.Runner`` between two ``run()`` calls owns the session: close() from another loop is refused
        instead of waiting for that loop, and close() on it closes the session."""
        self.open_session(monkeypatch)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(server._connect(), 10))
            before = self.state(server)
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert self.state(server) == before
            runner.run(asyncio.wait_for(server.close(), 10))
        assert server._session is None and server._owner_task is None

    def test_an_owner_a_cut_close_signalled_on_another_loop_is_refused(self):
        """close() on the session's loop signalled the owner and was cut waiting for it (the session's refs are gone,
        its owner still shutting down): a retry from another loop is refused, changing nothing; a retry on that loop
        waits for the owner."""
        owner_loop, stop = self.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:

            async def install():
                closed, release = asyncio.Event(), asyncio.Event()

                async def owner():
                    await closed.wait()
                    await release.wait()  # a transport that takes its time to shut down

                task = asyncio.ensure_future(owner())
                server._session_task, server._session_closed = task, closed
                server._owner_task = server._session_task  # as _open_session leaves them
                return task, closed, release

            owner, closed, release = asyncio.run_coroutine_threadsafe(install(), owner_loop).result(10)
            first = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            asyncio.run(until(closed.is_set))  # the first close() has signalled the owner
            first.cancel()
            assert server._owner_task is None and owner in server._owners_closing
            before = self.state(server)
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert self.state(server) == before
            retry = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            owner_loop.call_soon_threadsafe(release.set)
            retry.result(10)
            assert owner.done()  # waited for, there
        finally:
            stop()

    @staticmethod
    def ended_owner(monkeypatch, until_ended, error=None):
        """A session on a loop of its own thread whose transport ends (the server process exits) once ``end()`` is
        called, ``until_ended`` running in the owner task as it ends (it pauses the loop, or queues a callback that
        does not yield, ahead of the task's done callbacks). Returns (server, loop, thread, end)."""
        import threading

        owner_loop, gates = asyncio.new_event_loop(), {}

        async def run_session(_self, ready, _closed):
            gates["drop"] = asyncio.Event()
            ready.set_result(object())
            await gates["drop"].wait()  # the transport, until the server process exits
            until_ended(asyncio.get_running_loop())
            if error is not None:
                raise error

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        thread = threading.Thread(target=owner_loop.run_forever)
        thread.start()
        asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
        return server, owner_loop, thread, lambda: owner_loop.call_soon_threadsafe(gates["drop"].set)

    @staticmethod
    def stop_ended(owner_loop, thread):
        """Let the owner's loop run what it has pending (its task's done callbacks), then stop and close it."""
        import threading

        if not owner_loop.is_closed():
            if not thread.is_alive():
                thread = threading.Thread(target=owner_loop.run_forever)
                thread.start()
            owner_loop.call_soon_threadsafe(owner_loop.stop)
            thread.join(10)
            owner_loop.close()

    @pytest.mark.parametrize("owner", ["paused", "busy"])
    def test_a_session_whose_owner_has_ended_is_left_to_its_loop(self, monkeypatch, owner):
        """The transport's owner task ended on its loop (the server process exited), and that loop paused, or is busy
        in a callback, before the task's done callback forgot the session. Nothing of it is live: close() from
        another loop does not refuse (as on 0e7071e4), and writes nothing of it, that loop being free to reconnect
        meanwhile; the done callback forgets it once that loop runs it (review on #334)."""
        import threading

        hold, holding = threading.Event(), threading.Event()

        def block():  # a callback that does not yield
            holding.set()
            hold.wait(30)

        def until_ended(loop):
            if owner == "paused":
                loop.stop()  # stops before the task's done callbacks run
            else:
                loop.call_soon(block)  # queued ahead of the task's done callbacks

        server, owner_loop, thread, end = self.ended_owner(monkeypatch, until_ended)
        try:
            server._tools_cache, server._inflight[1] = ["the list"], self.call_on(owner_loop)
            end()
            if owner == "paused":
                thread.join(10)
                assert not thread.is_alive() and not owner_loop.is_running()
            else:
                assert holding.wait(10)
            assert server._owner_task.done() and server._session is not None  # its done callback has not run
            before = self.state(server)
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert self.state(server) == before
        finally:
            hold.set()
            self.stop_ended(owner_loop, thread)
        assert server._session is None and server._session_task is None and server._owner_task is None

    @pytest.mark.parametrize("then", ["its loop runs again", "its loop closed"])
    def test_an_ended_owners_error_is_read_once_whoever_forgets_it(self, monkeypatch, then):
        """The transport died with an error and its loop paused before the owner task's done callback ran. close()
        from another loop leaves it to that loop, whose callback reads and logs the error when it runs; if that loop
        closes instead (its callbacks dropped), close() forgets the session and reads and logs the error itself, as a
        close on its loop does. Either way once, and asyncio reports nothing as never retrieved (Bugbot on #334)."""
        import gc

        from timbal.core import mcp as mcp_module

        logged, unretrieved = [], []

        class Recorder:
            def __getattr__(self, level):
                return lambda _event, **fields: logged.append(fields.get("error"))

        monkeypatch.setattr(mcp_module, "logger", Recorder())
        error = ConnectionError("the server process exited")
        server, owner_loop, thread, end = self.ended_owner(monkeypatch, lambda loop: loop.stop(), error)
        owner_loop.set_exception_handler(lambda _loop, context: unretrieved.append(context["message"]))
        try:
            end()
            thread.join(10)
            assert server._owner_task.done() and server._session is not None  # its done callback has not run
            if then == "its loop closed":
                owner_loop.close()  # its pending callbacks dropped: they never run
            asyncio.run(asyncio.wait_for(server.close(), 10))
        finally:
            self.stop_ended(owner_loop, thread)
        assert server._session is None
        assert logged.count("ConnectionError: the server process exited") == 1
        del error
        gc.collect()
        assert not [message for message in unretrieved if "never retrieved" in message]

    def test_an_ended_owners_replacement_and_its_calls_are_left_alone(self):
        """close() on another loop finds an owner task that has ended, on a loop that still runs; that loop publishes a
        new session, with a call in flight on it, just as close() decides what to do with the ended one. close() writes
        nothing of that loop's: the new session's references and the call's record stay (cleared, the new session was
        left open with nothing referring to it, and the call lost its elicitation prompt; review on #334)."""
        other = asyncio.new_event_loop()  # the owner's loop: alive, not this one
        ended, new, closed = other.create_future(), other.create_future(), asyncio.Event()
        ended.set_result(None)
        fresh, call = object(), object()
        inside, published = [], []

        class Raced(MCPServer):
            async def _close_own_session(self, loop):
                inside.append(True)
                try:
                    return await super()._close_own_session(loop)
                finally:
                    inside.clear()

            def __getattr__(self, name):
                value = super().__getattr__(name)
                if inside and name == "_owner_task" and not published:
                    published.append(True)  # it read the ended owner; the owner's loop now opens a new session
                    self.__pydantic_private__.update(
                        _owner_task=new, _session_task=new, _session=fresh, _session_closed=closed
                    )
                    self._inflight[7] = call
                return value

        server = Raced(transport="stdio", command="unused")
        server.__pydantic_private__.update(_owner_task=ended, _session_task=ended, _session=object())
        try:
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert published
            assert server._session is fresh and server._session_task is new and server._owner_task is new
            assert server._session_closed is closed and server._inflight == {7: call}
        finally:
            other.close()

    @pytest.mark.asyncio
    async def test_the_refusal_reads_the_owner_before_the_owners_shutting_down(self):
        """A close on the session's loop moves its owner to ``_owners_closing`` and then lets go of the reference.
        close() on another thread reads the reference first, so it finds the owner in one of the two, and refuses,
        even when that move happens between its two reads (reading ``_owners_closing`` first, it found neither and
        went on to take the session's locks on its own loop)."""
        paused = asyncio.new_event_loop()  # the owner's loop, not running
        owner = paused.create_future()
        closer, armed = asyncio.get_running_loop(), [True]

        class Raced(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                if armed and name == "_owners_closing":
                    armed.clear()
                    before = set(value)  # what this read sees; then, on the owner's loop, the move:
                    value.add(owner)
                    self._forget_session()
                    return before
                return value

        server = Raced(transport="stdio", command="unused")
        server.__pydantic_private__.update(_session_task=owner, _owner_task=owner)
        try:
            with pytest.raises(RuntimeError, match=self.OWNS):
                server._refuse_other_loops(closer)
            assert not armed
        finally:
            paused.close()

    def test_a_close_that_looks_up_the_owner_as_the_handshake_publishes_still_finds_it(self, monkeypatch):
        """close() on another thread looks up the session's owner just as the handshake publishes the session, and the
        owner's loop pauses right after: the lookup still finds the owner, so close() refuses (the session is that
        loop's). With one field for the handshake and another once published, it read the first before the publish
        and the second after the publish had cleared it, and went on as if nothing were open."""
        import threading

        owner_loop = asyncio.new_event_loop()
        first = threading.Thread(target=owner_loop.run_forever)
        shaking, gates, connecting = threading.Event(), {}, {}

        async def run_session(_self, ready, closed):  # the transport: its handshake waits for the test
            gates["release"] = asyncio.Event()
            shaking.set()
            await gates["release"].wait()
            ready.set_result(object())
            await closed.wait()

        closer, armed = threading.current_thread(), []

        class Raced(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                owner_fields = ("_owner_task", "_opening_task", "_session_task")
                if armed and name in owner_fields and threading.current_thread() is closer:
                    armed.clear()  # close()'s first look at the owner; before its next one:
                    owner_loop.call_soon_threadsafe(gates["release"].set)
                    connecting["future"].result(10)  # the handshake published the session
                    owner_loop.call_soon_threadsafe(owner_loop.stop)
                    first.join(10)  # and its loop paused
                return value

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = Raced(transport="stdio", command="unused")
        first.start()
        running = first
        try:
            connecting["future"] = asyncio.run_coroutine_threadsafe(server._connect(), owner_loop)
            assert shaking.wait(10)
            armed.append(True)
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert not armed and not owner_loop.is_running()
        finally:
            armed.clear()
            first.join(10)
            running = first if first.is_alive() else threading.Thread(target=owner_loop.run_forever)
            if running is not first:
                running.start()

            async def settle():  # on its own loop: the close happens there, then whatever is left is cancelled
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)
                others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
                for task in others:
                    task.cancel()
                await asyncio.gather(*others, return_exceptions=True)

            asyncio.run_coroutine_threadsafe(settle(), owner_loop).result(20)
            owner_loop.call_soon_threadsafe(owner_loop.stop)
            running.join(10)
            owner_loop.close()
        assert server._session is None

    def test_close_from_another_loop_clears_the_tool_cache_after_the_transport_dropped(self, monkeypatch):
        """The session's transport dropped (its owner ended, the session forgotten) on a loop now paused: close() from
        another loop has nothing to close there, and clears the tool cache where it runs, as close() always did."""

        async def run_session(_self, ready, _closed):
            ready.set_result(object())  # and the transport drops at once

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:

            async def connect_and_drop():
                await server._connect()
                await until(lambda: server._session is None)

            runner.run(asyncio.wait_for(connect_and_drop(), 10))
            server._tools_cache = ["the old list"]
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert server._tools_cache is None

    @staticmethod
    def cache_races(monkeypatch, versions):
        """What the tool-cache tests share: a session listing ``versions`` in turn; the cache lock watched (``contended``
        set when a thread finds it held by another); and a foreign close() on a thread in ``closer`` stopped right after
        it cleared the tool list itself, before the rest (``halfway``, until ``resume``), holding the cache lock."""
        import threading
        from types import SimpleNamespace

        from timbal.core import mcp as mcp_module

        names = iter(versions)

        class Session:
            async def list_tools(self):
                return mcp_types.ListToolsResult(tools=[mcp_types.Tool(name=next(names), inputSchema={})])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        races = SimpleNamespace(
            contended=threading.Event(), halfway=threading.Event(), resume=threading.Event(), closer=[]
        )

        class Watched:
            def __init__(self, lock):
                self.lock = lock

            def __enter__(self):
                if not self.lock.acquire(blocking=False):
                    races.contended.set()
                    self.lock.acquire()
                return self

            def __exit__(self, *_exc):
                self.lock.release()

        setattr_ = MCPServer.__setattr__

        def clearing(self, name, value):
            setattr_(self, name, value)
            if name == "_tools_cache" and value is None and threading.current_thread() in races.closer:
                if not races.halfway.is_set():
                    races.halfway.set()
                    assert races.resume.wait(10)

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        monkeypatch.setattr(mcp_module, "_TOOL_CACHE_LOCK", Watched(threading.RLock()))
        monkeypatch.setattr(MCPServer, "__setattr__", clearing)
        return races

    @staticmethod
    def thread_of(loop):
        import threading

        async def this_thread():
            return threading.current_thread()

        return asyncio.run_coroutine_threadsafe(this_thread(), loop).result(10)

    @staticmethod
    async def drop_transport(server, changed):
        """Lists, is told the list changed, then loses its transport (no session left there)."""
        await server.resolve()
        await server._on_message(changed)
        server._session_task.cancel()
        await until(lambda: server._owner_task is None, 10)

    @staticmethod
    async def resolve_in(server, run, changed=None):
        """``resolve()`` in ``run``; then, given ``changed``, the server says the list changed."""
        from timbal.state import set_run_context

        set_run_context(run)
        tools = await server.resolve()
        if changed is not None:
            await server._on_message(changed)
        return tools

    def test_a_foreign_close_halfway_through_clearing_the_tools_keeps_the_owners_new_list(self, monkeypatch):
        """The owning loop's transport dropped, and a close() from another loop clearing the tool list stops right
        after the list itself (a thread switch). The owning loop reconnects, lists ``v1`` and is told the list changed.
        The clearing holds the cache lock, so the owner's resolve() waits for it: the change stays recorded, and the
        next run lists ``v2`` (review: the clearing's last writes landed after the notification, and the next run got
        ``v1``)."""
        from timbal.state import RunContext

        races = self.cache_races(monkeypatch, ["old", "v1", "v2"])
        server = MCPServer(transport="stdio", command="unused")
        changed = mcp_types.ServerNotification(root=mcp_types.ToolListChangedNotification())
        (owner, stop_owner), (foreign, stop_foreign) = self.owner_thread(), self.owner_thread()
        try:
            asyncio.run_coroutine_threadsafe(self.drop_transport(server, changed), owner).result(10)
            races.closer.append(self.thread_of(foreign))
            closing = asyncio.run_coroutine_threadsafe(server.close(), foreign)
            assert races.halfway.wait(10)
            run = RunContext()
            relisting = asyncio.run_coroutine_threadsafe(self.resolve_in(server, run, changed), owner)
            asyncio.run(until(lambda: races.contended.is_set() or relisting.done(), 10))
            races.resume.set()
            tools = relisting.result(10)
            closing.result(10)
            assert tools[0].name == "v1"
            assert asyncio.run_coroutine_threadsafe(self.resolve_in(server, run), owner).result(10) is tools
            assert (
                asyncio.run_coroutine_threadsafe(self.resolve_in(server, RunContext()), owner).result(10)[0].name
                == "v2"
            )
            asyncio.run_coroutine_threadsafe(server.close(), owner).result(10)
        finally:
            races.resume.set()
            stop_foreign()
            stop_owner()

    def test_a_foreign_close_halfway_through_clearing_the_tools_holds_up_a_listing_under_way(self, monkeypatch):
        """A close() from another loop passes its refusal before the owning loop starts listing again (unused there, its
        transport dropped). The listing finds no list to reuse and waits in its auth's ``prepare()``; the close() then
        clears the tool list and stops halfway, and the listing connects and lists ``v1``. The listing publishes it
        under the cache lock, after the clearing: the change the owner is told of next stays recorded, and the same run
        keeps ``v1`` while the next lists ``v2`` (review: the clearing's last writes landed on the listing's)."""
        import threading

        from timbal.state import RunContext

        races = self.cache_races(monkeypatch, ["old", "v1", "v2"])
        gate, past, go_on = threading.Event(), threading.Event(), threading.Event()
        gate.set()

        class Auth(httpx.Auth):
            async def prepare(self):
                await asyncio.get_running_loop().run_in_executor(None, gate.wait, 10)

        (owner, stop_owner), (foreign, stop_foreign) = self.owner_thread(), self.owner_thread()
        close_own = MCPServer._close_own_session

        async def close_own_held(self, loop):
            if loop is foreign:
                past.set()  # past its refusal
                await loop.run_in_executor(None, go_on.wait, 10)
            return await close_own(self, loop)

        monkeypatch.setattr(MCPServer, "_close_own_session", close_own_held)
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        changed = mcp_types.ServerNotification(root=mcp_types.ToolListChangedNotification())
        try:
            asyncio.run_coroutine_threadsafe(self.drop_transport(server, changed), owner).result(10)
            gate.clear()
            races.closer.append(self.thread_of(foreign))
            closing = asyncio.run_coroutine_threadsafe(server.close(), foreign)
            assert past.wait(10)
            run = RunContext()
            relisting = asyncio.run_coroutine_threadsafe(self.resolve_in(server, run, changed), owner)
            asyncio.run(until(lambda: server._preparing == 1, 10))  # no list to reuse: it waits in its auth
            go_on.set()
            assert races.halfway.wait(10)
            gate.set()  # the listing connects and lists v1
            asyncio.run(until(lambda: races.contended.is_set() or relisting.done(), 10))
            races.resume.set()
            tools = relisting.result(10)
            closing.result(10)
            assert tools[0].name == "v1"
            assert asyncio.run_coroutine_threadsafe(self.resolve_in(server, run), owner).result(10) is tools
            assert (
                asyncio.run_coroutine_threadsafe(self.resolve_in(server, RunContext()), owner).result(10)[0].name
                == "v2"
            )
            asyncio.run_coroutine_threadsafe(server.close(), owner).result(10)
        finally:
            gate.set()
            go_on.set()
            races.resume.set()
            stop_foreign()
            stop_owner()

    def test_a_foreign_close_cannot_clear_the_tools_while_the_owner_reads_them(self, monkeypatch):
        """The owning loop's list is stale (the server said it changed) and its transport dropped. A new run's resolve()
        reads the cached list, and between that read and its read of the stale flag (a thread switch) a close() from
        another loop comes to clear the tool list. The owner reads under the cache lock, so the clearing waits, and the
        new run lists again (review: the clearing landed between the two reads, and the new run got the stale list)."""
        import threading

        from timbal.state import RunContext

        races = self.cache_races(monkeypatch, ["old", "v1"])
        getattr_, reading, go_on, readers = MCPServer.__getattr__, threading.Event(), threading.Event(), []

        def stale_read(self, name):
            if name == "_tools_stale" and threading.current_thread() in readers and not reading.is_set():
                reading.set()
                assert go_on.wait(10)  # (the foreign close() comes meanwhile)
            return getattr_(self, name)

        monkeypatch.setattr(MCPServer, "__getattr__", stale_read)
        server = MCPServer(transport="stdio", command="unused")
        changed = mcp_types.ServerNotification(root=mcp_types.ToolListChangedNotification())
        (owner, stop_owner), (foreign, stop_foreign) = self.owner_thread(), self.owner_thread()
        try:
            asyncio.run_coroutine_threadsafe(self.drop_transport(server, changed), owner).result(10)
            readers.append(self.thread_of(owner))
            listing = asyncio.run_coroutine_threadsafe(self.resolve_in(server, RunContext()), owner)
            assert reading.wait(10)  # it read the cached list, not yet the stale flag
            closing = asyncio.run_coroutine_threadsafe(server.close(), foreign)
            asyncio.run(until(lambda: races.contended.is_set() or closing.done(), 10))
            go_on.set()
            assert listing.result(10)[0].name == "v1"
            closing.result(10)
            asyncio.run_coroutine_threadsafe(server.close(), owner).result(10)
        finally:
            go_on.set()
            stop_foreign()
            stop_owner()

    def test_foreign_close_preserves_a_reconnected_sessions_tool_list(self, monkeypatch):
        import threading

        from timbal.state import RunContext, set_run_context

        paused, finish = threading.Event(), threading.Event()
        versions = iter(["old", "v1", "v2"])

        class Session:
            async def list_tools(self):
                return mcp_types.ListToolsResult(tools=[mcp_types.Tool(name=next(versions), inputSchema={})])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        notification = mcp_types.ServerNotification(root=mcp_types.ToolListChangedNotification())

        async def drop_transport():
            await server.resolve()
            await server._on_message(notification)
            server._session_task.cancel()
            await until(lambda: server._owner_task is None, 10)

        async def resolve_in(run):
            set_run_context(run)
            return await server.resolve()

        foreign, stop = self.owner_thread()
        drop = MCPServer._drop_caches

        def pause_foreign_close(self):
            if asyncio.get_running_loop() is foreign:
                paused.set()
                assert finish.wait(10)
            drop(self)

        monkeypatch.setattr(MCPServer, "_drop_caches", pause_foreign_close)
        with asyncio.Runner() as owner:
            try:
                owner.run(drop_transport())
                closing = asyncio.run_coroutine_threadsafe(server.close(), foreign)
                assert paused.wait(10)
                run = RunContext()
                tools = owner.run(resolve_in(run))
                assert tools[0].name == "v1"
                owner.run(server._on_message(notification))
                finish.set()
                closing.result(10)
                assert owner.run(resolve_in(run)) is tools
                assert owner.run(resolve_in(RunContext()))[0].name == "v2"
            finally:
                finish.set()
                stop()
                owner.run(server.close())

    @pytest.mark.parametrize("how", ["published", "in its handshake"])
    @pytest.mark.asyncio
    async def test_a_session_whose_loop_closed_still_clears_the_caches(self, how):
        """The session's loop closed with it, nothing having cancelled its tasks: close() forgets the session and
        clears the tool list and the records of the calls in flight that died with it, as every close() does (a call
        left there would make every later elicitation look ambiguous, answered ``cancel``). A call that another loop,
        still running, has begun (it is about to reconnect) keeps its record: cleared, an elicitation during it would
        find no call to ask for, and the tool would complete without the question (Bugbot on #334)."""
        loop, other = asyncio.new_event_loop(), asyncio.new_event_loop()
        dead, theirs = self.call_on(loop), self.call_on(other)
        loop.close()

        class Owner:
            """The session's owner task, on that loop."""

            def get_loop(self):
                return loop

            def done(self):
                return False

        server = MCPServer(transport="stdio", command="unused")
        server._owner_task = Owner()
        if how == "published":
            server._session_task = server._owner_task  # as _open_session leaves them
        server._tools_cache, server._tools_cache_run_id, server._tools_stale = [object()], "run", True
        server._inflight[1], server._inflight[2] = dead, theirs
        try:
            await asyncio.wait_for(server.close(), 10)
            assert server._session_task is None and server._owner_task is None
            assert server._tools_cache is None and server._tools_cache_run_id is None and not server._tools_stale
            assert server._inflight == {2: theirs}
        finally:
            other.close()

    @pytest.mark.asyncio
    async def test_a_handshake_another_thread_starts_as_close_forgets_a_closed_loops_owner_keeps_its_owner(self):
        """The session's loop closed in its handshake. close() checks that the owner reference is still that one and
        then lets go of it; a call on a loop running in another thread starts a handshake right after the check (its
        owner reference recorded). That reference should stay: without it, close() on another loop no longer finds
        the live handshake to refuse."""
        loop, other = asyncio.new_event_loop(), asyncio.new_event_loop()
        new = other.create_future()  # the other loop's handshake
        loop.close()
        reads = []

        class Owner:
            def get_loop(self):
                return loop

            def done(self):
                return False

        class Raced(MCPServer):
            async def _close_own_session(self, loop):
                reads.append(0)
                try:
                    return await super()._close_own_session(loop)
                finally:
                    reads.clear()

            def __getattr__(self, name):
                value = super().__getattr__(name)
                if reads and name == "_owner_task":
                    reads.append(name)
                    if len(reads) == 3:  # the check, after close() read the owner once: a handshake starts now
                        self.__pydantic_private__["_owner_task"] = new
                return value

        server = Raced(transport="stdio", command="unused")
        server.__pydantic_private__["_owner_task"] = Owner()
        try:
            await asyncio.wait_for(server.close(), 10)
            assert server._owner_task is new
        finally:
            other.close()

    @pytest.mark.parametrize("how", ["nothing open", "its session open here"])
    @pytest.mark.asyncio
    async def test_close_drops_only_the_records_of_calls_whose_loop_closed(self, monkeypatch, how):
        """close() on the loop that owns the session, or with nothing open, drops the records of the calls that died
        with a loop that has closed. A call on a loop that has not closed, this one or another thread's, keeps its
        record, which it removes as it ends (cleared, as before, an elicitation during it would find no call to ask
        for)."""
        self.open_session(monkeypatch)
        server = MCPServer(transport="stdio", command="unused")
        if how == "its session open here":
            await server._connect()
        gone, other = asyncio.new_event_loop(), asyncio.new_event_loop()
        mine, dead, theirs = self.call_on(asyncio.get_running_loop()), self.call_on(gone), self.call_on(other)
        gone.close()
        server._inflight.update({1: mine, 2: dead, 3: theirs})
        try:
            await asyncio.wait_for(server.close(), 10)
            assert server._session is None and server._owner_task is None and server._tools_cache is None
            assert server._inflight == {1: mine, 3: theirs}
        finally:
            other.close()

    def test_what_a_closed_loop_held_is_forgotten(self):
        """A run's loop closed without running its cleanup, taking its sessions with it: close() from another loop
        forgets its pooled and cut connections (they hold their credential headers) and its pending closes, closes
        nothing of them, and succeeds."""
        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                raise AssertionError("closed on the wrong loop")

        gone = asyncio.new_event_loop()
        pending = gone.create_future()  # a close that never ran its callback
        gone.close()
        service = MCPServer(transport="http", service="api")
        service._run_connections["run"] = _RunConnection(Server(), "fingerprint", gone)
        cut = _RunConnection(Server(), "fingerprint", gone)
        service._unclosed[id(cut)] = ("run", cut)
        service._close_tasks.add(pending)
        service._run_closes["run"] = {pending}
        asyncio.run(asyncio.wait_for(service.close(), 10))
        assert not service._run_connections and not service._unclosed
        assert not service._close_tasks and not service._run_closes

    @pytest.mark.parametrize("owner", ["running", "paused"])
    def test_a_run_connection_of_another_loop_is_left_to_its_run(self, owner):
        """``service="api"``: a run's connections belong to the run, on its loop (running in another thread, or an
        ``asyncio.Runner`` between two ``run()`` calls). close() from another loop neither closes them nor raises
        (``main``'s close() never touched a call's connection, from any loop), changes nothing of them, and does not
        wait for a close already going there: they are left to their run's end or idle close, or a close() there."""
        import threading

        from timbal.core.mcp import _RunConnection

        if owner == "running":
            owner_loop, stop = self.owner_thread()

            def there(coroutine):
                return asyncio.run_coroutine_threadsafe(coroutine, owner_loop).result(10)

        else:
            runner = asyncio.Runner()
            owner_loop, stop = runner.get_loop(), runner.close

            def there(coroutine):
                return runner.run(asyncio.wait_for(coroutine, 10))

        closed, release = [], threading.Event()

        class Server:
            async def close(self):
                closed.append(True)

        class SlowClose:
            async def close(self):
                await asyncio.to_thread(release.wait, 30)
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        try:
            pooled, cut = _RunConnection(Server(), "fingerprint", owner_loop), _RunConnection(Server(), "f", owner_loop)
            service._run_connections["run"] = pooled
            service._unclosed[id(cut)] = ("run", cut)

            async def let_go():  # a credential change there: its close is going when close() comes
                service._run_connections["changed"] = _RunConnection(SlowClose(), "fingerprint", owner_loop)
                service._retire_run_connection("changed")

            there(let_go())
            before = self.state(service)
            asyncio.run(asyncio.wait_for(service.close(), 10))  # does not wait for the slow close
            assert self.state(service) == before and closed == [] and not pooled.ended
            release.set()
            there(service.close())
            assert closed == [True, True, True] and not service._run_connections and not service._unclosed
        finally:
            release.set()
            stop()

    def test_a_runs_end_on_another_loop_is_refused_and_leaves_the_connection_to_its_loop(self):
        """A run's end hook runs on another loop than the run's (its stream closed from there): it closes nothing and
        raises (the run logs it, ``run_end_hook_failed``), leaving the connection as it was but for its own hook
        record; close() on the run's loop closes it."""
        from timbal.core.mcp import _RunConnection

        owner_loop, stop = self.owner_thread()
        closed = []

        class Server:
            async def close(self):
                closed.append(True)

        service = MCPServer(transport="http", service="api")
        try:
            entry = _RunConnection(Server(), "fingerprint", owner_loop)
            self.pool(service, "run", entry)
            service._run_hooked["run"] = owner_loop

            async def end_the_run():
                return service._run_ended("run", owner_loop)

            with pytest.raises(RuntimeError, match=self.OWNS) as refused:
                asyncio.run(asyncio.wait_for(end_the_run(), 10))
            assert "closes on its own loop once idle (60 s after its last call or a close that failed)" in str(
                refused.value
            )
            assert service._run_connections == {"run": entry} and not entry.ended and entry.close_task is None
            assert not service._close_tasks and closed == []
            assert "run" not in service._run_hooked  # the hook ran, once
            asyncio.run_coroutine_threadsafe(service.close(), owner_loop).result(10)
            assert closed == [True] and not service._run_connections
        finally:
            stop()

    @pytest.mark.parametrize(
        "left",
        [
            "nothing",
            "a close that succeeded, not yet recorded",
            "a cut connection",
            "a close still going",
            "a close that failed, not yet recorded",
            "a close that was cut, not yet recorded",
            "a connection in use that close() let go of",
        ],
    )
    def test_a_runs_end_on_another_loop_refuses_only_while_the_run_has_something_to_close(self, monkeypatch, left):
        """The run's end on another loop than the run's, once the run's loop has let go of its connection: with the
        connection closed (a close() on its loop closed it all), it returns, so the run logs no failure (review on
        #334); with its close cut or failed (kept as cut), or still going there, it raises as when the connection
        is pooled. So it does for a close that ended cut or failed while its loop paused before ``_close_done``
        recorded it as cut: the session is still open (it returned quietly; review on #334); and for a connection a
        call still uses when close() let go of it, open until that call ends. A close that succeeded is closed, also
        before its ``_close_done`` ran (it raised; review on #334)."""
        from timbal.core.mcp import _RunConnection

        held, close_done = [], MCPServer._close_done
        if left.endswith("not yet recorded"):  # the run's loop pauses before the close's done callback runs
            monkeypatch.setattr(MCPServer, "_close_done", lambda *args: held.append(args))
        release = asyncio.Event()

        class Server:
            async def close(self):
                if left == "a close still going":
                    await release.wait()
                elif "cut" in left:
                    raise asyncio.CancelledError
                elif "failed" in left:
                    raise RuntimeError("the server's close() raised")

        owner_loop, stop = self.owner_thread()
        service = MCPServer(transport="http", service="api")
        try:
            entry = _RunConnection(Server(), "fingerprint", owner_loop)
            self.pool(service, "run", entry)
            service._run_hooked["run"] = owner_loop

            async def let_go():
                if left == "a connection in use that close() let go of":
                    entry.users = 1
                    await service.close()  # takes it from the pool; its last user closes it
                    assert entry.ended and entry.close_task is None
                    return
                task = service._retire_run_connection("run", entry)
                if left != "a close still going":
                    await asyncio.wait({task})
                    await asyncio.sleep(0)  # its done callbacks

            asyncio.run_coroutine_threadsafe(let_go(), owner_loop).result(10)
            assert len(held) == (1 if left.endswith("not yet recorded") else 0)
            assert bool(service._unclosed) == (left == "a cut connection")

            async def end_the_run():
                return service._run_ended("run", owner_loop)

            if left in ("nothing", "a close that succeeded, not yet recorded"):
                assert asyncio.run(asyncio.wait_for(end_the_run(), 10)) is None
            else:
                with pytest.raises(RuntimeError, match=self.OWNS):
                    asyncio.run(asyncio.wait_for(end_the_run(), 10))
            assert "run" not in service._run_hooked

            async def settle():  # what the run's loop does once it runs again
                for args in held:
                    close_done(*args)
                if entry.users:  # its call ends: the last user closes it
                    entry.users = 0
                    service._retire_run_connection("run", entry)
                release.set()
                for task in list(service._close_tasks):
                    await asyncio.wait({task})
                for _, kept in list(service._unclosed.values()):
                    kept.cancel_idle()

            asyncio.run_coroutine_threadsafe(settle(), owner_loop).result(10)
        finally:
            stop()

    def test_an_in_use_connection_whose_loop_closes_leaves_no_count_behind(self):
        """close() on the run's loop lets go of a connection a call still uses (its last user is to close it); the run
        ends on another loop (refused: it is open); then the run's loop closes with that call never finishing. A later
        close() forgets the run's count with the rest of what the closed loop held: repeated, the counts piled up,
        one run more each time, with every other record empty (review on #334). A close() on another loop while the
        run's loop is live keeps it: the connection is open."""
        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                raise AssertionError("never closed: its call never finishes")

        service = MCPServer(transport="http", service="api")
        for run in ("first", "second", "third"):
            owner_loop, stop = self.owner_thread()
            try:
                entry = _RunConnection(Server(), "fingerprint", owner_loop)
                self.pool(service, run, entry)
                service._run_hooked[run] = owner_loop

                async def let_go_in_use(entry=entry):
                    entry.users = 1  # a call still uses it
                    await service.close()
                    assert entry.ended and entry.close_task is None

                asyncio.run_coroutine_threadsafe(let_go_in_use(), owner_loop).result(10)
                asyncio.run(asyncio.wait_for(service.close(), 10))  # from another loop: the run's is live
                assert service._run_open[run][1] == 1

                async def end_the_run(run=run, owner_loop=owner_loop):
                    return service._run_ended(run, owner_loop)

                with pytest.raises(RuntimeError, match=self.OWNS):
                    asyncio.run(asyncio.wait_for(end_the_run(), 10))
            finally:
                stop()  # the run's loop closes, its call never finishing
            asyncio.run(asyncio.wait_for(service.close(), 10))
            assert not service._run_open, run
            assert not service._run_connections and not service._unclosed and not service._run_closes

    @pytest.mark.parametrize("then", ["its idle retry", "close()"])
    @pytest.mark.asyncio
    async def test_a_connection_being_closed_is_seen_by_the_runs_end_at_every_step(self, then):
        """A run's connection on its way out, on its loop: retired from the pool, its close failing (it is kept as cut),
        then closed again by its idle retry or by close(). A run's end on another thread may read at any step: at
        each one (every write to the pool, the cut list and the close records) the connection is still found, until
        a close has succeeded. Each was taken out of one place before its next was recorded, so a read in between
        returned quietly with the session open (review on #334)."""
        from timbal.core.mcp import _RunConnection

        service = MCPServer(transport="http", service="api")
        closes, closed, seen = [], [], []

        def look(step):
            seen.append((step, bool(closed) or service._run_holds("run")))

        class Watched(dict):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                look(f"{self.name}[{key!r}] =")

            def pop(self, key, *default):
                value = super().pop(key, *default)
                look(f"{self.name}.pop")
                return value

        class WatchedSet(set):
            def add(self, item):
                super().add(item)
                look("close recorded")

            def discard(self, item):
                super().discard(item)
                look("close discarded")

        class Closes(Watched):
            def setdefault(self, key, _default=None):  # each run's close records watched too
                return super().setdefault(key, WatchedSet())

        class Server:
            async def close(self):
                closes.append(True)
                if len(closes) == 1:
                    raise RuntimeError("the server's close() raised")
                closed.append(True)  # what follows may say the run holds nothing: it closed

        private = service.__pydantic_private__
        private["_run_connections"], private["_unclosed"], private["_run_closes"] = (
            Watched("pool"),
            Watched("cut"),
            Closes("closes"),
        )
        entry = _RunConnection(Server(), "fingerprint", asyncio.get_running_loop())
        self.pool(service, "run", entry)
        first = service._retire_run_connection("run", entry)
        await asyncio.wait({first})
        await asyncio.sleep(0)  # its done callbacks
        assert service._unclosed  # kept as cut
        if then == "its idle retry":
            entry.cancel_idle()
            service._retry_unclosed("run", entry)
            second = entry.close_task
            await asyncio.wait({second})
            await asyncio.sleep(0)
        else:
            await asyncio.wait_for(service.close(), 10)
        assert closes == [True, True] and closed == [True]
        assert not service._run_connections and not service._unclosed and not service._run_closes
        assert [step for step, holds in seen if not holds] == [], seen

    def test_a_run_ended_elsewhere_as_its_first_call_registers_the_hook_is_refused(self, monkeypatch):
        """Another loop closes the run's stream right after the run's first call registered the end hook, before that
        call went on. The hook knows the run's loop from its registration: it is refused there, the connection is
        closed on its own loop once idle, never on the loop that ended the run, and no record of the hook is left
        behind. With the loop looked up after the registration, the end found none, took the run's connection on the
        wrong loop, and its teardown failed there (review on #334)."""
        import threading

        from timbal.core import mcp as mcp_module
        from timbal.state import set_run_context
        from timbal.state.context import RunContext

        closed_on = []

        class Server:
            async def close(self):
                closed_on.append(asyncio.get_running_loop())

        monkeypatch.setattr("timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://x.test/mcp", {}))
        monkeypatch.setattr(MCPServer, "_new_project_server", lambda _self, _url, _headers: Server())
        monkeypatch.setattr(mcp_module, "_run_connection_key", lambda _context: "run")
        monkeypatch.setattr(mcp_connections, "_RUN_CONNECTION_IDLE_S", 0.2)
        on_end, ended = RunContext.on_end, []

        def end_elsewhere_once_accepted(self, hook):
            accepted = on_end(self, hook)
            if accepted and not ended:  # another loop closes the run's stream, now
                ended.append(True)
                thread = threading.Thread(target=lambda: asyncio.run(self._run_end_hooks()))
                thread.start()
                thread.join(10)
            return accepted

        monkeypatch.setattr(RunContext, "on_end", end_elsewhere_once_accepted)
        service = MCPServer(transport="http", service="api")

        async def first_call():
            set_run_context(RunContext())
            try:
                async with service._project_connection():
                    pass
                await until(lambda: closed_on, 10)  # closed once idle
                return asyncio.get_running_loop()
            finally:
                set_run_context(None)

        run_loop = asyncio.run(first_call())
        assert ended and closed_on == [run_loop]
        assert not service._run_hooked and not service._run_connections

    def test_a_runs_cut_connection_is_closed_on_its_loop_when_its_end_is_refused(self, monkeypatch):
        """A run's connection whose close failed is kept, out of the pool, for another try. The run's end on another
        loop is refused and does nothing, so that try is the connection's own: on its loop, once idle, as a pooled
        connection's idle close. Before, nothing but a close() on that loop closed it (Bugbot on #334)."""
        from timbal.core.mcp import _RunConnection

        monkeypatch.setattr(mcp_connections, "_RUN_CONNECTION_IDLE_S", 0.2)
        owner_loop, stop = self.owner_thread()
        closes = []

        class FailsOnce:
            async def close(self):
                closes.append(True)
                if len(closes) == 1:
                    raise RuntimeError("its session is still shutting down")

        service = MCPServer(transport="http", service="api")
        try:

            async def fail_its_close():  # a credential change there, whose close failed
                self.pool(service, "run", _RunConnection(FailsOnce(), "fingerprint", owner_loop))
                await asyncio.wait({service._retire_run_connection("run")})
                await until(lambda: service._unclosed)  # kept, out of the pool

            asyncio.run_coroutine_threadsafe(fail_its_close(), owner_loop).result(10)
            service._run_hooked["run"] = owner_loop

            async def end_the_run():
                return service._run_ended("run", owner_loop)

            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(end_the_run(), 10))
            # No close() anywhere: closed on its own loop, once idle.
            asyncio.run(until(lambda: len(closes) == 2 and not service._unclosed and not service._close_tasks, 10))
        finally:
            stop()

    @staticmethod
    def race_at(service, attribute, mapping, other, other_first=False):
        """Install ``mapping`` as ``service``'s ``attribute`` and run ``other`` on a thread of its own at this thread's
        first look into it (after the look, or before it with ``other_first``), going on once ``other`` has finished:
        where another thread's change would land. Returns a list that holds that thread once it started."""
        import threading

        armed, started = [True], []

        def race():
            if armed and threading.current_thread() is threading.main_thread():
                armed.clear()  # this thread is looking; the other one goes now
                started.append(threading.Thread(target=other))
                started[0].start()
                started[0].join(10)

        class Watched(dict):
            def get(self, key, default=None):
                if other_first:
                    race()
                value = super().get(key, default)
                race()
                return value

            def __getitem__(self, key):
                if other_first:
                    race()
                value = super().__getitem__(key)
                race()
                return value

        service.__pydantic_private__[attribute] = Watched(mapping)
        return started

    def test_two_closes_on_two_threads_take_a_closed_loops_connection_once(self):
        """close() on two threads both find a connection whose loop has closed: one takes it out of the pool and the
        other finds it gone, instead of passing the check too and failing on the delete (``KeyError``, which ended
        its cleanup)."""
        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                pass

        gone = asyncio.new_event_loop()
        gone.close()
        service = MCPServer(transport="http", service="api")
        results = []

        def close_here():
            try:
                asyncio.run(asyncio.wait_for(service.close(), 10))
                results.append(None)
            except BaseException as error:
                results.append(error)

        pool = {"run": _RunConnection(Server(), "fingerprint", gone)}
        other = self.race_at(service, "_run_connections", pool, close_here)
        close_here()
        other[0].join(10)
        assert results == [None, None] and not service._run_connections

    def test_two_closes_on_two_threads_forget_a_closed_loops_close_record_once(self):
        """A close finished on a loop that then closed before its callback ran: its record is left, with no pooled
        connection. close() on two threads both took that close to forget it, and both found its record; whichever
        looks it up second finds it gone instead of failing on the lookup (``KeyError``, which ended its cleanup).
        The other close() is run from that point: its ``_forget_close``, at this one's lookup."""
        gone = asyncio.new_event_loop()
        record = gone.create_future()  # the close, its loop closed under it
        gone.close()
        service = MCPServer(transport="http", service="api")
        service._close_tasks.add(record)
        errors = []

        def the_other_close():
            try:
                service._forget_close(record)
            except BaseException as error:
                errors.append(error)

        other = self.race_at(service, "_run_closes", {"run": {record}}, the_other_close, other_first=True)
        asyncio.run(asyncio.wait_for(service.close(), 10))
        other[0].join(10)
        assert not errors and not service._run_closes and not service._close_tasks

    def test_a_run_dropped_while_close_takes_its_connection_is_taken_once(self):
        """The run's loop closed: its end hook drops the run (``_drop_run``) on one thread while close() on another
        takes the run's connection out of the pool: whichever comes second finds it gone instead of failing on the
        delete (``KeyError``, which ended close()'s cleanup)."""
        from timbal.core.mcp import _RunConnection

        class Server:
            async def close(self):
                pass

        gone = asyncio.new_event_loop()
        gone.close()
        service = MCPServer(transport="http", service="api")
        errors = []

        def drop():
            try:
                service._drop_run("run")
            except BaseException as error:
                errors.append(error)

        pool = {"run": _RunConnection(Server(), "fingerprint", gone)}
        other = self.race_at(service, "_run_connections", pool, drop)
        asyncio.run(asyncio.wait_for(service.close(), 10))
        other[0].join(10)
        assert not errors and not service._run_connections

    @staticmethod
    def preparing(monkeypatch):
        """An HTTP server whose auth's ``prepare()`` (a token fetch) waits for the test the first time, then a
        transport that connects at once and lists no tools. Returns (server, entered, gates): ``entered`` is set
        inside ``prepare()``, ``gates["release"]`` (an asyncio.Event of ``prepare()``'s loop) lets it go on."""
        import threading
        from types import SimpleNamespace

        import httpx

        entered, gates = threading.Event(), {}

        class Auth(httpx.Auth):
            async def prepare(self):
                if "release" not in gates:
                    gates["release"] = asyncio.Event()
                    entered.set()
                    await gates["release"].wait()

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        return server, entered, gates

    @staticmethod
    def collect_closed_loops_tasks(held):
        """A closed loop's pending tasks, collected now and not during a later test: their coroutines can only be
        closed, and a connect closed in its handshake cannot wait for its owner there (an unraisable "no running event
        loop", as on main for any connect a closed loop abandoned)."""
        import gc
        import sys

        hook, sys.unraisablehook = sys.unraisablehook, lambda _report: None
        try:
            held.clear()
            gc.collect()
        finally:
            sys.unraisablehook = hook

    def test_a_tools_listing_paused_in_its_auth_on_another_loop_is_refused(self, monkeypatch):
        """``resolve()`` waits in ``auth.prepare()`` on an ``asyncio.Runner`` between two ``run()`` calls, holding the
        tools lock, before any connection exists: close() from another loop is refused at once, saying so, instead of
        waiting for that lock forever (#332). Once the Runner runs again, close() there closes it."""
        server, entered, gates = self.preparing(monkeypatch)
        with asyncio.Runner() as runner:

            async def start():
                listing = asyncio.ensure_future(server.resolve())
                await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
                return listing

            listing = runner.run(asyncio.wait_for(start(), 10))  # returns: the Runner pauses, the listing in prepare()
            assert server._owner_task is None  # no connection yet: no session for the refusal to find
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))

            async def finish():
                gates["release"].set()
                assert await asyncio.wait_for(listing, 10) == []
                await asyncio.wait_for(server.close(), 10)

            runner.run(finish())
            assert server._session is None and server._owner_task is None and server._owner_loop is None

    def test_a_close_on_the_loop_listing_the_tools_waits_for_the_listing(self, monkeypatch):
        """The refusal is for another loop only: close() on the loop whose listing waits in ``auth.prepare()`` waits
        for that listing (it holds the tools lock), then closes the session it opened, as on main."""
        server, entered, gates = self.preparing(monkeypatch)

        async def main():
            listing = asyncio.ensure_future(server.resolve())
            await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
            closing = asyncio.ensure_future(server.close())
            await until(lambda: server._tools_lock._waiters)  # (asyncio's own record) close() waits for the listing
            assert not closing.done()
            gates["release"].set()
            assert await asyncio.wait_for(listing, 10) == []
            await asyncio.wait_for(closing, 10)
            assert server._session is None and server._owner_task is None

        asyncio.run(main())

    def test_a_session_reset_paused_on_another_loop_is_refused(self, monkeypatch):
        """A call resets a session the server no longer knows (``Session terminated``), holding the session lock
        until its old owner has ended and been forgotten, with no owner left for the refusal to find. A Runner that
        pauses there: close() from another loop is refused at once instead of waiting for that lock forever (#332);
        once the Runner runs again the call reconnects and answers, and close() there closes."""
        from mcp.shared.exceptions import McpError
        from mcp.types import ErrorData
        from timbal.core.mcp import _SESSION_TERMINATED_CODE

        sessions = []

        class Session:
            async def call(self):
                if len(sessions) == 1:
                    raise McpError(ErrorData(code=_SESSION_TERMINATED_CODE, message="Session terminated"))
                return "answered"

        async def run_session(_self, ready, closed):
            sessions.append(Session())
            ready.set_result(sessions[-1])
            await closed.wait()

        shutdown, gates = MCPServer._shutdown_owner, {}

        async def shutdown_then_pause(self, task, closed):
            await shutdown(self, task, closed)
            await asyncio.sleep(0)  # the old owner's done callbacks run: it is in no record any more
            gates["paused"].set()
            await gates["resume"].wait()  # where a Runner may stop, the reset still holding the session lock

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        monkeypatch.setattr(MCPServer, "_shutdown_owner", shutdown_then_pause)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:

            async def reset():
                gates["paused"], gates["resume"] = asyncio.Event(), asyncio.Event()
                calling = asyncio.ensure_future(server._request(lambda session: session.call(), what="tools/call"))
                await asyncio.wait_for(gates["paused"].wait(), 10)
                return calling

            calling = runner.run(reset())
            assert server._owner_task is None and not server._owners_closing and server._lock.locked()
            with pytest.raises(RuntimeError, match=self.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))

            async def finish():
                gates["resume"].set()
                assert await asyncio.wait_for(calling, 10) == "answered"
                await asyncio.wait_for(server.close(), 10)

            runner.run(finish())
            assert len(sessions) == 2 and server._session is None and server._owner_task is None

    def test_a_lock_a_closed_loop_held_is_forgotten(self, monkeypatch):
        """The loop listing the tools closed while ``resolve()`` waited in ``auth.prepare()``, its task never ended:
        the tools lock it held would never be let go of. close() from another loop takes the server over, with fresh
        locks, and closes, instead of waiting for that lock forever (#332)."""
        import threading

        server, entered, gates = self.preparing(monkeypatch)
        gone, held = asyncio.new_event_loop(), [gates]
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        gone.call_soon_threadsafe(lambda: held.append(asyncio.ensure_future(server.resolve())))
        assert entered.wait(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # its tasks never cancelled: the listing stays in prepare(), holding the tools lock
        asyncio.run(asyncio.wait_for(server.close(), 10))
        assert server._tools_cache is None and server._session is None and server._owner_loop is None
        self.collect_closed_loops_tasks(held)

    def test_a_handshake_a_closed_loop_left_does_not_hold_the_next_connection(self, monkeypatch):
        """The loop opening the session closed during its handshake, its tasks never ended: the session lock it held
        would never be let go of, so a listing on another loop takes the server over, with fresh locks, and connects
        there, instead of waiting forever."""
        import threading
        from types import SimpleNamespace

        gone, entered, held = asyncio.new_event_loop(), threading.Event(), []

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            if asyncio.get_running_loop() is gone:
                never = asyncio.Event()
                held.append(never)  # its tasks stay alive, as a closed loop's pending tasks do while referenced
                entered.set()
                await never.wait()  # the handshake never answers
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        gone.call_soon_threadsafe(lambda: held.append(asyncio.ensure_future(server.resolve())))
        assert entered.wait(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()

        async def connect_and_close():
            assert await server.resolve() == []
            await server.close()

        asyncio.run(asyncio.wait_for(connect_and_close(), 10))
        assert server._session is None and server._owner_task is None
        self.collect_closed_loops_tasks(held)

    def test_a_tools_lock_waiter_whose_loop_closed_holds_nothing_up(self, monkeypatch):
        """A listing on loop A waits for the tools lock; the listing ahead of it lets go of the lock, which wakes it, and
        A closes before it runs again: the lock is free, its queue holds a waiter that finished. A listing on another
        loop takes the closed loop's server over, with fresh locks, and answers (#349: it raised "is bound to a
        different event loop", the lock bound to A by the waiter)."""
        import threading
        from types import SimpleNamespace

        listing, go, first = threading.Event(), threading.Event(), []

        class Session:
            async def list_tools(self):
                if not first:
                    first.append(True)
                    listing.set()
                    await asyncio.get_running_loop().run_in_executor(None, go.wait, 10)
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        gone = asyncio.new_event_loop()
        running = threading.Thread(target=gone.run_forever, daemon=True)
        running.start()
        held = []

        def start_two():
            held.append(asyncio.ensure_future(server.resolve()))
            held.append(asyncio.ensure_future(server.resolve()))

        gone.call_soon_threadsafe(start_two)
        assert listing.wait(10)
        asyncio.run_coroutine_threadsafe(until(lambda: server._tools_lock._waiters), gone).result(10)  # it waits
        lock = server._tools_lock
        release = lock.release

        def release_then_stop():  # the step that lets go of the lock, and wakes the waiter, is its loop's last
            release()
            gone.stop()

        lock.release = release_then_stop
        go.set()
        running.join(10)
        assert not lock.locked() and lock._waiters and all(waiter.done() for waiter in lock._waiters)
        gone.close()
        server._tools_cache = None  # (a listing due again)
        try:
            assert asyncio.run(asyncio.wait_for(server.resolve(), 10)) == []
        finally:
            self.collect_closed_loops_tasks(held)

    def test_a_call_while_close_takes_over_a_closed_loops_server_is_refused(self, monkeypatch):
        """The session's loop closed with the session open. close() on another loop takes the server over (under the
        claim lock, the closed loop's session forgotten) while a call arrives on a third loop: the call waits for that
        lock, then finds the server close()'s and is refused, opening nothing; close() leaves nothing open (#340: the
        forget was a check and then a write, and a handshake another thread published between the two lost its owner
        reference). close() is held, the server its, until the call is done: let go of sooner, the server is free and
        the call claims it on its own loop, which is right too but another case."""
        import threading

        from timbal.core import mcp as mcp_module

        opened = []
        TestOneOwningLoop.fake_session(monkeypatch, opened)

        class Watched:
            """``_CLAIM_LOCK``, noting when a thread waits for it."""

            def __init__(self):
                self.lock, self.waiting = threading.RLock(), threading.Event()

            def __enter__(self):
                if not self.lock.acquire(blocking=False):
                    self.waiting.set()
                    self.lock.acquire()
                return self

            def __exit__(self, *exc_info):
                self.lock.release()

        watched, taking_over = Watched(), threading.Event()
        take_over = MCPServer._take_over

        def take_over_slowly(self, gone):
            if not taking_over.is_set():  # close() holds the lock until the call waits for it
                taking_over.set()
                assert watched.waiting.wait(10)
            return take_over(self, gone)

        called = threading.Event()
        close_here = MCPServer._close_session_here

        async def close_once_called(self):  # close() keeps the server until the call is done
            assert await asyncio.get_running_loop().run_in_executor(None, called.wait, 10)
            await close_here(self)

        server = MCPServer(transport="stdio", command="unused")
        where = TestOneOwningLoop.where
        gone, close_gone = TestOneOwningLoop.own_loop()
        asyncio.run_coroutine_threadsafe(server._request(where, what="tools/call"), gone).result(10)
        close_gone()  # with its session open: its owner task stays pending for good
        monkeypatch.setattr(mcp_module, "_CLAIM_LOCK", watched)
        monkeypatch.setattr(MCPServer, "_take_over", take_over_slowly)
        monkeypatch.setattr(MCPServer, "_close_session_here", close_once_called)
        (closer, close_closer), (caller, close_caller) = (TestOneOwningLoop.own_loop(), TestOneOwningLoop.own_loop())
        try:
            closing = asyncio.run_coroutine_threadsafe(server.close(), closer)
            assert taking_over.wait(10)
            calling = asyncio.run_coroutine_threadsafe(server._request(where, what="tools/call"), caller)
            calling.add_done_callback(lambda _future: called.set())
            with pytest.raises(RuntimeError, match="in use on another event loop"):
                calling.result(10)
            closing.result(10)
            assert len(opened) == 1  # the call opened nothing
            assert server._session is None and server._owner_task is None and server._owner_loop is None
        finally:
            called.set()
            close_caller()
            close_closer()

    def test_a_server_switched_to_the_platform_after_it_connected_still_closes_its_session(self, monkeypatch):
        """A standalone server lists its tools (its own session open), then is switched to ``service="api"``: one
        close() on its loop still closes that session, as on main (review of #348)."""
        server, _entered, gates = self.preparing(monkeypatch)

        async def main():
            gates["release"] = asyncio.Event()  # (prepare() does not wait)
            gates["release"].set()
            assert await asyncio.wait_for(server.resolve(), 10) == []
            owner = server._session_task
            server.url = None
            server.service = "api"
            await asyncio.wait_for(server.close(), 10)
            return owner

        owner = asyncio.run(main())
        assert owner.done() and server._session is None and server._owner_task is None and server._owner_loop is None

    def test_a_platform_servers_close_on_one_loop_leaves_anothers_alone(self, monkeypatch):
        """A ``service="api"`` server shared by two loops opens no session of its own. While loop A's close() clears
        its caches, close() on loop B closes B's idle run connection, as on main, without being refused and without
        waiting for anything of A's (review of #348: it waited for a lock A held, from B's thread)."""
        import threading

        from timbal.core.mcp import _RunConnection

        closed = []

        class Server:
            async def close(self):
                closed.append(self)

        service = MCPServer(transport="http", service="api")
        clearing, go_on = threading.Event(), threading.Event()
        drop = MCPServer._drop_caches

        def drop_caches(self):
            if threading.current_thread().name == "a":
                clearing.set()
                assert go_on.wait(10)
            drop(self)

        monkeypatch.setattr(MCPServer, "_drop_caches", drop_caches)
        a_done = []

        def close_on_a():
            asyncio.run(asyncio.wait_for(service.close(), 10))
            a_done.append(True)

        a = threading.Thread(target=close_on_a, name="a", daemon=True)
        a.start()
        try:
            assert clearing.wait(10)  # loop A's close() is clearing the caches

            async def b():
                service._run_connections["run"] = _RunConnection(Server(), "fingerprint", asyncio.get_running_loop())
                await asyncio.wait_for(service.close(), 10)

            asyncio.run(b())
            assert "run" not in service._run_connections and len(closed) == 1
        finally:
            go_on.set()
            a.join(10)
        assert not a.is_alive() and a_done  # A's close() went through too


class TestOneOwningLoop:
    """A standalone server's own session, locks and tool cache belong to one event loop at a time (#340): from its
    first use there until close() finishes there, or that loop closes. Another loop's ``resolve()`` or tool call
    meanwhile is refused at once, saying why; the owner goes on using and closing it."""

    IN_USE = "in use on another event loop"

    @staticmethod
    def fake_session(monkeypatch, opened):
        """A transport that connects at once, on the loop that opens it, and stays up until closed."""

        async def run_session(_self, ready, closed):
            session = object()
            opened.append((session, asyncio.get_running_loop()))
            ready.set_result(session)
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)

    @staticmethod
    async def where(session):
        """A request that answers where it ran, and on which session."""
        return asyncio.get_running_loop(), session

    @staticmethod
    def own_loop():
        """A loop running in a thread of its own, and a stop that also closes it (leaving whatever is pending)."""
        import threading

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()

        def close():
            if not loop.is_closed():
                if loop.is_running():
                    loop.call_soon_threadsafe(loop.stop)
                thread.join(10)
                loop.close()

        return loop, close

    def test_a_call_from_another_loop_is_refused_and_the_owner_keeps_its_session(self, monkeypatch):
        """The session is open on a loop running in another thread. A call made on this loop is refused at once,
        saying why, and sends nothing (#340: it went out on that loop's session from this loop's thread, which worked
        by luck). The owner's calls still use its session, and close() there closes it."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            with pytest.raises(RuntimeError, match=self.IN_USE) as refused:
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            assert "tools/call" in str(refused.value) and "MCPServer of its own" in str(refused.value)
            ran_on, session = asyncio.run_coroutine_threadsafe(
                server._request(self.where, what="tools/call"), owner_loop
            ).result(10)
            assert ran_on is owner_loop and session is opened[0][0] and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._session is None and server._owner_loop is None
        finally:
            stop()

    def test_resolve_from_another_loop_is_refused_and_the_owner_keeps_its_tools(self, monkeypatch):
        """``resolve()`` on another loop than the one that listed the tools is refused at once, the cached list
        included (its tools' calls would be refused there anyway); the owner's ``resolve()`` and calls go on."""
        from types import SimpleNamespace

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[mcp_types.Tool(name="echo", inputSchema={"type": "object"})])

            async def call_tool(self, _name, arguments=None, meta=None):  # noqa: ARG002
                return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text="echoed")])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def on_the_owner():
            tools = await server.resolve()
            return [tool.name for tool in tools], (await tools[0]().collect()).output

        try:
            assert asyncio.run_coroutine_threadsafe(on_the_owner(), owner_loop).result(10) == (["echo"], "echoed")
            with pytest.raises(RuntimeError, match=self.IN_USE) as refused:
                asyncio.run(asyncio.wait_for(server.resolve(), 10))
            assert "resolve()" in str(refused.value)
            assert asyncio.run_coroutine_threadsafe(on_the_owner(), owner_loop).result(10) == (["echo"], "echoed")
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_tool_called_from_another_loop_runs_none_of_its_auth(self, monkeypatch):
        """The refusal comes before the auth's ``prepare()`` (a token fetch): nothing of a refused call runs."""
        import httpx

        opened, prepared = [], []
        self.fake_session(monkeypatch, opened)

        class Auth(httpx.Auth):
            async def prepare(self):
                prepared.append(asyncio.get_running_loop())

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop).result(10)
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            assert prepared == [owner_loop]
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_call_during_another_loops_first_handshake_is_refused(self, monkeypatch):
        """A call made while another loop opens the session (its handshake under way, nothing published yet) is
        refused at once: that loop claimed the server as its call began (#346's review: the call waited for the
        opener's lock from its own thread, woken from the wrong one). The opener's call answers on its session."""
        import threading

        opened, entered, release = [], threading.Event(), threading.Event()

        async def run_session(_self, ready, closed):
            session = object()
            opened.append((session, asyncio.get_running_loop()))
            entered.set()
            await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)  # a slow handshake
            ready.set_result(session)
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            first = asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop)
            assert entered.wait(10)
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            release.set()
            assert first.result(10) == (owner_loop, opened[0][0]) and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            release.set()
            stop()

    def test_another_loop_may_use_the_server_once_close_finished_on_its_owner(self, monkeypatch):
        """close() on the owning loop lets go of the server once it has closed its session: another loop's call then
        claims it, with fresh locks, and opens a session of its own, as two ``asyncio.run()`` in a row do."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def call_and_close():
            answer = await server._request(self.where, what="tools/call")
            await server.close()
            return answer, asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(call_and_close(), owner_loop).result(10)
            assert server._owner_loop is None and server._lock is None  # let go of, its locks with it
            (ran_on, session), here = asyncio.run(asyncio.wait_for(call_and_close(), 10))
            assert ran_on is here and session is opened[1][0] and len(opened) == 2
            assert server._owner_loop is None and server._lock is None
        finally:
            stop()

    def test_close_keeps_the_server_while_a_call_on_its_loop_waits_for_the_session_lock(self, monkeypatch):
        """A call on the owning loop waits for the session lock behind a close() there. The close() keeps the server, a
        call of its loop still under way: another loop's claim right after it is refused, and the call reconnects on
        its loop (review: the close let go, another loop claimed and let go again, and the call, holding the old lock,
        claimed with fresh locks, so a second call opened a session beside it that no close() ever closed)."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        other, close_other = self.own_loop()
        server = MCPServer(transport="stdio", command="unused")
        release, tried = MCPServer._release, []

        def release_then_another_loop_claims(self, loop):
            release(self, loop)
            if not tried:  # in the step the close is done with its session: the call still waits for the lock

                async def claim():
                    self._claim("tools/call")

                try:
                    asyncio.run_coroutine_threadsafe(claim(), other).result(10)
                    tried.append("claimed")
                except RuntimeError as refused:
                    tried.append(refused)

        monkeypatch.setattr(MCPServer, "_release", release_then_another_loop_claims)

        async def close_then_call():
            server._claim("the test")  # (the locks are this loop's: close() keeps them)
            async with server._get_lock():  # held, so close() and then the call queue for it in that order
                closing = asyncio.ensure_future(server.close())
                await until(lambda: server._lock._waiters)
                calling = asyncio.ensure_future(server._request(self.where, what="tools/call"))
                await until(lambda: len(server._lock._waiters) == 2)
            await closing
            return await calling

        try:
            ran_on, session = asyncio.run_coroutine_threadsafe(
                asyncio.wait_for(close_then_call(), 10), owner_loop
            ).result(15)
            assert isinstance(tried[0], RuntimeError) and self.IN_USE in str(tried[0]), tried
            assert ran_on is owner_loop and session is opened[0][0] and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is None and server._session is None
        finally:
            close_other()
            stop()

    @pytest.mark.parametrize("letting_go", ["a close() there", "a close() there after a cut one"])
    def test_a_call_paused_in_its_auth_keeps_the_server_on_its_loop(self, monkeypatch, letting_go):
        """A call on the owning loop waits in its auth's ``prepare()`` (a token fetch), holding no session nor lock, when
        a close() there would let go of the server (one called again after a cut one, too). The call is under way on
        that loop, so the server stays its: another loop is refused, and the call goes on there (review: the server
        was let go of, another loop claimed it, and the call was refused, the loop that used it having lost it)."""
        import threading

        import httpx

        sessions, sent = [], []
        entered, go_on = threading.Event(), threading.Event()
        teardown = threading.Event()

        async def run_session(_self, ready, closed):
            sessions.append((object(), asyncio.get_running_loop()))
            ready.set_result(sessions[-1][0])
            await closed.wait()
            if len(sessions) == 1 and letting_go != "a close() there":
                await asyncio.get_running_loop().run_in_executor(None, teardown.wait, 10)  # its shutdown takes a while

        class Auth(httpx.Auth):
            async def prepare(self):
                if pausing:
                    pausing.pop()
                    entered.set()
                    await asyncio.get_running_loop().run_in_executor(None, go_on.wait, 10)

        async def send(session):
            sent.append((asyncio.get_running_loop(), session))
            return "sent"

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        other, close_other = self.own_loop()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        pausing = []

        async def cut_close():
            await server._connect()
            closing = asyncio.ensure_future(server.close())
            await until(lambda: server._session is None)  # closing its session, which takes a while to shut down
            closing.cancel()
            await asyncio.gather(closing, return_exceptions=True)

        try:
            if letting_go != "a close() there":
                asyncio.run_coroutine_threadsafe(cut_close(), owner_loop).result(10)
            pausing.append(True)
            calling = asyncio.run_coroutine_threadsafe(server._request(send, what="tools/call"), owner_loop)
            assert entered.wait(10)
            if letting_go != "a close() there":
                teardown.set()  # the cut close()'s session ends
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is owner_loop
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run_coroutine_threadsafe(server._connect(), other).result(10)
            go_on.set()
            assert calling.result(10) == "sent" and sent[0][0] is owner_loop
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is None
        finally:
            go_on.set()
            teardown.set()
            close_other()
            stop()

    def test_close_lets_go_once_an_owner_it_waited_for_has_shut_down(self, monkeypatch):
        """A connect cut twice leaves its owner shutting down (``_owners_closing``). close() on that loop waits for it
        and then lets go of the server, so another loop's call claims it (review: close() returned, nothing left open,
        and the server stayed that loop's, refusing the others)."""
        closing = []

        async def run_session(_self, _ready, closed):
            closing.append(closed)
            await closed.wait()  # the handshake never answers; the cut sets closed
            await asyncio.sleep(0.05)  # and the transport takes a moment to shut down

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def cut_twice_then_close():
            calling = asyncio.ensure_future(server._request(self.where, what="tools/call"))
            await until(lambda: closing)
            calling.cancel()
            await until(lambda: closing[0].is_set())  # the connect waits for its owner to shut down
            calling.cancel()  # cut again: that wait is left
            await asyncio.gather(calling, return_exceptions=True)
            assert server._owners_closing  # (the next close() waits for it)
            await server.close()

        try:
            asyncio.run_coroutine_threadsafe(asyncio.wait_for(cut_twice_then_close(), 10), owner_loop).result(15)
            assert server._owner_loop is None and not server._owners_closing
        finally:
            stop()

    @pytest.mark.parametrize("lock", ["session", "tools"])
    def test_the_server_is_kept_while_a_lock_of_its_loop_is_in_use(self, lock):
        """Letting go of the server waits until no lock is held or waited for on its loop: a task there holding one
        would go on with it while a new owner made fresh locks (review). Today a call woken by close() for the lock
        runs, and reconnects, before close() lets go; the check does not lean on that order."""
        server = MCPServer(transport="stdio", command="unused")

        async def main():
            loop = asyncio.get_running_loop()
            server._claim("the test")
            held = server._get_lock() if lock == "session" else server._get_tools_lock()
            await held.acquire()
            waiting = asyncio.ensure_future(held.acquire())
            await until(lambda: held._waiters)
            server._release(loop)
            kept_while_held = server._owner_loop is loop
            held.release()  # the waiter is woken, not yet run
            server._release(loop)
            kept_while_waited = server._owner_loop is loop
            await waiting
            held.release()
            server._release(loop)
            return kept_while_held, kept_while_waited, server._owner_loop

        assert asyncio.run(main()) == (True, True, None)

    @pytest.mark.parametrize("cut", ["as its session shuts down", "as an earlier owner shuts down"])
    def test_a_cut_close_keeps_the_server_until_close_is_called_again(self, monkeypatch, cut):
        """close() is cut while what it closes is still shutting down: its session, or an owner a connect cut twice left
        shutting down. The shutdown goes on (shielded) and ends, and the server stays that loop's: a cut close() has not
        done what it set out to, as on main, where its error says to call close() again. Another loop is refused
        until close() is called again there, which lets go (review: a cut close() that let go later, from a callback,
        took the server from a loop that was using it again, between a cached ``resolve()`` and its first call)."""
        import threading

        owners = []  # (closed, gate) per transport

        async def run_session(_self, ready, closed):
            gate = asyncio.Event()
            owners.append((closed, gate))
            if cut == "as its session shuts down" or len(owners) > 1:
                ready.set_result(object())  # (the cut connect's handshake never answers)
            await closed.wait()
            if len(owners) == 1:
                await gate.wait()  # the first transport shuts down when the test says

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        other, close_other = self.own_loop()
        server = MCPServer(transport="stdio", command="unused")
        waiting = threading.Event()
        name = "_shutdown_owner" if cut == "as its session shuts down" else "_wait_owners_closing"
        wait = getattr(MCPServer, name)

        async def noted(*args):
            waiting.set()
            return await wait(*args)

        monkeypatch.setattr(MCPServer, name, noted)

        async def cut_close():
            if cut == "as its session shuts down":
                await server._connect()
            else:
                calling = asyncio.ensure_future(server._request(self.where, what="tools/call"))
                await until(lambda: owners)
                calling.cancel()
                await until(lambda: owners[0][0].is_set())  # the connect waits for its owner to shut down
                calling.cancel()  # cut again: that wait is left, the owner shutting down
                await asyncio.gather(calling, return_exceptions=True)
                assert server._owners_closing
            closing = asyncio.ensure_future(server.close())
            await asyncio.get_running_loop().run_in_executor(None, waiting.wait, 10)
            closing.cancel()  # cut while it waits for the shutdown
            await asyncio.gather(closing, return_exceptions=True)
            owners[0][1].set()
            await until(lambda: owners[0][0].is_set() and not server._owners_closing and server._owner_task is None)

        try:
            asyncio.run_coroutine_threadsafe(asyncio.wait_for(cut_close(), 15), owner_loop).result(20)
            assert server._owner_loop is owner_loop  # nothing left open, and still that loop's
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run_coroutine_threadsafe(server._connect(), other).result(10)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)  # called again: it lets go
            asyncio.run_coroutine_threadsafe(server._connect(), other).result(10)
            assert server._owner_loop is other
        finally:
            close_other()
            stop()

    def test_an_owner_that_ended_still_listed_does_not_keep_the_server(self, monkeypatch):
        """An owner close() is waiting for has ended, its done callback (which takes it off ``_owners_closing``) not
        run yet: nothing of the server is left on the loop, so close() lets go of it all the same (review)."""
        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")

        async def main():
            await server._connect()
            ended = asyncio.get_running_loop().create_future()
            ended.set_result(None)
            server._owners_closing.add(ended)  # ended, still listed
            await server.close()
            return server._owner_loop

        assert asyncio.run(main()) is None

    def test_a_server_used_and_closed_copies_and_pickles(self, monkeypatch):
        """A server used on a loop that still runs, then closed there, copies and pickles as on main: close() let go of
        its loop and its locks (review: the loop it kept a reference to made deepcopy and pickle fail)."""
        import copy
        import pickle

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def contended_then_closed():
            await asyncio.gather(*[server._request(self.where, what="tools/call") for _ in range(3)])  # (locks bound)
            await server.close()

        try:
            asyncio.run_coroutine_threadsafe(contended_then_closed(), owner_loop).result(10)
            assert copy.deepcopy(server).command == "unused"
            assert pickle.loads(pickle.dumps(server)).command == "unused"
        finally:
            stop()

    def test_a_server_pickled_before_claims_existed_still_works(self, monkeypatch):
        """A server pickled by a release without loop claims (no claim among its private attributes) loads and works:
        its first ``resolve()`` claims it and close() lets go (review: ``KeyError('_owner_loop')`` on first use, and
        close() raised ``AttributeError``). The old pickle is made by dropping what a claim adds, if anything."""
        import pickle
        from types import SimpleNamespace

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        state = MCPServer(transport="stdio", command="unused").__getstate__()
        for name in ("_owner_loop", "_locks_loop", "_preparing"):
            state["__pydantic_private__"].pop(name, None)
        old = pickle.dumps(state)
        server = MCPServer.__new__(MCPServer)
        server.__setstate__(pickle.loads(old))

        async def use_then_close():
            assert await server.resolve() == []
            await server.close()

        asyncio.run(asyncio.wait_for(use_then_close(), 10))
        assert server._owner_loop is None

    def test_a_server_whose_first_resolve_failed_copies_and_pickles(self):
        """The first ``resolve()`` fails in its auth's ``prepare()``, before any transport, and its loop closes: the
        server, claimed for that loop, still copies and pickles as on main, and the copies are unclaimed (review: the
        closed loop it kept a reference to made pickle fail)."""
        import copy
        import pickle

        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=_AuthWhoseTokenServiceIsDown())
        with pytest.raises(RuntimeError, match="token service"):
            asyncio.run(server.resolve())
        assert server._owner_loop is not None  # still that loop's, as a loop that closed leaves it
        for copied in (copy.deepcopy(server), pickle.loads(pickle.dumps(server)), server.model_copy(deep=True)):
            assert copied.url == server.url and copied._owner_loop is None

    @pytest.mark.parametrize("model_copy", [False, True])
    async def test_a_shallow_copy_lists_and_calls_its_own_tools(self, monkeypatch, model_copy):
        import copy

        server = MCPServer(transport="stdio", command="unused")
        listings = []

        class Session:
            def __init__(self, name):
                self.name = name

            async def list_tools(self):
                listings.append(self.name)
                return mcp_types.ListToolsResult(tools=[mcp_types.Tool(name="who", inputSchema={"type": "object"})])

            async def call_tool(self, name, **_kwargs):
                assert name == "who"
                return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text=self.name)])

        async def run_session(self, ready, closed):
            ready.set_result(Session("original" if self is server else "copy"))
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        await server.resolve()
        copied = server.model_copy() if model_copy else copy.copy(server)
        await server.close()
        try:
            original = await server.resolve()
            tools = await copied.resolve()
            assert await tools[0].handler() == "copy"
            assert await original[0].handler() == "original"
            assert await copied.resolve() is tools
            assert listings == ["original", "original", "copy"]
        finally:
            await copied.close()
            await server.close()

    def test_a_shallow_copy_of_a_server_in_use_is_refused_on_another_loop(self, monkeypatch):
        """A shallow copy of a server whose session is open on a loop shares that session's references but not its
        claim, which belongs to the original alone: on another loop the copy is refused too, instead of using that
        loop's session from this loop's thread."""
        import copy

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            copied = copy.copy(server)
            assert copied._owner_loop is None and copied._session is server._session  # unclaimed, sharing it
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run(asyncio.wait_for(copied._request(self.where, what="tools/call"), 10))
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    @pytest.mark.asyncio
    async def test_close_on_a_copy_made_before_the_first_listing_waits_for_it(self, monkeypatch):
        """A shallow copy is made once the server is in use on its loop (a tool call), before it ever listed its tools.
        The original then lists, and the copy's close() on that loop waits for that listing: a claim makes both locks
        at once, so the copy shares the tools lock too. On ``main`` the copy made a tools lock of its own, closed the
        session mid-listing, and the listing reconnected."""
        import copy
        from types import SimpleNamespace

        entered, finish, opened = asyncio.Event(), asyncio.Event(), []

        class Session:
            async def list_tools(self):
                entered.set()
                await finish.wait()
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            opened.append(Session())
            ready.set_result(opened[-1])
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        await server._request(self.where, what="tools/call")  # in use, never listed
        copied = copy.copy(server)
        listing = asyncio.create_task(server.resolve())
        await asyncio.wait_for(entered.wait(), 10)
        closing = asyncio.create_task(copied.close())
        try:
            await until(lambda: closing.done() or server._tools_lock._waiters, 10)
            assert not closing.done() and server._session_alive()
        finally:
            finish.set()
            await asyncio.wait_for(asyncio.gather(listing, closing), 10)
            await server.close()
        assert len(opened) == 1

    async def test_close_on_a_shallow_copy_waits_for_the_originals_listing(self, monkeypatch):
        import copy
        from types import SimpleNamespace

        entered, finish = asyncio.Event(), asyncio.Event()
        opened = []

        class Session:
            async def list_tools(self):
                entered.set()
                await finish.wait()
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            opened.append(Session())
            ready.set_result(opened[-1])
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        finish.set()
        await server.resolve()
        copied = copy.copy(server)
        await server._on_message(mcp_types.ServerNotification(root=mcp_types.ToolListChangedNotification()))
        finish.clear()
        entered.clear()
        listing = asyncio.create_task(server.resolve())
        await asyncio.wait_for(entered.wait(), 10)
        closing = asyncio.create_task(copied.close())
        try:
            await until(lambda: closing.done() or server._tools_lock._waiters, 10)
            assert not closing.done() and server._session_alive()
        finally:
            finish.set()
            await asyncio.wait_for(asyncio.gather(listing, closing), 10)
            await server.close()
        assert len(opened) == 1

    def test_a_shallow_copy_is_free_once_its_originals_session_has_ended(self, monkeypatch):
        """A shallow copy is made while the original's session is open, then the original is closed: the copy's
        references point to an owner task that has ended, so the copy, used on another loop, is not refused for good
        but opens a session of its own there, as on main (review: refused on every loop, its own close() changing
        nothing)."""
        import copy

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def call_and_close(target):
            answer = await target._request(self.where, what="tools/call")
            await target.close()
            return answer

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            copied = copy.copy(server)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            ran_on, session = asyncio.run(asyncio.wait_for(call_and_close(copied), 10))
            assert ran_on is not owner_loop and session is opened[1][0] and len(opened) == 2
        finally:
            stop()

    def test_a_close_on_another_loop_while_the_owners_close_holds_the_locks_returns(self, monkeypatch):
        """Two loops close an unused server at once, and one close() arrives while the owning loop's close() holds both
        locks (a thread switch inside its locked step). It returns, leaving the server to that close(), as on main:
        locks held by the owner's own close() are not a task using the server there, which a close() from another
        loop must not wait for (#332) (review: it was refused, saying the server is that loop's)."""
        import threading

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        holding, go_on = threading.Event(), threading.Event()
        drop = MCPServer._drop_caches

        def drop_holding_the_locks(self):
            if asyncio.get_running_loop() is owner_loop and self._lock is not None and self._lock.locked():
                holding.set()
                go_on.wait(10)  # (the other loop's close() runs meanwhile)
            return drop(self)

        monkeypatch.setattr(MCPServer, "_drop_caches", drop_holding_the_locks)
        try:
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            assert holding.wait(10)
            try:
                asyncio.run(asyncio.wait_for(server.close(), 10))
            finally:
                go_on.set()
            assert closing.result(10) is None and server._owner_loop is None
        finally:
            go_on.set()
            stop()

    def test_a_close_on_another_loop_while_the_owners_close_takes_the_locks_returns(self, monkeypatch):
        """Two loops close a server never opened at once, and one close() arrives while the owning loop's close() holds
        the tools lock and has yet to take the session lock (a thread switch between the two). It returns, leaving the
        server to that close() (review: the owner's close() counted only once it held both, and this one was
        refused)."""
        import threading

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        between, go_on = threading.Event(), threading.Event()
        acquire = asyncio.Lock.acquire

        async def between_the_locks(lock):
            if lock is server._lock and asyncio.get_running_loop() is owner_loop:
                assert server._tools_lock.locked()
                between.set()
                go_on.wait(10)  # (the other loop's close() runs meanwhile)
            return await acquire(lock)

        monkeypatch.setattr(asyncio.Lock, "acquire", between_the_locks)
        try:
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            assert between.wait(10)
            try:
                asyncio.run(asyncio.wait_for(server.close(), 10))
            finally:
                go_on.set()
            assert closing.result(10) is None and server._owner_loop is None
        finally:
            go_on.set()
            stop()

    def test_a_close_on_another_loop_once_the_listing_the_owners_close_waited_for_ended_returns(self):
        """The owning loop's close() waits behind a listing in its auth's ``prepare()``. The listing fails, and in that
        same step (the close() woken, not yet run there) a close() from another loop arrives: nothing uses the server
        any more but that close(), so it returns (review: the woken close() still waiting on the lock was taken for a
        task using the server)."""
        import threading

        go_on, ended, done = threading.Event(), threading.Event(), threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                await asyncio.get_running_loop().run_in_executor(None, go_on.wait, 10)
                raise RuntimeError("the token service is down")

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())

        async def lists():
            with pytest.raises(RuntimeError, match="token service"):
                await server.resolve()
            ended.set()
            done.wait(10)  # (the owning loop held in the listing's last step: the close() it woke has not run)

        try:
            listing = asyncio.run_coroutine_threadsafe(lists(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10))
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock._waiters, 10))  # the close waits behind the listing
            go_on.set()
            assert ended.wait(10)
            try:
                asyncio.run(asyncio.wait_for(server.close(), 10))
            finally:
                done.set()
            listing.result(10)
            assert closing.result(10) is None and server._owner_loop is None
        finally:
            go_on.set()
            done.set()
            stop()

    def test_a_close_on_another_loop_while_a_call_waits_to_reconnect_there_is_refused(self, monkeypatch):
        """The owning loop's close() has shut its session down and still holds the locks (where a Runner may stop),
        and a call there waits for the session lock, to reconnect once that close() is done. Nothing of the session is
        left for the refusal to find, but the call is using the server there: a close() from another loop is refused,
        while the owner's own close() alone is not counted (``_Claim.using``)."""
        import threading

        opened = []
        self.fake_session(monkeypatch, opened)
        shutdown, paused, resume = MCPServer._shutdown_owner, threading.Event(), threading.Event()

        async def shutdown_then_pause(self, task, closed):
            await shutdown(self, task, closed)
            await asyncio.sleep(0)  # the old owner's done callbacks run: it is in no record any more
            paused.set()
            await asyncio.get_running_loop().run_in_executor(None, resume.wait, 10)  # still holding the locks

        monkeypatch.setattr(MCPServer, "_shutdown_owner", shutdown_then_pause)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop).result(10)
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            assert paused.wait(10)
            calling = asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop)
            asyncio.run(until(lambda: server._lock._waiters, 10))  # the call waits for the session lock
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            resume.set()
            closing.result(10)
            assert calling.result(10) == (owner_loop, opened[1][0])  # it reconnected there
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            resume.set()
            stop()

    def test_a_close_on_another_loop_reads_the_count_before_the_session(self, monkeypatch):
        """A listing waits in its auth's ``prepare()`` on the owning loop, with no session yet, when a close() from
        another loop starts; before that close() reads the count of tasks using the server, the listing connects, lists
        and ends, leaving a session open there. The server was in use there all along: the close() is refused (review:
        it read the session's references first, finding none, then the count, back to 0, and returned). Simulated: the
        close() stalls at its first read of the count."""
        import threading
        import weakref
        from types import SimpleNamespace

        from timbal.core import mcp as mcp_module

        go_on = threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                await asyncio.get_running_loop().run_in_executor(None, go_on.wait, 10)

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        closer, listing = threading.current_thread(), []

        class StallsAtItsFirstRead(mcp_module._Claim):
            @property
            def using(self):
                if threading.current_thread() is closer and not self.__dict__.get("_stalled"):
                    self.__dict__["_stalled"] = True
                    go_on.set()
                    assert listing[0].result(10) == []  # the listing connects, lists and ends meanwhile
                return self.__dict__["_using"]

            @using.setter
            def using(self, value):
                self.__dict__["_using"] = value

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        claim = StallsAtItsFirstRead(weakref.ref(server, partial(mcp_module._unclaimed, id(server))))
        monkeypatch.setitem(mcp_module._CLAIMS, id(server), claim)
        try:
            listing.append(asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop))
            asyncio.run(until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10))
            assert server._owner_task is None  # no session yet
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            assert claim.__dict__["_stalled"] and server._session_alive()
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            go_on.set()
            stop()

    def test_a_closed_loops_listing_collected_during_a_takeover_counts_for_nothing(self, monkeypatch):
        """Collect the old loop's pending listing as the new owner takes over. Its finalizers decrement the old
        claim, and a listing on the new loop still prevents a foreign close."""
        import gc
        import sys
        import threading

        from timbal.core import mcp as mcp_module

        gone, entered, release = asyncio.new_event_loop(), threading.Event(), threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                if asyncio.get_running_loop() is gone:
                    entered.set()
                    await asyncio.Event().wait()  # a token fetch that never answers there
                await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)
                raise RuntimeError("the token service is down")

        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        gone.call_soon_threadsafe(lambda: asyncio.ensure_future(server.resolve()))  # (only the loop refers to it)
        assert entered.wait(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # with the listing pending
        claim = mcp_module._CLAIMS[id(server)]
        assert claim.using == 1 and claim.preparing == 1
        loop_ref, armed = mcp_module._loop_ref, []

        def collecting(loop):
            if armed:
                armed.clear()
                gc.collect()  # what an allocation may set off, the closed loop's listing finalized
            return loop_ref(loop)

        async def claim_it():
            armed.append(True)
            server._claim("the test")

        monkeypatch.setattr(mcp_module, "_loop_ref", collecting)
        monkeypatch.setattr(sys, "unraisablehook", lambda _report: None)  # (the finalized listing's own noise)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        try:
            asyncio.run_coroutine_threadsafe(claim_it(), owner_loop).result(10)  # taken over
            assert not armed and server._owner_loop is owner_loop
            assert claim.using == 0 and claim.preparing == 0
            listing = asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10))
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            release.set()
            with pytest.raises(RuntimeError, match="token service"):
                listing.result(10)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is None and claim.using == 0 and claim.preparing == 0
        finally:
            release.set()
            stop()

    @pytest.mark.parametrize("counter", ["using", "preparing"])
    def test_a_late_decrement_only_changes_the_closed_loops_counters(self, monkeypatch, counter):
        import threading
        import weakref

        from timbal.core import mcp

        paused, finish = threading.Event(), threading.Event()

        class PausedClaim(mcp._Claim):
            def __getattribute__(self, name):
                if name == counter and threading.current_thread() is finalizer:
                    paused.set()
                    assert finish.wait(10)
                return super().__getattribute__(name)

        class Auth(httpx.Auth):
            async def prepare(self):
                await asyncio.Event().wait()

        async def start(listing):
            listing.send(None)  # suspended in prepare(), holding the tools lock

        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        abandoned = server.resolve()
        finalizer = threading.Thread(target=abandoned.close)
        monkeypatch.setitem(mcp._CLAIMS, id(server), PausedClaim(weakref.ref(server)))
        asyncio.run(start(abandoned))  # closes the loop while the listing is suspended

        finalizer.start()
        with asyncio.Runner() as owner:
            current = server.resolve()
            try:
                assert paused.wait(10)
                owner.run(start(current))
                finish.set()
                finalizer.join(10)
                assert not finalizer.is_alive()
                claim = mcp._CLAIMS[id(server)]
                assert (claim.using, claim.preparing) == (1, 1)
                with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                    asyncio.run(server.close())
            finally:
                finish.set()
                finalizer.join(10)
                current.close()
                owner.run(server.close())

    @pytest.mark.parametrize("reconnect", [False, True], ids=["call waiting", "call reconnected"])
    def test_a_foreign_close_is_refused_across_session_changes(self, monkeypatch, reconnect):
        """The server stays busy as an old session hands off to a waiting call and then to a new session."""
        import re
        import threading
        import weakref

        from timbal.core import mcp as mcp_module

        teardown, first = threading.Event(), [True]

        async def run_session(_self, ready, closed):
            ready.set_result(object())
            await closed.wait()
            if first:
                first.clear()
                await asyncio.get_running_loop().run_in_executor(None, teardown.wait, 10)  # its shutdown takes a while

        closer, read, go_on = [], threading.Event(), threading.Event()

        class StallsAfterItsFirstRead(mcp_module._Claim):
            @property
            def using(self):
                value = self.__dict__["_using"]
                if threading.current_thread() in closer and not read.is_set():
                    read.set()
                    assert go_on.wait(10)
                return value

            @using.setter
            def using(self, value):
                self.__dict__["_using"] = value

        drop, holding, release = MCPServer._drop_caches, threading.Event(), threading.Event()

        def drop_holding_the_locks(self):
            if teardown.is_set() and not holding.is_set() and self._lock is not None and self._lock.locked():
                holding.set()  # the owner's close() holds the locks, its old session ended, the call waits
                assert release.wait(10)
            return drop(self)

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        monkeypatch.setattr(MCPServer, "_drop_caches", drop_holding_the_locks)

        class Server(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                if reconnect and name == "_owner_task" and value is None and threading.current_thread() in closer:
                    # The foreign close saw no session. Let the waiting call reconnect before it reads again.
                    release.set()
                    calling.result(10)
                return value

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = Server(transport="stdio", command="unused")
        claim = StallsAfterItsFirstRead(weakref.ref(server, partial(mcp_module._unclaimed, id(server))))
        monkeypatch.setitem(mcp_module._CLAIMS, id(server), claim)
        outcome = []

        def close_there():
            closer.append(threading.current_thread())
            try:
                asyncio.run(asyncio.wait_for(server.close(), 10))
                outcome.append("returned")
            except RuntimeError as error:
                outcome.append(error)

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            foreign = threading.Thread(target=close_there)
            foreign.start()
            assert read.wait(10)  # it read the count (0) and stalls
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            asyncio.run(until(lambda: server._owner_task is None and server._owners_closing, 10))
            old = next(iter(server._owners_closing))
            calling = asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop)
            asyncio.run(until(lambda: claim.__dict__["_using"] == 1 and server._lock._waiters, 10))  # it waits
            teardown.set()
            assert holding.wait(10) and old.done() and old not in server._owners_closing  # the old session ended
            go_on.set()
            foreign.join(10)
            assert len(outcome) == 1 and isinstance(outcome[0], RuntimeError)
            assert re.search(TestCloseOnAnotherLoop.OWNS, str(outcome[0]))
            release.set()
            closing.result(10)
            assert calling.result(10)[0] is owner_loop  # it reconnected there
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            teardown.set()
            go_on.set()
            release.set()
            stop()

    def test_a_close_on_another_loop_during_a_takeover_by_the_owners_close_returns(self, monkeypatch):
        """A listing is left pending in its auth's ``prepare()`` by a loop that closed. A close() on another loop takes
        the server over, and a close() from a third loop arrives right as the owner is switched: nothing uses the server
        but the close() taking it over, so the third returns, leaving it to that one (review: the owner was switched
        before the closed loop's counts were reset, and the third close() was refused in between). Simulated: the
        takeover stops right after it stores the new owner."""
        import threading

        from timbal.core import mcp as mcp_module

        held, gone, entered = [], asyncio.new_event_loop(), threading.Event()
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        switched, go_on = threading.Event(), threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                entered.set()
                await asyncio.Event().wait()  # a token fetch that never answers there

        owner_property = mcp_module._Claim.owner

        def stop_once_switched(claim, loop):
            owner_property.fset(claim, loop)
            if loop is owner_loop and not switched.is_set():
                switched.set()
                assert go_on.wait(10)  # the third loop's close() runs meanwhile

        monkeypatch.setattr(mcp_module._Claim, "owner", owner_property.setter(stop_once_switched))
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        try:
            gone.call_soon_threadsafe(lambda: held.append(asyncio.ensure_future(server.resolve())))
            assert entered.wait(10)
            gone.call_soon_threadsafe(gone.stop)
            thread.join(10)
            gone.close()  # with the listing pending, counted
            assert mcp_module._CLAIMS[id(server)].using == 1
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            assert switched.wait(10)
            try:
                asyncio.run(asyncio.wait_for(server.close(), 10))  # (raises if refused)
            finally:
                go_on.set()
            assert closing.result(10) is None and server._owner_loop is None
        finally:
            go_on.set()
            stop()
            TestCloseOnAnotherLoop.collect_closed_loops_tasks(held)

    def test_a_close_on_another_loop_reads_the_owner_once(self, monkeypatch):
        """The owning loop lets go of the server (``_release``) while a close() from another loop reads who owns it: the
        owner's reference is read once, and gives that loop or no owner, never half of each (review: read twice, the
        second read finding it gone raised ``TypeError``). Simulated: the release comes right after its first read."""
        import weakref

        from timbal.core import mcp as mcp_module

        class ReleasedAfterItsFirstRead(mcp_module._Claim):
            @property
            def owner_ref(self):
                ref = self.__dict__.get("_owner_ref")
                if ref is not None and not self.__dict__.get("_released"):
                    self.__dict__["_released"], self.__dict__["_owner_ref"] = True, None  # (``_release`` there)
                return ref

            @owner_ref.setter
            def owner_ref(self, value):
                self.__dict__["_owner_ref"] = value

        owner_loop = asyncio.new_event_loop()  # open, and nothing uses the server there
        server = MCPServer(transport="stdio", command="unused")
        try:
            claim = ReleasedAfterItsFirstRead(weakref.ref(server, partial(mcp_module._unclaimed, id(server))))
            claim.owner = owner_loop
            monkeypatch.setitem(mcp_module._CLAIMS, id(server), claim)
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert claim.__dict__["_released"]
        finally:
            owner_loop.close()

    def test_a_close_its_loop_closed_under_leaves_no_count_behind(self, monkeypatch):
        """The owning loop's close() holds both locks, shutting a session down that never ends, and that loop closes
        with it pending. Another loop takes the server over and lists in its auth's ``prepare()``, holding its tools
        lock: a close() from a third loop is refused, as for any loop using the server (#332), the closed loop's
        close() leaving nothing that would let it through (review: a count of it stayed, and that close() returned
        while the server was in use)."""
        import threading
        import time
        from types import SimpleNamespace

        gone = asyncio.new_event_loop()
        release_b, held = threading.Event(), []

        class Auth(httpx.Auth):
            async def prepare(self):
                if asyncio.get_running_loop() is not gone:
                    await asyncio.get_running_loop().run_in_executor(None, release_b.wait, 10)

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()
            if asyncio.get_running_loop() is gone:
                held.append(asyncio.Event())
                await held[-1].wait()  # its shutdown never ends there

        def wait_for(condition):
            deadline = time.monotonic() + 10
            while not condition():
                assert time.monotonic() < deadline
                time.sleep(0.01)

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        asyncio.run_coroutine_threadsafe(server._connect(), gone).result(10)
        held.append(asyncio.run_coroutine_threadsafe(server.close(), gone))
        wait_for(lambda: server._lock.locked() and server._owners_closing)  # holding both locks, shutting it down
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # with it pending
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        try:
            listing = asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop)
            wait_for(lambda: server._owner_loop is owner_loop and server._tools_lock.locked())
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            release_b.set()
            assert listing.result(10) == []
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            release_b.set()
            stop()
            TestCloseOnAnotherLoop.collect_closed_loops_tasks(held)

    def test_a_listing_its_loop_closed_under_leaves_no_count_behind(self):
        """A tools listing waits in its auth's ``prepare()`` on the owning loop, holding the tools lock, and that loop
        closes with it pending. Another loop takes the server over: with nothing in use there, a close() from a third
        loop returns, leaving the server to it; once it lists, the third loop's close() is refused, also after the
        closed loop's listing, collected, has run its ``finally`` (review: what a closed loop counted stayed, refusing
        every close() from another loop, or its collected coroutine took one of the new owner's off)."""
        import threading

        held, release = [], threading.Event()
        gone, entered = asyncio.new_event_loop(), threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                if asyncio.get_running_loop() is gone:
                    entered.set()
                    await asyncio.Event().wait()  # a token fetch that never answers there
                await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)
                raise RuntimeError("the token service is down")

        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        gone.call_soon_threadsafe(lambda: held.append(asyncio.ensure_future(server.resolve())))
        assert entered.wait(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # with the listing pending, holding the tools lock

        async def claim_it():
            server._claim("the test")

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        try:
            asyncio.run_coroutine_threadsafe(claim_it(), owner_loop).result(10)  # taken over: nothing in use there
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert server._owner_loop is owner_loop  # left to it
            listing = asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10))
            TestCloseOnAnotherLoop.collect_closed_loops_tasks(held)  # the closed loop's listing runs its finally
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            release.set()
            with pytest.raises(RuntimeError, match="token service"):
                listing.result(10)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is None
        finally:
            release.set()
            stop()
            TestCloseOnAnotherLoop.collect_closed_loops_tasks(held)

    def test_a_call_its_loop_closed_under_in_prepare_leaves_no_count_behind(self, monkeypatch):
        """A call waits in its auth's ``prepare()`` on the owning loop, and that loop closes with it pending. Another loop
        takes the server over, uses it and closes it, which lets go: the closed loop's call counts for nothing."""
        import threading

        opened, held = [], []
        self.fake_session(monkeypatch, opened)
        gone, entered = asyncio.new_event_loop(), threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                if asyncio.get_running_loop() is gone:
                    entered.set()
                    await asyncio.Event().wait()  # a token fetch that never answers there

        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        gone.call_soon_threadsafe(
            lambda: held.append(asyncio.ensure_future(server._request(self.where, what="tools/call")))
        )
        assert entered.wait(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # with the call pending in prepare()

        async def use_then_close():
            await server._request(self.where, what="tools/call")
            await server.close()

        try:
            asyncio.run(asyncio.wait_for(use_then_close(), 10))
            assert server._owner_loop is None and len(opened) == 1
        finally:
            TestCloseOnAnotherLoop.collect_closed_loops_tasks(held)

    async def test_a_close_queued_before_fork_leaves_the_child_session_open(self, monkeypatch):
        release = asyncio.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                await release.wait()
                raise RuntimeError("parent auth failed")

        self.fake_session(monkeypatch, [])
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        listing = asyncio.create_task(server.resolve())
        await until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10)
        closing = asyncio.create_task(server.close())
        await until(lambda: server._tools_lock._waiters, 10)
        server._forget_claim()  # As in the child, before resuming the inherited tasks.
        session = await server._connect()
        try:
            release.set()
            with pytest.raises(RuntimeError, match="parent auth failed"):
                await listing
            await asyncio.wait_for(closing, 10)
            assert server._session is session and server._session_alive()
        finally:
            await server.close()

    def test_a_listing_across_a_fork_does_not_count_on_the_childs_claim(self, monkeypatch):
        """A tools listing waits in its auth's ``prepare()`` on the owning loop, holding the tools lock, when the process
        forks, the child going on running that loop. The child's server starts from a fresh claim, with nothing in use
        counted, also once the child claims the very loop object it kept (an ``asyncio.Runner`` forked between two
        ``run()`` calls) and the listing it inherited ends: that one counts on the claim it began with, not on the
        child's, which it would leave short of one for good (review). Simulated: the fork hook is called as a fork
        calls it."""
        import threading

        from timbal.core import mcp as mcp_module

        go_on = threading.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                await asyncio.get_running_loop().run_in_executor(None, go_on.wait, 10)
                raise RuntimeError("the token service is down")

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())

        async def claim_it():
            server._claim("the test")

        try:
            listing = asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock is not None and server._tools_lock.locked(), 10))
            assert mcp_module._CLAIMS[id(server)].using == 1
            monkeypatch.setattr(mcp_module, "_CLAIM_LOCK", mcp_module._CLAIM_LOCK)  # put back after the test
            mcp_module._forget_claims_in_child()  # as in a forked child
            child = mcp_module._CLAIMS[id(server)]
            assert child.using == 0 and server._owner_loop is None
            asyncio.run_coroutine_threadsafe(claim_it(), owner_loop).result(10)  # the child claims the same loop
            go_on.set()  # the listing it inherited fails, and ends
            with pytest.raises(RuntimeError, match="token service"):
                listing.result(10)
            assert child.using == 0 and child.preparing == 0
        finally:
            go_on.set()
            stop()

    def test_a_call_left_by_a_loop_collected_unclosed_leaves_no_count_behind(self, monkeypatch):
        """A call waits in its auth's ``prepare()`` on a loop dropped without close() and collected: the claim holds that
        loop weakly, so the call's own end finds no owner to count for and leaves its count. A claim whose loop is gone
        is that of a loop that closed: another loop that uses the server and closes it lets go of it (review: the count
        stayed, and the server was that loop's for good). The collected loop is stood for by a dead reference: whether a
        collection frees a loop at a given point is the collector's business, not this test's."""
        import weakref

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")

        class Collected:
            pass

        gone = Collected()
        dead = weakref.ref(gone)
        del gone
        assert dead() is None
        claim = mcp_module._Claim(weakref.ref(server, partial(mcp_module._unclaimed, id(server))))
        claim.owner_ref, claim.preparing = dead, 1  # its call in prepare() counted, its loop collected
        monkeypatch.setitem(mcp_module._CLAIMS, id(server), claim)

        async def use_then_close():
            await server._request(self.where, what="tools/call")
            await server.close()

        asyncio.run(asyncio.wait_for(use_then_close(), 10))
        assert server._owner_loop is None and server._preparing == 0 and len(opened) == 1

    def test_a_close_queued_behind_a_listing_does_not_hide_its_lock(self, monkeypatch):
        """On the owning loop a listing waits in its auth's ``prepare()``, holding the tools lock, and a close() there
        waits for that lock behind it. A close() from another loop is refused, as for any loop whose lock is in use
        (#332): only locks the owner's close() holds are left to it (review: the queued close() counted as holding
        them, and the other loop's close() returned with both still pending)."""
        server, entered, gates = TestCloseOnAnotherLoop.preparing(monkeypatch)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        try:
            listing = asyncio.run_coroutine_threadsafe(server.resolve(), owner_loop)
            assert entered.wait(10)
            closing = asyncio.run_coroutine_threadsafe(server.close(), owner_loop)
            asyncio.run(until(lambda: server._tools_lock._waiters, 10))  # the close waits behind the listing
            with pytest.raises(RuntimeError, match=TestCloseOnAnotherLoop.OWNS):
                asyncio.run(asyncio.wait_for(server.close(), 10))
            owner_loop.call_soon_threadsafe(gates["release"].set)
            assert listing.result(10) == [] and closing.result(10) is None
            assert server._owner_loop is None
        finally:
            if "release" in gates:
                owner_loop.call_soon_threadsafe(gates["release"].set)
            stop()

    def test_a_claimed_server_and_its_loop_are_collected(self):
        """A server claimed by a loop that closed, its loop holding the application that holds the server (its
        exception handler), is collected with that loop and the application once nothing else refers to them, as on
        main: the claims refer to loops weakly (review: the registry held the loop, and with it all three, for good)."""
        import gc
        import weakref

        class App:
            def __init__(self):
                self.server = MCPServer(
                    transport="http", url="http://unused.test/mcp", auth=_AuthWhoseTokenServiceIsDown()
                )

            def on_error(self, loop, context):
                pass

        app, refs = App(), {}

        async def first_resolve_fails(app):
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(app.on_error)
            refs["loop"] = weakref.ref(loop)
            try:
                await app.server.resolve()
            except RuntimeError:
                pass

        asyncio.run(first_resolve_fails(app))
        refs["app"], refs["server"] = weakref.ref(app), weakref.ref(app.server)
        del app
        gc.collect()
        assert {name: ref() is None for name, ref in refs.items()} == {"loop": True, "app": True, "server": True}

    def test_two_loops_closing_an_unused_server_at_once_both_succeed(self, monkeypatch):
        """An unused server is closed on two loops at once: one finds it free and is about to claim it as the other
        claims it. Both close() return, as on main (review: the first's claim was refused, and its close() raised that
        the session's shutdown failed). Its decision and its claim are one step under the claim lock."""
        import threading

        from timbal.core import mcp as mcp_module

        a_loop, close_a = self.own_loop()
        b_loop, close_b = self.own_loop()
        server = MCPServer(transport="stdio", command="unused")
        a_at_claim, b_claimed, a_claimed = threading.Event(), threading.Event(), threading.Event()
        claim, release = MCPServer._claim_here, MCPServer._release

        def claim_racing(self, loop, what):
            if loop is a_loop and what == "close()":
                if not mcp_module._CLAIM_LOCK._is_owned():  # found it free, and claims it outside the lock
                    a_at_claim.set()
                    b_claimed.wait(10)  # the other loop claims it meanwhile
                try:
                    return claim(self, loop, what)
                finally:
                    a_claimed.set()
            try:
                return claim(self, loop, what)
            finally:
                if loop is b_loop:
                    b_claimed.set()

        def release_after_a(self, loop):
            if loop is b_loop:
                a_claimed.wait(10)  # (the other loop's claim is still held when the first claims)
            return release(self, loop)

        monkeypatch.setattr(MCPServer, "_claim_here", claim_racing)
        monkeypatch.setattr(MCPServer, "_release", release_after_a)
        try:
            closing_a = asyncio.run_coroutine_threadsafe(server.close(), a_loop)
            asyncio.run(until(lambda: a_at_claim.is_set() or closing_a.done(), 10))
            closing_b = asyncio.run_coroutine_threadsafe(server.close(), b_loop)
            assert closing_a.result(10) is None and closing_b.result(10) is None
            assert server._owner_loop is None
        finally:
            b_claimed.set()
            a_claimed.set()
            close_a()
            close_b()

    def test_a_server_is_known_to_the_fork_hook_before_it_is_claimed(self, monkeypatch):
        """A fork can come between any two steps of a claim on another thread. The server is registered for the fork
        hook before its owner is set, so a child forked between the two finds it unclaimed, or registered and let go
        of by the hook, never claimed by the parent's loop with nothing to let go of it (review)."""
        from timbal.core import mcp as mcp_module

        seen = []

        class Registry(dict):
            def __setitem__(self, key, claim):
                seen.append(claim.owner)  # what a child forked now would have
                super().__setitem__(key, claim)

        monkeypatch.setattr(mcp_module, "_CLAIMS", Registry())
        server = MCPServer(transport="stdio", command="unused")

        async def claim():
            server._claim("the test")

        asyncio.run(claim())
        assert seen == [None]

    def test_close_keeps_the_server_while_a_call_reconnected_on_its_loop(self, monkeypatch):
        """close() lets go of the server only once nothing of it is left on its loop: a call there that reconnected
        before the close let go (forced here) keeps it, so another loop's call is still refused instead of finding
        that loop's live session. The next close() there lets go."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        close_here, reconnected = MCPServer._close_session_here, []

        async def close_then_a_call_reconnects(self):
            await close_here(self)
            if not reconnected:
                reconnected.append(await self._request(TestOneOwningLoop.where, what="tools/call"))

        monkeypatch.setattr(MCPServer, "_close_session_here", close_then_a_call_reconnects)
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert len(opened) == 2 and reconnected and server._owner_loop is owner_loop and server._session_alive()
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert server._owner_loop is None and server._session is None
        finally:
            stop()

    def test_loops_that_find_the_owner_closed_take_it_over_once(self, monkeypatch):
        """The owning loop closed with the session open; calls on two other loops find it so at once. One takes the
        server over (its session forgotten, fresh locks); the other, waiting for the claim lock meanwhile, then finds
        the first's loop owning it and is refused: one new session, which close() there closes."""
        import threading

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)

        class Watched:
            """``_CLAIM_LOCK``, noting when a thread waits for it."""

            def __init__(self):
                self.lock, self.waiting = threading.RLock(), threading.Event()

            def __enter__(self):
                if not self.lock.acquire(blocking=False):
                    self.waiting.set()
                    self.lock.acquire()
                return self

            def __exit__(self, *exc_info):
                self.lock.release()

        watched, paused = Watched(), []
        take_over = MCPServer._take_over

        def take_over_slowly(self, gone):
            if not paused:  # the first to take it over holds the lock until the other caller waits for it
                paused.append(True)
                assert watched.waiting.wait(10)
            return take_over(self, gone)

        server = MCPServer(transport="stdio", command="unused")
        gone, close_gone = self.own_loop()
        asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), gone).result(10)
        close_gone()  # with its session open: the owner task stays pending for good
        monkeypatch.setattr(mcp_module, "_CLAIM_LOCK", watched)
        monkeypatch.setattr(MCPServer, "_take_over", take_over_slowly)
        loops = [self.own_loop(), self.own_loop()]
        try:
            calls = [
                asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), loop)
                for loop, _ in loops
            ]
            outcomes = []
            for call in calls:
                try:
                    outcomes.append(call.result(10))
                except RuntimeError as refused:
                    outcomes.append(refused)
            answered = [outcome for outcome in outcomes if not isinstance(outcome, RuntimeError)]
            refused = [outcome for outcome in outcomes if isinstance(outcome, RuntimeError)]
            assert len(answered) == 1 and len(refused) == 1 and self.IN_USE in str(refused[0])
            owner = answered[0][0]
            assert answered[0] == (owner, opened[1][0]) and len(opened) == 2 and opened[1][1] is owner
            asyncio.run_coroutine_threadsafe(server.close(), owner).result(10)
            assert server._session is None and server._owner_task is None and server._owner_loop is None
        finally:
            for _, close in loops:
                close()

    @pytest.mark.parametrize("closed_between", [True, False], ids=["closed between", "not closed between"])
    @pytest.mark.parametrize("calls", ["tools/call", "resolve()"])
    def test_two_runs_in_a_row_each_making_calls_at_once(self, monkeypatch, closed_between, calls):
        """Two ``asyncio.run()`` in a row, each with two calls at once on a fresh connection, the second waiting for
        the first's handshake (contending for the session lock): the second run works as the first. An asyncio lock
        contended once is bound to that loop for good, and the next run's contention raised "is bound to a different
        event loop", on main too (#349); the locks are made anew for a loop they were not made for. Two ``resolve()``
        at once contend for the tools lock the same way."""
        from types import SimpleNamespace

        opened = []

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            opened.append((Session(), asyncio.get_running_loop()))
            await asyncio.sleep(0)  # the second call waits for the first's handshake
            ready.set_result(opened[-1][0])
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")

        async def turn():
            if calls == "resolve()":
                server._tools_cache = None  # (a listing due in each run)
                answers = await asyncio.gather(server.resolve(), server.resolve())
            else:
                answers = await asyncio.gather(
                    server._request(self.where, what="tools/call"), server._request(self.where, what="tools/call")
                )
                answers = [(session, loop) for loop, session in answers]
            if closed_between:
                await server.close()
            return answers, asyncio.get_running_loop()

        for run in range(2):
            answers, loop = asyncio.run(asyncio.wait_for(turn(), 10))
            assert len(opened) == run + 1 and opened[run][1] is loop
            assert answers == ([[], []] if calls == "resolve()" else [(opened[run][0], loop)] * 2)

    def test_overlapping_calls_on_the_owning_loop_share_one_session(self, monkeypatch):
        """Many calls at once on the owning loop, each yielding while its answer comes: one session, every answer."""
        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")

        async def yielding(session):
            await asyncio.sleep(0)
            return session

        async def main():
            answers = await asyncio.gather(*[server._request(yielding, what="tools/call") for _ in range(64)])
            await server.close()
            return answers

        answers = asyncio.run(asyncio.wait_for(main(), 10))
        assert len(opened) == 1 and answers == [opened[0][0]] * 64

    def test_a_call_to_a_session_whose_loop_is_paused_is_refused(self, monkeypatch):
        """The owning loop is an ``asyncio.Runner`` between two ``run()`` calls: it still owns the server, so a call
        from another loop is refused at once, saying so, and close() on the Runner closes it."""
        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(server._connect(), 10))
            with pytest.raises(RuntimeError, match=self.IN_USE):
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            runner.run(asyncio.wait_for(server.close(), 10))
        assert len(opened) == 1 and server._session is None

    def test_a_call_to_a_session_whose_loop_closed_opens_its_own(self, monkeypatch):
        """The session's loop closed under it, its owner task never ended: the session went with it, so the call
        takes the server over and opens a session on its own loop (on main it used the dead one, and waited for an
        answer that never came)."""
        import threading

        opened = []
        self.fake_session(monkeypatch, opened)
        gone = asyncio.new_event_loop()
        thread = threading.Thread(target=gone.run_forever)
        thread.start()
        server = MCPServer(transport="stdio", command="unused")
        asyncio.run_coroutine_threadsafe(server._connect(), gone).result(10)
        gone.call_soon_threadsafe(gone.stop)
        thread.join(10)
        gone.close()  # its tasks never cancelled: the owner stays pending

        async def call_and_close():
            try:
                return await asyncio.wait_for(server._request(self.where, what="tools/call"), 10)
            finally:
                await server.close()

        ran_on, session = asyncio.run(call_and_close())
        assert len(opened) == 2 and opened[1][1] is not gone
        assert session is opened[1][0] and ran_on is opened[1][1]

    def test_a_forked_child_lists_its_own_tools_after_the_parent_loop_closed(self, monkeypatch):
        from types import SimpleNamespace

        catalogs = iter(("parent", "child"))

        async def run_session(_self, ready, closed):
            tool = mcp_types.Tool(name=next(catalogs), inputSchema={"type": "object"})
            listing = mcp_types.ListToolsResult(tools=[tool])
            ready.set_result(SimpleNamespace(list_tools=AsyncMock(return_value=listing)))
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")

        async def catalog():
            tools = await server.resolve()
            assert await server.resolve() is tools
            return [tool.name for tool in tools]

        assert asyncio.run(catalog()) == ["parent"]
        assert server._owner_task is None
        server._forget_claim()  # The fork hook runs this for each server.
        assert asyncio.run(catalog()) == ["child"]

    @pytest.mark.parametrize("first", ["a call", "close()"])
    @pytest.mark.parametrize("use_copy", [False, True], ids=["original", "unused shallow copy"])
    def test_a_forked_child_lets_go_of_the_parents_claim(self, monkeypatch, first, use_copy):
        """In a forked child the server's copy still names the parent's loop as its owner: a copy no thread runs,
        which would refuse the child's every call. The at-fork hook lets go of the parent's claim, session and locks,
        closing nothing (the transport is the parent's), so the child's first call, or close(), claims the server and
        a call opens a session of its own. Simulated: the hook is called as the fork calls it."""
        import copy

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def in_the_child(target):
            if first == "close()":
                await target.close()
            answer = await target._request(self.where, what="tools/call")
            await target.close()
            return answer, asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop).result(10)
            target = copy.copy(server) if use_copy else server
            parents = server._session_task
            monkeypatch.setattr(mcp_module, "_CLAIM_LOCK", mcp_module._CLAIM_LOCK)  # put back after the test
            mcp_module._forget_claims_in_child()  # as in a forked child
            (ran_on, session), here = asyncio.run(asyncio.wait_for(in_the_child(target), 10))
            assert ran_on is here and session is opened[1][0] and len(opened) == 2
            assert not parents.done()  # the parent's transport left alone
        finally:
            stop()


class TestInflightCallsPerSession:
    """The records of the ``tools/call``s in flight (``_inflight``), which the elicitation and sampling callbacks read
    to find the call that asked. A record lives as long as its call (a ``close()`` keeps it); a server request on a
    session counts only the calls whose request is outstanding on that session (``_InflightCall.session``)."""

    QUESTION = {"message": "Which one?", "requestedSchema": {"type": "object", "properties": {}}}

    @staticmethod
    def on(session):
        """The request context the SDK hands a callback: the session the server's request arrived on."""
        from types import SimpleNamespace

        return SimpleNamespace(session=session)

    @staticmethod
    def sent_on(call, session):
        """The call's request sent on ``session``, as ``_request`` notes it."""
        call.session = session
        return call

    @staticmethod
    def asking_session(server, on):
        """A session whose ``tools/call`` of ``ask`` makes the server ask the question first (it answers with what the
        client said); any other tool just answers."""

        class Session:
            async def call_tool(self, name, **_request):
                if name != "ask":
                    return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text="done")])
                params = mcp_types.ElicitRequestFormParams(**TestInflightCallsPerSession.QUESTION)
                answer = await on(self)(server._on_elicitation, params)
                return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text=answer.action)])

        return Session

    @staticmethod
    def assert_asked(result):
        """The question reached the call: its run stopped for the answer, instead of the tool completing on a
        ``cancel`` it never showed."""
        assert result.status.reason == "input_required", (result.status, result.output)
        assert result.output["kind"] == "mcp_elicitation" and result.output["payload"]["message"] == "Which one?"

    @pytest.mark.asyncio
    async def test_an_elicitation_counts_only_the_calls_with_a_request_on_its_session(self):
        """A call still waiting to send (in ``auth.prepare()``, or to connect) and one sent on another session are not
        counted: the question goes to the one call whose request is on its session (outside a run it is declined),
        not answered ``cancel`` for three calls in flight. Two calls sent on that session are ambiguous, as before."""
        server = MCPServer(transport="stdio", command="unused")
        session, other = object(), object()
        asking = self.sent_on(server._begin_call("ask"), session)
        waiting = server._begin_call("waiting")
        elsewhere = self.sent_on(server._begin_call("elsewhere"), other)
        result = await server._on_elicitation(self.on(session), mcp_types.ElicitRequestFormParams(**self.QUESTION))
        assert result.action == "decline"
        assert asking.ambiguous_with == waiting.ambiguous_with == elsewhere.ambiguous_with == 0
        also = self.sent_on(server._begin_call("also"), session)
        result = await server._on_elicitation(self.on(session), mcp_types.ElicitRequestFormParams(**self.QUESTION))
        assert result.action == "cancel" and asking.ambiguous_with == also.ambiguous_with == 2
        assert waiting.ambiguous_with == elsewhere.ambiguous_with == 0

    @pytest.mark.asyncio
    async def test_a_sampling_request_counts_only_the_calls_with_a_request_on_its_session(self, monkeypatch):
        """With another call still waiting to send, sampling runs in the context of the one call whose request is on
        its session (its span under the tool), not outside the run."""
        import contextvars

        from timbal.core.test_model import TestModel

        whose = contextvars.ContextVar("whose", default="nobody's")

        async def sample(_self, _params):
            return whose.get()

        monkeypatch.setattr(MCPServer, "_sample", sample)
        server = MCPServer(transport="stdio", command="unused", sampling_model=TestModel(responses=["unused"]))
        session = object()
        server._begin_call("waiting")
        token = whose.set("the call's")
        self.sent_on(server._begin_call("ask"), session)  # its context is taken here
        whose.reset(token)
        params = mcp_types.CreateMessageRequestParams(messages=[], maxTokens=16)
        result = await server._on_sampling(self.on(session), params)
        assert result.content.text == "the call's"

    @pytest.mark.asyncio
    async def test_a_call_waiting_in_prepare_across_close_leaves_another_calls_question_to_it(self, monkeypatch):
        """One loop: a call waits in ``auth.prepare()`` while close() runs, and outlives it (its record kept); another
        call then opens a new session, and the server asks it a question. The question reaches that call, the first
        one having sent nothing (counted, the two were ambiguous and the question answered ``cancel``; review on
        #334). The first call then completes on the new session."""
        import httpx

        held, release = asyncio.Event(), asyncio.Event()

        class Auth(httpx.Auth):
            async def prepare(self):
                if not held.is_set():
                    held.set()
                    await release.wait()  # the first call only: a token fetch that takes a while

        def on(session):
            return lambda callback, params: callback(self.on(session), params)

        async def run_session(_self, ready, closed):
            ready.set_result(session_class())
            await closed.wait()

        server = MCPServer(name="srv", transport="http", url="http://unused.test/mcp", auth=Auth())
        session_class = self.asking_session(server, on)
        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        await server._connect()
        other = server._make_tool(mcp_types.Tool(name="other", inputSchema={"type": "object"}))
        ask = server._make_tool(mcp_types.Tool(name="ask", inputSchema={"type": "object"}))
        try:
            first = asyncio.create_task(other().collect())
            await asyncio.wait_for(held.wait(), 10)
            await asyncio.wait_for(server.close(), 10)
            assert len(server._inflight) == 1  # the first call's record, kept
            self.assert_asked(await asyncio.wait_for(ask().collect(), 10))
            release.set()
            assert (await asyncio.wait_for(first, 10)).output == "done"
        finally:
            release.set()
            await server.close()

    def test_a_tool_called_on_another_loop_than_its_sessions_is_refused(self, monkeypatch):
        """The session was opened on a loop running in another thread, and the tool is called on this loop: the call is
        refused at once, saying why, and nothing of it is sent (#340: its request went out on that loop's session from
        this loop's thread, which worked by luck). Called on the session's loop, it runs, and its question reaches
        it."""
        import threading

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()

        def on(session):  # the SDK runs the callback on the session's receive loop: that thread's
            return lambda callback, params: asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(callback(self.on(session), params), loop)
            )

        async def run_session(_self, ready, closed):
            ready.set_result(session_class())
            await closed.wait()

        server = MCPServer(name="srv", transport="stdio", command="unused")
        session_class = self.asking_session(server, on)
        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), loop).result(10)
            ask = server._make_tool(mcp_types.Tool(name="ask", inputSchema={"type": "object"}))
            refused = asyncio.run(asyncio.wait_for(ask().collect(), 10))
            assert refused.status.code == "error" and "in use on another event loop" in refused.error["message"]
            assert not server._inflight  # its record is gone with it

            async def on_its_loop():
                return await asyncio.wait_for(ask().collect(), 10)

            self.assert_asked(asyncio.run_coroutine_threadsafe(on_its_loop(), loop).result(10))
        finally:
            asyncio.run_coroutine_threadsafe(server.close(), loop).result(10)
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()

    @pytest.mark.parametrize("already_ended", [False, True])
    async def test_late_stateless_abort_does_not_log_an_unhandled_exception(self, already_ended):
        import gc

        server = MCPServer(transport="http", url="http://unused.test/mcp")
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        errors = []
        loop.set_exception_handler(lambda _, context: errors.append(context))
        try:
            call = server._begin_call("ask")
            if already_ended:
                server._end_call(call)
            server._abort_inflight_for_stateless([call], "elicitation")
            if not already_ended:
                server._end_call(call)  # The tool reply won the race.
            del call
            gc.collect()
            assert not errors
        finally:
            loop.set_exception_handler(previous)

    def test_a_stateless_servers_question_fails_a_call_on_another_loop_on_that_loop(self):
        """A stateless HTTP server (no ``Mcp-Session-Id``) asks a question during a call made on another loop than the
        session's: the client cannot deliver an answer, so it fails the call fast through its ``abort`` future. That
        future is the call's loop's and is not thread-safe: it is completed there (``call_soon_threadsafe``), not from
        the session's loop, where asyncio's debug check refused it and a loop not in debug could miss the wake-up and
        leave the call waiting for its timeout (Bugbot on #334)."""
        import threading

        loop = asyncio.new_event_loop()
        loop.set_debug(True)  # asyncio then checks which thread schedules on it
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        server = MCPServer(transport="http", url="http://unused.test/mcp")
        server._get_session_id = lambda: None  # connected, and the server gave no session id
        session = object()

        async def begin():  # the call sends on the session and waits, as _request races its abort future
            call = self.sent_on(server._begin_call("ask"), session)
            waiting = asyncio.ensure_future(asyncio.wait({call.abort}))
            await asyncio.sleep(0)
            return call, waiting

        async def outcome(waiting):
            await asyncio.wait_for(waiting, 10)
            return waiting

        try:
            call, waiting = asyncio.run_coroutine_threadsafe(begin(), loop).result(10)
            params = mcp_types.ElicitRequestFormParams(**self.QUESTION)
            answer = asyncio.run(asyncio.wait_for(server._on_elicitation(self.on(session), params), 10))
            assert answer.code == mcp_types.INVALID_REQUEST
            asyncio.run_coroutine_threadsafe(outcome(waiting), loop).result(10)
            assert "stateless" in call.abort.result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()

    def test_a_call_another_thread_began_is_asked_after_close_from_another_loop(self):
        """A call begun on a loop running in another thread, not connected yet: close() from this loop has nothing open
        to refuse, and keeps that call's record. When the call has sent its request and the server's question
        arrives on that session, it reaches the call (its payload recorded for the suspend), instead of finding no
        call and being answered ``cancel`` (Bugbot on #334)."""
        import threading
        from types import SimpleNamespace

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        server = MCPServer(transport="stdio", command="unused")
        session = object()

        async def begin():
            call = server._begin_call("ask")
            call.run_context = SimpleNamespace(_resume_values={}, _used_resume_ids=set())
            call.path = "agent.ask"
            return call

        async def ask():
            return await server._on_elicitation(self.on(session), mcp_types.ElicitRequestFormParams(**self.QUESTION))

        try:
            call = asyncio.run_coroutine_threadsafe(begin(), loop).result(10)
            asyncio.run(asyncio.wait_for(server.close(), 10))
            assert list(server._inflight.values()) == [call]
            self.sent_on(call, session)
            asyncio.run_coroutine_threadsafe(ask(), loop).result(10)
            assert call.pending_payload is not None and call.pending_payload["message"] == "Which one?"
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()

    @pytest.mark.asyncio
    async def test_a_call_waiting_to_connect_while_close_shuts_down_is_still_asked(self, monkeypatch):
        """One loop: close() is shutting the session down (it holds the session's lock) when a tool call begins and
        waits for that lock; it then reconnects, and the server asks a question during it. The question reaches the
        call, instead of being answered ``cancel`` for no call in flight while the tool returns as if nothing was
        asked: close() dropped the record of a call that went on (review on #334)."""
        shutting_down, finish, sessions = asyncio.Event(), asyncio.Event(), []

        def on(session):
            return lambda callback, params: callback(self.on(session), params)

        async def run_session(_self, ready, closed):
            sessions.append(True)
            ready.set_result(session_class())
            await closed.wait()
            if len(sessions) == 1:
                shutting_down.set()
                await finish.wait()  # a slow teardown, the lock held meanwhile

        server = MCPServer(name="srv", transport="stdio", command="unused")
        session_class = self.asking_session(server, on)
        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        await server._connect()
        tool = server._make_tool(mcp_types.Tool(name="ask", inputSchema={"type": "object"}))
        try:
            closing = asyncio.create_task(server.close())
            await asyncio.wait_for(shutting_down.wait(), 10)
            calling = asyncio.create_task(tool().collect())
            await until(lambda: len(server._inflight) == 1)  # begun, waiting for the lock
            finish.set()
            await asyncio.wait_for(closing, 10)
            result = await asyncio.wait_for(calling, 10)
            assert len(sessions) == 2  # it reconnected
            self.assert_asked(result)
        finally:
            finish.set()
            await server.close()

    @pytest.mark.asyncio
    async def test_calls_begun_at_once_get_keys_of_their_own(self):
        """Another thread begins a call just as this one takes its key: each gets its own, wherever in ``_begin_call``
        the other call starts (an instance counter's ``+= 1``, read and then written, handed both the same key, so one
        record replaced the other and the first call's end removed the second's). Tried at every attribute of the
        server that ``_begin_call`` reads."""
        state = {"at": 0, "reads": -1, "nested": []}  # reads < 0: not counting

        class Raced(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                if state["reads"] >= 0 and name.startswith("_"):
                    state["reads"] += 1
                    if state["reads"] == state["at"]:  # another thread begins a call here
                        state["reads"] = -1
                        state["nested"].append(self._begin_call("theirs"))
                return value

        tried = 0
        while True:
            server = Raced(transport="stdio", command="unused")
            state.update(at=tried + 1, reads=0, nested=[])  # count only what _begin_call reads
            mine = server._begin_call("mine")
            state["reads"] = -1
            if not state["nested"]:
                break  # _begin_call reads fewer attributes than that: every point was tried
            theirs = state["nested"][0]
            assert mine.key != theirs.key, f"at read {state['at']}"
            assert server._inflight == {mine.key: mine, theirs.key: theirs}
            server._end_call(mine)
            assert server._inflight == {theirs.key: theirs}
            tried += 1
        assert tried >= 1


class TestPlatformConnectionOutsideARun:
    """With the real resolver, which creates and sets a run context when there is none."""

    @pytest.fixture
    def platform(self, tmp_path, monkeypatch):
        script = tmp_path / "meta_server.py"
        script.write_text(META_SERVER_SCRIPT)
        for name in [name for name in os.environ if name.startswith("TIMBAL_")]:
            monkeypatch.delenv(name)
        monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.timbal credentials
        monkeypatch.setenv("TIMBAL_START_API_PORT", "1")
        opened = []

        def new(_self, url, _headers):
            assert url == "http://localhost:1/mcp"  # the real resolver ran
            server = MCPServer(transport="stdio", command=sys.executable, args=[str(script)])
            server._first_party = True
            opened.append(server)
            return server

        monkeypatch.setattr(MCPServer, "_new_project_server", new)
        return opened

    @pytest.mark.asyncio
    @pytest.mark.parametrize("context", ["none", "set by hand"])
    async def test_each_call_opens_and_closes_its_own(self, platform, context):
        from timbal.state import get_run_context, set_call_id, set_run_context
        from timbal.state.context import RunContext

        set_run_context(None if context == "none" else RunContext())
        set_call_id(None)
        service = MCPServer(transport="http", service="api")
        try:
            tools = await service.resolve()
            assert get_run_context() is not None  # the resolver set one: not a run all the same
            assert isinstance(await tools[0].handler(), str)  # the call went through
            assert len(platform) == 2 and all(server._session is None for server in platform)
            assert not service._run_connections
            assert not get_run_context().__dict__.get("_end_hooks")  # nothing left waiting for an end that never comes
        finally:
            set_run_context(None)
            await service.close()


class TestMCPToolNamespacing:
    def test_unnamed_server_keeps_bare_tool_names(self):
        server = MCPServer(transport="http", url="https://example.com/mcp")
        tool = server._make_tool(
            mcp_types.Tool(
                name="greet",
                description="Greet someone.",
                inputSchema={"type": "object", "properties": {}},
            )
        )
        assert tool.name == "greet"
        assert tool.description == "Greet someone."

    def test_named_server_prefixes_tool_names(self):
        server = MCPServer(name="alpha", transport="http", url="https://example.com/mcp")
        tool = server._make_tool(
            mcp_types.Tool(
                name="greet",
                description="Greet someone.",
                inputSchema={"type": "object", "properties": {}},
            )
        )
        assert tool.name == "alpha__greet"
        assert tool.description == "[alpha] Greet someone."
        assert tool.interruption_mode == "allow"

    def test_server_interruption_mode_is_copied_onto_tools(self):
        server = MCPServer(
            name="alpha",
            transport="http",
            url="https://example.com/mcp",
            interruption_mode="disable_during_tool",
        )
        tool = server._make_tool(
            mcp_types.Tool(
                name="greet",
                description="Greet someone.",
                inputSchema={"type": "object", "properties": {}},
            )
        )
        assert tool.interruption_mode == "disable_during_tool"

    @pytest.mark.asyncio
    async def test_two_named_servers_with_same_tool_both_register(self):
        """Two MCPServers exposing the same bare tool name must both be usable."""
        from timbal.core.test_model import TestModel
        from timbal.types.events import OutputEvent

        calls: list[tuple[str, str]] = []

        def _fake_server(name: str) -> MCPServer:
            server = MCPServer(name=name, transport="http", url=f"https://{name}.example/mcp")

            async def resolve() -> list:
                tool = server._make_tool(
                    mcp_types.Tool(
                        name="greet",
                        description=f"Greet via {name}.",
                        inputSchema={
                            "type": "object",
                            "properties": {"who": {"type": "string"}},
                            "required": ["who"],
                        },
                    )
                )

                # Replace the real MCP handler with one that records which server ran.
                async def _handler(**kwargs):
                    calls.append((name, kwargs["who"]))
                    return f"{name}:{kwargs['who']}"

                tool.handler = _handler
                return [tool]

            server.resolve = resolve  # type: ignore[method-assign]
            return server

        alpha = _fake_server("alpha")
        beta = _fake_server("beta")

        tool_calls = Message(
            role="assistant",
            content=[
                ToolUseContent(id="c1", name="alpha__greet", input={"who": "A"}),
                ToolUseContent(id="c2", name="beta__greet", input={"who": "B"}),
            ],
            stop_reason="tool_use",
        )
        agent = Agent(
            name="multi_mcp",
            model=TestModel(responses=[tool_calls, "done"]),
            tools=[alpha, beta],
            max_iter=3,
        )
        events = [event async for event in agent(prompt="greet both")]
        final = events[-1]
        assert isinstance(final, OutputEvent)
        assert final.status.code == "success"

        paths = {e.path for e in events if isinstance(e, OutputEvent)}
        assert "multi_mcp.alpha__greet" in paths
        assert "multi_mcp.beta__greet" in paths
        assert sorted(calls) == [("alpha", "A"), ("beta", "B")]

    @pytest.mark.asyncio
    async def test_qualified_name_still_calls_bare_mcp_tool(self, stdio_server):
        """Wire call must use the bare MCP name even when the agent sees a prefix."""
        named = MCPServer(
            name="demo",
            transport="stdio",
            command=sys.executable,
            args=stdio_server.args,
        )
        try:
            tools = {t.name: t for t in await named.resolve()}
            assert "demo__greet" in tools
            assert "greet" not in tools
            result = await tools["demo__greet"](name="Zed").collect()
            assert result.status.code == "success"
            assert result.output == "Hello, Zed!"
        finally:
            await named.close()


GATED_STDIO_SERVER = """
import json, os, pathlib, sys, time

pid_file, gate, mode, marker = sys.argv[1:5]
pathlib.Path(pid_file).write_text(str(os.getpid()))
for line in sys.stdin:
    message = json.loads(line)
    if message.get("method") == "initialize":
        if mode == "fail":  # refuse the handshake, then ignore stdin closing: only a signal ends this process
            error = {"code": -32603, "message": "refused"}
            print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": error}), flush=True)
            pathlib.Path(marker).write_text("answered")
            while True:
                time.sleep(1)
        while not os.path.exists(gate):  # the handshake waits for the test's gate
            time.sleep(0.05)
        result = {
            "protocolVersion": message["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "gated", "version": "0"},
        }
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


class TestCancelledHandshake:
    """A stdio server's handshake is cut: the caller of ``resolve()`` is cancelled while the server has not answered
    ``initialize`` (#331), or while the session's owner is already closing the transport. The server ignores stdin
    closing while it holds its handshake, so only the SDK's shutdown (stdin closed, then SIGTERM after 2 s) ends it.
    Every wait is bounded: a regression fails, and the test's cleanup kills what is left."""

    @staticmethod
    def alive(pid: int) -> bool:
        """Whether the subprocess still runs, without signalling it: on Windows ``os.kill(pid, 0)`` terminates it."""
        from timbal.state.chat_store import _pid_alive

        return _pid_alive(pid)

    @contextlib.asynccontextmanager
    async def gated(self, tmp_path, mode="gate", **options):
        import signal

        kill = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows has no SIGKILL: there SIGTERM terminates
        script, files = tmp_path / "server.py", {name: tmp_path / name for name in ("pid", "gate", "marker")}
        script.write_text(GATED_STDIO_SERVER)
        args = [str(script), str(files["pid"]), str(files["gate"]), mode, str(files["marker"])]
        server = MCPServer(transport="stdio", command=sys.executable, args=args, **options)
        loop, self.unretrieved = asyncio.get_running_loop(), []
        handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: self.unretrieved.append(context.get("message", "")))
        try:
            yield server, files
        finally:
            loop.set_exception_handler(handler)
            files["gate"].write_text("open")
            if files["pid"].exists() and files["pid"].read_text() and self.alive(int(files["pid"].read_text())):
                os.kill(int(files["pid"].read_text()), kill)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.close(), 10)

    async def cut(self, resolving):
        resolving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(resolving), 10)

    async def closed_with_no_subprocess(self, server, files):
        """``close()`` returns with the subprocess gone, and no error of the cut connect is left unread (the owner's,
        or ``ready``'s): asyncio would log each as never retrieved."""
        import gc

        await asyncio.wait_for(server.close(), 15)
        pid = int(files["pid"].read_text())
        await until(lambda: not self.alive(pid), 10)  # Windows ends a job's processes without waiting for them
        assert server._owner_task is None and not [t for t in server._owners_closing if not t.done()]
        gc.collect()
        assert not [message for message in self.unretrieved if "never retrieved" in message], self.unretrieved

    @pytest.mark.parametrize("cuts", [1, 2])
    @pytest.mark.asyncio
    async def test_a_cut_handshake_leaves_no_subprocess_once_closed(self, tmp_path, monkeypatch, cuts):
        """The cancelled ``resolve()`` ends without waiting for the server to answer, and once ``close()`` returns the
        subprocess has exited, also when the caller is cut a second time while it waits for the transport's cleanup.
        The opener only signalled the owner to close, which the handshake never looked at: one cut waited for the
        server's answer, and a second left the owner and its subprocess running for ``close()`` to wait on."""
        closing, run_session = [], MCPServer._run_session

        async def recording(self, ready, closed):
            closing.append(closed)
            return await run_session(self, ready, closed)

        monkeypatch.setattr(MCPServer, "_run_session", recording)
        async with self.gated(tmp_path) as (server, files):
            resolving = asyncio.ensure_future(server.resolve())
            await until(lambda: files["pid"].exists() and files["pid"].read_text())
            if cuts == 2:
                resolving.cancel()
                await until(lambda: closing and closing[0].is_set())  # the opener now waits for the cleanup
            await self.cut(resolving)
            del resolving  # its error's traceback holds the opener's frames, and with them the owner
            await self.closed_with_no_subprocess(server, files)

    @pytest.mark.asyncio
    async def test_a_refusal_after_a_connect_timeout_caller_is_cut_twice_is_read(self, tmp_path, monkeypatch):
        """With ``connect_timeout`` the opener waits on ``ready`` without awaiting it, so a cut leaves ``ready``
        pending. The server refuses the handshake, the caller is cut while the owner closes the transport, and cut
        again while the opener waits for it: the refusal, set on ``ready`` after the opener left, is read (it was read
        only by the opener's wait, which the second cut skipped; review on #345)."""
        closing, refused, run_session, handshake = [], [], MCPServer._run_session, MCPServer._handshake

        async def recording(self, ready, closed):
            closing.append(closed)
            return await run_session(self, ready, closed)

        async def noting(self, session):
            try:
                return await handshake(self, session)
            except Exception:
                refused.append(True)  # the owner has the refusal: it now closes the transport
                raise

        monkeypatch.setattr(MCPServer, "_run_session", recording)
        monkeypatch.setattr(MCPServer, "_handshake", noting)
        async with self.gated(tmp_path, mode="fail", connect_timeout=30) as (server, files):
            resolving = asyncio.ensure_future(server.resolve())
            await until(lambda: refused)
            resolving.cancel()
            await until(lambda: closing and closing[0].is_set())  # the opener now waits for the cleanup
            await self.cut(resolving)
            del resolving  # its error's traceback holds the opener's frames, and with them the owner
            await self.closed_with_no_subprocess(server, files)

    @pytest.mark.asyncio
    async def test_a_refusal_its_caller_sees_is_not_logged_as_left_behind(self, tmp_path, monkeypatch):
        """A refused handshake whose caller waits for it: the caller gets the error, and nothing says its caller let go
        of it (review on #345)."""
        from timbal.core import mcp as mcp_module

        logged = []

        class Recorder:
            def __getattr__(self, level):
                return lambda event, **_fields: logged.append(event)

        monkeypatch.setattr(mcp_module, "logger", Recorder())
        async with self.gated(tmp_path, mode="fail") as (server, files):
            with pytest.raises(ConnectionError, match="refused"):
                await asyncio.wait_for(server.resolve(), 15)
            await self.closed_with_no_subprocess(server, files)
        assert not [event for event in logged if "let go of it" in event], logged

    @pytest.mark.asyncio
    async def test_a_connect_timeout_after_a_refused_handshake_leaves_no_subprocess(self, tmp_path):
        """The server refused the handshake and ignores stdin closing while the owner closes the transport, when
        ``connect_timeout`` expires: the connect fails, and the subprocess is gone. The timeout cancelled the owner,
        which cut the SDK's stdio shutdown short, and anyio's process close then waited for the server to exit
        (review on #345)."""
        async with self.gated(tmp_path, mode="fail", connect_timeout=0.5) as (server, files):
            resolving = asyncio.ensure_future(server.resolve())
            # Not wait_for: cancelling a connect stuck in that shutdown waits for it again; this fails instead, and
            # the cleanup's kill ends the server, and with it the connect.
            done, _ = await asyncio.wait({resolving}, timeout=10)
            assert done, "the connect never ended"
            with pytest.raises(ConnectionError, match="timed out after 0.5s"):
                resolving.result()
            del resolving
            await self.closed_with_no_subprocess(server, files)

    @pytest.mark.asyncio
    async def test_a_refusal_set_as_the_caller_is_cut_is_read(self, monkeypatch):
        """With ``connect_timeout``, the owner sets the refusal in the same step the caller is cut: ``ready`` is done
        when the opener leaves, with an error it never saw, and that error is read (review on #345)."""
        import gc

        readies = []

        async def run_session(_self, ready, closed):
            readies.append(ready)
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        loop, unretrieved = asyncio.get_running_loop(), []
        handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: unretrieved.append(context.get("message", "")))
        try:
            server = MCPServer(transport="stdio", command="unused", connect_timeout=30)
            connecting = asyncio.ensure_future(server._connect())
            await until(lambda: readies)
            connecting.cancel()
            readies[0].set_exception(ConnectionError("refused"))  # in the same step
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(connecting), 10)
            del connecting, readies[:]
            await asyncio.wait_for(server.close(), 10)
            gc.collect()
            await asyncio.sleep(0)  # the reader runs as a callback
            gc.collect()
            assert not [message for message in unretrieved if "never retrieved" in message], unretrieved
        finally:
            loop.set_exception_handler(handler)

    @pytest.mark.asyncio
    async def test_a_connect_timeout_during_the_handshake_leaves_no_subprocess(self, tmp_path):
        """``connect_timeout`` expires while the server holds its handshake: the connect fails at the deadline, and the
        subprocess is gone with it."""
        async with self.gated(tmp_path, connect_timeout=1.0) as (server, files):
            with pytest.raises(ConnectionError, match="timed out after 1.0s"):
                await asyncio.wait_for(server.resolve(), 10)
            await self.closed_with_no_subprocess(server, files)

    @pytest.mark.asyncio
    async def test_a_connect_timeout_during_the_process_startup_fails_at_the_deadline(self, monkeypatch):
        """``connect_timeout`` expires while the SDK is still starting the server's process, before any handshake: the
        connect fails at the deadline. The timeout only told the handshake to stop, which had not begun, so the connect
        waited for the startup, holding the connect lock (review on #345)."""
        import mcp.client.stdio as sdk_stdio

        starting, startup = asyncio.Event(), asyncio.Event()
        create = sdk_stdio._create_platform_compatible_process

        async def held(*args, **kwargs):
            starting.set()
            await startup.wait()
            return await create(*args, **kwargs)

        monkeypatch.setattr(sdk_stdio, "_create_platform_compatible_process", held)
        args = ["-c", "import sys; sys.stdin.read()"]
        server = MCPServer(transport="stdio", command=sys.executable, args=args, connect_timeout=0.2)
        resolving = asyncio.ensure_future(server.resolve())
        try:
            done, _ = await asyncio.wait({resolving}, timeout=10)
            assert done, "the connect waited for the process startup"
            assert starting.is_set() and not startup.is_set()
            with pytest.raises(ConnectionError, match="timed out after 0.2s"):
                resolving.result()
        finally:
            startup.set()
            await asyncio.wait({resolving}, timeout=10)
            if resolving.done() and not resolving.cancelled():
                resolving.exception()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_a_connect_timeout_after_the_transport_failed_leaves_no_subprocess(self, tmp_path, monkeypatch):
        """The server's process has started, the transport failed before any handshake (here no session could be
        made), and the SDK is shutting the process down when ``connect_timeout`` expires: the connect fails, and the
        subprocess is gone. The connect was still noted as starting, the timeout cancelled the owner inside that
        shutdown, and anyio's process close then waited for a server that ignores stdin closing (review on #345)."""
        pid = tmp_path / "pid"
        script = f"import os, pathlib, time\npathlib.Path({str(pid)!r}).write_text(str(os.getpid()))\n"
        script += "while True:\n    time.sleep(1)\n"  # never reads stdin: only a signal ends it

        def no_session(_self, _read, _write):
            raise RuntimeError("no session")

        monkeypatch.setattr(MCPServer, "_client_session", no_session)
        # The SDK gives the process 2 s after stdin closes: the timeout lands in that wait.
        server = MCPServer(transport="stdio", command=sys.executable, args=["-c", script], connect_timeout=1.0)
        resolving = asyncio.ensure_future(server.resolve())
        try:
            done, _ = await asyncio.wait({resolving}, timeout=10)
            assert done, "the connect never ended"
            with pytest.raises(ConnectionError, match="timed out after 1.0s"):
                resolving.result()
            # No pid once the connect ended: the process was stopped before it wrote one (a slow start, cut there).
            await until(lambda: not (pid.exists() and pid.read_text() and self.alive(int(pid.read_text()))), 10)
        finally:
            if pid.exists() and pid.read_text() and self.alive(int(pid.read_text())):
                import signal

                os.kill(int(pid.read_text()), getattr(signal, "SIGKILL", signal.SIGTERM))
            await asyncio.wait({resolving}, timeout=10)
            if resolving.done() and not resolving.cancelled():
                resolving.exception()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_a_cut_after_a_connect_timeout_leaves_the_shutdown_to_finish(self, tmp_path, monkeypatch):
        """The connect timed out and its owner is closing the transport (the SDK's stdio shutdown, up to 2 s), when the
        caller is cut: the shutdown is not cut with it, so the caller ends and the subprocess is gone. Cutting the
        owner a second time stopped that shutdown short, and anyio's process close then waited for a server that
        ignores stdin closing (review of the fix for #331)."""
        closing, run_session = [], MCPServer._run_session

        async def recording(self, ready, closed):
            closing.append(closed)
            return await run_session(self, ready, closed)

        monkeypatch.setattr(MCPServer, "_run_session", recording)
        async with self.gated(tmp_path, connect_timeout=0.5) as (server, files):
            resolving = asyncio.ensure_future(server.resolve())
            await until(lambda: closing and closing[0].is_set())  # timed out: the owner closes the transport
            await self.cut(resolving)
            del resolving  # its error's traceback holds the opener's frames, and with them the owner
            await self.closed_with_no_subprocess(server, files)

    @pytest.mark.asyncio
    async def test_a_cut_after_a_refused_handshake_leaves_the_shutdown_to_finish(self, tmp_path):
        """The server refused the handshake and the owner is closing the transport, when the caller is cut: the
        shutdown finishes, and the subprocess is gone (review of the fix for #331)."""
        async with self.gated(tmp_path, mode="fail") as (server, files):
            resolving = asyncio.ensure_future(server.resolve())
            await until(lambda: files["marker"].exists())  # refused: the owner is closing the transport
            await self.cut(resolving)
            del resolving  # its error's traceback holds the opener's frames, and with them the owner
            await self.closed_with_no_subprocess(server, files)


class TestCancelledHttpHandshake:
    """An HTTP handshake whose caller is cut (#331's case, over HTTP): the server has allocated a session when the
    caller is cancelled, and its ``initialize`` answer, which carries the session id, is still on its way."""

    @staticmethod
    @contextlib.contextmanager
    def stateful_server(release, hold=10, version=None, *, release_body=None):
        """``version``: the protocol version it answers with (by default the client's own)."""
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = {"initialize": threading.Event(), "headers": threading.Event(), "deleted": []}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def _empty(self, status):
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                self._empty(405)

            def do_DELETE(self):
                seen["deleted"].append(self.headers.get("Mcp-Session-Id"))
                self._empty(200)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if body.get("method") != "initialize":
                    return self._empty(202)
                seen["initialize"].set()  # the session is allocated
                release.wait(hold)  # hold the entire answer, including the session ID
                result = {
                    "protocolVersion": version or body["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "stateful", "version": "0"},
                }
                out = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "the-session")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                seen["headers"].set()
                if release_body is not None:
                    release_body.wait(hold)  # the client has the ID but still needs the JSON body
                with contextlib.suppress(OSError):  # the timeout may have closed the socket
                    self.wfile.write(out)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/mcp", seen
        finally:
            release.set()
            if release_body is not None:
                release_body.set()
            server.shutdown()
            server.server_close()
            thread.join(10)

    @pytest.mark.asyncio
    async def test_a_cut_http_handshake_waits_no_longer_than_connect_timeout(self):
        """A silent server cannot keep the caller past its deadline or the owner past its cleanup budget."""
        import threading
        import time

        release = threading.Event()  # never set before the end: the answer never comes
        with self.stateful_server(release, hold=60) as (url, seen):
            server = MCPServer(transport="http", url=url, connect_timeout=1.0)
            try:
                resolving = asyncio.ensure_future(server.resolve())
                loop = asyncio.get_running_loop()
                assert await asyncio.wait_for(loop.run_in_executor(None, seen["initialize"].wait, 10), 15)
                started = time.monotonic()
                resolving.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 10)
                await asyncio.wait_for(server.close(), 10)
                assert not server._owners_closing and not seen["deleted"]
                assert time.monotonic() - started < 8  # the deadline, not the server's 60 s
            finally:
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_an_http_handshake_cut_twice_still_bounds_cleanup(self, monkeypatch):
        """A second cancellation must not disarm the owner's deadline (review on #345)."""
        import threading

        closing, run_session = [], MCPServer._run_session

        async def recording(self, ready, closed):
            closing.append(closed)
            return await run_session(self, ready, closed)

        monkeypatch.setattr(MCPServer, "_run_session", recording)
        release = threading.Event()
        with self.stateful_server(release, hold=60) as (url, seen):
            server = MCPServer(transport="http", url=url, connect_timeout=1.0)
            try:
                resolving = asyncio.ensure_future(server.resolve())
                loop = asyncio.get_running_loop()
                assert await asyncio.wait_for(loop.run_in_executor(None, seen["initialize"].wait, 10), 15)
                owner = server._owner_task
                resolving.cancel()
                await until(lambda: closing and closing[0].is_set())  # the cut connect now waits for its owner
                resolving.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 10)
                await asyncio.wait_for(asyncio.wait({owner}), 8)
                assert owner.done()
                await asyncio.wait_for(server.close(), 10)
            finally:
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_a_cut_http_handshake_still_closes_the_servers_session(self):
        """The cut connect still learns the session id from the answer and closes the session (``DELETE``) once the
        caller has left. Cut in its handshake, the request was cancelled before its answer came, so the client never
        knew the id, sent no ``DELETE``, and left the session open on the server (review on #345)."""
        import threading

        release = threading.Event()
        with self.stateful_server(release) as (url, seen):
            server = MCPServer(transport="http", url=url)
            try:
                resolving = asyncio.ensure_future(server.resolve())
                loop = asyncio.get_running_loop()
                assert await asyncio.wait_for(loop.run_in_executor(None, seen["initialize"].wait, 10), 15)
                resolving.cancel()
                # The answer stays held while a connect that does not wait for it closes (it then never learns the
                # id); one that waits for it is still waiting here.
                await asyncio.wait({resolving}, timeout=2)
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 10)
                await asyncio.wait_for(server.close(), 10)
                assert seen["deleted"] == ["the-session"]
            finally:
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @staticmethod
    def holding_delete():
        """An ``httpx.Auth`` that holds a ``DELETE`` (the transport closing the server's session) until ``proceed``."""
        import httpx

        class HoldDelete(httpx.Auth):
            def __init__(self):
                self.deleting, self.proceed = asyncio.Event(), asyncio.Event()

            async def async_auth_flow(self, request):
                if request.method == "DELETE":
                    self.deleting.set()
                    await self.proceed.wait()
                yield request

        return HoldDelete()

    @staticmethod
    @contextlib.contextmanager
    def deadline_stops():
        """The stops a cut connect arms on the loop for its ``connect_timeout`` deadline, as ``(handle, callback,
        args)``: a test runs one by hand rather than waiting for the deadline."""
        loop, stops = asyncio.get_running_loop(), []
        call_at = loop.call_at

        def noting(when, callback, *args, **kwargs):
            handle = call_at(when, callback, *args, **kwargs)
            if isinstance(getattr(callback, "__self__", None), MCPServer):
                stops.append((handle, callback, args))
            return handle

        loop.call_at = noting
        try:
            yield stops
        finally:
            del loop.call_at

    @pytest.mark.parametrize("stall_body", [False, True])
    async def test_cancelled_handshake_deletes_a_session_id_received_after_the_deadline(self, stall_body):
        import threading

        release = threading.Event()
        body = threading.Event() if stall_body else None
        with self.stateful_server(release, release_body=body) as (url, seen), self.deadline_stops() as stops:
            server = MCPServer(transport="http", url=url, connect_timeout=60)
            resolving = asyncio.create_task(server.resolve())
            try:
                assert await asyncio.to_thread(seen["initialize"].wait, 5)
                resolving.cancel()
                await until(lambda: stops, 5)
                [(handle, stop, args)] = stops
                handle.cancel()
                stop(*args)  # The connection deadline expires before the server sends headers.
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 5)
                release.set()
                await asyncio.wait_for(server.close(), 5)
                assert seen["deleted"] == ["the-session"]
                assert not server._owners_closing
            finally:
                release.set()
                await server.close()

    @pytest.mark.asyncio
    async def test_a_deadline_after_the_answer_leaves_the_servers_session_to_close(self):
        """The cut connect got its answer, and is closing the server's session (``DELETE``) when its
        ``connect_timeout`` deadline passes: the ``DELETE`` still goes out. The deadline cancelled the owner whatever
        it was doing, the ``DELETE`` on its way out included, and the session stayed open on the server (Bugbot on
        #345)."""
        import threading

        auth, release = self.holding_delete(), threading.Event()
        with self.stateful_server(release) as (url, seen), self.deadline_stops() as stops:
            server = MCPServer(transport="http", url=url, auth=auth, connect_timeout=60)
            try:
                resolving = asyncio.ensure_future(server.resolve())
                loop = asyncio.get_running_loop()
                assert await asyncio.wait_for(loop.run_in_executor(None, seen["initialize"].wait, 10), 15)
                resolving.cancel()
                release.set()  # the answer, with the session id
                await asyncio.wait_for(auth.deleting.wait(), 10)  # the owner closes the server's session
                [(handle, stop, args)] = stops
                handle.cancel()
                stop(*args)  # the deadline passes now
                auth.proceed.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 10)
                await asyncio.wait_for(server.close(), 10)
                assert seen["deleted"] == ["the-session"]
            finally:
                auth.proceed.set()
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_a_cut_connect_that_ended_leaves_no_stop_for_its_deadline(self):
        """The cut connect got its answer and ended before its ``connect_timeout`` deadline: nothing is left to stop it
        there. Its stop stayed armed, holding the owner, until the deadline (Bugbot on #345)."""
        import threading

        release = threading.Event()
        with self.stateful_server(release) as (url, seen), self.deadline_stops() as stops:
            server = MCPServer(transport="http", url=url, connect_timeout=60)
            try:
                resolving = asyncio.ensure_future(server.resolve())
                loop = asyncio.get_running_loop()
                assert await asyncio.wait_for(loop.run_in_executor(None, seen["initialize"].wait, 10), 15)
                resolving.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(resolving), 10)  # its owner has ended
                [(handle, _stop, _args)] = stops
                assert handle.cancelled()
                assert seen["deleted"] == ["the-session"]
            finally:
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @pytest.mark.parametrize(
        ("hold_body", "cancel_at", "timeout"),
        [
            (True, None, 1.0),
            (True, "initialize", 1.0),
            (False, None, None),
            (False, "initialize", 60.0),
            (False, "delete", 60.0),
        ],
    )
    async def test_stalled_delete_after_failed_handshake_preserves_the_original_error(
        self, hold_body, cancel_at, timeout
    ):
        import threading

        auth, release = self.holding_delete(), threading.Event()
        version = None if hold_body else "1999-01-01"
        body = threading.Event() if hold_body else None
        if hold_body:
            release.set()  # send headers immediately
        with self.stateful_server(release, version=version, release_body=body) as (url, seen):
            server = MCPServer(transport="http", url=url, auth=auth, connect_timeout=timeout)
            resolving = asyncio.create_task(server.resolve())
            try:
                assert await asyncio.to_thread(seen["headers" if hold_body else "initialize"].wait, 5)
                owner = server._owner_task
                if cancel_at == "initialize":
                    resolving.cancel()
                if not hold_body:
                    release.set()
                await asyncio.wait_for(auth.deleting.wait(), 5)
                if cancel_at == "delete":
                    resolving.cancel()
                done, _ = await asyncio.wait({resolving}, timeout=3)
                assert done and owner.done(), "failed setup is still waiting for DELETE"
                if cancel_at:
                    assert resolving.cancelled()
                else:
                    cause = "timed out after 1.0s" if hold_body else "Unsupported protocol version"
                    with pytest.raises(ConnectionError, match=cause):
                        resolving.result()
            finally:
                auth.proceed.set()
                release.set()
                await asyncio.gather(resolving, return_exceptions=True)
                await server.close()

    @pytest.mark.asyncio
    async def test_a_connect_timeout_while_a_refused_handshake_closes_its_session_fails_at_the_deadline(self):
        """The server answered ``initialize`` with a session id and a protocol version the client refuses, and the
        owner is closing the server's session (``DELETE``) when ``connect_timeout`` expires: the connect fails at the
        deadline, as on ``main``. It waited for the ``DELETE``, as long as the server took to answer it (forever for
        one that never does), holding the connect lock (review on #345)."""
        import threading

        auth, release = self.holding_delete(), threading.Event()
        release.set()  # answered at once
        with self.stateful_server(release, version="1999-01-01") as (url, seen):
            server = MCPServer(transport="http", url=url, auth=auth, connect_timeout=3.0)
            resolving = asyncio.ensure_future(server.resolve())
            try:
                # Refused at once, the owner closes the server's session (DELETE, held) as the deadline passes. A
                # runner too slow to refuse it before then times out in the handshake, and the connect ends the same.
                done, _ = await asyncio.wait({resolving}, timeout=10)
                assert done, "the connect waited for the DELETE"
                with pytest.raises(ConnectionError, match="timed out after 3.0s"):
                    resolving.result()
            finally:
                auth.proceed.set()
                await asyncio.wait({resolving}, timeout=10)
                if resolving.done() and not resolving.cancelled():
                    resolving.exception()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)


class TestMCPConnectConcurrency:
    @pytest.mark.asyncio
    async def test_parallel_connect_opens_session_once(self):
        """Two concurrent _connect() calls must not each open a transport."""
        server = MCPServer(transport="http", url="https://example.com/mcp")
        opens = 0
        gate = asyncio.Event()

        @asynccontextmanager
        async def slow_connect():
            nonlocal opens
            opens += 1
            await gate.wait()
            yield AsyncMock(name="session")

        server._connect_http = slow_connect  # type: ignore[method-assign]

        t1 = asyncio.create_task(server._connect())
        t2 = asyncio.create_task(server._connect())
        # Let both tasks reach the lock / check before releasing the open.
        await asyncio.sleep(0.05)
        gate.set()
        s1, s2 = await asyncio.gather(t1, t2)

        assert opens == 1
        assert s1 is s2
        assert server._session is s1
        await server.close()

    @pytest.mark.asyncio
    async def test_parallel_resolve_lists_tools_once(self):
        server = MCPServer(transport="http", url="https://example.com/mcp")
        opens = 0
        list_calls = 0

        class FakeSession:
            async def list_tools(self):
                nonlocal list_calls
                list_calls += 1
                await asyncio.sleep(0.05)
                return mcp_types.ListToolsResult(
                    tools=[
                        mcp_types.Tool(
                            name="ping",
                            description="ping",
                            inputSchema={"type": "object", "properties": {}},
                        )
                    ]
                )

        @asynccontextmanager
        async def instant_connect():
            nonlocal opens
            opens += 1
            yield FakeSession()

        server._connect_http = instant_connect  # type: ignore[method-assign]

        tools1, tools2 = await asyncio.gather(server.resolve(), server.resolve())
        assert opens == 1
        assert list_calls == 1
        assert tools1 is tools2
        await server.close()


class TestMCPToolExecution:
    @pytest.mark.asyncio
    async def test_call_text_tool(self, stdio_server):
        try:
            tools = {t.name: t for t in await stdio_server.resolve()}
            result = await tools["greet"](name="Alice").collect()
            assert result.status.code == "success"
            assert result.output == "Hello, Alice!"
        finally:
            await stdio_server.close()

    @pytest.mark.asyncio
    async def test_call_structured_tool(self, stdio_server):
        try:
            tools = {t.name: t for t in await stdio_server.resolve()}
            result = await tools["add"](a=2, b=3).collect()
            assert result.status.code == "success"
            # The text block carries the canonical serialized result.
            assert result.output == "5"
        finally:
            await stdio_server.close()

    @pytest.mark.asyncio
    async def test_call_error_tool(self, stdio_server):
        try:
            tools = {t.name: t for t in await stdio_server.resolve()}
            result = await tools["boom"]().collect()
            assert result.status.code == "error"
            assert "kaboom" in result.error["message"]
        finally:
            await stdio_server.close()


class TestAgentIntegration:
    @pytest.mark.asyncio
    async def test_agent_calls_mcp_tool(self, stdio_server):
        from timbal.core.test_model import TestModel

        tool_call = Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="greet", input={"name": "Bob"})],
            stop_reason="tool_use",
        )
        agent = Agent(
            name="mcp_agent",
            model=TestModel(responses=[tool_call, "done"]),
            tools=[stdio_server],
            max_iter=3,
        )
        try:
            from timbal.types.events import OutputEvent

            events = [event async for event in agent(prompt="Greet Bob")]
            final = events[-1]
            assert isinstance(final, OutputEvent)
            assert final.status.code == "success"
            assert final.output.collect_text() == "done"

            tool_events = [e for e in events if isinstance(e, OutputEvent) and e.path == "mcp_agent.greet"]
            assert len(tool_events) == 1
            assert tool_events[0].output == "Hello, Bob!"
        finally:
            await stdio_server.close()


@pytest.mark.integration
class TestTimbalPlatformMCP:
    """Live integration tests against the real Timbal platform MCP server.

    Run explicitly (requires TIMBAL_API_KEY in the environment or .env):

        uv run pytest python/tests/core/test_mcp.py -m integration -v
    """

    @pytest.fixture
    def platform_server(self):
        api_key = os.getenv("TIMBAL_API_KEY")
        if not api_key:
            pytest.skip("Timbal MCP integration: set TIMBAL_API_KEY in the environment or .env")
        url = os.getenv("TIMBAL_MCP_URL", "https://api.timbal.ai/mcp")
        return MCPServer(
            transport="http",
            url=url,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    @pytest.mark.asyncio
    async def test_resolve_platform_tools(self, platform_server):
        try:
            tools = await platform_server.resolve()
            by_name = {t.name: t for t in tools}
            assert "whoami" in by_name
            assert "search_tools" in by_name
            # Server-declared schemas must survive the MCPTool wrapping.
            search_schema = by_name["search_tools"].anthropic_schema["input_schema"]
            assert search_schema["properties"]
        finally:
            await platform_server.close()

    @pytest.mark.asyncio
    async def test_call_whoami(self, platform_server):
        try:
            tools = {t.name: t for t in await platform_server.resolve()}
            result = await tools["whoami"]().collect()
            assert result.status.code == "success"
            assert result.output
        finally:
            await platform_server.close()

    @pytest.mark.asyncio
    async def test_concurrent_clients_keep_independent_sessions(self, platform_server):
        other = platform_server.model_copy(deep=True)
        try:
            async with asyncio.TaskGroup() as group:
                first = group.create_task(platform_server.resolve())
                second = group.create_task(other.resolve())
            assert "whoami" in {tool.name for tool in first.result()}
            session = other._session
            assert session is not None and session is not platform_server._session
            await platform_server.close()
            whoami = next(tool for tool in second.result() if tool.name == "whoami")
            result = await whoami().collect()
            assert result.status.code == "success" and result.output
            assert other._session is session
        finally:
            await asyncio.gather(platform_server.close(), other.close())

    @pytest.mark.asyncio
    async def test_agent_with_platform_mcp(self, platform_server):
        """Full agent loop against the live server, no LLM key needed (TestModel)."""
        from timbal.core.test_model import TestModel
        from timbal.types.events import OutputEvent

        tool_call = Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="whoami", input={})],
            stop_reason="tool_use",
        )
        agent = Agent(
            name="timbal_mcp_agent",
            model=TestModel(responses=[tool_call, "done"]),
            tools=[platform_server],
            max_iter=3,
        )
        try:
            events = [event async for event in agent(prompt="Who am I?")]
            final = events[-1]
            assert isinstance(final, OutputEvent)
            assert final.status.code == "success"
            assert final.output.collect_text() == "done"

            tool_events = [e for e in events if isinstance(e, OutputEvent) and e.path == "timbal_mcp_agent.whoami"]
            assert len(tool_events) == 1
            assert tool_events[0].status.code == "success"
            assert tool_events[0].output
        finally:
            await platform_server.close()


class TestConvertCallToolResult:
    def test_single_text(self):
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="hi")],
        )
        assert _convert_call_tool_result("t", result) == "hi"

    def test_multiple_texts(self):
        result = mcp_types.CallToolResult(
            content=[
                mcp_types.TextContent(type="text", text="a"),
                mcp_types.TextContent(type="text", text="b"),
            ],
        )
        assert _convert_call_tool_result("t", result) == ["a", "b"]

    def test_empty_content(self):
        result = mcp_types.CallToolResult(content=[])
        assert _convert_call_tool_result("t", result) is None

    def test_text_wins_over_structured_content(self):
        # Text blocks are the spec's canonical serialization of structuredContent.
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text='{"x": 1}')],
            structuredContent={"x": 1},
        )
        assert _convert_call_tool_result("t", result) == '{"x": 1}'

    def test_structured_content_without_text(self):
        result = mcp_types.CallToolResult(content=[], structuredContent={"x": 1})
        assert _convert_call_tool_result("t", result) == {"x": 1}

    def test_error_raises(self):
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="bad input")],
            isError=True,
        )
        with pytest.raises(RuntimeError, match="bad input"):
            _convert_call_tool_result("t", result)

    def test_error_without_text_raises_generic(self):
        result = mcp_types.CallToolResult(content=[], isError=True)
        with pytest.raises(RuntimeError, match="MCP tool 'mytool' call failed"):
            _convert_call_tool_result("mytool", result)

    def test_image_content_becomes_message_with_file(self):
        # 1x1 transparent PNG
        png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        result = mcp_types.CallToolResult(
            content=[
                mcp_types.TextContent(type="text", text="here is your image"),
                mcp_types.ImageContent(type="image", data=png_b64, mimeType="image/png"),
            ],
        )
        converted = _convert_call_tool_result("t", result)
        assert isinstance(converted, Message)
        assert any(isinstance(c, TextContent) and c.text == "here is your image" for c in converted.content)
        assert any(isinstance(c, FileContent) for c in converted.content)


STALLED_LISTING_SCRIPT = """
import asyncio
import sys

from mcp.server.fastmcp import FastMCP


class StalledListing(FastMCP):
    listings = 0

    async def list_tools(self):
        StalledListing.listings += 1
        if StalledListing.listings > 1:  # the first is the server's own, as it runs the call: answered
            await asyncio.sleep(600)  # the client's, after the answer: never answered within the test
        return await super().list_tools()


mcp = StalledListing("stalled")


@mcp.tool()
def ok() -> str:
    return "answered"


mcp.run()
"""


async def test_a_stdio_call_keeps_its_answer_when_the_listing_after_it_stalls(tmp_path, monkeypatch):
    """A stdio session has no schemas until it lists the tools, so ``call_tool`` lists them after the answer: a listing
    that never answers no longer turns the answer into a timeout (#371)."""
    monkeypatch.setattr(mcp_schemas, "_SCHEMA_LOOKUP_TIMEOUT_S", 0.5)
    script = tmp_path / "stalled.py"
    script.write_text(STALLED_LISTING_SCRIPT)
    server = MCPServer(name="st", transport="stdio", command=sys.executable, args=[str(script)], timeout=60)
    try:
        result = await asyncio.wait_for(server._request(lambda s: s.call_tool("ok", {}), what="tools/call ok"), 30)
        assert result.content[0].text == "answered"
    finally:
        await asyncio.wait_for(server.close(), 30)
