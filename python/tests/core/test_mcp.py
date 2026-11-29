import asyncio
import contextlib
import os
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from timbal import Agent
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
    async def test_a_changed_credential_gets_a_new_connection(self, platform):
        from timbal.core.test_model import TestModel
        from timbal.state import set_call_id, set_parent_call_id, set_run_context

        opened, credential = platform
        service = MCPServer(transport="http", service="api")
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
        from timbal.core import mcp as mcp_module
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
        monkeypatch.setattr(mcp_module, "_RUN_END_CLOSE_S", 0.2)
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
        own = MCPServer._close_own_session_at_home

        async def held(self, loop, pid):  # (a platform server's takes no lock: held here instead)
            holding.set()
            await free.wait()
            return await own(self, loop, pid)

        monkeypatch.setattr(MCPServer, "_close_own_session_at_home", held)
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
        thread = threading.Thread(target=loop.run_forever, daemon=True)  # a stuck loop never holds the process
        thread.start()

        async def cancel_the_rest():  # every task still pending there, cancelled and awaited on its loop
            others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in others:
                task.cancel()
            await asyncio.gather(*others, return_exceptions=True)

        def stop():
            try:
                if loop.is_running():
                    asyncio.run_coroutine_threadsafe(cancel_the_rest(), loop).result(10)
            finally:  # stopped whatever that left (a task that would not end: a broken change under test)
                if not loop.is_closed():
                    loop.call_soon_threadsafe(loop.stop)
                    thread.join(10)
                    if not thread.is_alive():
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
            assert server._session is None and server._owner_task is None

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

    def test_a_lock_a_closed_loop_held_is_forgotten(self, monkeypatch):
        """The loop listing the tools closed while ``resolve()`` waited in ``auth.prepare()``, its task never ended:
        the tools lock it held would never be let go of. close() from another loop takes the home over with fresh
        locks and closes, instead of waiting for it forever (#332)."""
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
        assert server._tools_cache is None and server._session is None
        self.collect_closed_loops_tasks(held)

    def test_a_handshake_a_closed_loop_left_does_not_hold_the_next_connection(self, monkeypatch):
        """The loop opening the session closed during its handshake, its tasks never ended: the session lock it held
        would never be let go of, so a listing on another loop takes the home over with fresh locks and connects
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
        assert owner.done() and server._session is None and server._owner_task is None and server._home is None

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

    def test_a_tools_lock_waiter_whose_loop_closed_holds_nothing_up(self, monkeypatch):
        """A listing on loop A waits for the tools lock; the listing ahead of it lets go of the lock, which wakes it, and
        A closes before it runs again: the lock is free, its queue holds a waiter that finished. A listing on another
        loop takes the closed home over with fresh locks and answers (#349: it raised "is bound to a different event
        loop", the lock bound to A by the waiter)."""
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

    def test_a_call_while_close_takes_over_a_closed_home_runs_on_closes_loop(self, monkeypatch):
        """The session's loop closed with the session open. close() on another loop takes the home over (under the
        home lock, its session forgotten) while a call arrives on a third loop: the call waits for that lock, then,
        close() still at home, is handed to close()'s loop, where it opens a session of its own, which close() then
        closes, leaving nothing (#340: forgetting the closed loop's session references was a check and then a write,
        and a handshake another thread published between the two lost its owner reference). close() is held at home
        until the call is done: let go of sooner, the home is free and the call takes it on its own loop, which is
        right too but another case."""
        import threading

        from timbal.core import mcp as mcp_module

        opened = []
        TestCallsFromAnotherLoop.fake_session(monkeypatch, opened)

        class Watched:
            """``_HOME_LOCK``, noting when a thread waits for it."""

            def __init__(self):
                self.lock, self.waiting = threading.Lock(), threading.Event()

            def __enter__(self):
                if not self.lock.acquire(blocking=False):
                    self.waiting.set()
                    self.lock.acquire()
                return self

            def __exit__(self, *exc_info):
                self.lock.release()

        watched, taking_over = Watched(), threading.Event()
        take_over = MCPServer._take_over_home

        def take_over_slowly(self, gone):
            if not taking_over.is_set():  # close() holds the lock until the call waits for it
                taking_over.set()
                assert watched.waiting.wait(10)
            take_over(self, gone)

        called = threading.Event()
        close_here = MCPServer._close_session_here

        async def close_once_called(self):  # close() stays at home until the call it was handed is done
            assert await asyncio.get_running_loop().run_in_executor(None, called.wait, 10)
            await close_here(self)

        server = MCPServer(transport="stdio", command="unused")
        where = TestCallsFromAnotherLoop.where
        gone, close_gone = TestCallsFromAnotherLoop.own_loop()
        asyncio.run_coroutine_threadsafe(server._request(where, what="tools/call"), gone).result(10)
        close_gone()  # with its session open: its owner task stays pending for good
        monkeypatch.setattr(mcp_module, "_HOME_LOCK", watched)
        monkeypatch.setattr(MCPServer, "_take_over_home", take_over_slowly)
        monkeypatch.setattr(MCPServer, "_close_session_here", close_once_called)
        (closer, close_closer), (caller, close_caller) = (
            TestCallsFromAnotherLoop.own_loop(),
            TestCallsFromAnotherLoop.own_loop(),
        )
        try:
            closing = asyncio.run_coroutine_threadsafe(server.close(), closer)
            assert taking_over.wait(10)
            calling = asyncio.run_coroutine_threadsafe(server._request(where, what="tools/call"), caller)
            calling.add_done_callback(lambda _future: called.set())
            ran_on, session = calling.result(10)
            closing.result(10)
            assert ran_on is closer and session is opened[1][0] and opened[1][1] is closer and len(opened) == 2
            assert server._session is None and server._owner_task is None and server._home is None
        finally:
            close_closer()
            close_caller()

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
        monkeypatch.setattr(mcp_module, "_RUN_CONNECTION_IDLE_S", 0.2)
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
        from timbal.core import mcp as mcp_module
        from timbal.core.mcp import _RunConnection

        monkeypatch.setattr(mcp_module, "_RUN_CONNECTION_IDLE_S", 0.2)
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

    def test_a_call_on_another_loop_using_this_session_is_asked(self, monkeypatch):
        """The tools were resolved, and the session opened, on a loop running in another thread; the tool is called on
        this loop and its request goes out on that session, whose callbacks run on that loop. The question reaches
        the call (it was answered ``cancel`` when only the calls of the callback's loop counted; review on #334)."""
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
            self.assert_asked(asyncio.run(asyncio.wait_for(ask().collect(), 10)))
        finally:
            asyncio.run_coroutine_threadsafe(server.close(), loop).result(10)
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()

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
            assert "stateless" in str(call.abort.exception())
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


class TestCallsFromAnotherLoop:
    """A standalone server's session belongs to the loop that opened it (its owner task, its streams). A request made
    on another loop runs on the session's loop, awaited where it was made (#340): used from the caller's loop, the
    session's streams were driven from the wrong thread, and a call worked only by luck."""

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

    def test_a_call_from_another_loop_runs_on_the_sessions_loop(self, monkeypatch):
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            ran_on, session = asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            assert ran_on is owner_loop and session is opened[0][0] and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_call_cut_where_it_was_made_is_cut_on_the_sessions_loop(self, monkeypatch):
        """The caller is cancelled while its request waits on the session's loop: the request is cancelled there too,
        and nothing of it is left running."""
        import threading

        opened, started, outcome = [], threading.Event(), []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def waits(_session):
            outcome.append(asyncio.get_running_loop())
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                outcome.append("cancelled")
                raise

        async def cut():
            calling = asyncio.ensure_future(server._request(waits, what="tools/call"))
            await asyncio.get_running_loop().run_in_executor(None, started.wait, 10)
            calling.cancel()
            with pytest.raises(asyncio.CancelledError):
                await calling

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            asyncio.run(asyncio.wait_for(cut(), 10))
            asyncio.run_coroutine_threadsafe(until(lambda: "cancelled" in outcome, 10), owner_loop).result(15)
            assert outcome == [owner_loop, "cancelled"]
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_session_another_loop_opens_while_the_call_prepares_gets_the_call(self, monkeypatch):
        """The call waits in ``auth.prepare()`` (a token fetch) and another loop opens the session meanwhile: the call
        still runs on that loop, checked again once connected (it ran on the caller's loop, on the other loop's
        session)."""
        import threading

        import httpx

        opened, entered, release = [], threading.Event(), threading.Event()
        self.fake_session(monkeypatch, opened)

        prepares = []

        class Auth(httpx.Auth):
            async def prepare(self):
                prepares.append(asyncio.get_running_loop())
                if not entered.is_set():
                    entered.set()
                    await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)

        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())

        async def call_while_another_loop_connects():
            calling = asyncio.ensure_future(server._request(self.where, what="tools/call"))
            await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(server._connect(), owner_loop))
            release.set()
            return await asyncio.wait_for(calling, 10)

        try:
            ran_on, session = asyncio.run(asyncio.wait_for(call_while_another_loop_connects(), 20))
            assert ran_on is owner_loop and session is opened[0][0] and len(opened) == 1
            assert len(prepares) == 1 and prepares[0] is not owner_loop  # once, on the caller's loop (review of #346)
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            release.set()
            stop()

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

    def test_a_call_during_another_loops_first_handshake_waits_on_that_loop(self, monkeypatch):
        """A call made while another loop opens the session (its handshake under way, no session published yet) is
        run on that loop and waits for the session there (review of #346: it waited for the opener's lock from its
        own thread, and the opener's release woke it from the wrong one, which asyncio's debug mode refuses). The
        caller runs on a loop of its own thread: a regression leaves its task never woken, which no cancel ends."""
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
        caller_loop, close_caller = self.own_loop()
        owner_loop.set_debug(True)
        caller_loop.set_debug(True)
        server = MCPServer(transport="stdio", command="unused")

        async def call_while_it_opens():
            first = asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop)
            )
            await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
            second = asyncio.ensure_future(server._request(self.where, what="tools/call"))
            await until(lambda: server._lock is not None and server._lock._waiters)  # (asyncio's own record)
            release.set()
            return await asyncio.gather(first, second)

        try:
            answers = asyncio.run_coroutine_threadsafe(call_while_it_opens(), caller_loop).result(15)
            assert answers == [(owner_loop, opened[0][0])] * 2 and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            release.set()
            close_caller()
            stop()

    def test_a_tools_refresh_from_another_loop_takes_the_lock_on_the_sessions_loop(self, monkeypatch):
        """``resolve()`` from another loop than the session's runs its whole refresh there, the tool-cache lock
        included: a close() on the session's loop waiting for that lock is woken on its own loop (review of #346: the
        refresh held the lock on the caller's loop and woke the close from the wrong thread, which then hung)."""
        import threading
        from types import SimpleNamespace

        listing, go = threading.Event(), threading.Event()

        class Session:
            async def list_tools(self):
                listing.set()
                await asyncio.get_running_loop().run_in_executor(None, go.wait, 10)
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            ready.set_result(Session())
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        owner_loop.set_debug(True)
        server = MCPServer(transport="stdio", command="unused")

        async def refresh_while_it_closes():
            resolving = asyncio.ensure_future(server.resolve())
            await asyncio.get_running_loop().run_in_executor(None, listing.wait, 10)
            closing = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(server.close(), owner_loop))
            await until(lambda: server._tools_lock is not None and server._tools_lock._waiters)  # close() waits
            go.set()
            assert await asyncio.wait_for(resolving, 10) == []
            await asyncio.wait_for(closing, 10)

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            asyncio.run(asyncio.wait_for(refresh_while_it_closes(), 20), debug=True)
            assert server._session is None and server._owner_task is None
        finally:
            go.set()
            stop()

    def test_a_result_reached_there_survives_its_loop_stopping_right_after(self, monkeypatch):
        """The request answers on the session's loop and that loop stops in the very step the request's work ends:
        the caller still gets the answer (review of #346: the outcome reached the caller in a callback that loop never
        ran, and the caller took it for a lost connection, which a retry would have run twice)."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, close = self.own_loop()
        send = MCPServer._send

        async def send_then_stop(self, *args, **kwargs):
            result = await send(self, *args, **kwargs)
            if asyncio.get_running_loop() is owner_loop:
                owner_loop.stop()  # takes effect once this step is over: nothing more runs there
            return result

        monkeypatch.setattr(MCPServer, "_send", send_then_stop)
        server = MCPServer(transport="stdio", command="unused")
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            ran_on, session = asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            assert ran_on is owner_loop and session is opened[0][0]
        finally:
            close()

    def test_loops_that_find_the_home_closed_take_it_over_once(self, monkeypatch):
        """The session's loop closed with the session open; two calls on two other loops find it so at once. One takes
        the home over (its session forgotten, fresh locks) while the other waits for it, then runs its call on the
        first's loop: one new session, which close() there closes (review of #346: the second caller's forget erased
        the session the first had just published, and its owner outlived close() on both loops)."""
        import threading

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)

        class Watched:
            """``_HOME_LOCK``, noting when a thread waits for it."""

            def __init__(self):
                self.lock, self.waiting = threading.Lock(), threading.Event()

            def __enter__(self):
                if not self.lock.acquire(blocking=False):
                    self.waiting.set()
                    self.lock.acquire()
                return self

            def __exit__(self, *exc_info):
                self.lock.release()

        watched, paused = Watched(), []
        take_over = MCPServer._take_over_home

        def take_over_slowly(self, gone):
            if not paused:  # the first to take it over holds the lock until the other caller waits for it
                paused.append(True)
                assert watched.waiting.wait(10)
            take_over(self, gone)

        monkeypatch.setattr(mcp_module, "_HOME_LOCK", watched)
        monkeypatch.setattr(MCPServer, "_take_over_home", take_over_slowly)
        server = MCPServer(transport="stdio", command="unused")
        gone, close_gone = self.own_loop()
        asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), gone).result(10)
        close_gone()  # with its session open: the owner task stays pending for good
        loops = [self.own_loop(), self.own_loop()]
        try:
            calls = [
                asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), loop)
                for loop, _ in loops
            ]
            answers = [call.result(10) for call in calls]
            home = answers[0][0]
            assert answers == [(home, opened[1][0])] * 2 and len(opened) == 2 and opened[1][1] is home
            asyncio.run_coroutine_threadsafe(server.close(), home).result(10)
            assert server._session is None and server._owner_task is None and server._home is None
        finally:
            for _, close in loops:
                close()

    @pytest.mark.parametrize("how", ["tools/call", "resolve()"])
    def test_the_auths_prepare_runs_once_on_the_callers_loop(self, monkeypatch, how):
        """The auth's ``prepare()`` runs on the loop of the call, not on the session's, and once: it may await what
        belongs to the caller's loop (review of #346: a token refresh awaiting a future of the caller's loop failed
        with "attached to a different loop")."""
        from types import SimpleNamespace

        import httpx

        opened, prepared = [], []

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            opened.append(Session())
            ready.set_result(opened[-1])
            await closed.wait()

        class Auth(httpx.Auth):
            async def prepare(self):
                prepared.append(asyncio.get_running_loop())

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())

        async def call():
            if how == "resolve()":
                assert await server.resolve() == []
            else:
                await server._request(self.where, what="tools/call")
            return asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            here = asyncio.run(asyncio.wait_for(call(), 10))
            assert prepared == [here] and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    @pytest.mark.parametrize("when", ["as it is handed", "right after it is handed"])
    def test_a_home_that_closes_as_the_call_is_handed_to_it_is_taken_over(self, monkeypatch, when):
        """The session's loop closes between the check that it runs and the hand-off, or right after the hand-off,
        before it ran the work: nothing of the call ran there, so it runs on the caller's loop, which takes the home
        over, and the work handed to the closed loop is closed, never left unawaited (review of #346: "Event loop is
        closed" reached the caller, with a coroutine never awaited)."""
        import gc
        import threading
        import warnings

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop = asyncio.new_event_loop()
        thread = threading.Thread(target=owner_loop.run_forever, daemon=True)
        thread.start()
        server = MCPServer(transport="stdio", command="unused")
        handing = mcp_module._hand_to

        def stop_owner():
            if owner_loop.is_running():
                owner_loop.call_soon_threadsafe(owner_loop.stop)
            thread.join(10)

        def closes_around(loop, start):
            if loop is not owner_loop:
                return handing(loop, start)
            stop_owner()  # it no longer runs anything
            if when == "as it is handed":
                owner_loop.close()  # closed with the session open: the hand-off fails
                return handing(loop, start)
            handing(loop, start)  # queued, never run:
            owner_loop.close()  # closed with the hand-off in it

        async def call_and_close():
            answer = await asyncio.wait_for(server._request(self.where, what="tools/call"), 10)
            await server.close()
            return answer, asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            monkeypatch.setattr(mcp_module, "_hand_to", closes_around)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                (ran_on, session), here = asyncio.run(call_and_close())
                gc.collect()
            assert ran_on is here and session is opened[1][0] and len(opened) == 2
            assert not [w for w in caught if "never awaited" in str(w.message)]
        finally:
            stop_owner()
            if not owner_loop.is_closed():
                owner_loop.close()

    @pytest.mark.parametrize("home", ["let go of by its loop", "still held by its loop"])
    def test_work_handed_to_a_loop_that_stops_before_starting_it_is_withdrawn(self, monkeypatch, home):
        """The hand-off finds the session's loop running, and that loop stops before it starts the work: having closed
        the server first (the home let go of), or with its session still open. The work is withdrawn: it never runs
        there, also once that loop runs again. Let go of, it runs on the caller's loop, which finds the home free; still
        held, the call is refused like one made while that loop is paused (review of #346: the caller got
        ``ConnectionError``, and the work, still queued, ran there once that loop ran again)."""
        import threading

        from timbal.core import mcp as mcp_module

        opened, sent = [], []
        self.fake_session(monkeypatch, opened)
        monkeypatch.setattr(mcp_module, "_HANDOFF_POLL_S", 0.05)
        owner_loop = asyncio.new_event_loop()
        threads = [threading.Thread(target=owner_loop.run_forever, daemon=True)]
        threads[0].start()
        server = MCPServer(transport="stdio", command="unused")
        running, stopped = owner_loop.is_running, []

        def stop_owner():
            if owner_loop.is_running():
                owner_loop.call_soon_threadsafe(owner_loop.stop)
            threads[-1].join(10)

        def stops_once_looked_at():
            # Asked by the hand-off, from the caller's thread: it was running, then it closes the server (or not) and
            # stops, before the hand-off queues the work.
            if not stopped and threading.current_thread() is not threads[-1]:
                stopped.append(True)
                if home == "let go of by its loop":
                    asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
                stop_owner()
                return True
            return running()

        async def send(session):
            sent.append((asyncio.get_running_loop(), session))
            return asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            owner_loop.is_running = stops_once_looked_at

            async def call():
                try:
                    return await asyncio.wait_for(server._request(send, what="tools/call"), 10)
                finally:
                    if home == "let go of by its loop":
                        await asyncio.wait_for(server.close(), 10)

            if home == "let go of by its loop":
                assert asyncio.run(call()) is not owner_loop and len(opened) == 2  # ran here, on a session of its own
            else:
                with pytest.raises(RuntimeError, match="not running"):
                    asyncio.run(call())
            assert stopped and not [loop for loop, _ in sent if loop is owner_loop]
            del owner_loop.is_running
            threads.append(threading.Thread(target=owner_loop.run_forever, daemon=True))
            threads[-1].start()  # it runs again, with the work it was handed still queued
            for _ in range(5):
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner_loop).result(10)
            assert not [loop for loop, _ in sent if loop is owner_loop], "the withdrawn work ran there"
            if home == "still held by its loop":
                asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
                assert len(opened) == 1
        finally:
            with contextlib.suppress(AttributeError):
                del owner_loop.is_running
            stop_owner()
            if not owner_loop.is_closed():
                owner_loop.close()

    def test_work_whose_loop_stops_as_it_starts_it_never_begins_there(self, monkeypatch):
        """The session's loop makes the handed work's task and stops before that task's first step, its session still
        open. The work is withdrawn before it begins: once that loop runs again, its task does nothing, and the call is
        refused like one made while that loop is paused (review of #346)."""
        import threading

        from timbal.core import mcp as mcp_module

        opened, sent = [], []
        self.fake_session(monkeypatch, opened)
        monkeypatch.setattr(mcp_module, "_HANDOFF_POLL_S", 0.05)
        owner_loop = asyncio.new_event_loop()
        threads = [threading.Thread(target=owner_loop.run_forever, daemon=True)]
        threads[0].start()
        server = MCPServer(transport="stdio", command="unused")
        handing = mcp_module._hand_to

        def stops_as_it_starts(loop, start):
            def start_then_stop():
                start()  # its task is made, its first step queued for the loop's next round,
                loop.stop()  # which does not come before the stop

            handing(loop, start_then_stop if loop is owner_loop else start)

        async def send(_session):
            sent.append(asyncio.get_running_loop())
            return "sent"

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            monkeypatch.setattr(mcp_module, "_hand_to", stops_as_it_starts)
            with pytest.raises(RuntimeError, match="not running"):
                asyncio.run(asyncio.wait_for(server._request(send, what="tools/call"), 10))
            threads[0].join(10)
            threads.append(threading.Thread(target=owner_loop.run_forever, daemon=True))
            threads[-1].start()  # it runs again, the withdrawn work's task first
            for _ in range(5):
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner_loop).result(10)
            assert sent == [], "the withdrawn work ran there"
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
            assert len(opened) == 1
        finally:
            if owner_loop.is_running():
                owner_loop.call_soon_threadsafe(owner_loop.stop)
            threads[-1].join(10)
            owner_loop.close()

    def test_work_cancelled_there_before_it_begins_is_a_lost_connection(self, monkeypatch):
        """The handed work's task is cancelled on the session's loop before its first step (a loop shutting down
        cancels every task, then runs on while its executor shuts down), and that loop runs on. The caller is told the
        connection was lost, as for work cancelled once begun, instead of waiting until that loop stops; the work never
        runs there (review of #346: the caller waited, as long as that loop ran)."""
        from timbal.core import mcp as mcp_module

        opened, sent = [], []
        self.fake_session(monkeypatch, opened)
        monkeypatch.setattr(mcp_module, "_HANDOFF_POLL_S", 0.05)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        handing = mcp_module._hand_to

        def cancelled_as_it_starts(loop, start):
            def start_then_cancel():
                start()
                start.func.__self__.task.cancel()  # its task, cancelled before its first step

            handing(loop, start_then_cancel if loop is owner_loop else start)

        async def send(_session):
            sent.append(asyncio.get_running_loop())
            return "sent"

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            monkeypatch.setattr(mcp_module, "_hand_to", cancelled_as_it_starts)
            with pytest.raises(ConnectionError, match="connection lost"):
                asyncio.run(asyncio.wait_for(server._request(send, what="tools/call"), 5))
            assert owner_loop.is_running() and sent == [] and len(opened) == 1
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_dead_calls_cleanup_never_waits_for_a_home_lock_its_thread_holds(self, monkeypatch):
        """A call left in flight on a loop that closed without cancelling it, its home since taken over: the garbage
        collector closes its coroutine whenever an allocation sets it off, on whatever thread, also one that holds
        ``_HOME_LOCK`` (taken around every entry and exit). Its cleanup does not wait for that lock (review of the
        home loop: a plain lock deadlocked that thread, and with it every MCP server of the process)."""
        import gc
        import sys
        import threading

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        monkeypatch.setattr(mcp_module, "_HOME_LOCK", mcp_module._HOME_LOCK)  # put back after the test
        mcp_module._new_home_lock()  # a lock of the module's own kind, this test's alone
        server = MCPServer(transport="stdio", command="unused")
        gone, close_gone = self.own_loop()
        started = threading.Event()

        async def never(_session):
            started.set()
            await asyncio.Event().wait()

        async def quick(_session):
            return "answered"

        def collect_holding_the_lock():
            hook, sys.unraisablehook = sys.unraisablehook, lambda _report: None
            try:
                with mcp_module._HOME_LOCK:
                    gc.collect()
            finally:
                sys.unraisablehook = hook

        enabled = gc.isenabled()
        gc.disable()  # the dead call is closed by the collection below, not by one an allocation sets off earlier
        try:
            gone.call_soon_threadsafe(lambda: asyncio.ensure_future(server._request(never, what="tools/call")))
            assert started.wait(10)
            close_gone()  # without cancelling it: the call stays where it waits, at its home

            async def on_another_loop():
                assert await server._request(quick, what="tools/call") == "answered"  # the closed home taken over
                await server.close()

            asyncio.run(asyncio.wait_for(on_another_loop(), 10))
            collecting = threading.Thread(target=collect_holding_the_lock, daemon=True)
            collecting.start()
            collecting.join(10)
            assert not collecting.is_alive()  # (one stuck holds this test's lock only)
        finally:
            if enabled:
                gc.enable()

    @pytest.mark.parametrize("closed_between", [True, False], ids=["closed between", "not closed between"])
    @pytest.mark.parametrize("calls", ["tools/call", "resolve()"])
    def test_two_runs_in_a_row_each_making_calls_at_once(self, monkeypatch, closed_between, calls):
        """Two ``asyncio.run()`` in a row, each with two calls at once on a fresh connection, the second waiting for
        the first's handshake (contending for the session lock): the second run works as the first. An asyncio lock
        contended once is bound to that loop for good, and the next run's contention raised "is bound to a different
        event loop", on main too (review of the home loop; #349); the locks are made anew when the home moves. Two
        ``resolve()`` at once contend for the tools lock the same way."""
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

    @pytest.mark.parametrize("first", ["a call", "close()"])
    def test_a_forked_childs_copy_of_the_parents_home_is_taken_over(self, monkeypatch, first):
        """In a forked child the server still names the parent's loop as its home: a copy no thread runs, where a
        handed call would wait forever (its own timeout runs at the home), and whose owner close() would take for a
        live session of another loop. The child's first call, or close(), takes that home over, as a closed loop's,
        and a call opens a session of its own (review of the home loop). The fork is simulated: the process id the
        home was claimed in no longer matches."""
        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def in_the_child():
            if first == "close()":
                await server.close()
            answer = await server._request(self.where, what="tools/call")
            await server.close()
            return answer, asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), owner_loop).result(10)
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # as in a forked child
            (ran_on, session), here = asyncio.run(asyncio.wait_for(in_the_child(), 10))
            assert ran_on is here and session is opened[1][0] and len(opened) == 2
        finally:
            stop()

    def test_a_home_that_closed_after_it_was_chosen_is_taken_over(self, monkeypatch):
        """The home loop closes after a call chose it and before the hand-off looks at it (another thread closed it
        meanwhile): the call takes the home over and runs on its own loop, instead of being refused as if that loop
        were only paused (Bugbot on #346)."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, close = self.own_loop()
        server = MCPServer(transport="stdio", command="unused")

        async def call_on_a_closed_home():
            answer = await server._run_at_home(
                owner_loop,
                lambda: server._send(self.where, what="tools/call", idempotent=False, call=None, timeout=10),
                what="tools/call",
            )
            await server.close()
            return answer, asyncio.get_running_loop()

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            close()  # with its session open, after the call chose it
            (ran_on, session), here = asyncio.run(asyncio.wait_for(call_on_a_closed_home(), 10))
            assert ran_on is here and session is opened[1][0] and len(opened) == 2
        finally:
            close()

    @pytest.mark.parametrize("then", ["let go, still running", "paused", "closed"])
    def test_a_refresh_finds_the_home_anew_after_its_auths_prepare(self, monkeypatch, then):
        """``resolve()`` from another loop waits in ``auth.prepare()`` while the home changes: its loop closes the
        server and goes on running, or closes it and pauses (an ``asyncio.Runner`` between two ``run()`` calls), or
        closes. The refresh then finds the home anew instead of handing off to the loop it saw before the token
        fetch: free or closed, it is taken here, and the session opened here (Bugbot on #346: it was refused as if
        that loop still held the session, or, that loop still running, reopened the session there)."""
        import threading
        from types import SimpleNamespace

        import httpx

        opened, preparing, release, done = [], threading.Event(), threading.Event(), threading.Event()
        connected = threading.Event()

        class Session:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            opened.append((Session(), asyncio.get_running_loop()))
            ready.set_result(opened[-1][0])
            await closed.wait()

        class Auth(httpx.Auth):
            async def prepare(self):
                if threading.current_thread() is threading.main_thread() and not preparing.is_set():
                    preparing.set()  # the refresh from the other loop
                    await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())

        def home_thread():
            if then == "let go, still running":
                loop = asyncio.new_event_loop()
                running = threading.Thread(target=loop.run_forever, daemon=True)
                running.start()
                try:
                    asyncio.run_coroutine_threadsafe(server._connect(), loop).result(10)
                    connected.set()
                    assert preparing.wait(10)
                    asyncio.run_coroutine_threadsafe(server.close(), loop).result(10)  # it goes on running
                    release.set()
                    assert done.wait(10)
                finally:
                    loop.call_soon_threadsafe(loop.stop)
                    running.join(10)
                    loop.close()
            elif then == "paused":
                with asyncio.Runner() as runner:
                    runner.run(server._connect())
                    connected.set()
                    assert preparing.wait(10)
                    runner.run(server.close())  # nothing of the server left on it, and the Runner pauses
                    release.set()
                    assert done.wait(10)  # paused until the refresh is over
            else:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(server._connect())
                connected.set()
                assert preparing.wait(10)
                loop.close()  # with the session open: the home's loop closed
                release.set()

        homes = threading.Thread(target=home_thread, daemon=True)

        async def refresh():
            homes.start()
            assert await asyncio.get_running_loop().run_in_executor(None, connected.wait, 10)  # its home is that loop
            return await asyncio.wait_for(server.resolve(), 10), asyncio.get_running_loop()

        try:
            tools, here = asyncio.run(refresh())
            assert tools == [] and opened[-1][1] is here and len(opened) == 2
        finally:
            release.set()
            done.set()
            homes.join(10)

    def test_an_old_owners_late_callback_leaves_the_new_session_alone(self, monkeypatch):
        """The session's owner ends by itself (its transport died) on its loop, which hands the home back, then is
        slow in the callback that forgets that session (here: in its log line). Another loop takes the home and
        publishes a session of its own meanwhile. When the old callback goes on, it forgets nothing of the new one
        (review of #346: it erased the new session's references, and its owner outlived close())."""
        import threading

        from timbal.core import mcp as mcp_module

        opened, logging_it, go_on = [], threading.Event(), threading.Event()
        dies = {}

        async def run_session(_self, ready, closed):
            session = object()
            loop = asyncio.get_running_loop()
            opened.append((session, loop, asyncio.current_task()))
            ready.set_result(session)
            if not dies:  # the first one's transport dies once the test says so
                dies["now"] = asyncio.Event()
                await dies["now"].wait()
                return
            await closed.wait()

        class SlowLog:
            def __init__(self, real):
                self.real = real

            def warning(self, event, **fields):
                if event.startswith("MCP session ended unexpectedly"):
                    logging_it.set()
                    assert go_on.wait(10)  # the old loop's callback is held here
                return self.real.warning(event, **fields)

            def __getattr__(self, name):
                return getattr(self.real, name)

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        monkeypatch.setattr(mcp_module, "logger", SlowLog(mcp_module.logger))
        server = MCPServer(transport="stdio", command="unused")
        old_loop, close_old = self.own_loop()
        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), old_loop).result(10)
            old_loop.call_soon_threadsafe(dies["now"].set)
            assert logging_it.wait(10)  # its owner has ended; its callback is in its log line

            async def on_another_loop():
                answer = await server._request(self.where, what="tools/call")
                go_on.set()
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asyncio.sleep(0), old_loop))  # it went on
                alive = server._session is opened[1][0] and server._session_task is opened[1][2]
                await server.close()
                return answer, alive, asyncio.get_running_loop()

            (ran_on, session), alive, here = asyncio.run(asyncio.wait_for(on_another_loop(), 10))
            assert ran_on is here and session is opened[1][0] and alive
            assert opened[1][2].done() and server._session is None and server._owner_task is None
        finally:
            go_on.set()
            close_old()

    def test_a_forked_child_on_the_parents_own_loop_takes_the_home_over(self, monkeypatch):
        """A real fork between two ``asyncio.Runner.run()`` calls keeps the very loop object in the child: the home is
        that loop, and the child would use the parent's session. The process id is checked first, so the child takes
        the home over and opens a session of its own (review of #346). The fork is simulated: the process id the home
        was claimed in no longer matches."""
        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:
            parent_ran_on, parent_session = runner.run(server._request(self.where, what="tools/call"))
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # as in the forked child
            ran_on, session = runner.run(server._request(self.where, what="tools/call"))
            assert ran_on is parent_ran_on and session is not parent_session and session is opened[1][0]
            runner.run(server.close())

    def test_a_home_let_go_of_as_the_hand_off_looks_is_taken_over(self, monkeypatch):
        """The hand-off finds that the loop holds the home, then that loop closes the server and closes before the
        hand-off reads whether it runs: the work runs on the caller's loop, which finds the home free, instead of being
        refused as if that loop were paused (review of #346)."""
        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, close = self.own_loop()
        server = MCPServer(transport="stdio", command="unused")
        holds, checks = MCPServer._holds_home, []

        def holds_then_lets_go(self, loop):
            held = holds(self, loop)
            if held and not checks:  # the first check: right after it, the home's loop lets go and closes
                checks.append(True)
                asyncio.run_coroutine_threadsafe(self.close(), loop).result(10)
                close()
            return held

        monkeypatch.setattr(MCPServer, "_holds_home", holds_then_lets_go)
        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)

            async def call_and_close():
                answer = await asyncio.wait_for(server._request(self.where, what="tools/call"), 10)
                await server.close()
                return answer, asyncio.get_running_loop()

            (ran_on, session), here = asyncio.run(call_and_close())
            assert checks and ran_on is here and session is opened[1][0] and len(opened) == 2
        finally:
            close()

    def test_a_late_callback_between_two_looks_at_the_session_breaks_nothing(self, monkeypatch):
        """The old loop's late callback forgets the dead session just as the new home's connect looks at it, between
        two reads of the same field: the connect reads each field once, so it opens a session of its own instead of
        failing on the one that went (review of #346: ``AttributeError: 'NoneType' object has no attribute 'done'``)."""
        import threading

        from timbal.core import mcp as mcp_module

        opened, dies, logging_it, go_on, forgot = [], {}, threading.Event(), threading.Event(), threading.Event()

        async def run_session(_self, ready, closed):
            opened.append(object())
            ready.set_result(opened[-1])
            if not dies:
                dies["now"] = asyncio.Event()
                await dies["now"].wait()
                return
            await closed.wait()

        class SlowLog:
            def __init__(self, real):
                self.real = real

            def warning(self, event, **fields):
                if event.startswith("MCP session ended unexpectedly"):
                    logging_it.set()
                    assert go_on.wait(10)
                return self.real.warning(event, **fields)

            def __getattr__(self, name):
                return getattr(self.real, name)

        caller, reads = [], []

        class Raced(MCPServer):
            def __getattr__(self, name):
                value = super().__getattr__(name)
                if name == "_session_task" and caller and threading.current_thread() is caller[0] and value is not None:
                    reads.append(value)
                    if len(reads) == 1:  # the new home's first look: the late callback goes on now
                        go_on.set()
                        assert forgot.wait(10)
                return value

            def _forget_session(self, owner=None):
                super()._forget_session(owner)
                if not caller or threading.current_thread() is not caller[0]:
                    forgot.set()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        monkeypatch.setattr(mcp_module, "logger", SlowLog(mcp_module.logger))
        server = Raced(transport="stdio", command="unused")
        old_loop, close_old = self.own_loop()

        async def on_another_loop():
            caller.append(threading.current_thread())
            try:
                return await asyncio.wait_for(server._request(lambda session: asyncio.sleep(0, session), what="x"), 10)
            finally:
                caller.clear()
                go_on.set()
                await server.close()

        try:
            asyncio.run_coroutine_threadsafe(server._request(self.where, what="tools/call"), old_loop).result(10)
            old_loop.call_soon_threadsafe(dies["now"].set)
            assert logging_it.wait(10)
            assert asyncio.run(on_another_loop()) is opened[1] and reads
        finally:
            go_on.set()
            close_old()

    def test_a_parents_handshake_left_on_a_forked_loop_does_not_replace_the_childs_session(self, monkeypatch):
        """A fork keeps the loop a parent's handshake was left on (an ``asyncio.Runner`` forked between two ``run()``
        calls). The child takes the home over and opens a session of its own; when the parent's handshake then ends
        in the child, it is not published over the child's session: its opener is told the connection was taken over,
        and close() closes the child's session (review of #346: the parent's replaced it, and the child's owner
        outlived close()). The fork is simulated: the process id the home was claimed in no longer matches."""
        from timbal.core import mcp as mcp_module

        opened, gates = [], {}

        async def run_session(_self, ready, closed):
            opened.append((object(), asyncio.current_task()))
            if len(opened) == 1:
                gates["parent"] = asyncio.Event()
                await gates["parent"].wait()  # the parent's handshake is under way at the fork
            ready.set_result(opened[-1][0])
            await closed.wait()

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:

            async def start_the_parents():
                parents = asyncio.ensure_future(server._request(self.where, what="tools/call"))
                await until(lambda: opened)
                return parents

            parents = runner.run(start_the_parents())  # left in its handshake between two run() calls
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child

            async def in_the_child():
                ran_on, session = await asyncio.wait_for(server._request(self.where, what="tools/call"), 10)
                assert session is opened[1][0]
                gates["parent"].set()
                with pytest.raises(ConnectionError, match="taken over"):
                    await asyncio.wait_for(parents, 10)
                assert server._session is opened[1][0] and server._session_task is opened[1][1]
                await asyncio.wait_for(server.close(), 10)

            runner.run(in_the_child())
            assert opened[1][1].done() and server._session is None and server._owner_task is None

    def test_a_parents_call_left_on_a_forked_loop_leaves_the_childs_home_alone(self, monkeypatch):
        """A call of the parent is left at home on the loop a fork keeps (an ``asyncio.Runner`` forked between two
        ``run()`` calls), and the child takes the home over. When the parent's copy of that call ends in the child, it
        does not count itself out of the child's home: the child's own call is still counted there (review of #346:
        the count went one too low for good, and another loop could take the home while the child used it). The fork is
        simulated: the process id the home was claimed in no longer matches."""
        from timbal.core import mcp as mcp_module

        opened, gates = [], {}
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")

        async def waits(name):
            async def send(_session):
                await gates[name].wait()
                return name

            return send

        with asyncio.Runner() as runner:

            async def start_the_parents():
                gates["parent"] = asyncio.Event()
                parents = asyncio.ensure_future(server._request(await waits("parent"), what="tools/call"))
                await until(lambda: server._home_users == 1 and server._session is not None)
                return parents

            parents = runner.run(start_the_parents())  # left at home between two run() calls
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child

            async def in_the_child():
                gates["child"] = asyncio.Event()
                childs = asyncio.ensure_future(server._request(await waits("child"), what="tools/call"))
                await until(lambda: len(opened) == 2)  # the child took the home over and opened its own session
                gates["parent"].set()
                assert await asyncio.wait_for(parents, 10) == "parent"
                counted = server._home_users
                gates["child"].set()
                assert await asyncio.wait_for(childs, 10) == "child"
                return counted, server._home_users

            assert runner.run(in_the_child()) == (1, 0)
            runner.run(server.close())

    @pytest.mark.parametrize(
        "where",
        [
            "queued behind its handshake",
            "queued behind its handshake, the child's own under way",
            "in its auth's prepare()",
            "a tools listing behind its handshake",
            "a tools listing in its auth's prepare()",
        ],
    )
    def test_a_request_the_parent_began_is_never_sent_from_a_forked_child(self, monkeypatch, where):
        """A request of the parent's is left on the loop a fork keeps (an ``asyncio.Runner`` forked between two
        ``run()`` calls): waiting for the session lock behind the parent's handshake, or in its auth's ``prepare()``.
        The child takes the home over and opens a session of its own. When the parent's request goes on in the child,
        it is not sent from there: the parent sends it too, and a tool with side effects would run twice (review of
        #346: it went out on the child's session). Nor does it open a session there: woken while the child's own
        handshake is under way, it would replace it, and the child's call would fail. The fork is simulated: the
        process id no longer matches."""
        import contextvars
        from types import SimpleNamespace

        import httpx
        from timbal.core import mcp as mcp_module

        opened, sent, gates, records = [], [], {}, []

        class Session:
            def __init__(self):
                opened.append(self)

            async def list_tools(self):
                sent.append(("tools/list", self))
                return SimpleNamespace(tools=[])

        async def run_session(_self, ready, closed):
            session = Session()
            if len(opened) == 1 and not where.endswith("prepare()"):
                gates["handshake"] = asyncio.Event()
                await gates["handshake"].wait()  # the parent's handshake is under way at the fork
            elif len(opened) == 2 and where.endswith("the child's own under way"):
                gates["childs"] = asyncio.Event()
                await gates["childs"].wait()
            ready.set_result(session)
            await closed.wait()

        class Auth(httpx.Auth):
            async def prepare(self):
                if where.endswith("prepare()") and "prepare" not in gates:
                    gates["prepare"] = asyncio.Event()
                    await gates["prepare"].wait()  # the parent's first call is fetching a token at the fork

        def sending(name):
            async def send(session):
                sent.append((name, session))
                return name

            return send

        monkeypatch.setattr(MCPServer, "_run_session", run_session)
        server = MCPServer(transport="http", url="http://unused.test/mcp", auth=Auth())
        with asyncio.Runner() as runner:

            async def start_the_parents():
                if where == "a tools listing in its auth's prepare()":
                    first = asyncio.ensure_future(server.resolve())
                else:
                    record = mcp_module._InflightCall(
                        key=0,
                        tool_name="first",
                        path=None,
                        tool_call_id=None,
                        run_context=None,
                        ctx=contextvars.copy_context(),
                        abort=asyncio.get_running_loop().create_future(),
                    )
                    records.append(record)
                    request = server._request(sending("parent's first"), what="tools/call", call=record)
                    first = asyncio.ensure_future(request)
                if where.endswith("prepare()"):
                    await until(lambda: "prepare" in gates)
                    return [first]
                await until(lambda: opened)  # its handshake is under way, holding the session lock
                if where.startswith("queued behind its handshake"):
                    queued = asyncio.ensure_future(server._request(sending("parent's queued"), what="tools/call"))
                else:
                    queued = asyncio.ensure_future(server.resolve())
                await until(lambda: server._lock is not None and server._lock._waiters)
                return [first, queued]

            parents = runner.run(start_the_parents())  # left on the loop between two run() calls
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child

            async def in_the_child():
                calling = asyncio.ensure_future(server._request(sending("child's"), what="tools/call"))
                if where.endswith("the child's own under way"):
                    await until(lambda: "childs" in gates)  # the child's handshake is under way as the parent's go on
                else:
                    await asyncio.wait_for(asyncio.shield(calling), 10)
                childs_gate = gates.pop("childs", None)
                for gate in gates.values():
                    gate.set()
                outcomes = await asyncio.wait_for(asyncio.gather(*parents, return_exceptions=True), 10)
                if childs_gate is not None:
                    childs_gate.set()  # the child's handshake ends once the parent's requests are over
                childs = await asyncio.wait_for(calling, 10)
                await asyncio.wait_for(server.close(), 10)
                return childs, outcomes

            childs, outcomes = runner.run(in_the_child())
        assert childs == "child's"
        assert [name for name, _ in sent] == ["child's"], sent  # the parent's requests were never sent from here
        assert len(opened) == (1 if where.endswith("prepare()") else 2)  # nor opened a session there
        if where == "in its auth's prepare()":  # nor noted the parent's call on the child's session (elicitation)
            assert records[0].session is None
        assert all(isinstance(outcome, ConnectionError) for outcome in outcomes), outcomes

    def test_a_request_made_as_the_parents_loop_stops_is_not_sent_from_a_fork(self, monkeypatch):
        """The parent's call passes every check and makes its request's task in the last round of a ``Runner.run()``
        whose main coroutine returned right after starting it, so that task's first step comes after the fork, in the
        child. It is not sent from there: the check is that task's own first step (review of #346: the child sent it,
        and the parent too). The fork is simulated: the process id no longer matches."""
        from timbal.core import mcp as mcp_module

        opened, sent = [], []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")

        async def send(_session):
            sent.append(mcp_module._current_pid())
            return "sent"

        with asyncio.Runner() as runner:
            runner.run(server._connect())

            async def start_the_parents():
                return asyncio.ensure_future(server._request(send, what="tools/call"))  # returns at once

            parents = runner.run(start_the_parents())
            assert sent == [] and server._home_users == 1  # in _send, its request's task made and not yet begun
            parent = mcp_module._current_pid()
            monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child
            with pytest.raises(ConnectionError, match="forked"):
                runner.run(asyncio.wait_for(parents, 10))
            assert sent == []
            runner.run(server.close())

    @pytest.mark.parametrize("locked", ["nothing locked", "the hand-off's lock held"])
    def test_a_parents_call_waiting_on_another_threads_loop_ends_in_a_fork(self, monkeypatch, locked):
        """A ``Runner`` is forked between two ``run()`` calls while a parent's call waits, handed to the session's loop,
        which another thread runs. In the child no thread runs that loop, though its copy says it is running. The call
        notices it is in a fork and ends, instead of waiting for good (review of #346). It takes no lock that loop's
        thread may have held at the fork, which the child has no thread to let go of: here, the hand-off's own.
        Simulated: that loop's thread is held, and the process id patched."""
        import threading

        from timbal.core import mcp as mcp_module

        opened, sent, handoffs, stuck = [], [], [], []
        self.fake_session(monkeypatch, opened)
        monkeypatch.setattr(mcp_module, "_HANDOFF_POLL_S", 0.05)
        handing = mcp_module._hand_to

        def noting(loop, start):
            handoffs.append(start.func.__self__)
            handing(loop, start)

        monkeypatch.setattr(mcp_module, "_hand_to", noting)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        held, release = threading.Event(), threading.Event()

        async def send(_session):
            sent.append(mcp_module._current_pid())
            return "sent"

        def hold():
            held.set()
            release.wait(10)  # no thread runs it, as in the child

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            owner_loop.call_soon_threadsafe(hold)
            assert held.wait(10)
            with asyncio.Runner() as runner:

                async def start_the_parents():
                    parents = asyncio.ensure_future(server._request(send, what="tools/call"))
                    await asyncio.sleep(0.2)  # handed to the session's loop, and waiting
                    return parents

                parents = runner.run(start_the_parents())
                parent = mcp_module._current_pid()
                monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child
                lock = handoffs[0]._lock
                rescue = threading.Timer(5, lambda: (stuck.append(True), lock.release()))
                if locked == "the hand-off's lock held":
                    lock.acquire()  # held at the fork by the thread that ran that loop, which the child has not
                    rescue.start()  # (a caller that waits for it blocks its own loop: no wait_for ends that)
                try:
                    with pytest.raises(ConnectionError, match="forked"):
                        runner.run(asyncio.wait_for(parents, 5))
                finally:
                    rescue.cancel()
                assert not stuck, "the forked caller waited for the hand-off's lock"
                if locked == "the hand-off's lock held":
                    lock.release()
            release.set()
            for _ in range(5):  # the session's loop runs again, with the withdrawn work queued
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner_loop).result(10)
            assert sent == []
        finally:
            release.set()
            stop()

    def test_a_parents_handshake_taken_over_leaves_the_childs_session_id_alone(self, monkeypatch):
        """The parent's HTTP handshake is left on the loop a fork keeps, and ends in the child after the child opened a
        session of its own, with an answer that carries no session id. The child's session keeps its own id: it is not
        taken for a stateless one, whose server requests (elicitation, sampling) fail at once (review of #346: the old
        handshake wrote its session-id getter over the child's). The fork is simulated: the process id no longer
        matches."""
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from timbal.core import mcp as mcp_module

        initializing, release, deleted = threading.Event(), threading.Event(), []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            initializes = 0

            def log_message(self, *_):
                pass

            def _empty(self, status):
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                self._empty(405)

            def do_DELETE(self):
                deleted.append(self.headers.get("Mcp-Session-Id"))
                self._empty(200)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if body.get("method") != "initialize":
                    return self._empty(202)
                Handler.initializes += 1
                first = Handler.initializes == 1
                if first:  # the parent's: held past the fork, then answered with no session id
                    initializing.set()
                    release.wait(10)
                result = {
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "forked", "version": "0"},
                }
                out = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if not first:
                    self.send_header("Mcp-Session-Id", "the-childs")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        http_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        serving = threading.Thread(target=http_server.serve_forever, daemon=True)
        serving.start()
        server = MCPServer(transport="http", url=f"http://127.0.0.1:{http_server.server_address[1]}/mcp")
        try:
            with asyncio.Runner() as runner:

                async def start_the_parents():
                    parents = asyncio.ensure_future(server._request(self.where, what="tools/call"))
                    await asyncio.get_running_loop().run_in_executor(None, initializing.wait, 10)
                    return parents

                parents = runner.run(start_the_parents())  # left in its handshake between two run() calls
                parent = mcp_module._current_pid()
                monkeypatch.setattr(mcp_module, "_current_pid", lambda: parent + 1)  # the forked child

                async def in_the_child():
                    await asyncio.wait_for(server._request(self.where, what="tools/call"), 10)
                    release.set()
                    with pytest.raises(ConnectionError, match="taken over"):
                        await asyncio.wait_for(parents, 10)
                    ids = server._get_session_id(), server._stateless_http()
                    await asyncio.wait_for(server.close(), 10)
                    return ids

                assert runner.run(in_the_child()) == ("the-childs", False)
            assert deleted == ["the-childs"]
        finally:
            release.set()
            http_server.shutdown()
            http_server.server_close()

    @pytest.mark.parametrize("what", ["tools/call", "tools/list"])
    def test_a_handed_request_that_fails_there_leaves_no_unread_error_here(self, monkeypatch, what):
        """The request fails on the session's loop (the tool's error, a timeout, a lost connection): the caller gets
        that error, read from the hand-off's thread-safe future, and its copy on the caller's loop is read too, so
        asyncio reports nothing as never retrieved when that copy is collected (Bugbot on #346: it reported it once
        the cycle through the error's traceback was collected, on every failed call made from another loop)."""
        from timbal.core import mcp as mcp_module

        class Boom(Exception):
            pass

        opened, handed = [], []
        self.fake_session(monkeypatch, opened)
        wrap_future = asyncio.wrap_future

        def kept(future, **kwargs):
            handed.append(wrap_future(future, **kwargs))
            return handed[-1]

        monkeypatch.setattr(mcp_module.asyncio, "wrap_future", kept)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def fails_there(_session):
            raise Boom("the tool failed")

        async def call():
            with pytest.raises(Boom):
                await server._request(fails_there, what=what, idempotent=what == "tools/list")
            await asyncio.sleep(0)  # (callbacks of the copy run)
            assert len(handed) == 1 and handed[0].done()
            assert not handed[0]._log_traceback  # (asyncio's own mark: an exception set and never read)

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            asyncio.run(asyncio.wait_for(call(), 10))
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    @pytest.mark.parametrize("what", ["tools/call", "tools/list"])
    def test_a_handed_request_cancelled_by_its_loop_is_a_lost_connection(self, monkeypatch, what):
        """The session's loop shuts down (its tasks cancelled, then closed) with the request in it: the caller, cut by
        nobody, gets a lost connection, as for a dead transport (a ``CancelledError`` reached it, and its tool call
        ended as interrupted). Not asked again from here, ``tools/list`` neither: the session it would go to is the
        one going away. Nothing is logged for the closed loop."""
        import threading

        opened, started, logged = [], threading.Event(), []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")

        async def waits_there(_session):
            started.set()
            await asyncio.Event().wait()

        async def call_while_its_loop_shuts_down():
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _loop, context: logged.append(context.get("message")))
            calling = asyncio.ensure_future(server._request(waits_there, what=what, idempotent=what == "tools/list"))
            await loop.run_in_executor(None, started.wait, 10)
            await loop.run_in_executor(None, stop)  # cancels every task there, then closes it
            try:
                return await asyncio.wait_for(calling, 10)
            finally:
                await server.close()

        asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
        with pytest.raises(ConnectionError, match=f"connection lost during {what}"):
            asyncio.run(asyncio.wait_for(call_while_its_loop_shuts_down(), 20))
        assert len(opened) == 1 and not logged

    def test_a_result_its_loop_closed_before_handing_over_is_kept(self, monkeypatch):
        """The request finished on the session's loop, which then closed before the result reached the caller's loop:
        the caller still gets it (the tool ran; reported as a lost connection, it would be called again)."""
        import concurrent.futures

        from timbal.core import mcp as mcp_module

        opened = []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        server = MCPServer(transport="stdio", command="unused")
        pending = []

        def never_handed_over(future: concurrent.futures.Future):  # the caller's loop has not taken the result yet
            pending.append(future)
            return asyncio.get_running_loop().create_future()

        monkeypatch.setattr(mcp_module.asyncio, "wrap_future", never_handed_over)

        async def answers(_session):
            return "the tool ran"

        async def call_then_its_loop_closes():
            calling = asyncio.ensure_future(server._request(answers, what="tools/call"))
            await until(lambda: pending and pending[0].done(), 10)  # finished there
            await asyncio.get_running_loop().run_in_executor(None, stop)  # and its loop closes
            return await asyncio.wait_for(calling, 10)

        asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
        try:
            assert asyncio.run(asyncio.wait_for(call_then_its_loop_closes(), 20)) == "the tool ran"
        finally:
            stop()

    def test_a_handed_request_whose_loop_stops_is_a_lost_connection(self, monkeypatch):
        """The session's loop is an ``asyncio.Runner`` whose ``run()`` returns while the request is in it: nothing runs
        it until the Runner runs again, so the caller gets a lost connection at once instead of waiting past its
        timeout (or forever), as a call made while that loop was paused is refused."""
        import threading

        opened, started, outcome = [], threading.Event(), []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused", timeout=1)

        async def waits_there(_session):
            started.set()
            await asyncio.Event().wait()

        def caller():
            try:
                asyncio.run(asyncio.wait_for(server._request(waits_there, what="tools/call"), 15))
            except BaseException as error:  # noqa: BLE001 - the outcome is what the test checks
                outcome.append(error)

        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(server._connect(), 10))
            thread = threading.Thread(target=caller, daemon=True)

            async def until_handed():
                thread.start()
                await asyncio.get_running_loop().run_in_executor(None, started.wait, 10)

            runner.run(asyncio.wait_for(until_handed(), 10))  # returns: the Runner's loop stops with the request
            thread.join(10)
            assert len(outcome) == 1 and isinstance(outcome[0], ConnectionError), outcome
            assert "stopped with the request in it" in str(outcome[0])
            runner.run(asyncio.wait_for(server.close(), 10))

    def test_a_handed_request_whose_loop_closes_under_it_is_a_lost_connection_quietly(self, monkeypatch, caplog):
        """The session's loop stops and closes with the request still pending in it (its tasks never cancelled): the
        caller gets a lost connection, and cancelling a request on a closed loop is not attempted
        (``concurrent.futures`` logged "exception calling callback", the cancel reaching a closed loop)."""
        import logging
        import threading

        caplog.set_level(logging.ERROR, logger="concurrent.futures")
        opened, started, logged = [], threading.Event(), []
        self.fake_session(monkeypatch, opened)
        gone = asyncio.new_event_loop()
        thread = threading.Thread(target=gone.run_forever, daemon=True)
        thread.start()
        server = MCPServer(transport="stdio", command="unused")

        async def waits_there(_session):
            started.set()
            await asyncio.Event().wait()

        def close_it_under_the_request():
            gone.call_soon_threadsafe(gone.stop)
            thread.join(10)
            gone.close()

        async def call():
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _loop, context: logged.append(context.get("message")))
            calling = asyncio.ensure_future(server._request(waits_there, what="tools/call"))
            await loop.run_in_executor(None, started.wait, 10)
            await loop.run_in_executor(None, close_it_under_the_request)
            return await asyncio.wait_for(calling, 10)

        asyncio.run_coroutine_threadsafe(server._connect(), gone).result(10)
        with pytest.raises(ConnectionError, match="connection lost during tools/call"):
            asyncio.run(asyncio.wait_for(call(), 20))
        assert not logged, logged
        assert not [r for r in caplog.records if r.name == "concurrent.futures"], caplog.records

    def test_a_stateless_question_during_a_handed_call_fails_it_where_it_was_made(self, monkeypatch):
        """A stateless server asks a question during a call handed to the session's loop: the call fails at once on
        the caller's loop through its abort future, which the handed request never races there (it belongs to the
        caller's loop: raced from the session's, asyncio's debug check refused the cross-thread wake-up)."""
        opened, seen = [], []
        self.fake_session(monkeypatch, opened)
        owner_loop, stop = TestCloseOnAnotherLoop.owner_thread()
        owner_loop.set_debug(True)
        owner_loop.set_exception_handler(lambda _loop, context: seen.append(repr(context.get("exception"))))
        server = MCPServer(transport="stdio", command="unused")

        async def asks(session):  # the stateless callback, on the session's loop, then no answer
            server._abort_inflight_for_stateless(server._calls_on(session), "elicitation")
            await asyncio.Event().wait()

        async def call():
            loop = asyncio.get_running_loop()
            loop.set_debug(True)
            loop.set_exception_handler(lambda _loop, context: seen.append(repr(context.get("exception"))))
            record = server._begin_call("ask")
            try:
                await asyncio.wait_for(server._request(asks, what="tools/call", call=record), 10)
            finally:
                server._end_call(record)

        try:
            asyncio.run_coroutine_threadsafe(server._connect(), owner_loop).result(10)
            with pytest.raises(RuntimeError, match="stateless"):
                asyncio.run(asyncio.wait_for(call(), 20))
            assert not [message for message in seen if "Non-thread-safe" in message], seen
            asyncio.run_coroutine_threadsafe(server.close(), owner_loop).result(10)
        finally:
            stop()

    def test_a_call_to_a_session_whose_loop_is_paused_is_refused(self, monkeypatch):
        """The session's loop is an ``asyncio.Runner`` between two ``run()`` calls: nothing would run the request until
        it runs again, so the call is refused at once, saying so, instead of waiting."""
        opened = []
        self.fake_session(monkeypatch, opened)
        server = MCPServer(transport="stdio", command="unused")
        with asyncio.Runner() as runner:
            runner.run(asyncio.wait_for(server._connect(), 10))
            with pytest.raises(RuntimeError, match="not running"):
                asyncio.run(asyncio.wait_for(server._request(self.where, what="tools/call"), 10))
            runner.run(asyncio.wait_for(server.close(), 10))

    def test_a_call_to_a_session_whose_loop_closed_opens_its_own(self, monkeypatch):
        """The session's loop closed under it, its owner task never ended: the session went with it, so the call
        opens a session on its own loop (it used the dead one, and waited for an answer that never came)."""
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
    def stateful_server(release, hold=10, version=None):
        """``version``: the protocol version it answers with (by default the client's own)."""
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = {"initialize": threading.Event(), "deleted": []}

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
                release.wait(hold)  # its answer, with the session id, is held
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
                self.wfile.write(out)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/mcp", seen
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(10)

    @pytest.mark.asyncio
    async def test_a_cut_http_handshake_waits_no_longer_than_connect_timeout(self):
        """The server never answers ``initialize`` and the caller is cut: the cut connect waits for the answer no longer
        than what is left of ``connect_timeout``, then its owner is cancelled as on the timeout, and ``close()``
        returns. It waited for the answer for good, holding the connect lock (review on #345)."""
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
                assert time.monotonic() - started < 8  # the deadline, not the server's 60 s
            finally:
                release.set()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(server.close(), 10)

    @pytest.mark.asyncio
    async def test_an_http_handshake_cut_twice_is_still_stopped_at_its_deadline(self, monkeypatch):
        """As above, and the caller is cut again while the cut connect waits (as an anyio cancel scope does at every
        await): the owner is still stopped at the deadline, and ``close()`` returns. The second cut skipped the stop and
        the opener's bookkeeping, leaving an owner waiting for an answer that never comes, which close() could not
        end (review on #345)."""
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
                await asyncio.wait_for(asyncio.wait({owner}), 8)  # stopped at the deadline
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
