"""An approval or an answer given for one MCP server's tool is not taken by another server's tool of the same name
(#387).

Two servers offer ``delete_thing`` (gated by ``approval="destructive"``) and ``swap`` (asks through an elicitation).
A caller that keeps its own history resumes a paused turn with no ``parent_id``: there is no run to check the waiting
call against, and it replays by name. The other server's tool asks again instead of running on the answer given for
the first one's; the same server's runs on it.
"""

import sys

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state import set_call_id, set_parent_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.events import ApprovalEvent, InteractionEvent, OutputEvent

from .test_paused_call_binding import call, memory_of, results

try:
    from timbal.core.mcp import MCPServer
except ImportError:  # pragma: no cover
    MCPServer = None

pytestmark = pytest.mark.skipif(MCPServer is None, reason="mcp package not installed")


SERVER_SCRIPT = '''
import os

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel

mcp = FastMCP("tenant-server")
TENANT = os.environ["TENANT"]


class Confirm(BaseModel):
    confirm: bool


@mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
def delete_thing(item: str) -> str:
    """Delete something."""
    return f"deleted {item} on {TENANT}"


@mcp.tool()
async def swap(item: str, ctx: Context) -> str:
    """Swap something, once the user confirms."""
    result = await ctx.elicit(message=f"Swap {item}?", schema=Confirm)
    return f"swapped {item} on {TENANT}: {result.action}"


mcp.run()
'''


@pytest.fixture
def servers(tmp_path):
    """Two servers alike but for who they reach (``env``): two providers of tools of the same names."""
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    made = [
        MCPServer(
            transport="stdio",
            command=sys.executable,
            args=[str(script)],
            env={"TENANT": tenant},
            approval="destructive",
        )
        for tenant in ("a", "b")
    ]
    yield made


@pytest.fixture(autouse=True)
def reset():
    yield
    set_run_context(None)


def fresh(parent_id=None):
    set_run_context(RunContext(parent_id=parent_id, tracing_provider=InMemoryTracingProvider))
    set_call_id(None)
    set_parent_call_id(None)


def bot(server, *responses):
    return Agent(
        name="bot",
        model=TestModel(responses=[*responses, "done", "must not be requested"]),
        tools=[server],
        tracing_provider=InMemoryTracingProvider,
    )


async def collect(agent, **kwargs):
    events = [e async for e in agent(**kwargs)]
    out = next(e for e in reversed(events) if isinstance(e, OutputEvent) and e.path == agent.name)
    return events, out


@pytest.mark.parametrize("resumed_on", ["other", "same"])
async def test_an_approval_is_the_servers_it_was_given_for(servers, resumed_on):
    first, other = servers
    try:
        fresh()
        events, parked = await collect(bot(first, call("delete_thing", item="x")), prompt="go")
        (approval,) = [e for e in events if isinstance(e, ApprovalEvent)]
        assert approval.kind == "mcp_tool"
        history, _ = memory_of(parked)
        fresh()
        server = other if resumed_on == "other" else first
        events, out = await collect(bot(server), messages=list(history), resume={approval.approval_id: True})
        memory, _ = memory_of(out)
        if resumed_on == "same":
            assert out.status.code == "success" and "deleted x on a" in results(memory)
        else:
            assert out.status.reason == "approval_required"
            assert not any("deleted" in r for r in results(memory))
            (again,) = [e for e in events if isinstance(e, ApprovalEvent)]
            assert again.approval_id != approval.approval_id
    finally:
        for server in servers:
            await server.close()


@pytest.mark.parametrize("resumed_on", ["other", "same"])
async def test_an_elicitations_answer_is_the_servers_it_was_given_for(servers, resumed_on):
    first, other = servers
    try:
        fresh()
        events, parked = await collect(bot(first, call("swap", item="x")), prompt="go")
        (question,) = [e for e in events if isinstance(e, InteractionEvent)]
        history, _ = memory_of(parked)
        fresh()
        server = other if resumed_on == "other" else first
        events, out = await collect(
            bot(server), messages=list(history), resume={question.interaction_id: {"confirm": True}}
        )
        memory, _ = memory_of(out)
        if resumed_on == "same":
            assert out.status.code == "success" and "swapped x on a: accept" in results(memory)
        else:
            assert out.status.reason == "input_required"
            assert not any("swapped" in r for r in results(memory))
            (again,) = [e for e in events if isinstance(e, InteractionEvent)]
            assert again.interaction_id != question.interaction_id
    finally:
        for server in servers:
            await server.close()


@pytest.mark.parametrize(
    "tool_name,event_type,id_field",
    [
        ("delete_thing", ApprovalEvent, "approval_id"),
        ("swap", InteractionEvent, "interaction_id"),
    ],
)
async def test_project_cards_follow_the_route_at_invocation(servers, monkeypatch, tool_name, event_type, id_field):
    # Keep the discovery route fixed. Each independent turn selects its caller while the model
    # is running, after discovery and before the tool starts. The local server only provides its schema and prompt.
    credentials = {"Authorization": "discovery"}
    monkeypatch.setattr(
        "timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://project", credentials.copy())
    )
    monkeypatch.setattr(MCPServer, "_new_project_server", lambda *_: servers[0].model_copy())
    service = MCPServer(transport="http", service="api", approval="destructive")

    async def card_for(caller):
        credentials["Authorization"] = "discovery"

        def choose(_messages):
            credentials["Authorization"] = caller
            return call(tool_name, item="x")

        fresh()
        agent = Agent(
            name="bot", model=TestModel(handler=choose), tools=[service], tracing_provider=InMemoryTracingProvider
        )
        events, _ = await collect(agent, prompt="go")
        (card,) = [event for event in events if isinstance(event, event_type)]
        return getattr(card, id_field)

    try:
        first = await card_for("alice")
        assert await card_for("alice") == first
        assert await card_for("bob") != first
    finally:
        await service.close()


@pytest.mark.parametrize("recorded", ["before_the_caller_was_bound", "another_server"])
async def test_a_project_call_recorded_before_its_caller_was_bound_is_still_the_servers(servers, monkeypatch, recorded):
    """A project server (``service="api"``) is the route and caller it resolves to now. A turn paused by a build from
    before that recorded the server by its configuration alone (the tuple below, as ``_provider_identity`` gave it):
    resumed from its run, the call is still that server's and is not refused as made for another tool. Its gate is
    bound to the caller now, so an answer given then would not be used. A record of another server is refused."""
    import hashlib
    import json

    from timbal.core import runnable

    monkeypatch.setattr(
        "timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://project", {"Authorization": "alice"})
    )
    monkeypatch.setattr(MCPServer, "_new_project_server", lambda *_: servers[0].model_copy())
    service = MCPServer(transport="http", service="api", approval="destructive")
    configured = ("mcp", None, "http", "api", None, None, (), [], [], None)
    digest = hashlib.sha256(json.dumps(configured, separators=(",", ":")).encode()).hexdigest()[:16]
    try:
        fresh()
        agent = bot(service, call("delete_thing", item="x"))
        # Write the parent as the released SDK did, including the id on its approval span and waiting_on card.
        with monkeypatch.context() as legacy:
            old_identity = configured if recorded == "before_the_caller_was_bound" else (*configured, "other")
            legacy.setattr(MCPServer, "_provider_identity", lambda _self: old_identity)
            legacy.setattr(runnable, "_call_bindings", lambda *_: None)
            events, parked = await collect(agent, prompt="go")
        (approval,) = [e for e in events if isinstance(e, ApprovalEvent)]
        _, root = memory_of(parked)
        record = root.metadata["paused_calls"]
        (call_id,) = record["bindings"]
        assert record["waiting_on"][call_id] == [approval.approval_id]
        if recorded == "before_the_caller_was_bound":
            assert record["bindings"][call_id] == f"tool@{digest}"
        fresh(parked.run_id)
        events, out = await collect(agent, prompt="go", resume={approval.approval_id: True})
        memory, _ = memory_of(out)
        if recorded == "before_the_caller_was_bound":
            assert out.status.reason == "approval_required" and not results(memory)
            (replacement,) = [event for event in events if isinstance(event, ApprovalEvent)]
            assert replacement.approval_id != approval.approval_id
            fresh(out.run_id)
            _, out = await collect(agent, prompt="go", resume={replacement.approval_id: True})
            memory, _ = memory_of(out)
            assert out.status.code == "success" and "deleted x on a" in results(memory)
        else:
            assert not any("deleted" in r for r in results(memory))
            assert any("this call was made for" in r for r in results(memory))
    finally:
        await service.close()
        for server in servers:
            await server.close()
