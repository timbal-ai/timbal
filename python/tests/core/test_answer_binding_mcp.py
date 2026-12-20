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


@pytest.fixture
async def legacy_project(servers, monkeypatch):
    import hashlib
    import json

    from timbal.core import approval as approval_gate

    caller = "alice"
    monkeypatch.setattr(
        "timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://project", {"Authorization": caller})
    )
    monkeypatch.setattr(
        MCPServer,
        "_new_project_server",
        lambda _self, _url, headers: servers[0 if headers["Authorization"] == "alice" else 1].model_copy(),
    )
    service = MCPServer(transport="http", service="api", approval="all")
    configured = ("mcp", None, "http", "api", None, None, (), [], [], None)
    digest = hashlib.sha256(json.dumps(configured, separators=(",", ":")).encode()).hexdigest()[:16]

    async def park(tool="delete_thing", recorded="legacy"):
        nonlocal caller
        fresh()
        agent = bot(service, call(tool, item="x"))
        # Write the parent as the released SDK did, including the id on its approval span and waiting_on card.
        with monkeypatch.context() as legacy:
            old_identity = configured if recorded == "legacy" else (*configured, "other")
            legacy.setattr(MCPServer, "_provider_identity", lambda _self: old_identity)
            legacy.setattr(approval_gate, "_call_bindings", lambda *_: None)
            events, parked = await collect(agent, prompt="go")
        (approval,) = [e for e in events if isinstance(e, ApprovalEvent)]
        _, root = memory_of(parked)
        record = root.metadata["paused_calls"]
        (call_id,) = record["bindings"]
        assert record["waiting_on"][call_id] == [approval.approval_id]
        if recorded == "legacy":
            assert record["bindings"][call_id] == f"tool@{digest}"
        caller = "bob"
        return parked, approval

    wire_calls = []
    begin_call = MCPServer._begin_call

    def observe(server, name):
        wire_calls.append(name)
        return begin_call(server, name)

    monkeypatch.setattr(MCPServer, "_begin_call", observe)
    try:
        yield service, park, wire_calls
    finally:
        await service.close()
        for server in servers:
            await server.close()


@pytest.mark.parametrize(
    "recorded,policy,expects_card",
    [
        ("legacy", "destructive", True),
        ("legacy", None, False),
        ("legacy", lambda _tool, args: args["item"] == "x", True),
        ("legacy", lambda _tool, args: args["item"] != "x", False),
        ("another_server", "destructive", False),
    ],
    ids=["gated", "ungated", "policy-requires-approval", "policy-skips-approval", "different-server"],
)
async def test_legacy_project_call_requires_explicit_approval_on_the_current_route(
    legacy_project, monkeypatch, recorded, policy, expects_card
):
    """Resume a pending call whose original approval predates endpoint and credential binding."""
    from timbal.core.runnable import Runnable

    async def unexpected_grant(*_args):
        pytest.fail("A legacy route's replay looked up a session grant")

    service, park, wire_calls = legacy_project
    parked, approval = await park(recorded=recorded)
    service.approval = policy
    monkeypatch.setattr(Runnable, "_find_approval_grant", staticmethod(unexpected_grant))
    agent = Agent(
        name="bot",
        model=TestModel(responses=["done"]),
        tools=[service],
        approval_reviewer=lambda _request: "approve",
        tracing_provider=InMemoryTracingProvider,
    )
    fresh(parked.run_id)
    events, out = await collect(agent, prompt="go", resume={approval.approval_id: True})
    memory, _ = memory_of(out)
    assert wire_calls == []
    if recorded == "another_server":
        assert any("this call was made for" in r for r in results(memory))
    elif expects_card:
        assert out.status.reason == "approval_required" and not results(memory)
        (replacement,) = [event for event in events if isinstance(event, ApprovalEvent)]
        assert replacement.approval_id != approval.approval_id
        fresh(out.run_id)
        events, out = await collect(agent, prompt="go", resume={})
        (again,) = [event for event in events if isinstance(event, ApprovalEvent)]
        assert again.approval_id == replacement.approval_id and wire_calls == []
        if policy == "destructive":
            # The gate can also disappear after the operator has seen the replacement card.
            service.approval = None
            fresh(out.run_id)
            _, refused = await collect(bot(service), prompt="go", resume={replacement.approval_id: True})
            assert any("call was not run" in result for result in results(memory_of(refused)[0]))
            assert wire_calls == []
            service.approval = policy
        fresh(out.run_id)
        _, out = await collect(agent, prompt="go", resume={replacement.approval_id: True})
        memory, _ = memory_of(out)
        assert out.status.code == "success" and "deleted x on b" in results(memory)
        assert wire_calls == ["delete_thing"]
    else:
        assert any("call was not run" in r for r in results(memory))
        if policy is None:
            fresh()
            _, new_call = await collect(bot(service, call("delete_thing", item="x")), prompt="go")
            assert "deleted x on b" in results(memory_of(new_call)[0])
            assert wire_calls == ["delete_thing"]


async def test_reapproved_project_call_can_resume_a_followup_question(legacy_project):
    service, park, wire_calls = legacy_project
    parked, old_card = await park("swap")
    fresh(parked.run_id)
    events, pending = await collect(bot(service), prompt="go", resume={old_card.approval_id: True})
    (approval,) = [event for event in events if isinstance(event, ApprovalEvent)]
    assert wire_calls == []

    fresh(pending.run_id)
    events, pending = await collect(bot(service), prompt="go", resume={approval.approval_id: True})
    (question,) = [event for event in events if isinstance(event, InteractionEvent)]
    assert pending.status.reason == "input_required" and wire_calls == ["swap"]

    # The call is now bound to the approved caller and follows the current policy.
    service.approval = None
    fresh(pending.run_id)
    _, out = await collect(bot(service), prompt="go", resume={question.interaction_id: {"confirm": True}})
    assert out.status.code == "success" and "swapped x on b: accept" in results(memory_of(out)[0])
    assert wire_calls == ["swap", "swap"]


@pytest.mark.parametrize("rotate", [False, True])
async def test_a_project_tools_session_grant_holds_for_the_caller_it_was_given_under(servers, monkeypatch, rotate):
    """The same caller can use a grant after a verified refresh. A different caller must ask again."""
    from .test_approval_grants import REMEMBER, _calling

    credentials = {"Authorization": "alice"}
    monkeypatch.setattr(
        "timbal.platform.utils._resolve_url_and_headers", lambda *_: ("https://project", credentials.copy())
    )
    monkeypatch.setattr(MCPServer, "_new_project_server", lambda *_: servers[0].model_copy())

    def verified(_url, headers):
        return {"alice": "a", "alice-new": "a", "bob": "b"}[headers["Authorization"]]

    service = MCPServer(
        transport="http", service="api", approval="destructive", project_principal=verified if rotate else None
    )

    async def turn(caller, parent_id=None, **kwargs):
        credentials["Authorization"] = caller
        fresh(parent_id)
        agent = Agent(
            name="bot",
            model=_calling("delete_thing", item="x"),
            tools=[service],
            tracing_provider=InMemoryTracingProvider,
        )
        events, out = await collect(agent, prompt="go", **kwargs)
        return [e for e in events if isinstance(e, ApprovalEvent)], out

    try:
        (card,), parked = await turn("alice")
        assert card.grantable and card.grant_key.startswith("bot.delete_thing@")
        cards, remembered = await turn("alice", parked.run_id, resume={card.approval_id: REMEMBER})
        assert not cards and remembered.usage.get("approvals:remembered") == 1

        cards, granted = await turn("alice-new" if rotate else "alice", remembered.run_id)
        assert not cards and granted.status.code == "success" and granted.usage.get("approvals:granted") == 1
        assert "deleted x on a" in results(memory_of(granted)[0])

        (again,), asked = await turn("bob", granted.run_id)
        assert asked.status.reason == "approval_required" and not asked.usage.get("approvals:granted")
        assert again.grant_key != card.grant_key and again.grant_key.startswith("bot.delete_thing@")
    finally:
        await service.close()
        for server in servers:
            await server.close()
