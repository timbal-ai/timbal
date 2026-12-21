"""What the model sees and what a paused turn keeps while tools change between steps."""

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.core.tool_set import ToolSet
from timbal.errors import PauseRequired
from timbal.state import set_call_id, set_parent_call_id, set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider as Memory
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent
from timbal.types.message import Message


@pytest.fixture(autouse=True)
def isolated_context():
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)
    yield
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)


def request(name):
    return Message(role="assistant", content=[ToolUseContent(id="id", name=name, input={})], stop_reason="tool_use")


@pytest.mark.parametrize(
    ("mode", "expected"), [("client", ["search_tools"]), ("dispatch", ["search_tools", "call_tool"]), ("off", ["work"])]
)
async def test_second_catalog_introduces_deferred_tool(mode, expected):
    calls, resolutions = [], []
    first = Tool(name="work", handler=lambda: calls.append("first") or "ok")
    second = Tool(name="work", handler=lambda: calls.append("second") or "ok", defer_loading=True)

    class Changing(ToolSet):
        async def resolve(self):
            resolutions.append(len(resolutions))
            return [first if len(resolutions) == 1 else second]

    bot = Agent(
        name="bot",
        model=TestModel(responses=[request("work"), "done"]),
        tools=[Changing()],
        tool_search=mode,
        tracing_provider=Memory,
    )
    out = await bot(prompt="go").collect()
    assert out.status.code == "success" and out.output.collect_text() == "done"
    spans = Memory._storage[out.run_id].get_path("bot.llm")
    assert [[t["name"] if isinstance(t, dict) else t.name for t in s.input["tools"]] for s in spans] == [
        ["work"],
        expected,
    ]
    assert len(resolutions) == 2 and calls == ["first"]


async def test_pause_during_search_setup_records_current_provider():
    calls = []
    tool = Tool(name="work", handler=lambda: calls.append("work") or "ok", requires_approval=True, defer_loading=True)

    class Provider(ToolSet):
        route: str

        async def resolve(self):
            return [tool]

    provider = Provider(route="first")
    bot = Agent(
        name="bot",
        model=TestModel(responses=[request("work"), "done"]),
        tools=[provider],
        tool_search="client",
        tracing_provider=Memory,
    )
    parked = [e async for e in bot(prompt="go")]
    (card,) = [e for e in parked if isinstance(e, ApprovalEvent)]
    initial = Memory._storage[card.run_id][parked[-1].call_id].metadata["paused_calls"]

    async def pause(*_args):
        # Repeat a child's pause before the new step has an execution index.
        raise PauseRequired(parked[-1])

    provider.route = "second"
    _, _, _, providers = await bot._resolve_step_tools(0)
    bot._plan_tool_search = pause
    set_run_context(None)
    out = await bot(prompt="", parent_id=card.run_id, resume={card.approval_id: True}).collect()
    assert out.status.reason == "approval_required" and not calls
    record = Memory._storage[out.run_id][out.call_id].metadata["paused_calls"]
    assert record["bindings"] != initial["bindings"]
    assert record["bindings"] == {"id": f"tool@{providers[id(tool)]}"}


def test_reused_tool_follows_its_owner_and_name():
    tool = Tool(name="lookup", handler=lambda: "found")
    for parent, name in [("one", "lookup"), ("one", "lookup"), ("two", "lookup"), ("two", "find")]:
        tool.name = name
        tool.nest(parent)
        assert tool._path == f"{parent}.{name}"
