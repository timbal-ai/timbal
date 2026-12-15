"""2.8 compatibility for the agent policy used by SAP tools."""

import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.core.tool_set import ToolSet
from timbal.state import (
    RunContext,
    get_call_id,
    get_run_context,
    list_background_tasks,
    set_run_context,
    wait_for_background,
)
from timbal.tools import SAPBoundRead
from timbal.types.content import ToolUseContent
from timbal.types.message import Message


def request_tool(name: str) -> Message:
    return Message(
        role="assistant", content=[ToolUseContent(id="call", name=name, input={})], stop_reason="tool_use"
    )


@pytest.fixture(autouse=True)
def reset_context():
    set_run_context(None)
    yield
    set_run_context(None)


@pytest.mark.parametrize("policy,allowed", [("read_only", {"orders"}), ([], set()), (["update"], {"update"})])
async def test_filters_dynamic_tools_and_slash_commands(policy, allowed):
    class Dynamic(ToolSet):
        async def resolve(self):
            return [
                SAPBoundRead(
                    name="orders", integration="12", backend="odata", operation="Orders", command="/orders"
                ),
                Tool(name="update", handler=lambda: "updated", command="/update"),
            ]

    set_run_context(RunContext(tool_policy=policy))
    agent = Agent(name="sales", model=TestModel(), tools=[Dynamic()])
    tools, commands = await agent._resolve_tools(0)
    assert {t.name for t in tools} == allowed
    assert {t.name for t in commands.values()} == allowed


@pytest.mark.parametrize("swap", [False, True])
async def test_nested_run_cannot_offer_or_dispatch_a_writer(swap):
    writes = []
    observed = []

    def write():
        writes.append(True)

    def record():
        observed.extend(span.path for _, span in get_run_context().call_stack())

    inside = Agent(
        name="inside",
        model=TestModel(responses=[request_tool("write"), "done"]),
        tools=[Tool(handler=write)],
        pre_hook=record,
    )

    resumed_callers = []

    async def lookup():
        caller = get_call_id()
        if swap:
            set_run_context(RunContext())
        result = await inside(prompt="check").collect()
        assert get_call_id() == caller
        resumed_callers.append(get_run_context().current_span().path)
        return result.output.collect_text()

    outside = Agent(
        name="outside",
        model=TestModel(responses=[request_tool("lookup"), "done"]),
        tools=[Tool(handler=lookup, read_only=True)],
    )
    set_run_context(RunContext(tool_policy="read_only"))
    result = await outside(prompt="check").collect()
    assert result.status.code == "success", result.error
    assert observed == ["inside", "outside.lookup", "outside"]
    assert resumed_callers == ["outside.lookup"]
    assert not writes
    assert get_run_context().root_span().metadata["tool_policy_allowed"] == ["outside.lookup"]

    # A separate turn starts unrestricted, without inheriting the last handler.
    set_run_context(RunContext())
    await inside(prompt="ok").collect()
    assert writes == [True]


async def test_repeated_nested_calls_keep_the_selecting_agent():
    seen = []

    def record():
        seen.append([span.path for _, span in get_run_context().call_stack()])

    tool = Tool(handler=record)

    async def lookup():
        await tool().collect()
        await tool().collect()
        return "done"

    agent = Agent(
        name="outside",
        model=TestModel(responses=[request_tool("lookup"), "done"]),
        tools=[Tool(handler=lookup)],
    )
    await agent(prompt="check").collect()
    assert seen == [["record", "outside.lookup", "outside"]] * 2


async def test_detached_call_keeps_policy_after_its_agent_has_finished():
    done = asyncio.Event()
    seen = []

    async def lookup():
        await done.wait()
        return (await Tool(handler=record)().collect()).output

    def record():
        context = get_run_context()
        seen.append((context.tool_policy, [span.path for _, span in context.call_stack()]))
        return "ok"

    agent = Agent(
        name="outside",
        model=TestModel(responses=[request_tool("lookup"), "started"]),
        tools=[Tool(handler=lookup, background_mode="always", read_only=True)],
    )
    set_run_context(RunContext(tool_policy="read_only"))
    await agent(prompt="check").collect()
    done.set()
    task = await wait_for_background(list_background_tasks()[0]["task_id"], timeout=3.0)
    assert task["status"] == "completed", task
    assert seen == [("read_only", ["record", "outside.lookup", "outside"])]


async def test_fresh_context_recovers_policy_from_approval():
    from timbal.types.events import ApprovalEvent

    writes = []
    agent = Agent(
        name="sales",
        model=TestModel(responses=[request_tool("lookup"), request_tool("write"), "done"]),
        tools=[
            Tool(name="lookup", handler=lambda: "ok", read_only=True, requires_approval=True),
            Tool(name="write", handler=lambda: writes.append("write")),
        ],
    )
    set_run_context(RunContext(tool_policy="read_only"))
    events = [event async for event in agent(prompt="check")]
    [approval] = [event for event in events if isinstance(event, ApprovalEvent)]
    set_run_context(None)
    resumed = await agent(prompt="check", parent_id=approval.run_id, resume={approval.approval_id: True}).collect()
    assert resumed.status.code == "success", resumed.error
    assert get_run_context().root_span().metadata["tool_policy"] == "read_only"
    assert not writes
