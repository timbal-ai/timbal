"""A pending answer belongs to its original card and to the work that consumes it."""

import asyncio
import sqlite3
from collections.abc import AsyncGenerator

import pytest
from timbal import Agent, Tool, suspend
from timbal.core.test_model import TestModel as ScriptedModel
from timbal.core.tool_set import ToolSet
from timbal.state import get_run_context, set_run_context
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider, SqliteTracingProvider
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent
from timbal.types.events.delta import DeltaEvent, TextDelta
from timbal.types.message import Message


@pytest.fixture(params=["memory", "jsonl", "sqlite"])
def provider(request, tmp_path):
    if request.param == "memory":
        return InMemoryTracingProvider.configured(_storage={})
    if request.param == "jsonl":
        return JsonlTracingProvider.configured(path=tmp_path / "trace.jsonl")
    return SqliteTracingProvider.configured(path=tmp_path / "trace.db")


@pytest.mark.parametrize("scope", ["call", "session"])
async def test_invalid_edit_neither_claims_nor_grants(provider, scope):
    charges = []

    def charge(amount: int) -> str:
        charges.append(amount)
        return "paid"

    tool = Tool(handler=charge, requires_approval=True, tracing_provider=provider)
    events = [event async for event in tool(amount=9)]
    card = next(event for event in events if isinstance(event, ApprovalEvent))

    async def edit(amount):
        decision = {"approved": True, "scope": scope, "override_input": {"amount": amount}}
        return await tool(amount=9, parent_id=card.run_id, resume={card.approval_id: decision}).collect()

    invalid = await edit("oops")
    assert invalid.status.code == "error" and invalid.error["type"] == "ValidationError"
    later = await tool(amount=47, parent_id=invalid.run_id).collect()
    assert later.status.reason == "approval_required" and not charges

    assert (await edit("7")).status.code == "success"
    assert (await edit(8)).status.reason == "approval_already_claimed"
    assert charges == [7]


@pytest.mark.parametrize("kind", ["approval", "question"])
async def test_background_child_keeps_its_answer_after_the_parent_returns(provider, kind):
    release = asyncio.Event()
    seen = []
    hooks = []
    detached = False

    def paint():
        seen.append("blue")
        return "blue"

    gated = Tool(handler=paint, requires_approval=True)
    gated.nest("parent.child")

    async def work():
        if detached:
            await release.wait()
        if kind == "approval":
            return (await gated().collect()).output
        seen.append(suspend({"question": "Color?"}))
        return seen[-1]

    child = Tool(name="child", handler=work, background_mode="auto")
    child.nest("parent")

    async def launch():
        if detached:
            ctx = get_run_context()
            ctx.on_end(lambda: hooks.append(dict(ctx._resume_values)))
        return (await child(run_in_background=detached).collect()).output

    parent = Tool(name="parent", handler=launch, tracing_provider=provider)
    first = await parent().collect()
    detached = True
    answer = {first.output["approval_id"]: True} if kind == "approval" else {first.output["suspension_id"]: "blue"}
    result = await parent(parent_id=first.run_id, resume=answer).collect()
    ctx = get_run_context()
    try:
        assert hooks == [{}] and not ctx._resume_values
    finally:
        release.set()
    record = await parent.wait_for_background(result.output["task_id"], timeout=5)
    assert record["status"] == "completed" and seen == ["blue"]
    assert not ctx._resume_values and not ctx._resume_scopes


async def test_stream_handoff_keeps_the_answer_until_the_continuation_finishes():
    release = asyncio.Event()
    seen = []

    async def stream() -> AsyncGenerator[TextDelta, None]:
        yield TextDelta(id="s", text_delta="start")
        yield TextDelta(id="s", text_delta="cut")
        await release.wait()
        seen.append(suspend({"question": "Color?"}))
        yield TextDelta(id="s", text_delta=seen[-1])

    tool = Tool(handler=stream, background_mode="auto", tracing_provider=InMemoryTracingProvider)
    release.set()
    first = await tool().collect()
    release.clear()
    run = tool(parent_id=first.run_id, resume={first.output["suspension_id"]: "blue"})
    handoff = None
    async for event in run:
        if isinstance(event, DeltaEvent) and handoff is None:
            handoff = run.background()
    task = await handoff
    ctx = get_run_context()
    release.set()
    record = await tool.wait_for_background(task["task_id"], timeout=5)
    assert record["status"] == "completed" and seen == ["blue"]
    assert not ctx._resume_values and not ctx._resume_scopes


@pytest.mark.parametrize("recovers", [True, False])
async def test_resume_rechecks_a_failed_session_read_before_accepting_an_answer(tmp_path, monkeypatch, recovers):
    provider = SqliteTracingProvider.configured(path=tmp_path / "trace.db")
    effects = []

    def ask():
        effects.append(suspend({"question": "Color?"}))

    tool = Tool(handler=ask, tracing_provider=provider)
    first = await tool().collect()
    answer = {first.output["suspension_id"]: "blue"}
    read = provider.get_strict
    attempts = 0

    async def flaky(_cls, ctx):
        nonlocal attempts
        attempts += 1
        if attempts == 1 or not recovers:
            raise sqlite3.OperationalError("database is locked")
        return await read(ctx)

    with monkeypatch.context() as patch:
        patch.setattr(provider, "get_strict", classmethod(flaky))
        result = await tool(parent_id=first.run_id, resume=answer).collect()
    if not recovers:
        assert result.status.code == "error" and not effects
        result = await tool(parent_id=first.run_id, resume=answer).collect()
    assert result.status.code == "success" and effects == ["blue"]
    duplicate = await tool(parent_id=first.run_id, resume=answer).collect()
    assert duplicate.status.reason == "interaction_already_claimed" and effects == ["blue"]


@pytest.mark.parametrize("how", ["ignore", "answer", "close"])
async def test_handling_a_nested_pause_preserves_the_next_question(provider, how):
    def inside():
        return suspend({"question": "Inside?"})

    child = Tool(name="child", handler=inside)
    child.nest("outer")

    async def handle():
        stream = child()
        async for event in stream:
            if isinstance(event, InteractionEvent):
                card = event
                if how == "close":
                    await stream.aclose()
                    break
        if how == "answer":
            assert (await child(resume={card.interaction_id: "ok"}).collect()).output == "ok"
        return "handled"

    def ask():
        return suspend({"question": "Outside?"})

    outer = Tool(name="outer", handler=handle, tracing_provider=provider)
    later = Tool(handler=ask, tracing_provider=provider)
    handled = await outer().collect()
    assert handled.status.code == "success"
    pause = await later(parent_id=handled.run_id).collect()
    assert pause.status.reason == "input_required"
    answer = {pause.output["suspension_id"]: "blue"}
    assert (await later(parent_id=pause.run_id, resume=answer).collect()).output == "blue"
    assert (await later(parent_id=pause.run_id, resume=answer).collect()).status.reason == "interaction_already_claimed"


async def test_background_child_cannot_spend_a_refused_approval(provider):
    release = asyncio.Event()
    started = []
    seen = []
    outcomes = []

    def record():
        seen.append("record")
        return "ok"

    gated = Tool(name="record", handler=record, requires_approval=True)
    call = Message(
        role="assistant", content=[ToolUseContent(id="call", name="record", input={})], stop_reason="tool_use"
    )
    agent = Agent(name="bot", model=ScriptedModel(responses=[call]), tools=[gated], tracing_provider=provider)
    events = [e async for e in agent(prompt="go")]
    card = next(e for e in events if isinstance(e, ApprovalEvent))
    assert card.path == "bot.record"
    set_run_context(None)

    async def work():
        await release.wait()
        outcomes.append((await gated().collect()).status.reason)
        return "done"

    worker = Tool(name="worker", handler=work, background_mode="auto")
    worker.nest("bot")

    class Refresh(ToolSet):
        async def resolve(self):
            if not started:
                task = await worker(run_in_background=True).collect()
                started.append(task.output["task_id"])
            return []

    bot = Agent(name="bot", model=ScriptedModel(responses=["done"]), tools=[Refresh()], tracing_provider=provider)
    out = await bot(prompt="", parent_id=card.run_id, resume={card.approval_id: True}).collect()
    ctx = get_run_context()
    release.set()
    task = await bot.wait_for_background(started[0], timeout=5)
    assert task["status"] == "completed"
    assert out.status.code == "success"
    assert any(s.metadata.get("calls_not_resumed") for s in ctx._trace.values() if s.path == "bot")
    assert not seen, "The background task executed the tool with an approval the agent had retired."
    assert outcomes == ["approval_required"]


async def test_nested_resume_cannot_restore_an_answer_retired_while_it_was_running():
    def inner():
        ctx = get_run_context()
        assert set(ctx._resume_values) == {"refused", "allowed", "inner"}
        ctx._retire_answers({"refused"})
        return sorted(ctx._resume_values)

    nested = Tool(handler=inner)
    nested.nest("outer")

    async def outer():
        result = await nested(resume={"inner": "extra"}).collect()
        return [result.output, sorted(get_run_context()._resume_values)]

    result = await Tool(handler=outer)(resume={"refused": True, "allowed": True}).collect()
    assert result.output == [["allowed", "inner"], ["allowed"]]
    assert not get_run_context()._resume_values


async def test_parallel_resumes_release_their_own_answers_when_the_first_call_finishes_first():
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold():
        entered.set()
        await release.wait()
        return "done"

    async def read():
        release.set()
        await earlier
        return sorted(get_run_context()._resume_values)

    first = Tool(handler=hold)
    second = Tool(handler=read)
    first.nest("outer")
    second.nest("outer")
    earlier = None

    async def outer():
        nonlocal earlier
        earlier = asyncio.create_task(first(resume={"first": True}).collect())
        await entered.wait()
        result = await second(resume={"second": True}).collect()
        return [result.output, sorted(get_run_context()._resume_values)]

    result = await Tool(handler=outer)().collect()
    assert result.output == [["second"], []]
