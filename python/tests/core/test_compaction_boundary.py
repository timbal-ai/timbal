"""The next model request makes one compaction decision for each version of its history."""

import asyncio
from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core import background_compaction
from timbal.core.test_model import TestModel
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message
from timbal.utils import dump


async def boundary(ratio):
    readings, calls, usage = [], [], []
    memory = [
        Message.validate("old"),
        Message.validate("keep"),
        Message(role="assistant", content=[ToolUseContent(id="id", name="work", input={"n": 1})]),
        Message(role="tool", content=[ToolResultContent(id="id", content=[TextContent(text="answer")])]),
    ]
    metadata = {"context_measurement": {"usage": {"model:input_text_tokens": 25}, "messages": 3}}
    span = SimpleNamespace(input={}, metadata=metadata, memory=memory, _memory_dump=await dump(memory))
    ctx = SimpleNamespace(id="turn", parent_id="parent", update_usage=lambda key, count: usage.append((key, count)))

    class Bot(Agent):
        def _context_utilization(self, _model, messages, measurement):
            readings.append(([m.collect_text() for m in messages[:2]], len(messages), measurement["messages"]))
            return ratio if messages[0].collect_text() == "old" else 0.1

    async def unchanged(messages):
        calls.append([m.collect_text() for m in messages])
        return messages

    agent = Bot(name="bot", model=TestModel(), memory_compaction=unchanged, memory_compaction_prepare_ratio=0.4)
    return agent, span, ctx, readings, calls, usage


@pytest.mark.parametrize("ratio", [0.39, 0.4, 0.74, 0.75, None])
async def test_one_estimate_including_the_pending_result(ratio):
    agent, span, ctx, readings, calls, _ = await boundary(ratio)
    original = span.memory
    prepared = await agent._compaction_boundary(span, ctx, None)
    if prepared is not None:
        await prepared.task
    assert (prepared is not None) == (ratio in (0.4, 0.74))
    assert calls == ([] if ratio == 0.39 else [["old", "keep"]])
    assert ("compaction" in span.metadata) == (ratio in (None, 0.75))
    assert span.memory is original and await dump(span.memory) == span._memory_dump
    assert readings == [(["old", "keep"], 4, 3)]


@pytest.mark.parametrize("ready", [True, False])
async def test_a_deferred_summary_below_the_limit_keeps_its_place(ready):
    agent, span, ctx, readings, calls, _ = await boundary(0.5)
    record = asyncio.get_running_loop().create_future()
    if ready:
        record.set_result({"covered": 2})
    handoff = background_compaction._Handoff(record)
    background_compaction.defer(ctx, agent._path, handoff, span.memory, span.memory[:2])
    try:
        assert await agent._compaction_boundary(span, ctx, None) is None
        assert background_compaction.deferred(ctx, agent._path).handoff is handoff
        assert not calls
        assert readings == [(["old", "keep"], 4, 3)]
    finally:
        record.cancel()


@pytest.mark.parametrize("outcome", ["changed", "failed", "cancelled"])
async def test_a_wait_rechecks_the_live_history_before_inline_fallback(outcome):
    agent, span, ctx, readings, calls, usage = await boundary(0.75)

    async def background():
        assert readings == [(["old", "keep"], 4, 3)]
        if outcome == "changed":
            span.memory[0].content[0].text = "edited"
            span.metadata["context_measurement"] = {"usage": {}, "messages": 0}
            return [Message.validate("stale")], []
        if outcome == "cancelled":
            raise asyncio.CancelledError
        raise RuntimeError("no summary")

    prepared = background_compaction._Prepared(asyncio.create_task(background()), span.memory[:2], 0.4)
    turn = SimpleNamespace(span=span, run_context=ctx, prepared=prepared, sections=None)
    await agent._compact_step_memory(turn, None)
    assert turn.prepared is None
    if outcome == "changed":
        assert not calls and usage == [("compaction:prepared_stale", 1)]
        assert span._memory_dump[0]["content"][0]["text"] == "edited"
        assert readings[-1] == (["edited", "keep"], 4, 0)
    else:
        assert calls == [["old", "keep"]]
        assert readings[-1] == (["old", "keep"], 4, 3)
    assert len(readings) == 2
    assert span.memory[-1].content[0].id == "id"


async def test_cancelled_wait_leaves_the_producer_running():
    agent, span, ctx, readings, _, _ = await boundary(0.75)
    release = asyncio.Event()
    worker = asyncio.create_task(release.wait())
    prepared = background_compaction._Prepared(worker, span.memory[:2], 0.4)
    waiter = asyncio.create_task(agent._compaction_boundary(span, ctx, prepared))
    try:
        await asyncio.sleep(0)
        assert readings
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not worker.done()
    finally:
        release.set()
        await worker
