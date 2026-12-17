"""Inline compaction must keep the next batch intact and the traced history current."""

import asyncio
from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core import resume
from timbal.core.test_model import TestModel
from timbal.state.tracing.span import Span
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message
from timbal.utils import dump


async def history(*, pending):
    request = Message(
        role="assistant",
        content=[ToolUseContent(id=i, name="work", input={"key": i}) for i in ("a", "b")],
        stop_reason="tool_use",
    )
    tail = [request]
    for i in ("b",) if pending else ("b", "a"):
        tail.append(Message(role="tool", content=[ToolResultContent(id=i, content=[TextContent(text=i)])]))
    messages = [Message.validate("old"), Message.validate("keep"), *tail]
    span = Span(path="bot", call_id="turn", t0=0, input={}, memory=messages)
    span._memory_dump = await dump(messages)
    span.metadata["context_measurement"] = {"usage": {"test/model:input_text_tokens": 23}, "messages": 2}
    return span, tail


async def compact(agent, span, resuming):
    if resuming:
        await agent._compact_preserving_last_assistant(
            span, measurement=span.metadata["context_measurement"], resuming=True
        )
    else:
        turn = SimpleNamespace(span=span, run_context=SimpleNamespace(id="turn"), prepared=None, sections=None)
        await agent._compact_step_memory(turn, None)


@pytest.mark.parametrize("resuming", [True, False])
@pytest.mark.parametrize("edit", ["trim", "replace", "block", "noop"])
async def test_same_list_strategy_keeps_its_edits_and_the_complete_batch(resuming, edit):
    span, tail = await history(pending=resuming)
    original = span.memory

    def change(messages):
        assert [m.collect_text() for m in messages] == ["old", "keep"]
        if edit == "trim":
            del messages[0]
        elif edit == "replace":
            messages[0] = Message.validate("new")
        elif edit == "block":
            messages[0].content[0].text = "new"
        return messages

    agent = Agent(name="bot", model=TestModel(), memory_compaction=change, memory_compaction_ratio=0)
    await compact(agent, span, resuming)
    expected = {"trim": ["keep"], "noop": ["old", "keep"]}.get(edit, ["new", "keep"])
    assert [m.collect_text() for m in span.memory[: -len(tail)]] == expected
    assert span.memory[-len(tail) :] == tail
    assert [c.id for c in resume.pending_calls(span.memory)] == (["a"] if resuming else [])
    assert (span.memory is original) == (edit == "noop")
    assert span.metadata["compaction"]["steps"] == [{"compactor": "change", "before": 2, "after": len(expected)}]
    serialized = await dump(span.memory)
    assert [m["content"][0]["text"] for m in serialized[: -len(tail)]] == expected
    if not resuming:
        assert span._memory_dump == serialized
        assert span.metadata["context_measurement"]["messages"] == len(expected)


@pytest.mark.parametrize("resuming", [True, False])
async def test_strategy_cancellation_restores_the_original_list_with_its_batch(resuming):
    span, _ = await history(pending=resuming)
    original = span.memory
    entered = asyncio.Event()

    async def cancel(messages):
        messages.clear()
        entered.set()
        await asyncio.Event().wait()

    agent = Agent(name="bot", model=TestModel(), memory_compaction=cancel, memory_compaction_ratio=0)
    task = asyncio.create_task(compact(agent, span, resuming))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert span.memory is original
    assert span._memory_dump == await dump(span.memory)
    assert "compaction" not in span.metadata


@pytest.mark.parametrize("resuming", [True, False])
@pytest.mark.parametrize("ratio", [0.749, 0.75])
async def test_ratio_counts_every_message_but_compacts_only_the_prefix(resuming, ratio):
    span, tail = await history(pending=resuming)
    original = span.memory
    seen = []

    class Bot(Agent):
        def _context_utilization(self, _model, messages, measurement):
            assert messages == original and measurement["messages"] == 2
            return ratio

    def compact_history(messages):
        seen.append(len(messages))
        return messages[-1:]

    agent = Bot(name="bot", model=TestModel(), memory_compaction=compact_history)
    await compact(agent, span, resuming)
    assert seen == ([2] if ratio >= 0.75 else [])
    assert span.memory[-len(tail) :] == tail
    assert (span.memory is original) == (ratio < 0.75)


async def test_nested_tool_argument_edit_is_type_sensitive_in_a_retained_message():
    span, _ = await history(pending=False)
    early = Message(role="assistant", content=[ToolUseContent(id="old", name="work", input={"items": [True]})])
    span.memory[:0] = [early, Message(role="tool", content=[ToolResultContent(id="old", content=[])])]
    span._memory_dump = await dump(span.memory)

    def revise(messages):
        messages[0].content[0].input["items"][0] = 1
        return messages

    agent = Agent(name="bot", model=TestModel(), memory_compaction=revise, memory_compaction_ratio=0)
    await compact(agent, span, False)
    assert type(span._memory_dump[0]["content"][0]["input"]["items"][0]) is int
