"""Turn-start cleaning must preserve measured positions, pending calls and the parent's trace."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from timbal import Agent
from timbal.core import resume
from timbal.core.test_model import TestModel
from timbal.state.tracing.span import Span
from timbal.state.tracing.trace import Trace
from timbal.types.content import TextContent, ToolUseContent
from timbal.types.message import Message
from timbal.utils import dump


def continuation(memory, metadata, *, pause=None):
    parent = Trace()
    parent["turn"] = Span(
        path="bot",
        call_id="turn",
        t0=0,
        input={},
        metadata=metadata,
        memory=memory,
        status={"code": "cancelled", "reason": pause} if pause else None,
    )
    ctx = SimpleNamespace(parent_id="before", _peer=None, _get_parent_trace=AsyncMock(return_value=parent))
    span = Span(path="bot", call_id="next", t0=1, input={"prompt": "new"})
    return ctx, span


@pytest.mark.parametrize(("boundary", "kept"), [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2), (18, 2), (-2, 1)])
async def test_measured_positions_survive_cleaning_repeated_messages(boundary, kept):
    repeated = Message(role="user", content=[TextContent(text=""), TextContent(text="shared")])
    blank = Message.validate("")
    memory = [blank, repeated, blank, repeated, blank]
    measurement = {"messages": boundary, "usage": {"input_tokens": 27}}
    ctx, span = continuation(memory, {"context_measurement": measurement})
    estimates = []

    class Bot(Agent):
        def _context_utilization(self, _model, messages, measurement):
            estimates.append((measurement["messages"], [m.collect_text() for m in messages]))
            return 0.1

    agent = Bot(name="bot", model=TestModel(), memory_compaction=lambda messages: messages)
    assert await agent._resolve_memory(ctx, span) == resume.NOTHING_PAUSED
    ctx._get_parent_trace.assert_awaited_once_with()
    assert estimates == [(kept, ["shared", "shared", "new"])]
    assert span.metadata["context_measurement"] == {**measurement, "messages": kept}
    assert span._prev_memory_dump == await dump(span.memory[:-1])
    assert len(repeated.content) == 2 and measurement["messages"] == boundary


async def test_cleaning_does_not_visit_the_measured_prefix_twice():
    visits = []

    class Counted(Message):
        def without_empty_text_blocks(self):
            visits.append(self.collect_text())
            return super().without_empty_text_blocks()

    messages = [Counted(role="user", content=[TextContent(text=t)]) for t in ("a", "", "b")]
    ctx, span = continuation(messages, {"context_measurement": {"messages": 3, "usage": {"input_tokens": 2}}})
    agent = Agent(name="bot", model=TestModel(), memory_compaction=lambda history: history, memory_compaction_ratio=0)
    await agent._resolve_memory(ctx, span)
    assert visits == ["a", "", "b"]
    assert span.metadata["context_measurement"]["messages"] == 2


@pytest.mark.parametrize("reason", ["approval_required", "input_required"])
async def test_failed_compaction_keeps_the_waiting_batch_and_delivery_state(reason):
    call = ToolUseContent(id="id", name="work", input={"key": 1})
    request = Message(role="assistant", content=[call], stop_reason="tool_use")
    memory = [Message.validate("old"), Message.validate(""), request]
    metadata = {"sent_before_pause": 1, "messages_sent": ["posted"], "end_turn": True, "silent": True}
    ctx, span = continuation(memory, metadata, pause=reason)

    def fail(messages):
        assert [m.collect_text() for m in messages] == ["old"]
        messages.clear()
        raise RuntimeError("unavailable")

    agent = Agent(name="bot", model=TestModel(), memory_compaction=fail, memory_compaction_ratio=0)
    with pytest.raises(RuntimeError, match="unavailable"):
        await agent._resolve_memory(ctx, span)
    assert span.memory == [memory[0], request]
    assert span._parent_read == resume.NOTHING_PAUSED
    assert span.metadata["sent_before_pause"] == 2
    assert span.metadata["end_turn"] and span.metadata["silent"]
    assert resume.pending_calls(span.memory) == [call]
    ctx._get_parent_trace.assert_awaited_once_with()
