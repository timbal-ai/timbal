"""An interrupted turn can supply a prompt or replace the earlier history entirely."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state.tracing.span import Span
from timbal.state.tracing.trace import Trace
from timbal.types.message import Message


def trace(prompt, parent_id=None, **fields):
    result = Trace(parent_id=parent_id)
    result["turn"] = Span(path="bot", call_id="turn", t0=0, input={"prompt": prompt}, **fields)
    return result


async def load(current, earlier):
    agent = Agent(name="bot", model=TestModel(), memory_compaction=lambda messages: messages)
    ctx = SimpleNamespace(id="next", _get_parent_trace=AsyncMock(side_effect=earlier.get), update_usage=Mock())
    memory, source, measurement = await agent._previous_memory(ctx, current, current["turn"])
    return ctx, memory, source, measurement


@pytest.mark.parametrize("text", ["replacement", ""])
async def test_cut_override_is_loaded_once_even_if_cleaning_removes_every_message(text):
    class Messages(list):
        reads = 0

        def __iter__(self):
            self.reads += 1
            return super().__iter__()

    messages = Messages([{"role": "user", "content": text}])
    override = trace("unused", "older")
    override["turn"].input["messages"] = messages
    current = trace("later", "override")
    ctx, memory, source, measurement = await load(current, {"override": override})

    assert [m.collect_text() for m in memory] == ([text, "later"] if text else ["later"])
    assert source is measurement is None
    ctx._get_parent_trace.assert_awaited_once_with("override")
    ctx.update_usage.assert_not_called()
    assert messages.reads == 1


@pytest.mark.parametrize("stored", [True, False])
async def test_rebuilt_history_keeps_the_source_measurement_separate_from_each_child(stored):
    boundary = {"messages": 9, "usage": {"input_tokens": 23}}
    last = Message.validate("source")
    earlier = trace(
        "unused",
        memory=[last if stored else {"role": "user", "content": "source"}],
        metadata={"context_measurement": boundary},
    )
    cut = trace({"role": "assistant", "content": "one"}, "earlier")
    current = trace("two", "cut")
    for _ in range(2):
        ctx, memory, source, measurement = await load(current, {"cut": cut, "earlier": earlier})
        assert source is earlier["turn"]
        assert [(m.role, m.collect_text()) for m in memory] == [("user", t) for t in ("source", "one", "two")]
        if stored:
            assert memory[0] is last
        assert measurement == {"messages": 1, "usage": {"input_tokens": 23}}
        assert ctx._get_parent_trace.await_args_list == [call("cut"), call("earlier")]
        measurement["messages"] = 0
        memory.clear()
    assert len(earlier["turn"].memory) == 1
    assert boundary["messages"] == 9


@pytest.mark.parametrize("matches", [0, 1, 2])
async def test_only_one_matching_agent_path_can_supply_history(matches):
    earlier = trace("unused", "unread", memory=["other"])
    earlier["turn"].path = "other"
    for i in range(matches):
        earlier[str(i)] = Span(path="bot", call_id=str(i), parent_call_id="turn", t0=0, memory=["own"])
    ctx, memory, source, measurement = await load(trace("latest", "earlier"), {"earlier": earlier})
    assert [m.collect_text() for m in memory] == (["own", "latest"] if matches == 1 else ["latest"])
    assert source is (earlier["0"] if matches == 1 else None)
    assert measurement is None
    ctx._get_parent_trace.assert_awaited_once_with("earlier")
    ctx.update_usage.assert_not_called()


@pytest.mark.parametrize("depth", [8, 9])
async def test_walk_reads_at_most_eight_earlier_traces_and_keeps_each_reached_prompt(depth):
    records = {"0": trace("unused", memory=["base"])}
    for i in range(1, depth + 1):
        records[str(i)] = trace(str(i), str(i - 1))
    ctx, memory, source, _ = await load(records[str(depth)], records)
    assert ctx._get_parent_trace.await_count == 8
    assert source is (records["0"]["turn"] if depth == 8 else None)
    assert [m.collect_text() for m in memory] == (["base"] if depth == 8 else []) + [
        str(i) for i in range(1, depth + 1)
    ]
    ctx.update_usage.assert_not_called()


async def test_resume_after_explicit_input_skips_its_placeholder_but_keeps_later_prompts():
    paused = trace("unused", "unread", status={"code": "cancelled", "reason": "approval_required"})
    paused["turn"].input["messages"] = ["request"]
    cut = trace("resume placeholder", "paused")
    ctx, memory, source, measurement = await load(trace("next", "cut"), {"cut": cut, "paused": paused})
    assert [m.collect_text() for m in memory] == ["request", "next"]
    assert source is measurement is None
    assert ctx._get_parent_trace.await_args_list == [call("cut"), call("paused")]
    ctx.update_usage.assert_not_called()
