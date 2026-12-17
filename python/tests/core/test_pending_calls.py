"""Pending calls must reflect the current history, including edits that preserve its shape."""

from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core import resume
from timbal.core.test_model import TestModel
from timbal.types.content import TextContent, ToolResultContent, ToolUseContent
from timbal.types.message import Message


def request(*ids):
    return Message(role="assistant", content=[ToolUseContent(id=i, name="work", input={}) for i in ids])


def reply(*ids):
    return Message(role="tool", content=[ToolResultContent(id=i, content=[]) for i in ids])


@pytest.mark.parametrize("role", ["tool", "user"])
def test_match_again_after_editing_the_same_result(role):
    call = request("a")
    answer = Message(role=role, content=reply("a").content)
    memory = [call, answer]
    assert not resume.pending_calls(memory)
    answer.content[0].id = "b"
    assert resume.pending_calls(memory) == call.content
    answer.content[0] = TextContent(text="pending")
    assert resume.pending_calls(memory) == call.content
    call.content[0].is_server_tool_use = True
    assert not resume.pending_calls(memory)


def test_only_results_after_the_last_assistant_count():
    last = request("a", "b", "c", "d")
    history = [request("b"), reply("b"), last, reply("c", "a"), Message.validate("note")]
    assert resume.pending_calls(history) == [last.content[1], last.content[3]]
    assert not resume.pending_calls([reply("orphan")])
    history.append(Message(role="assistant", content=[TextContent(text="done")]))
    assert not resume.pending_calls(history)


@pytest.mark.parametrize("complete", [False, True])
async def test_resume_compaction_locates_the_batch_once(monkeypatch, complete):
    bot = Agent(name="bot", model=TestModel())
    prompt = Message.validate("start")
    history = [prompt, request("a", "b"), reply("b")]
    if complete:
        history.append(reply("a"))
    span = SimpleNamespace(memory=history)
    split = resume.last_assistant
    visits = []
    compactions = []

    def locate(messages):
        visits.append(len(messages))
        return split(messages)

    async def compact(current, *, measurement, tail):
        assert current.memory == [prompt] and measurement is None
        compactions.append(tail)

    monkeypatch.setattr(resume, "last_assistant", locate)
    monkeypatch.setattr(bot, "_maybe_compact_memory", compact)
    await bot._compact_preserving_last_assistant(span, measurement=None, resuming=True)
    assert visits == [len(history)]
    assert compactions == ([] if complete else [history[1:]])
    assert span.memory is history


def test_cleaning_preserves_the_original_and_result_positions():
    original = reply("a")
    assert original.without_empty_text_blocks() is original
    mixed = Message(
        role="tool",
        content=[TextContent(text=""), *original.content, TextContent(text="")],
        metadata={"tool_call_index": 3},
    )
    cleaned = mixed.without_empty_text_blocks()
    assert len(mixed.content) == 3 and cleaned.content == original.content
    assert cleaned.metadata == {"tool_call_index": 3}
    assert Message.validate("").without_empty_text_blocks() is None
