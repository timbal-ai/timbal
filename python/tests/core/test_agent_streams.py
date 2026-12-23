"""One child stream has the same lifetime through a command, a model call and a resumed call."""

import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state import set_call_id, set_parent_call_id, set_run_context, suspend
from timbal.state.tracing.providers import InMemoryTracingProvider as Memory
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent, InteractionEvent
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


async def test_queued_cancel_precedes_tool_dispatch():
    actions = []

    async def work():
        actions.append("ran")
        return "ok"

    call = ToolUseContent(id="call", name="work", input={})
    reply = Message(role="assistant", content=[call], stop_reason="tool_use")
    model = TestModel(responses=[reply, "done"])
    agent = Agent(name="bot", model=model, tools=[Tool(handler=work)], tracing_provider=Memory)

    async def run():
        stream = agent(prompt="go")
        try:
            async for event in stream:
                if event.type == "OUTPUT" and event.path == "bot.llm":
                    asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)
            return event
        finally:
            await stream.aclose()

    final = await asyncio.create_task(run())
    assert not actions
    assert final.path == "bot" and final.status.code == "cancelled"
    assert model.call_count == 1


@pytest.mark.parametrize("command", [True, False], ids=["command", "model"])
@pytest.mark.parametrize("gate", ["fresh", "approval", "question"])
@pytest.mark.parametrize("close", [True, False], ids=["early", "complete"])
async def test_stream_lifetime(command, gate, close):
    actions, raw = [], []

    async def work():
        if gate == "question":
            answer = suspend({"question": "Start?"})
            assert answer == "yes"
        actions.append("first")
        yield "first"
        actions.append("second")
        yield "second"

    class ObservedTool(Tool):
        async def _stream(self, **kwargs):
            events = super()._stream(**kwargs)
            try:
                async for event in events:
                    if event.type == "DELTA":
                        raw.append(event)
                    yield event
            finally:
                await events.aclose()
                actions.append("closed")

    def respond(messages):
        if messages[-1].role == "tool":
            return "done"
        call = ToolUseContent(id="call", name="work", input={})
        return Message(role="assistant", content=[call], stop_reason="tool_use")

    model = TestModel(handler=respond)
    tool = ObservedTool(handler=work, command="work", requires_approval=gate == "approval")
    agent = Agent(name="bot", model=model, tools=[tool], tracing_provider=Memory)
    args = {"prompt": "/work" if command else "go"}
    if gate != "fresh":
        parked = agent(**args)
        cards = []
        try:
            async for event in parked:
                if isinstance(event, ApprovalEvent | InteractionEvent):
                    cards.append(event)
                    if close:
                        break
        finally:
            await parked.aclose()
        (card,) = cards
        assert actions == ["closed"] and not raw
        actions.clear()
        set_run_context(None)
        resume = {card.approval_id: True} if gate == "approval" else {card.interaction_id: "yes"}
        args.update(parent_id=card.run_id, resume=resume)

    stream = agent(**args)
    chunks = []
    try:
        async for event in stream:
            if event.path == "bot.work" and event.type == "DELTA":
                chunks.append(event)
                if len(chunks) == 1:
                    assert actions == ["first"]
                    if close:
                        break
    finally:
        await stream.aclose()
    assert actions == (["first", "closed"] if close else ["first", "second", "closed"])
    assert [chunk.item.data for chunk in chunks] == (["first"] if close else ["first", "second"])
    assert all(sent is received for sent, received in zip(raw, chunks, strict=True))
    assert model.call_count == (0 if command else 1 if close else 2)
    if not close:
        trace = Memory._storage[event.run_id]
        (child,) = [span for span in trace.values() if span.path == "bot.work"]
        assert {chunk.call_id for chunk in chunks} == {child.call_id}
        assert child.status.code == "success"
        assert child.output == "firstsecond"
        assert event.status.code == "success"


@pytest.mark.parametrize(
    "arguments",
    [
        "",
        "one two",
        "one\ttwo\r\nthree",
        "'single quoted' \"double quoted\"",
        "'' \"\"",
        "España 日本語 #literal",
        "one\u3000two\vthree",
        r"one\ two",
        r"'a\b' \"a\\b\"",
        "a'b c'd",
        '"a""b"',
        "unterminated '",
        "trailing \\",
    ],
)
def test_command_words_match_shell_quoting(arguments):
    import shlex

    from timbal.core.commands import _command_words

    text = f"/echo {arguments}"
    try:
        words = shlex.split(text)
    except ValueError as expected:
        with pytest.raises(ValueError) as error:
            _command_words(text)
        assert error.value.args == expected.args
    else:
        assert _command_words(text) == words
