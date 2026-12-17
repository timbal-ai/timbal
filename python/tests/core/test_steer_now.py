"""ChatSession.send(mode="now"): cut the answer being streamed or the interruptible tools in flight."""

import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.agent import DEFAULT_STEERED_TOOL_RESULT
from timbal.core.chat_session import ChatSession
from timbal.core.test_model import TestModel
from timbal.state import set_call_id, set_parent_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.content import ToolResultContent, ToolUseContent
from timbal.types.events import OutputEvent
from timbal.types.message import Message

from ..guardrails.conftest import StreamingTestModel, text_stream


@pytest.fixture(autouse=True)
def isolated_context():
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)
    yield
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)


def calls(*names):
    return Message(
        role="assistant",
        content=[ToolUseContent(id=f"call-{name}", name=name, input={}) for name in names],
        stop_reason="tool_use",
    )


def user_texts(messages):
    return [m.collect_text() for m in messages if m.role == "user" and not m.is_runtime()]


async def records(session, kind, count, timeout=5.0):
    found = []

    async def collect():
        async for item in session.events():
            if isinstance(item, dict) and item.get("kind") == kind:
                found.append(item)
                if len(found) >= count:
                    return

    await asyncio.wait_for(collect(), timeout)
    return found


async def until(condition, timeout=30.0):
    """Wait for ``condition()``. The budget is for a slow machine: one where it never holds fails here."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


async def memory_of(session):
    events, _ = session.log.peek()
    root = [e for e in events if isinstance(e, OutputEvent) and e.parent_call_id is None and e.path == "agent"][-1]
    trace = await RunContext(tracing_provider=InMemoryTracingProvider)._get_parent_trace(root.run_id)
    return root, [Message.validate(m) for m in trace[root.call_id].memory]


def tool_result_pairs(memory):
    return [
        (c.id, c.content[0].text if c.content and hasattr(c.content[0], "text") else c.content)
        for m in memory
        if m.role == "tool"
        for c in m.content
        if isinstance(c, ToolResultContent)
    ]


def tool_results(memory):
    return dict(tool_result_pairs(memory))


class Probe:
    """Tools that block until released (or forever), recording how they ended."""

    def __init__(self):
        self.started: dict[str, asyncio.Event] = {}
        self.release = asyncio.Event()
        self.ended: dict[str, str] = {}

    def tool(self, name, *, forever=False, **flags):
        self.started[name] = asyncio.Event()

        async def handler() -> str:
            self.started[name].set()
            try:
                if forever:
                    await asyncio.Event().wait()
                await self.release.wait()
                self.ended[name] = "finished"
                return f"{name} done"
            except asyncio.CancelledError:
                self.ended[name] = "cancelled"
                raise

        return Tool(name=name, handler=handler, **flags)


def batch_model(*names, reuse_id=False):
    """Calls ``names`` in one batch for 'start'; any later step answers the last user message."""

    def handler(messages):
        last_user = user_texts(messages)[-1]
        if messages[-1].role == "user" and last_user == "start":
            request = calls(*names)
            if reuse_id:
                for block in request.content[1:]:
                    block.id = request.content[0].id
            return request
        return f"answer to: {last_user}"

    return TestModel(handler=handler)


def agent(model, tools=(), **kwargs):
    return Agent(name="agent", model=model, tools=list(tools), tracing_provider=InMemoryTracingProvider, **kwargs)


class TestToolCut:
    async def test_cuts_a_read_only_tool_and_answers_in_the_same_turn(self):
        probe = Probe()
        a = agent(batch_model("search"), [probe.tool("search", forever=True, read_only=True)])
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["search"].wait(), 2)
            session.send("never mind, just say hi", mode="now")
            (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success"
        assert probe.ended["search"] == "cancelled"
        root, memory = await memory_of(session)
        assert tool_results(memory)["call-search"] == DEFAULT_STEERED_TOOL_RESULT
        assert user_texts(memory) == ["start", "never mind, just say hi"]
        assert root.output.collect_text() == "answer to: never mind, just say hi"
        assert root.metadata["steer_now"] == [{"cut": "tool", "tool": "search"}]

    async def test_waits_for_a_tool_that_acts(self):
        probe = Probe()
        a = agent(batch_model("charge"), [probe.tool("charge")])
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["charge"].wait(), 2)
            session.send("also say hi", mode="now")
            await asyncio.sleep(0.3)
            assert "charge" not in probe.ended  # still running: not cancelled
            probe.release.set()
            await records(session, "turn_finished", 1)
        assert probe.ended["charge"] == "finished"
        root, memory = await memory_of(session)
        assert tool_results(memory)["call-charge"] == "charge done"
        assert root.output.collect_text() == "answer to: also say hi"
        assert "steer_now" not in root.metadata

    @pytest.mark.parametrize("reuse_id", [False, True])
    async def test_mixed_batch_cuts_only_the_interruptible_one(self, reuse_id):
        probe = Probe()
        a = agent(
            batch_model("search", "charge", reuse_id=reuse_id),
            [probe.tool("search", forever=True, read_only=True), probe.tool("charge")],
        )
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["search"].wait(), 2)
            await asyncio.wait_for(probe.started["charge"].wait(), 2)
            session.send("stop searching", mode="now")
            await until(lambda: "search" in probe.ended)
            assert probe.ended == {"search": "cancelled"}  # cut at once; charge still running
            probe.release.set()
            await records(session, "turn_finished", 1)
        assert probe.ended == {"search": "cancelled", "charge": "finished"}
        _, memory = await memory_of(session)
        charge_id = "call-search" if reuse_id else "call-charge"
        assert sorted(tool_result_pairs(memory)) == sorted(
            [("call-search", DEFAULT_STEERED_TOOL_RESULT), (charge_id, "charge done")]
        )

    @pytest.mark.parametrize(
        "flags, cut", [({"read_only": True, "interruptible": False}, False), ({"interruptible": True}, True)]
    )
    async def test_interruptible_overrides_read_only(self, flags, cut):
        probe = Probe()
        a = agent(batch_model("work"), [probe.tool("work", **flags)])
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["work"].wait(), 2)
            session.send("hi", mode="now")
            await asyncio.sleep(0.3)
            assert ("work" in probe.ended) is cut
            probe.release.set()
            await records(session, "turn_finished", 1)
        assert probe.ended["work"] == ("cancelled" if cut else "finished")

    async def test_cut_tool_card_closes_on_its_own_span(self):
        probe = Probe()
        a = agent(batch_model("search"), [probe.tool("search", forever=True, read_only=True)])
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["search"].wait(), 2)
            session.send("hi", mode="now")
            await records(session, "turn_finished", 1)
        events, _ = session.log.peek()
        start = next(e for e in events if getattr(e, "type", None) == "START" and e.path == "agent.search")
        outs = [e for e in events if isinstance(e, OutputEvent) and e.path == "agent.search"]
        assert [(o.call_id, o.status.reason) for o in outs] == [(start.call_id, "steered")]

    @pytest.mark.parametrize("reuse_id", [False, True])
    async def test_a_tool_cut_before_its_start_was_taken_closes_on_its_own_span_too(self, reuse_id):
        """The cut can land while a tool's START is still queued. Its result must wait for that START and go
        out on the same span, not on a made-up one with the real START thrown away."""
        probe = Probe()
        a = agent(
            batch_model("search", "browse", reuse_id=reuse_id),
            [probe.tool("search", forever=True, read_only=True), probe.tool("browse", forever=True, read_only=True)],
        )
        context = RunContext(tracing_provider=InMemoryTracingProvider)
        context._steering, context._cut = True, asyncio.Event()

        async def cut_as_the_batch_starts(_agent_path, _calls):
            # In before any event of the batch is taken: once the first START is, the second is still queued.
            context._cut.set()

        context._before_tool_dispatch = cut_as_the_batch_starts
        set_run_context(context)
        seen: dict[str, list] = {}
        async for event in a(prompt="start"):
            if event.path in ("agent.search", "agent.browse") and event.type in ("START", "OUTPUT"):
                seen.setdefault(event.path, []).append(event)
        for path in ("agent.search", "agent.browse"):
            start, result = seen[path]  # one START, then one result, for each
            assert start.type == "START" and isinstance(result, OutputEvent), path
            assert (result.status.reason, result.call_id) == ("steered", start.call_id), path
        # And no span of the trace is left running.
        spans = [span for span in context._trace.as_records() if span.path in seen]
        assert len(spans) == 2 and all(span.t1 is not None for span in spans)

    async def test_closing_while_a_cuttable_batch_waits_leaves_no_helper_task_behind(self):
        """The batch waits on the next event and on the cut at once: cancelled there (a close, an interrupt),
        neither wait may be left pending."""
        probe = Probe()
        a = agent(batch_model("charge"), [probe.tool("charge", forever=True)])
        before = asyncio.all_tasks()
        session = ChatSession(a)
        session.send("start")
        await asyncio.wait_for(probe.started["charge"].wait(), 2)
        await session.close()
        await asyncio.sleep(0)
        left = [task for task in asyncio.all_tasks() - before if not task.done() and task is not asyncio.current_task()]
        assert left == [], [task.get_coro().__qualname__ for task in left]


class SlowStream(StreamingTestModel):
    """Streams its scripts a chunk at a time so a test can act mid-answer."""

    __test__ = False

    def __init__(self, scripts, delay=0.03):
        super().__init__(scripts)
        self.delay = delay
        self.streaming = asyncio.Event()

    async def stream(self, messages, **kwargs):
        async for chunk in super().stream(messages, **kwargs):
            self.streaming.set()
            yield chunk
            await asyncio.sleep(self.delay)


class TestAnswerCut:
    async def test_cuts_the_answer_keeps_its_text_and_answers_again(self):
        long = "Once upon a time there was a lighthouse keeper who " * 6
        model = SlowStream([text_stream(long), text_stream("Sure: BANANA.")])
        async with ChatSession(agent(model)) as session:
            session.send("tell me a long story")
            await asyncio.wait_for(model.streaming.wait(), 2)
            await asyncio.sleep(0.1)
            session.send("stop, just say BANANA", mode="now")
            (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success"
        root, memory = await memory_of(session)
        assert [m.role for m in memory] == ["user", "assistant", "user", "assistant"]
        partial = memory[1]
        assert partial.metadata.get("interrupted") == "steer_now"
        assert 0 < len(partial.collect_text()) < len(long)
        assert long.startswith(partial.collect_text())
        assert root.output.collect_text() == "Sure: BANANA."
        (record,) = root.metadata["steer_now"]
        assert record["cut"] == "answer" and record["kept_chars"] == len(partial.collect_text())

    async def test_a_burst_of_now_messages_makes_one_cut(self):
        model = SlowStream([text_stream("word " * 200), text_stream("ok")])
        async with ChatSession(agent(model)) as session:
            session.send("go")
            await asyncio.wait_for(model.streaming.wait(), 2)
            for text in ("one", "two", "three"):
                session.send(text, mode="now")
                await asyncio.sleep(0.05)
            await records(session, "turn_finished", 1)
        root, memory = await memory_of(session)
        assert user_texts(memory) == ["go", "one", "two", "three"]
        assert len(root.metadata["steer_now"]) == 1
        assert model.call_count == 2


class StalledStream(StreamingTestModel):
    """A provider that stops sending: its first call (or the one numbered ``call``, from 0) streams
    ``chunks_before`` chunks and then waits on ``gate`` (never, unless a test opens it). The others stream
    normally."""

    __test__ = False

    def __init__(self, scripts, *, chunks_before=1, call=0):
        super().__init__(scripts)
        self.chunks_before, self.call = chunks_before, call
        self.stalled = asyncio.Event()
        self.gate = asyncio.Event()
        self.ended: list[str] = []  # how each call's stream ended

    async def stream(self, messages, **kwargs):
        first, sent = self.call_count == self.call, 0
        try:
            async for chunk in super().stream(messages, **kwargs):
                if first and sent == self.chunks_before:
                    self.stalled.set()
                    await self.gate.wait()
                yield chunk
                sent += 1
            self.ended.append("finished")
        except (asyncio.CancelledError, GeneratorExit):
            self.ended.append("stopped")
            raise


class TestAnswerCutWhileTheModelIsSilent:
    """A 'now' message must not wait for the model's next chunk: a provider that has stalled (or is slow
    to produce its next token) sends none, and the message would sit there until the provider timed out."""

    async def test_cuts_a_stream_that_never_sends_another_chunk(self):
        long = "Once upon a time there was a lighthouse keeper who " * 6
        model = StalledStream([text_stream(long), text_stream("Sure: BANANA.")])
        async with ChatSession(agent(model)) as session:
            session.send("tell me a long story")
            await asyncio.wait_for(model.stalled.wait(), 30)
            receipt = session.send("stop, just say BANANA", mode="now")
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert receipt.state == "delivered"
        assert model.call_count == 2 and model.ended == ["stopped", "finished"]  # the stalled call was ended
        root, memory = await memory_of(session)
        assert [m.role for m in memory] == ["user", "assistant", "user", "assistant"]
        partial = memory[1]
        assert partial.metadata.get("interrupted") == "steer_now"
        assert partial.collect_text() == long[:7]  # the one chunk it had sent
        assert root.output.collect_text() == "Sure: BANANA."
        (record,) = root.metadata["steer_now"]
        assert record == {"cut": "answer", "kept_chars": 7}

    async def test_a_cut_by_a_message_a_guardrail_empties_takes_the_partial_answer_back(self):
        """The message that cut the answer is redacted down to nothing: nothing joined, so the partial
        answer is not kept either (the history would end with it) and the answer is given again. The
        record says what is in memory: nothing of the cut answer."""
        from timbal.guardrails import guardrail

        long = "Once upon a time there was a lighthouse keeper who " * 6
        model = StalledStream([text_stream(long)])  # asked the same again, it tells the story again
        strip = guardrail(lambda text: "" if "strip me" in text else True, stages=["input"], action="redact")
        async with ChatSession(agent(model, guardrails=[strip])) as session:
            session.send("tell me a long story")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.send("strip me", mode="now")
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert model.call_count == 2  # the same step once more, not a loop
        root, memory = await memory_of(session)
        assert [m.role for m in memory] == ["user", "assistant"]
        assert root.output.collect_text() == long.strip()  # whole this time
        assert root.metadata["steer_now"] == [{"cut": "answer", "kept_chars": 0}]

    async def test_cuts_a_stream_that_has_not_sent_anything_yet(self):
        # One script: the model picks it by the assistant messages so far, and the cut call leaves none.
        model = StalledStream([text_stream("Sure: BANANA.")], chunks_before=0)
        async with ChatSession(agent(model)) as session:
            session.send("tell me a long story")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.send("stop, just say BANANA", mode="now")
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert model.call_count == 2 and model.ended == ["stopped", "finished"]
        root, memory = await memory_of(session)
        # Nothing was said, so nothing is kept of the cut call: the two messages, then the answer.
        assert [m.role for m in memory] == ["user", "user", "assistant"]
        assert user_texts(memory) == ["tell me a long story", "stop, just say BANANA"]
        assert root.output.collect_text() == "Sure: BANANA."
        assert root.metadata["steer_now"] == [{"cut": "answer", "kept_chars": 0}]

    async def test_a_burst_while_it_is_silent_makes_one_cut(self):
        model = StalledStream([text_stream("word " * 50), text_stream("ok")])
        async with ChatSession(agent(model)) as session:
            session.send("go")
            await asyncio.wait_for(model.stalled.wait(), 30)
            for text in ("one", "two", "three"):
                session.send(text, mode="now")
                await asyncio.sleep(0.05)
            await records(session, "turn_finished", 1, timeout=30)
        root, memory = await memory_of(session)
        assert user_texts(memory) == ["go", "one", "two", "three"]
        assert len(root.metadata["steer_now"]) == 1 and model.call_count == 2

    async def test_an_interrupt_while_it_is_silent_still_ends_the_turn_and_keeps_what_was_said(self):
        """Reading the model so that a cut can end the wait must not change what an interrupt does there:
        the call ends interrupted, the turn with it, and its partial answer stays in the conversation."""
        long = "Once upon a time there was a lighthouse keeper who " * 6
        model = StalledStream([text_stream(long), text_stream("As I was saying.")])
        async with ChatSession(agent(model)) as session:
            session.send("tell me a long story")
            await asyncio.wait_for(model.stalled.wait(), 30)
            assert session.interrupt() is True
            (first,) = await records(session, "turn_finished", 1, timeout=30)
            assert first["status"] == {
                "code": "cancelled",
                "reason": "interrupted",
                "message": first["status"]["message"],
            }
            assert model.ended == ["stopped"]
            session.send("go on")
            await records(session, "turn_finished", 2, timeout=30)
        _, memory = await memory_of(session)
        assert user_texts(memory) == ["tell me a long story", "go on"]
        assert memory[1].role == "assistant" and memory[1].collect_text() == long[:7]

    async def test_closing_while_it_is_silent_leaves_no_helper_task_behind(self):
        model = StalledStream([text_stream("word " * 50)])
        before = asyncio.all_tasks()
        session = ChatSession(agent(model))
        session.send("go")
        await asyncio.wait_for(model.stalled.wait(), 30)
        await session.close()
        await asyncio.sleep(0)
        left = [task for task in asyncio.all_tasks() - before if not task.done() and task is not asyncio.current_task()]
        assert left == [], [task.get_coro().__qualname__ for task in left]
        assert model.ended == ["stopped"]

    async def test_the_turns_deadline_still_ends_a_silent_model_call(self):
        """``Agent.timeout`` cancels the handler where it waits, which is now the read of the model: the
        call is stopped, the turn ends ``timeout``, and the session goes on."""
        model = StalledStream([text_stream("word " * 50), text_stream("here I am")])
        before = asyncio.all_tasks()
        async with ChatSession(agent(model, timeout=0.3)) as session:
            session.send("go")
            (first,) = await records(session, "turn_finished", 1, timeout=30)
            assert first["status"]["code"] == "timeout" and model.ended == ["stopped"]
            session.send("still there?")
            (_, second) = await records(session, "turn_finished", 2, timeout=30)
            assert second["status"]["code"] == "success"
        await asyncio.sleep(0)
        left = [task for task in asyncio.all_tasks() - before if not task.done() and task is not asyncio.current_task()]
        assert left == [], [task.get_coro().__qualname__ for task in left]

    async def test_a_model_call_that_fails_while_it_is_read_fails_the_turn_as_before(self):
        class Broken(StreamingTestModel):
            __test__ = False

            async def stream(self, messages, **kwargs):
                async for chunk in super().stream(messages, **kwargs):
                    yield chunk
                    raise ConnectionError("the provider hung up")

        async with ChatSession(agent(Broken([text_stream("word " * 50)]))) as session:
            session.send("go")
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "error" and "hung up" in str(finished.get("error"))

    async def test_a_stream_that_resumes_by_itself_is_read_to_its_end(self):
        """No cut: the reads in between are the model's own pace, and the answer is whole."""
        text = "A short answer, in a few chunks."
        model = StalledStream([text_stream(text)])
        async with ChatSession(agent(model)) as session:
            session.send("hello")
            await asyncio.wait_for(model.stalled.wait(), 30)
            model.gate.set()
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        root, _ = await memory_of(session)
        assert root.output.collect_text() == text and model.ended == ["finished"]


class TestReadingTheModelDoesNotLoseACancellation:
    """The model's stream is read by a task of its own, so an event reaches the agent a moment after the
    stream produced it. A cancellation of the turn that lands in that moment was never delivered to the
    stream: it is the agent's, and must end the turn. Handed the event instead, the agent would go on (and
    run the tools the model had just asked for) as if nobody had stopped it."""

    async def test_a_cancellation_arriving_just_after_an_event_is_not_swallowed(self):
        from timbal.core.agent import _CuttableModelEvents

        async def stream():
            yield "one"
            yield "two"

        events = _CuttableModelEvents(stream(), asyncio.Event())
        reading = asyncio.ensure_future(events.__anext__())
        await asyncio.sleep(0)  # the read is asked for; the stream has not been stepped yet
        assert not events._slot.done()
        # The event is there, and the turn is cancelled before the agent has taken it.
        events._slot.add_done_callback(lambda _slot: reading.cancel())
        with pytest.raises(asyncio.CancelledError):
            await reading
        await events.aclose()

    async def test_a_cancellation_during_the_read_is_still_passed_to_the_stream(self):
        """The other case, unchanged: nothing has arrived, so the stream gets the cancellation and says how
        the call ended."""
        from timbal.core.agent import _CuttableModelEvents

        waiting = asyncio.Event()

        async def stream():
            try:
                waiting.set()
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "interrupted"  # as a model call does: it ends itself and reports it

        events = _CuttableModelEvents(stream(), asyncio.Event())
        reading = asyncio.ensure_future(events.__anext__())
        await waiting.wait()
        reading.cancel()
        assert await reading == "interrupted"
        await events.aclose()

    @pytest.mark.parametrize("steps", range(30))
    async def test_an_interrupt_at_any_point_of_a_turn_ends_it_there(self, steps):
        """Swept over where the interrupt lands (``steps`` loop steps after the message): whatever the turn
        is doing then, it does not carry on as if nobody had stopped it. A cancellation taken away from the
        turn shows as exactly that: the run goes back to the model after the interrupt and ends well.

        (A step already in flight when the interrupt comes may still complete: a model call or a tool
        that had just been started is a task of its own, and takes a step before the cancellation reaches
        it. And a turn cut before it started hands its message back: the next turn, another run, answers.)"""
        from timbal.state import get_run_context

        asked: list[str] = []  # the run of each model call, in order

        def model(messages):
            asked.append(get_run_context().id)
            if messages[-1].role == "tool":
                return "done"
            return calls("act")

        a = agent(TestModel(handler=model), [Tool(name="act", handler=lambda: "acted")])
        session = ChatSession(a)
        session.send("start")
        for _ in range(steps):
            await asyncio.sleep(0)
        cut_run, asked_before = session.run_id, len(asked)
        interrupted = session.interrupt()
        await until(lambda: not session.busy and not session.pending_messages())
        ended = {
            record["run_id"]: record["status"]["code"]
            for record in session.log.peek()[0]
            if isinstance(record, dict) and record.get("kind") == "turn_finished"
        }
        await session.close()
        if interrupted and ended.get(cut_run, "cancelled") != "cancelled":
            # It ended by itself: allowed only when nothing of it was left to cut.
            assert cut_run not in asked[asked_before:], "the interrupted run carried on and finished"


class CutAsItArrives(StreamingTestModel):
    """Calls ``cut()`` in the middle of its first answer, just before a chunk goes out: the turn is cancelled
    with that chunk already there for it, the moment a cancellation is the agent's and not the stream's."""

    __test__ = False

    def __init__(self, scripts, *, after=2):
        super().__init__(scripts)
        self.after, self.cut = after, None

    async def stream(self, messages, **kwargs):
        sent = 0
        async for chunk in super().stream(messages, **kwargs):
            if sent == self.after and self.cut is not None:
                cut, self.cut = self.cut, None
                cut()
            yield chunk
            sent += 1


class TestWhatIsStoredOfACutAnswer:
    """The turn's memory is stored from its dump, not from the live list, and so is the model call's output.
    A cut that ends the turn between two chunks must leave both holding what the model had said by then
    (the chunk that had just arrived included): the next turn, and anyone reading the trace, reads the
    stored ones."""

    PARTIAL = "Once upon a time ther"  # three chunks of seven: two streamed on, one there when the cut came

    async def _cut_mid_answer(self, tmp_path):
        from timbal.state.tracing.providers import SqliteTracingProvider

        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        model = CutAsItArrives([text_stream("Once upon a time there was a lighthouse keeper."), text_stream("ok")])
        a = Agent(name="agent", model=model, tools=[], tracing_provider=provider)
        session = ChatSession(a)
        model.cut = session.interrupt
        session.send("tell me")
        (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "cancelled"
        stored = await provider.get_strict(RunContext(parent_id=finished["run_id"], tracing_provider=provider))
        spans = stored.as_records()
        root = next(span for span in spans if span.path == "agent")
        llm = next(span for span in spans if span.path == "agent.llm")
        return session, root, llm

    async def test_the_stored_memory_holds_the_partial_answer(self, tmp_path):
        session, root, llm = await self._cut_mid_answer(tmp_path)
        memory = [Message.validate(message) for message in root.memory]
        assert [(m.role, m.collect_text()) for m in memory] == [("user", "tell me"), ("assistant", self.PARTIAL)]
        assert Message.validate(llm.output).collect_text() == self.PARTIAL  # the call's own span too
        await session.close()

    async def test_the_next_turn_reads_it(self, tmp_path):
        session, _root, _llm = await self._cut_mid_answer(tmp_path)
        seen = []
        real = session._agent.model.stream

        async def watched(messages, **kwargs):
            seen.append([(m.role, m.collect_text()) for m in messages if not m.is_runtime()])
            async for item in real(messages, **kwargs):
                yield item

        session._agent.model.stream = watched
        session.send("go on")
        await records(session, "turn_finished", 2)
        assert seen[-1] == [("user", "tell me"), ("assistant", self.PARTIAL), ("user", "go on")]
        await session.close()


async def tools_offered(run_id):
    """The tool names each model call of the run was given, in order."""
    trace = await RunContext(tracing_provider=InMemoryTracingProvider)._get_parent_trace(run_id)
    llm_calls = sorted((span for span in trace.values() if span.path == "agent.llm"), key=lambda span: span.t0)
    return [
        [tool["name"] if isinstance(tool, dict) else tool.name for tool in span.input.get("tools") or []]
        for span in llm_calls
    ]


class TestStepBudget:
    async def test_a_now_message_with_the_last_chunk_keeps_only_the_partial_reply(self):
        model = CutAsItArrives([text_stream("seven..last"), text_stream("done")], after=1)
        async with ChatSession(agent(model)) as session:
            model.cut = lambda: session.send("again", mode="now")
            session.send("start")
            await records(session, "turn_finished", 1)
            root, memory = await memory_of(session)

        assert [m.collect_text() for m in memory] == ["start", "seven..last", "again", "done"]
        assert memory[1].metadata["interrupted"] == "steer_now"
        assert root.metadata["steer_now"] == [{"cut": "answer", "kept_chars": len("seven..last")}]

    async def test_a_now_message_with_the_output_keeps_the_completed_reply(self):
        class AtEnd(StreamingTestModel):
            async def stream(self, messages, **kwargs):
                async for chunk in super().stream(messages, **kwargs):
                    yield chunk
                if self.call_count == 1:
                    session.send("again", mode="now")

        model = AtEnd([text_stream("first"), text_stream("second")])
        async with ChatSession(agent(model)) as session:
            session.send("start")
            await records(session, "turn_finished", 1)
            root, memory = await memory_of(session)

        assert [m.collect_text() for m in memory] == ["start", "first", "again", "second"]
        assert "interrupted" not in memory[1].metadata
        assert "steer_now" not in root.metadata

    @pytest.mark.parametrize("step", ["cut", "answer", "batch"])
    @pytest.mark.parametrize("blocked", [False, True])
    async def test_only_a_kept_user_message_renews_a_spent_step(self, step, blocked):
        from timbal.guardrails import Verdict, guardrail

        from ..guardrails.conftest import tool_use_item

        ran = []

        def act() -> str:
            ran.append("act")
            return "done"

        def screen(text):
            return Verdict.block("blocked") if blocked and text == "again" else True

        first = [tool_use_item("act", {})] if step == "batch" else text_stream("first response")
        model = StalledStream([first, text_stream("second")], chunks_before=0 if step == "batch" else 1)
        bot = agent(model, [Tool(handler=act)], max_iter=1, guardrails=[guardrail(screen, stages=["input"])])
        async with ChatSession(bot) as session:
            session.send("start")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.send("again", mode="now" if step == "cut" else "steer")
            if step != "cut":
                model.gate.set()
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
            root, memory = await memory_of(session)

        assert finished["status"]["code"] == "success"
        assert model.ended == ["stopped" if step == "cut" else "finished", "finished"]
        assert ran == (["act"] if step == "batch" else [])
        assert user_texts(memory) == (["start"] if blocked else ["start", "again"])
        assert sum(m.metadata.get("kind") == "steer_blocked" for m in memory) == int(blocked)
        # A cut resumes the unfinished step even when the new message became a runtime notice.
        exhausted = blocked and step != "cut"
        assert await tools_offered(root.run_id) == [["act"], [] if exhausted else ["act"]]
        assert sum(m.metadata.get("kind") == "max_iter_notice" for m in memory) == int(exhausted)


class TestToolsTakenAwayStayAway:
    """After ``max_consecutive_denials`` the next model call gets no tools. Only a user message gives them
    back (it is a new request). A step that is repeated for another reason, an answer cut with nothing of
    the user's to let in, a runtime event that joined, is still that tool-less step."""

    def _agent(self, model, **kwargs):
        from timbal.guardrails import Verdict, guardrail

        refused = guardrail(lambda _args: Verdict.block("no"), stages=["tool_args"])
        return agent(
            model,
            [Tool(name="act", handler=lambda: "acted", guardrails=[refused])],
            max_consecutive_denials=1,
            **kwargs,
        )

    def _model(self):
        from ..guardrails.conftest import tool_use_item

        # 1: calls the tool (refused). 2: tool-less, stalls mid-answer. 3: whatever the turn goes on with.
        return StalledStream(
            [[tool_use_item("act", {})], text_stream("I could not do that. " * 8), text_stream("as I said")],
            call=1,
        )

    async def test_an_answer_cut_by_a_message_a_guardrail_drops(self):
        from timbal.guardrails import Verdict, guardrail

        model = self._model()
        blocked = guardrail(lambda text: Verdict.block("nope") if "forbidden" in text else True, stages=["input"])
        async with ChatSession(self._agent(model, guardrails=[blocked])) as session:
            session.send("start")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.send("something forbidden", mode="now")  # cuts the answer; nothing of the user's joins
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert await tools_offered(finished["run_id"]) == [["act"], [], []]

    async def test_a_runtime_event_that_joins_before_the_turn_ends(self):
        model = self._model()
        async with ChatSession(self._agent(model)) as session:
            session.send("start")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.store.post_event("the deploy finished", lane="next")  # the application's, not the user's
            model.gate.set()
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert await tools_offered(finished["run_id"]) == [["act"], [], []]

    @pytest.mark.parametrize("texts", [("keep", "drop"), ("drop", "keep")])
    async def test_a_kept_message_restores_both_budgets_even_beside_a_blocked_message(self, texts):
        from timbal.guardrails import Verdict, guardrail

        def respond(_messages):
            if model.call_count == 1:
                for text in texts:
                    session.send(text, mode="steer")
                return calls("act")
            return "finished"

        model = TestModel(handler=respond)
        screen = guardrail(lambda text: Verdict.block("blocked") if text == "drop" else True, stages=["input"])
        async with ChatSession(self._agent(model, max_iter=1, guardrails=[screen])) as session:
            session.send("start")
            (finished,) = await records(session, "turn_finished", 1)
            root, memory = await memory_of(session)

        assert finished["status"]["code"] == "success"
        assert await tools_offered(root.run_id) == [["act"], ["act"]]
        assert user_texts(memory) == ["start", "keep"]
        assert root.metadata["denial_limit"] == [{"denials": 1}]
        assert "max_iter_reached" not in root.metadata
        assert sum(m.metadata.get("kind") == "steer_blocked" for m in memory) == 1

    async def test_only_the_current_batch_can_restore_tools_after_a_denial(self):
        def respond(_messages):
            if model.call_count == 1:
                session.send("try the tool")
                return "first answer"
            if model.call_count == 2:
                session.store.post_event("deployment finished", lane="next")
                return calls("act")
            return "done"

        model = TestModel(handler=respond)
        async with ChatSession(self._agent(model)) as session:
            session.send("start")
            (finished,) = await records(session, "turn_finished", 1)
            _, memory = await memory_of(session)
        assert finished["status"]["code"] == "success"
        assert await tools_offered(finished["run_id"]) == [["act"], ["act"], []]
        assert user_texts(memory) == ["start", "try the tool"]
        assert memory[-4].role == "tool"
        assert memory[-3].metadata.get("kind") == "denial_limit"
        assert memory[-2].is_runtime() and "deployment finished" in memory[-2].collect_text()

    async def test_a_user_message_still_gets_them_back(self):
        model = self._model()
        async with ChatSession(self._agent(model)) as session:
            session.send("start")
            await asyncio.wait_for(model.stalled.wait(), 30)
            session.send("try something else then", mode="now")
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        assert await tools_offered(finished["run_id"]) == [["act"], [], ["act"]]


class TestACutAnswerThatIsAllRedacted:
    async def test_nothing_of_it_is_kept_and_the_users_message_stays(self):
        """The output rail redacts everything the model had said when the cut came, so there is no partial
        answer to keep. With nothing steered in either (the message was withdrawn), the step is repeated
        from the same history: the user's message, not one message less."""
        from timbal.guardrails import KeywordGuard

        class Unsaid(KeywordGuard):
            def redact_match(self, match):  # noqa: ARG002
                return ""

        long = "Once upon a time there was a lighthouse keeper who " * 6
        model = StalledStream([text_stream(long), text_stream("ok")], chunks_before=3)
        rail = Unsaid(banned=[r"Once[\s\S]*"], stages=["model_output"], action="redact")
        async with ChatSession(agent(model, guardrails=[rail])) as session:
            session.send("tell me")
            await asyncio.wait_for(model.stalled.wait(), 30)
            # (The scripts go by the answers in the history, and none of this one will be there.)
            model.scripts = [text_stream("ok")]
            receipt = session.send("stop", mode="now")
            assert session.withdraw(receipt.id)  # taken back before the turn let it in: the cut stands
            (finished,) = await records(session, "turn_finished", 1, timeout=30)
        assert finished["status"]["code"] == "success"
        root, memory = await memory_of(session)
        assert [(m.role, m.collect_text()) for m in memory] == [("user", "tell me"), ("assistant", "ok")]
        assert root.metadata["steer_now"] == [{"cut": "answer", "kept_chars": 0}]


class TestEdges:
    async def test_now_while_idle_starts_a_turn(self):
        async with ChatSession(agent(batch_model())) as session:
            session.send("hello", mode="now")
            (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success"
        root, _ = await memory_of(session)
        assert root.output.collect_text() == "answer to: hello"

    async def test_agent_without_steering_gets_it_as_a_followup(self):
        probe = Probe()
        a = agent(batch_model("search"), [probe.tool("search", read_only=True)], steering=False)
        async with ChatSession(a) as session:
            session.send("start")
            await asyncio.wait_for(probe.started["search"].wait(), 2)
            session.send("hi", mode="now")
            await asyncio.sleep(0.3)
            assert "search" not in probe.ended  # no cut without steering
            probe.release.set()
            finished = await records(session, "turn_finished", 2)
        assert [f["status"]["code"] for f in finished] == ["success", "success"]
        assert probe.ended["search"] == "finished"

    async def test_message_record_says_now(self):
        async with ChatSession(agent(batch_model())) as session:
            session.send("hello", mode="now")
            (message,) = await records(session, "message", 1)
            await records(session, "turn_finished", 1)
        assert message["mode"] == "now"
