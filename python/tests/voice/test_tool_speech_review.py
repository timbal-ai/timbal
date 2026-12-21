"""Regression cases from the interruption and tool-boundary review of #231."""

import asyncio
from copy import copy
from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.content import TextContent, ToolUseContent
from timbal.types.message import Message
from timbal.voice import VoiceSession
from timbal.voice._heard import UnheardTail
from timbal.voice.playback import map_played_bytes_to_text

from .test_session import FakePlaybackTracker, MockSTT, MockTTS, MockTTSStream, StreamingMockTTS


def make_session(tts=None, **kwargs):
    return VoiceSession(
        agent=Agent(name="desk", model=TestModel(responses=["done"])),
        stt=MockSTT(),
        tts=tts or MockTTS(),
        turn_detector="heuristic",
        **kwargs,
    )


class HungStream(MockTTSStream):
    def __init__(self):
        super().__init__()
        self.end_started = asyncio.Event()

    async def end(self):
        self.ended = True
        self.end_started.set()
        # No final audio: the consumer remains blocked until abort().


@pytest.mark.parametrize("at_boundary", [False, True])
async def test_interrupt_aborts_stream_and_pump_while_draining(at_boundary):
    session = make_session(tool_beat_secs=0.1)
    stream = HungStream()
    session._speech.stream = stream
    session._speech.pump = asyncio.create_task(session._pump_tts_stream(stream, ["Checking", 0]))
    pump = session._speech.pump
    session._speech.scheduled = "Checking"
    if at_boundary:
        session._schedule_tool_boundary()
    session._current_turn_task = asyncio.create_task(session._await_tts_chain())
    try:
        await asyncio.wait_for(stream.end_started.wait(), 30)
        await asyncio.wait_for(session.interrupt(), 30)
        assert stream.aborted
        assert pump.done()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)


@pytest.mark.parametrize("during_feed", [False, True])
async def test_timeout_preserves_stream_until_cleanup_without_second_drain(during_feed):
    import time

    session = make_session()
    stream = HungStream()
    session._speech.stream = stream
    session._speech.pump = asyncio.create_task(session._pump_tts_stream(stream, ["Checking", 0]))
    pump = session._speech.pump
    if during_feed:
        session._speech.tail = asyncio.create_task(asyncio.Event().wait())
    session._turn_deadline = time.monotonic() + 0.02

    async def expire():
        with pytest.raises(TimeoutError):
            await session._await_turn_deadline(session._await_tts_chain())

    task = asyncio.create_task(expire())
    try:
        done, _ = await asyncio.wait([task], timeout=0.5)
        assert task in done, "expired turn entered another stream drain"
        await task
        await session._speech.abort_stream()
        assert stream.aborted
        assert pump.done()
    finally:
        task.cancel()
        pump.cancel()
        if session._speech.tail is not None:
            session._speech.tail.cancel()
            await asyncio.gather(session._speech.tail, return_exceptions=True)
        await asyncio.gather(task, pump, return_exceptions=True)


@pytest.mark.parametrize("heard_post", [0, 10, 30])
async def test_multistep_memory_keeps_only_heard_text_per_iteration(heard_post):
    session = make_session()
    pre = Message(
        role="assistant", content=[TextContent(text="Checking…"), ToolUseContent(id="lookup", name="lookup", input={})]
    )
    result = Message(role="tool", content=[TextContent(text="tool result")])
    post = Message(role="assistant", content=[TextContent(text="Order has shipped tomorrow.")])
    root = SimpleNamespace(memory=[pre, result, post], output=post)
    session._turn_assistant_text = "Checking… Order has shipped tomorrow."
    session._turn_iteration_prefix = "Checking… "
    session._turn_completed_replies = [(pre, ""), (post, "Checking… ")]
    session._turn_tts_segment_records = [["Checking…", 10], [" Order has shipped tomorrow.", 30]]
    session._turn_heard_bytes = 10 + heard_post
    assert session._apply_interruption_truncation(SimpleNamespace(root_span=lambda: root))
    expected = map_played_bytes_to_text([(" Order has shipped tomorrow.", 30)], heard_post)
    assert root.memory[0].collect_text() == "Checking…"
    assert root.memory[0].content[-1] is pre.content[-1]
    assert root.output.collect_text() == expected
    if heard_post:
        assert root.memory[-1].collect_text() == expected
    else:
        assert root.memory[-1] is result
    assert post.collect_text() == "Order has shipped tomorrow.", "LLM span must retain its original output"


@pytest.mark.parametrize(("source", "pending"), [("greeting", 3000), ("backchannel", 1600)])
@pytest.mark.parametrize("stop", ["interrupt", "fail"])
async def test_unfinished_replay_excludes_audio_queued_before_the_reply(monkeypatch, source, pending, stop):
    ready = asyncio.Event()
    release = asyncio.Event()

    class ReplayTTS(MockTTS):
        async def synthesize(self, text):
            # 100 bytes per character. Only the first word of the replay reaches the caller.
            if text == "Your order has shipped.":
                yield b"\x00\x01" * 250
                if stop == "fail":
                    raise RuntimeError("replay failed")
                ready.set()
                await release.wait()
                return
            yield b"\x00\x01" * (50 * len(text))

    tracker = FakePlaybackTracker()
    model = TestModel(responses=["Checking. Your order has shipped."])
    agent = Agent(name="desk", model=model, tracing_provider=InMemoryTracingProvider)
    session = VoiceSession(agent, MockSTT(), ReplayTTS(), playback_tracker=tracker, turn_detector="heuristic")
    monkeypatch.setattr(session, f"_{source}_pending_bytes", lambda: pending)
    await session._run_turn("Where is it?")
    tracker.playing, tracker.played = True, pending + 1000  # Through "Checking. "
    await session.interrupt()
    tracker.playing = False
    await session._begin_user_turn("Yeah.", replace_user_entry=False)
    if stop == "interrupt":
        try:
            await asyncio.wait_for(ready.wait(), timeout=3)
            tracker.played += 500
            await session.interrupt()
        finally:
            release.set()
    else:
        await session._speech.tail

    root = session._last_run_context.root_span()
    assert [entry.text for entry in session.transcript if entry.role == "assistant"] == ["Checking.", "Your"]
    assert root.memory[-1].collect_text() == root.output.collect_text() == "Checking. Your"


def test_filler_alone_cannot_predict_the_duration_of_silent_speech():
    segments = [("", 900), ("Your order has shipped.", 0)]
    _, tail = UnheardTail.split(segments, 0, finished=True)
    assert tail.replayed_prefix(500, emitted=500, complete=False) == ""
    assert tail.replayed_prefix(500, emitted=2300, complete=True) == "Your"


@pytest.mark.parametrize("played", [0, 900], ids=["before_preamble", "after_preamble"])
@pytest.mark.parametrize("outcome", ["complete", "interrupt", "fail"])
async def test_replay_retries_a_silent_tool_result_before_restoring_it(played, outcome):
    result = "Your order has shipped."
    ready = asyncio.Event()
    release = asyncio.Event()

    async def lookup() -> str:
        return "shipped"

    class SilentResult(MockTTS):
        async def synthesize(self, text):
            self.synthesized_texts.append(text)
            if len(self.synthesized_texts) == 2 and text.strip() == result:
                return
            # 100 bytes per character. Stop the replay just after "Checking. " or "Your ".
            audio = b"\x00\x01" * (50 * len(text))
            if len(self.synthesized_texts) == 3 and outcome != "complete":
                yield audio[: 500 if played else 1000]
                if outcome == "fail":
                    raise RuntimeError("replay failed")
                ready.set()
                await release.wait()
                return
            yield audio

    preamble = Message(
        role="assistant",
        content=[TextContent(text="Checking. "), ToolUseContent(id="a", name="lookup", input={})],
        stop_reason="tool_use",
    )
    model = TestModel(responses=[preamble, result])
    agent = Agent(name="desk", model=model, tools=[lookup], tracing_provider=InMemoryTracingProvider)
    tracker = FakePlaybackTracker()
    tts = SilentResult()
    session = VoiceSession(agent, MockSTT(), tts, playback_tracker=tracker, turn_detector="heuristic", tool_beat_secs=0)
    await session._run_turn("Where is it?")
    assert tracker.emitted_bytes == 900
    tracker.playing, tracker.played = True, played
    await session.interrupt()
    tracker.playing = False
    root = session._last_run_context.root_span()
    assert root.output.collect_text() == ""

    await session._begin_user_turn("Yeah.", replace_user_entry=False)
    assert session._speech.tail is not None
    if outcome == "interrupt":
        try:
            await asyncio.wait_for(ready.wait(), timeout=3)
            tracker.played += 400 if played else 900
            tracker.playing = True
            await session.interrupt()
        finally:
            release.set()
    else:
        await session._speech.tail
    replay = result if played else f"Checking. {result}"
    assert tts.synthesized_texts[2:] == [replay]
    if outcome == "complete":
        assert tracker.emitted_bytes == 900 + 100 * len(replay)
    expected = result if outcome == "complete" else ("Your" if played else "")
    heard = f"Checking. {expected}".rstrip()
    assert " ".join(e.text for e in session.transcript if e.role == "assistant") == heard
    assert " ".join(m.collect_text() for m in root.memory if m.role == "assistant") == heard
    assert root.output.collect_text() == expected
    assert model.call_count == 2


async def test_resuming_speech_does_not_overwrite_replaced_memory_with_identical_text():
    session = make_session()
    full = "Your order will arrive before noon on Friday."
    original = Message(role="assistant", content=[TextContent(text=full)])
    root = SimpleNamespace(memory=[original], output=original)
    ctx = session._last_run_context = SimpleNamespace(root_span=lambda: root)
    session._turn_finalized_ok = True
    session._turn_assistant_text = full
    session._turn_completed_replies = [(original, "")]
    session._turn_tts_segment_records = [[full, 100]]
    session._turn_heard_bytes = 60
    assert session._apply_interruption_truncation(ctx)
    assert root.output.collect_text() == "Your order will arrive"

    # Memory compaction replaced the message after the cut. The audio can still resume.
    replacement = copy(root.memory[-1])
    assert replacement is not root.memory[-1]
    root.memory[-1] = root.output = replacement
    assert session._queue_unheard_tail()
    assert not session._queue_unheard_tail()
    await session._speech.tail
    assert session.tts.synthesized_texts == ["before noon on Friday."]
    assert root.memory[-1] is root.output is replacement
    assert original.collect_text() == full


async def test_multistep_memory_truncates_cleaned_message_copy_on_barge_in():
    """Agent._append_memory stores message.without_empty_text_blocks(), which
    allocates a new Message when empty TextContent blocks exist."""
    tool_entered = asyncio.Event()
    release_tool = asyncio.Event()

    async def lookup() -> str:
        tool_entered.set()
        await release_tool.wait()
        return "shipped"

    pre_with_empty = Message(
        role="assistant",
        content=[
            TextContent(text=""),
            TextContent(text="Okay, let me check that order for you right now."),
            ToolUseContent(id="lookup", name="lookup", input={}),
        ],
        stop_reason="tool_use",
    )
    agent = Agent(name="desk", tools=[lookup], model=TestModel(responses=[pre_with_empty, "Done."]))
    tts = MockTTS(chunk=b"\x00" * 3200, num_chunks=4)
    session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
    turn = asyncio.create_task(session._run_turn("check order"))
    try:
        await asyncio.wait_for(tool_entered.wait(), 30)
        # Wait until TTS has emitted the pre-tool audio, then simulate only a prefix played.
        while session._turn_audio_bytes == 0:
            await asyncio.sleep(0)
        session._turn_heard_bytes = session._turn_audio_bytes // 4
        session._cancel_turn.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
    finally:
        release_tool.set()
        await asyncio.gather(turn, return_exceptions=True)

    root = session._last_run_context.root_span()
    assistant_msgs = [m for m in root.memory if m.role == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].collect_text() == "Okay, let"
    assert assistant_msgs[0].metadata.get("interrupted") is True
    assert any(isinstance(c, ToolUseContent) for c in assistant_msgs[0].content)


class FlushStream(MockTTSStream):
    def __init__(self):
        super().__init__()
        self.flushes = 0
        self.drained = asyncio.Event()

    async def flush(self):
        self.flushes += 1
        return True

    async def drain(self):
        await self.drained.wait()
        return True


@pytest.mark.parametrize("failed", [False, True])
async def test_boundary_survives_failed_or_cancelled_predecessor(failed):
    session = make_session()
    stream = FlushStream()
    stream.drained.set()
    session._speech.stream = stream
    session._speech.scheduled = "Checking"

    async def predecessor():
        if failed:
            raise RuntimeError("filler failed")
        raise asyncio.CancelledError

    prev = asyncio.create_task(predecessor())
    await asyncio.gather(prev, return_exceptions=True)
    session._speech.tail = prev
    session._schedule_tool_boundary()
    await asyncio.gather(session._speech.tail, return_exceptions=True)
    assert stream.flushes == 1


async def test_silent_second_tool_does_not_schedule_another_boundary():
    session = make_session()
    stream = FlushStream()
    stream.drained.set()
    session._speech.stream = stream
    session._speech.scheduled = "Checking"
    session._schedule_tool_boundary()
    await session._speech.tail
    session._schedule_tool_boundary()
    await session._speech.tail
    assert stream.flushes == 1


async def test_new_iteration_does_not_mark_unemitted_text_as_heard():
    class DelayedPostStream(FlushStream):
        async def feed(self, text):
            if not self.fed:
                await super().feed(text)
            else:
                self.fed.append(text)  # post-tool audio has not arrived yet

    class TTS(StreamingMockTTS):
        def open_stream(self):
            stream = DelayedPostStream()
            self.streams.append(stream)
            return stream

    tts = TTS()
    session = make_session(tts)
    session._schedule_tts("Checking…")
    await session._speech.tail
    while not session._turn_audio_bytes:
        await asyncio.sleep(0)
    before = session._turn_audio_bytes
    tts.streams[0].drained.set()
    session._schedule_tool_boundary()
    await session._speech.tail
    session._schedule_tts(" Order has shipped.")
    await session._speech.tail
    try:
        assert len(tts.streams) == 1
        assert map_played_bytes_to_text(session._turn_tts_segment_records, before) == "Checking…"
    finally:
        await session._speech.abort_stream()


async def test_deferred_tool_boundary_runs_after_the_held_preamble():
    from timbal.voice.speculative import AudioHold

    class PreambleOnly(MockTTSStream):
        async def feed(self, text):
            if text == "Checking.":
                await super().feed(text)
            else:
                self.fed.append(text)  # Result text arrived, but its audio has not.

    class TTS(StreamingMockTTS):
        def open_stream(self):
            stream = PreambleOnly()
            self.streams.append(stream)
            return stream

    tts = TTS()
    session = make_session(tts, tool_beat_secs=0.1)
    hold = session._audio_hold = AudioHold()
    beats = []

    async def beat():
        beats.append(session._turn_audio_bytes)

    session._await_tool_beat = beat
    session._schedule_tts("Checking.")
    session._schedule_tool_boundary()
    session._schedule_tool_boundary()  # The final tool call repeats its streamed announcement.
    await session._await_tts_chain()
    assert not tts.streams

    hold.release()
    await session._flush_speculative_outputs()
    await session._flush_speculative_outputs()
    session._schedule_tts(" Order shipped.")
    await session._await_tts_chain()

    heard = session._turn_audio_bytes
    assert map_played_bytes_to_text(session._heard_segments(), heard) == "Checking."
    assert beats == [heard]
    assert [stream.fed for stream in tts.streams] == [["Checking."], [" Order shipped."]]


async def test_beat_does_not_restart_at_late_poll_wakeup(monkeypatch):
    import timbal.voice.session as mod

    now = [0.0]
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)
        now[0] += delay + (0.04 if len(sleeps) == 1 else 0)

    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(asyncio, "sleep", sleep)

    class Playback:
        @property
        def is_playing(self):
            return now[0] < 0.01

    session = make_session(tool_beat_secs=0.6)
    session.playback = Playback()
    session._speech.scheduled = "Checking"
    session._turn_audio_bytes = 320
    session._turn_audio_playing_until = 0.01
    session._schedule_tool_boundary()
    await session._speech.tail
    assert now[0] == pytest.approx(0.61)


async def test_punctuated_text_flushes_before_tool_arguments_finish():
    from contextlib import aclosing

    from timbal.types.events.delta import DeltaEvent, TextDelta, ToolUse
    from timbal.types.events.output import OutputEvent

    flushed = asyncio.Event()

    class Stream(MockTTSStream):
        async def flush(self):
            flushed.set()
            return True

    class TTS(StreamingMockTTS):
        def open_stream(self):
            stream = Stream()
            self.streams.append(stream)
            return stream

    class StreamingAgent(Agent):
        def __call__(self, **kwargs):
            source = super().__call__(**kwargs)

            async def events():
                async with aclosing(source):
                    async for event in source:
                        if isinstance(event, OutputEvent) and event.path == "desk.llm":
                            for block in event.output.content:
                                item = (
                                    TextDelta(id="text", text_delta=block.text)
                                    if isinstance(block, TextContent)
                                    else ToolUse(id=block.id, name=block.name)
                                )
                                yield DeltaEvent(run_id=event.run_id, path=event.path, call_id=event.call_id, item=item)
                                if isinstance(item, ToolUse):
                                    # Model is still generating arguments: no OutputEvent yet.
                                    await asyncio.wait_for(flushed.wait(), 30)
                        yield event

            return events()

    async def lookup():
        return "shipped"

    agent = StreamingAgent(
        name="desk",
        tools=[lookup],
        model=TestModel(
            responses=[
                Message(
                    role="assistant",
                    content=[
                        TextContent(text="Let me check that for you."),
                        ToolUseContent(id="lookup", name="lookup", input={}),
                    ],
                    stop_reason="tool_use",
                ),
                "It shipped.",
            ]
        ),
    )
    session = VoiceSession(agent=agent, stt=MockSTT(), tts=TTS(), turn_detector="heuristic")
    await asyncio.wait_for(session._run_turn("check it"), 30)
    assert flushed.is_set()
    assert session._last_run_context.root_span().output.collect_text() == "It shipped."


async def test_cancelled_turn_cannot_enter_a_new_drain():
    session = make_session()
    stream = HungStream()
    session._speech.stream = stream

    async def cancelled_turn():
        asyncio.current_task().cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass  # An upstream provider swallowed the deadline cancellation.
        await session._await_tts_chain()

    task = asyncio.create_task(cancelled_turn())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not stream.end_started.is_set()
    assert session._speech.stream is stream
    await session._speech.abort_stream()
